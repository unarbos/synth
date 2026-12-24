"""BX-eligible round selection and pot-specific mixture weights for SN50 strategy signals.

Shared by the live forward runner (strategy/runner.py) and the historical replay
(strategy/backtest.py) so both pick the same round and the same weights at every
decision. Pure selection logic plus small read-only loaders. UTC unix seconds.

Round selection (spec fixed 2026-12-24 after realcharliers' report):
  - A round is BX-eligible for an asset when it is on that asset's round grid and on
    the BX credit stride (sn50/bx_data.py on_stride):
      1h : rounds start every minute; stride T % 900 < 60  -> T at :00/:15/:30/:45.
      24h: each asset starts every 5 minutes on its grid slot; stride T % 3600 < 300
           -> the asset's first round of each hour (:00..:04 depending on the asset).
  - A round T is complete at decision time t when t >= T: submissions close at T
    (arrival < T), and spool files are written before T, so T <= t is the no-lookahead
    availability rule.
  - At each decision use the latest complete eligible round with at least one valid
    submission; if that round is older than the max age the asset has no signal for
    that horizon (the strategy sees a missing signal and follows its own rules).
      24h max age: 75 min. 1h max age: 2 x 15 min stride = 30 min.

Weights:
  - Pot-specific all-player mixture (EM) weights of the latest FINAL block of the
    matching pot whose weights were available at decision time:
      1h -> pot "1h"; 24h crypto -> "24h_crypto"; 24h equity/index/commodity -> "24h_eq".
  - Renormalized over the miners who responded in the round, plus the house
    component (house_weight) when the vintage has one. The house enters as its
    zero-drift lognormal at the round's house sigma (sigma_1h for 1h,
    sigma_1h * sqrt(24) for the 24h terminal horizon).
  - If the responding miners' pot weight sums to zero (or no vintage is available
    yet) the miners are equal-weighted and the fallback mode is recorded.
"""
from __future__ import annotations

import bisect
import csv
import datetime as _dt
import json
import math
import os
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from .types import QUANTILE_KEYS, QUANTILE_PROBS, EnsembleDistribution

# Same asset order as sn50/config.py ASSETS_24H (the 24h grid slot is index % 5).
GRID_ASSETS_24H: tuple[str, ...] = (
    "BTC", "ETH", "SOL", "XRP", "HYPE", "XAU", "SP500", "NVDAX",
    "GOOGLX", "TSLAX", "AAPLX", "WTIOIL", "SPCX",
)
ASSETS_1H: tuple[str, ...] = ("BTC", "ETH", "SOL", "XRP", "HYPE")
POT_ASSETS: dict[str, tuple[str, ...]] = {
    "1h": ASSETS_1H,
    "24h_crypto": ASSETS_1H,
    "24h_eq": ("XAU", "NVDAX", "GOOGLX", "TSLAX", "AAPLX", "WTIOIL", "SPCX", "SP500"),
}

STRIDE_S = {"1h": 900, "24h": 3600}
STRIDE_WIN_S = {"1h": 60, "24h": 300}
MAX_AGE_S = {"24h": 75 * 60, "1h": 2 * STRIDE_S["1h"]}

DEFAULT_EM_WEIGHTS_DIR = os.environ.get("SN50_EM_WEIGHTS_DIR", "/srv/sn50/state/em_weights")
DEFAULT_EM_WEIGHTS_CSV = os.environ.get(
    "SN50_EM_WEIGHTS_CSV", "/var/www/sn50/data/em_weights/em_weights.csv"
)
# The public EM export runs every 30 min after the scorer computed the block; a vintage
# counts as available this long after the block's credit computed_at.
EM_PUBLISH_LAG_S = 3600
BLOCK_S = 12 * 3600

HOUSE_KEY = "__house__"


def pot_for(horizon: str, asset: str) -> str | None:
    if horizon == "1h":
        return "1h" if asset in POT_ASSETS["1h"] else None
    if horizon == "24h":
        if asset in POT_ASSETS["24h_crypto"]:
            return "24h_crypto"
        if asset in POT_ASSETS["24h_eq"]:
            return "24h_eq"
    return None


def on_grid(horizon: str, asset: str, t: int) -> bool:
    if t % 60:
        return False
    if horizon == "1h":
        return asset in ASSETS_1H
    if asset not in GRID_ASSETS_24H:
        return False
    return (t // 60) % 5 == GRID_ASSETS_24H.index(asset) % 5


def is_eligible(horizon: str, asset: str, t: int) -> bool:
    """BX credit stride round for this asset (sn50.bx_data.on_stride + asset grid)."""
    return on_grid(horizon, asset, t) and (t % STRIDE_S[horizon] < STRIDE_WIN_S[horizon])


def eligible_rounds_desc(horizon: str, asset: str, decision_ts: int, n: int) -> list[int]:
    """The n latest eligible rounds T of (horizon, asset) with T <= decision_ts, newest first."""
    t = (int(decision_ts) // 60) * 60
    out: list[int] = []
    # bounded scan: eligible rounds are at most one stride apart per asset
    limit = t - (n + 2) * STRIDE_S[horizon] - 600
    while t >= limit and len(out) < n:
        if is_eligible(horizon, asset, t):
            out.append(t)
        t -= 60
    return out


def rounds_within_max_age(horizon: str, asset: str, decision_ts: int) -> list[int]:
    """Eligible complete rounds whose age at decision_ts is <= the horizon max age."""
    max_age = MAX_AGE_S[horizon]
    n = max_age // STRIDE_S[horizon] + 2
    return [t for t in eligible_rounds_desc(horizon, asset, decision_ts, n) if decision_ts - t <= max_age]


# --------------------------------------------------------------------------- weights


def _parse_utc(s: str) -> int:
    return int(_dt.datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=_dt.timezone.utc).timestamp())


@dataclass
class WeightVintage:
    pot: str
    block_start: int
    computed_at: int
    available_ts: int
    by_hotkey: dict[str, float]
    by_uid: dict[int, float]
    house_weight: float

    @property
    def label(self) -> str:
        c = _dt.datetime.fromtimestamp(self.computed_at, _dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        b = _dt.datetime.fromtimestamp(self.block_start, _dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        return f"{self.pot}@{b}|computed:{c}"

    def weight_of(self, uid: int, hotkey: str) -> float:
        if hotkey and hotkey in self.by_hotkey:
            return self.by_hotkey[hotkey]
        if hotkey and any(True for _ in self.by_hotkey):
            # hotkey known to the round but not to this vintage: fall through to uid only
            # if that uid is unambiguous in the vintage
            return self.by_uid.get(uid, 0.0) if uid in self._unique_uids else 0.0
        return self.by_uid.get(uid, 0.0)

    _unique_uids: set[int] = field(default_factory=set)


class PotWeightStore:
    """Read-only vintages of pot-specific mixture weights, looked up as of a decision time."""

    def __init__(self, vintages: dict[str, list[WeightVintage]] | None = None) -> None:
        self._v: dict[str, list[WeightVintage]] = {}
        for pot, vs in (vintages or {}).items():
            self._v[pot] = sorted(vs, key=lambda v: (v.available_ts, v.block_start))
        self._sig: tuple[Any, ...] | None = None
        self._src: tuple[str, str] | None = None

    @classmethod
    def from_sources(
        cls,
        em_dir: str | None = DEFAULT_EM_WEIGHTS_DIR,
        em_csv: str | None = DEFAULT_EM_WEIGHTS_CSV,
    ) -> "PotWeightStore":
        st = cls()
        st._src = (em_dir or "", em_csv or "")
        st.reload()
        return st

    def _signature(self) -> tuple[Any, ...]:
        em_dir, em_csv = self._src or ("", "")
        sig: list[Any] = []
        if em_dir and os.path.isdir(em_dir):
            try:
                sig.append((em_dir, os.path.getmtime(em_dir), len(os.listdir(em_dir))))
            except OSError:
                pass
        if em_csv and os.path.exists(em_csv):
            try:
                sig.append((em_csv, os.path.getmtime(em_csv)))
            except OSError:
                pass
        return tuple(sig)

    def reload(self) -> None:
        if self._src is None:
            return
        sig = self._signature()
        if sig == self._sig and self._v:
            return
        em_dir, em_csv = self._src
        vintages: dict[str, list[WeightVintage]] = {}
        if em_dir and os.path.isdir(em_dir):
            vintages = load_vintages_from_cache_dir(em_dir)
        if not any(vintages.values()) and em_csv and os.path.exists(em_csv):
            vintages = load_vintages_from_csv(em_csv)
        self._v = {p: sorted(vs, key=lambda v: (v.available_ts, v.block_start)) for p, vs in vintages.items()}
        self._sig = sig

    def as_of(self, pot: str, decision_ts: int) -> WeightVintage | None:
        """Latest vintage of pot available at decision_ts (available_ts <= decision_ts)."""
        self.reload()
        vs = self._v.get(pot) or []
        best: WeightVintage | None = None
        for v in vs:
            if v.available_ts <= decision_ts:
                if best is None or (v.block_start, v.available_ts) > (best.block_start, best.available_ts):
                    best = v
            # do not break: availability order follows block order in practice, but stay safe
        return best


def _mk_vintage(pot: str, block_start: int, computed_at: int, available_ts: int,
                keys: Iterable[tuple[int, str, float]], house_weight: float) -> WeightVintage:
    by_hotkey: dict[str, float] = {}
    by_uid: dict[int, float] = {}
    uid_count: dict[int, int] = {}
    for uid, hk, w in keys:
        w = max(float(w or 0.0), 0.0)
        if hk:
            by_hotkey[hk] = by_hotkey.get(hk, 0.0) + w
        by_uid[int(uid)] = by_uid.get(int(uid), 0.0) + w
        uid_count[int(uid)] = uid_count.get(int(uid), 0) + 1
    v = WeightVintage(pot, int(block_start), int(computed_at), int(available_ts), by_hotkey, by_uid,
                      max(float(house_weight or 0.0), 0.0))
    v._unique_uids = {u for u, c in uid_count.items() if c == 1}
    return v


def load_vintages_from_cache_dir(em_dir: str) -> dict[str, list[WeightVintage]]:
    """EM export cache: <pot>_<block_start>.json with computed_at, house_weight, keys."""
    out: dict[str, list[WeightVintage]] = {}
    for p in sorted(Path(em_dir).glob("*_*.json")):
        try:
            rec = json.loads(p.read_text())
        except Exception:
            continue
        if not rec.get("ok") or "keys" not in rec:
            continue
        pot = str(rec["pot"])
        computed = _parse_utc(rec["computed_at"])
        # Not the file mtime: blocks finalized before the export existed were backfilled in one
        # batch, so their mtime is later than when the weights were actually computable.
        available = computed + EM_PUBLISH_LAG_S
        keys = [(int(k[0]), str(k[2] or ""), float(k[4] or 0.0)) for k in rec["keys"]]
        out.setdefault(pot, []).append(
            _mk_vintage(pot, int(rec["block_start"]), computed, available, keys, rec.get("house_weight") or 0.0)
        )
    return out


def load_vintages_from_csv(em_csv: str) -> dict[str, list[WeightVintage]]:
    """Public export em_weights.csv (final blocks). Available = credit_computed_at + 1h."""
    blocks_csv = os.path.join(os.path.dirname(em_csv), "em_weights_blocks.csv")
    computed: dict[tuple[str, int], int] = {}
    if os.path.exists(blocks_csv):
        with open(blocks_csv, newline="") as f:
            for r in csv.DictReader(f):
                try:
                    computed[(r["pot"], int(r["block_start"]))] = _parse_utc(r["credit_computed_at_utc"])
                except Exception:
                    continue
    grouped: dict[tuple[str, int], list[tuple[int, str, float]]] = {}
    house: dict[tuple[str, int], float] = {}
    with open(em_csv, newline="") as f:
        for r in csv.DictReader(f):
            key = (r["pot"], int(r["block_start"]))
            grouped.setdefault(key, []).append((int(r["uid"]), r.get("hotkey") or "", float(r["em_weight"] or 0.0)))
            house[key] = float(r.get("house_weight") or 0.0)
    out: dict[str, list[WeightVintage]] = {}
    for (pot, b0), keys in grouped.items():
        c = computed.get((pot, b0), b0 + BLOCK_S + 26 * 3600)
        out.setdefault(pot, []).append(_mk_vintage(pot, b0, c, c + EM_PUBLISH_LAG_S, keys, house.get((pot, b0), 0.0)))
    return out


@dataclass
class BlendWeights:
    miner_weights: list[float]  # normalized, aligns with responders
    house_weight: float         # normalized house share (0 if not included)
    mode: str                   # pot_mixture | pot_mixture_house | equal_fallback | equal_no_vintage
    coverage: float | None      # responding miner pot weight / all miner pot weight in the vintage
    responder_weight_sum: float


def blend_weights(
    responders: list[tuple[int, str]],
    vintage: WeightVintage | None,
    house_available: bool,
) -> BlendWeights:
    n = len(responders)
    if n == 0:
        return BlendWeights([], 0.0, "no_responders", None, 0.0)
    if vintage is None:
        return BlendWeights([1.0 / n] * n, 0.0, "equal_no_vintage", None, 0.0)
    raw = [vintage.weight_of(int(uid), str(hk)) for uid, hk in responders]
    s = float(sum(raw))
    total_miners = float(sum(vintage.by_uid.values()))
    coverage = (s / total_miners) if total_miners > 0 else None
    hw = vintage.house_weight if (house_available and vintage.house_weight > 0) else 0.0
    if s <= 0:
        # equal miners; keep the house share relative to an equal miner pool only if house exists
        return BlendWeights([1.0 / n] * n, 0.0, "equal_fallback", coverage, s)
    denom = s + hw
    mode = "pot_mixture_house" if hw > 0 else "pot_mixture"
    return BlendWeights([w / denom for w in raw], hw / denom, mode, coverage, s)


# --------------------------------------------------------------------------- distributions

_BX_EDGES: tuple[float, ...] = (
    (-math.inf,) + tuple(round(-6.0 + 0.4 * i, 6) for i in range(31)) + (math.inf,)
)
_BX_MID: tuple[float, ...] = (
    (-6.2,) + tuple((_BX_EDGES[i] + _BX_EDGES[i + 1]) / 2.0 for i in range(1, 31)) + (6.2,)
)


def _norm_cdf(x: float) -> float:
    return 0.5 * math.erfc(-x / math.sqrt(2.0))


def bin_scale(horizon: str, sigma_1h: float) -> float:
    """BX standardises by the horizon sigma: s = sigma_1h * sqrt(h / 60 min) (sn50 bx_density.counts_from_paths)."""
    return sigma_1h if horizon == "1h" else sigma_1h * math.sqrt(24.0)


def house_bin_probs_sigma(horizon: str, sigma_1h: float) -> list[float]:
    sig_h = sigma_1h if horizon == "1h" else sigma_1h * math.sqrt(24.0)
    mu_lr = -0.5 * sig_h * sig_h
    probs = []
    for i in range(32):
        lo = _BX_EDGES[i] * sig_h
        hi = _BX_EDGES[i + 1] * sig_h
        p = _norm_cdf((hi - mu_lr) / sig_h) - _norm_cdf((lo - mu_lr) / sig_h)
        probs.append(max(p, 0.0))
    tot = sum(probs)
    return [p / tot for p in probs] if tot > 0 else [1.0 / 32] * 32


def bin_log_returns(log_r: np.ndarray, sigma_1h: float, horizon: str = "1h") -> np.ndarray:
    """Normalized 32-bin histogram of z = log_return / (sigma_1h * sqrt(h/60)) on the BX grid."""
    z = np.asarray(log_r, dtype=np.float64) / bin_scale(horizon, sigma_1h)
    idx = np.searchsorted(np.asarray(_BX_EDGES[1:-1]), z, side="right")
    c = np.bincount(idx, minlength=32).astype(np.float64)
    s = c.sum()
    return c / s if s > 0 else c


def distribution_from_components(
    horizon: str,
    round_ts: int,
    comps: list[tuple[np.ndarray, float]],
    house: tuple[list[float], float] | None,
    sigma_1h: float | None,
    house_vol: float | None,
    mode: str,
    n_miners: int,
) -> EnsembleDistribution | None:
    """Mixture summary of weighted per-miner terminal log-return samples (+ optional house).

    comps: [(log_returns, normalized weight)]. Moments use every miner's own samples
    (same binned moments as the replay); quantiles, skew and tails use the BX 32-bin grid
    (z = log return / horizon sigma, bin midpoints), which is also what the replay reads from
    bx.sqlite, so live and replay summarize the same mixture the same way.
    """
    if not comps or sigma_1h is None or sigma_1h <= 0:
        return None
    w = np.array([cw for _, cw in comps], dtype=np.float64)
    if w.sum() <= 0:
        return None
    # Per-miner moments from each miner's BX-binned terminal histogram, exactly as the replay
    # computes them from bx.sqlite, so live and replay produce the same distribution.
    miner_hists = [bin_log_returns(lr, sigma_1h, horizon) for lr, _ in comps]
    moments = [binned_moments(h, sigma_1h, horizon) for h in miner_hists]
    mus = np.array([m[0] for m in moments])
    vars_ = np.array([m[1] for m in moments])
    pups = np.array([m[2] for m in moments])

    hist = np.zeros(32)
    for mh, (_, cw) in zip(miner_hists, comps):
        hist += cw * mh
    house_mu = 0.0
    if house is not None and house[1] > 0:
        hp, hw = house
        hist = hist + hw * np.asarray(hp)
        # house simple-return moments: zero drift => E[simple] = 0
        sig_h = sigma_1h if horizon == "1h" else sigma_1h * math.sqrt(24.0)
        house_var = math.expm1(sig_h * sig_h)
        house_pup = 0.5 * math.erfc((sig_h / 2.0) / math.sqrt(2.0))
    else:
        hw = 0.0
        house_var = 0.0
        house_pup = 0.0
    tot = hist.sum()
    if tot <= 0:
        return None
    probs = hist / tot

    mu = float((w * mus).sum() + hw * house_mu)
    var = float((w * (vars_ + mus ** 2)).sum() + hw * (house_var + house_mu ** 2) - mu ** 2)
    vol = math.sqrt(max(var, 1e-12))
    p_up = float((w * pups).sum() + hw * house_pup)

    sr = np.array([math.expm1(m * bin_scale(horizon, sigma_1h)) for m in _BX_MID])
    centered = sr - mu
    m3 = float((probs * centered ** 3).sum())
    skew = m3 / vol ** 3 if vol > 1e-12 else 0.0
    left_tail = float(probs[centered < -2.0 * vol].sum())
    right_tail = float(probs[centered > 2.0 * vol].sum())
    cdf = np.cumsum(probs)
    qs = np.interp(QUANTILE_PROBS, cdf, sr)
    quantiles = {k: float(q) for k, q in zip(QUANTILE_KEYS, qs)}
    dispersion = float(mus.std()) if len(mus) > 1 else 0.0
    house_p_up = (0.5 * math.erfc((house_vol / 2.0) / math.sqrt(2.0))) if (house_vol and house_vol > 0) else None
    return EnsembleDistribution(
        horizon=horizon,  # type: ignore[arg-type]
        round_ts=int(round_ts),
        n_miners=int(n_miners),
        weight_mode=mode,
        mean_ret=mu,
        vol=vol,
        p_up=p_up,
        skew=skew,
        quantiles=quantiles,
        left_tail_prob=left_tail,
        right_tail_prob=right_tail,
        dispersion=dispersion,
        house_vol=house_vol,
        house_p_up=house_p_up,
    )


def distribution_from_binned(
    horizon: str,
    round_ts: int,
    miners: list[tuple[np.ndarray, float]],
    miner_moments: list[tuple[float, float, float]],
    house_w: float,
    sigma_1h: float | None,
    house_vol: float | None,
    mode: str,
) -> EnsembleDistribution | None:
    """Replay variant: miners given as normalized 32-bin histograms + (mean, var, p_up) moments."""
    if not miners or sigma_1h is None or sigma_1h <= 0:
        return None
    sr = np.array([math.expm1(m * bin_scale(horizon, sigma_1h)) for m in _BX_MID])
    w = np.array([cw for _, cw in miners], dtype=np.float64)
    if w.sum() <= 0:
        return None
    hist = np.zeros(32)
    for (h, cw) in miners:
        hist += cw * h
    mus = np.array([m[0] for m in miner_moments])
    vars_ = np.array([m[1] for m in miner_moments])
    pups = np.array([m[2] for m in miner_moments])
    hw = house_w if house_w > 0 else 0.0
    if hw > 0:
        hist += hw * np.asarray(house_bin_probs_sigma(horizon, sigma_1h))
    tot = hist.sum()
    if tot <= 0:
        return None
    probs = hist / tot
    if hw > 0:
        sig_h = sigma_1h if horizon == "1h" else sigma_1h * math.sqrt(24.0)
        house_var = math.expm1(sig_h * sig_h)
        house_pup = 0.5 * math.erfc((sig_h / 2.0) / math.sqrt(2.0))
    else:
        house_var = 0.0
        house_pup = 0.0
    mu = float((w * mus).sum())
    var = float((w * (vars_ + mus ** 2)).sum() + hw * house_var - mu ** 2)
    vol = math.sqrt(max(var, 1e-12))
    p_up = float((w * pups).sum() + hw * house_pup)
    centered = sr - mu
    m3 = float((probs * centered ** 3).sum())
    skew = m3 / vol ** 3 if vol > 1e-12 else 0.0
    left_tail = float(probs[centered < -2.0 * vol].sum())
    right_tail = float(probs[centered > 2.0 * vol].sum())
    cdf = np.cumsum(probs)
    qs = np.interp(QUANTILE_PROBS, cdf, sr)
    quantiles = {k: float(q) for k, q in zip(QUANTILE_KEYS, qs)}
    house_p_up = (0.5 * math.erfc((house_vol / 2.0) / math.sqrt(2.0))) if (house_vol and house_vol > 0) else None
    return EnsembleDistribution(
        horizon=horizon,  # type: ignore[arg-type]
        round_ts=int(round_ts),
        n_miners=len(miners),
        weight_mode=mode,
        mean_ret=mu,
        vol=vol,
        p_up=p_up,
        skew=skew,
        quantiles=quantiles,
        left_tail_prob=left_tail,
        right_tail_prob=right_tail,
        dispersion=float(mus.std()) if len(mus) > 1 else 0.0,
        house_vol=house_vol,
        house_p_up=house_p_up,
    )


def binned_moments(hist: np.ndarray, sigma_1h: float, horizon: str = "1h") -> tuple[float, float, float]:
    s = hist.sum()
    p = hist / s if s > 0 else hist
    sr = np.array([math.expm1(m * bin_scale(horizon, sigma_1h)) for m in _BX_MID])
    mu = float((p * sr).sum())
    var = float((p * (sr - mu) ** 2).sum())
    # P(return > 0) = P(z > 0): bins with midpoint > 0
    pup = float(sum(pi for pi, m in zip(p, _BX_MID) if m > 0))
    return mu, var, pup


# --------------------------------------------------------------------------- meta rows

@dataclass
class SignalMeta:
    ts: int
    asset: str
    horizon: str
    round_ts: int | None
    round_age_s: int | None
    weight_vintage: str
    responders: int
    responder_weight_coverage: float | None
    fallback_mode: str
    pot: str | None = None
    house_weight: float | None = None
    prev_round_ts: int | None = None


META_COLUMNS = (
    "ts", "asset", "horizon", "pot", "round_ts", "round_age_s", "prev_round_ts",
    "weight_vintage", "responders", "responder_weight_coverage", "house_weight", "fallback_mode",
)
