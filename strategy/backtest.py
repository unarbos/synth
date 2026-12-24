"""Deterministic 1-minute historical backtester for canonical SN50 strategies.

Replays real historical SN50 ensemble signals (with empirical binned tail
probabilities from bx.sqlite where available), real 1-minute Hyperliquid OHLCV
bars (candleSnapshot), and real hourly Hyperliquid funding rates through the
exact same Simulator engine used in live forward paper trading.

Honest execution model:
  - Per-asset Hyperliquid Tier-0 fees (both positive = cost paid):
      * Main-dex crypto (BTC, ETH, SOL, XRP, HYPE): 4.5 bps taker / +1.5 bps maker
      * HIP-3 xyz growthMode: 0.9 bps taker / +0.3 bps maker
      * HIP-3 xyz non-growthMode (XAU): 9.0 bps taker / +3.0 bps maker
  - Taker orders use L1 touch fallback (default 1.0 bps half-spread = 2.0 bps
    full spread) because historical top-20 l2Book depth was not recorded prior
    to live runner deployment; documented explicitly in backtest metadata.
  - Passive post-only limit orders are tick-rounded per Hyperliquid perp rules,
    fill ONLY when the real 1m bar strictly trades through the limit price
    (bar.low < bid or bar.high > ask), are capped at 10% of real 1m bar.volume
    per side per asset, keep partial remainders resting, and pay +1.5 bps maker
    fees (main-dex crypto).
  - Hourly Hyperliquid funding accrues on UTC hour boundaries using the
    pre-rollover settled rate (zero lookahead).

Usage:
  PYTHONPATH=. python3 -m strategy.backtest \
    --paper-db /var/lib/sn50-paper/paper.sqlite \
    --bx-db /srv/sn50/bx/data/bx.sqlite \
    --cache-dir /srv/sn50/strategy-runner/cache \
    --versions v0_baseline v1_tail_gated_mm v2_tail_gated_carry \
    --out /srv/sn50/strategy-runner/backtests.json
"""
from __future__ import annotations

import argparse
import bisect
import json
import math
import os
import sqlite3
import struct
import zlib
import tempfile
import time
import urllib.request
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

from .registry import build_strategy, github_source_url, list_versions
from .signal_select import (
    DEFAULT_EM_WEIGHTS_CSV,
    DEFAULT_EM_WEIGHTS_DIR,
    MAX_AGE_S,
    PotWeightStore,
    binned_moments,
    blend_weights,
    distribution_from_binned,
    eligible_rounds_desc,
    pot_for,
    rounds_within_max_age,
)
from .simulator import Mark, Simulator, compute_metrics
from .types import (
    ASSETS_1H,
    HL_FEE_SCHEDULE,
    HL_SYMBOLS,
    QUANTILE_KEYS,
    QUANTILE_PROBS,
    AssetSignal,
    Candle,
    EnsembleDistribution,
    MarketState,
    RiskConfig,
)

# Standard normal quantiles for fallback when a round has no bx.sqlite binned counts
_NORMAL_Z: dict[str, float] = {
    "p05": -1.6448536269514722,
    "p10": -1.2815515655446004,
    "p25": -0.6744897501960817,
    "p50": 0.0,
    "p75": 0.6744897501960817,
    "p90": 1.2815515655446004,
    "p95": 1.6448536269514722,
}
_NORMAL_2SIGMA_TAIL = 0.022750131948179195
HL_INFO_URL = "https://api.hyperliquid.xyz/info"

# Exact BX 32-bin standardized log-return grid (matches sn50/bx_density.py)
_BX_EDGES: tuple[float, ...] = (
    (-math.inf,) + tuple(round(-6.0 + 0.4 * i, 6) for i in range(31)) + (math.inf,)
)
_BX_MID: tuple[float, ...] = (
    (-6.2,) + tuple((_BX_EDGES[i] + _BX_EDGES[i + 1]) / 2.0 for i in range(1, 31)) + (6.2,)
)


@dataclass
class HistoricalTape:
    """Aligned 1-minute historical replay tape."""

    timestamps: list[int]
    assets: tuple[str, ...]
    mids_by_ts: dict[int, dict[str, float]]
    # asset -> sorted list of (round_T, EnsembleDistribution)
    signals_by_asset: dict[str, list[tuple[int, EnsembleDistribution]]]
    # asset -> {hour_ts: hourly_funding_rate} where hour_ts is the settlement timestamp
    funding_by_asset: dict[str, dict[int, float]]
    half_spread_bps: float = 1.0
    # asset -> {bar_start_ts: Candle} (real 1m OHLCV bars from HL candleSnapshot)
    candles_by_asset: dict[str, dict[int, Candle]] = field(default_factory=dict)
    candle_source: str = "synthetic_mids"
    # (horizon, asset) -> {round_T: [(uid, hotkey, 32-bin hist of the terminal horizon)]}
    bx_rounds: dict = field(default_factory=dict)
    # (horizon, asset, round_T) -> sigma_1h (BX rmeta)
    bx_sigma: dict = field(default_factory=dict)
    # asset -> {hour_ts: house_vol} from the legacy paper signals (hourly anchor)
    house_vol_by_asset: dict = field(default_factory=dict)
    weights: Any = None
    n_signals_total: int = 0
    n_signals_real_tails: int = 0
    n_signals_normal_fallback: int = 0


def _decode_counts(blob: bytes) -> Any:
    import numpy as np

    if blob[:1] == b"x":  # zlib-compressed extracts (tests)
        blob = zlib.decompress(blob[1:])
    return np.frombuffer(blob, dtype="<u2").reshape(4, 32).astype(np.float64)


def load_bx_eligible_rounds(
    bx_db_path: str,
    assets: tuple[str, ...],
    horizons: tuple[str, ...] = ("1h", "24h"),
) -> tuple[dict, dict]:
    """BX-eligible rounds per (horizon, asset) with each responder's terminal-horizon binned forecast.

    Terminal slice: 1h -> 60 min (index 3 of [5, 15, 30, 60]); 24h -> 1440 min (index 3 of
    [5, 30, 180, 1440]). Eligibility: 1h T % 900 < 60; 24h T % 3600 < 300 on the asset grid.
    """
    from .signal_select import is_eligible

    rounds: dict = {}
    sigma: dict = {}
    if not bx_db_path or not os.path.exists(bx_db_path):
        return rounds, sigma
    conn = sqlite3.connect(f"file:{bx_db_path}?mode=ro", uri=True, timeout=60)
    try:
        ph = ",".join("?" for _ in assets)
        ens_cols = {r[1] for r in conn.execute("PRAGMA table_info(ens)")}
        hk_col = "hotkey" if "hotkey" in ens_cols else "CAST(uid AS TEXT)"
        for comp in horizons:
            stride, win = (900, 60) if comp == "1h" else (3600, 300)
            for asset, t, sg in conn.execute(
                f"SELECT asset, T, sigma FROM rmeta WHERE comp=? AND asset IN ({ph}) AND T % ? < ? AND sigma > 0",
                (comp, *assets, stride, win),
            ):
                sigma[(comp, str(asset), int(t))] = float(sg)
            seen: dict = defaultdict(set)
            for asset, t, uid, hotkey, blob in conn.execute(
                f"SELECT asset, T, uid, {hk_col}, counts FROM ens WHERE comp=? AND asset IN ({ph})"
                f" AND T % ? < ? ORDER BY T",
                (comp, *assets, stride, win),
            ):
                asset = str(asset)
                t = int(t)
                if blob is None or not is_eligible(comp, asset, t) or int(uid) >= 256:
                    continue
                hk = str(hotkey or "")
                if hk in seen[(asset, t)]:
                    continue
                try:
                    c = _decode_counts(bytes(blob))[3]
                except Exception:
                    continue
                if c.sum() <= 0:
                    continue
                seen[(asset, t)].add(hk)
                rounds.setdefault((comp, asset), {}).setdefault(t, []).append((int(uid), hk, c / c.sum()))
    finally:
        conn.close()
    return rounds, sigma


class ReplaySignalSelector:
    """Same round selection and pot weighting as the live runner, on BX binned rounds."""

    def __init__(self, tape: "HistoricalTape") -> None:
        self.tape = tape
        self.weights: PotWeightStore = tape.weights or PotWeightStore()
        self._dist_cache: dict = {}
        self.meta: list[dict[str, Any]] = []

    def _house_vol(self, asset: str, hour_ts: int) -> float | None:
        return self.tape.house_vol_by_asset.get(asset, {}).get(hour_ts)

    def build(self, horizon: str, asset: str, rt: int, decision_ts: int, hour_ts: int):
        miners = self.tape.bx_rounds.get((horizon, asset), {}).get(rt) or []
        pot = pot_for(horizon, asset)
        vintage = self.weights.as_of(pot, decision_ts) if pot else None
        vlabel = vintage.label if vintage else "none"
        key = (horizon, asset, rt, vlabel, hour_ts)
        sigma = self.tape.bx_sigma.get((horizon, asset, rt))
        blend = blend_weights([(u, h) for u, h, _ in miners], vintage, house_available=sigma is not None)
        meta = {
            "ts": decision_ts, "asset": asset, "horizon": horizon, "pot": pot, "round_ts": rt,
            "round_age_s": decision_ts - rt, "weight_vintage": vlabel, "responders": len(miners),
            "responder_weight_coverage": blend.coverage, "fallback_mode": blend.mode,
            "house_weight": vintage.house_weight if vintage else None, "prev_round_ts": None,
        }
        if key in self._dist_cache:
            return self._dist_cache[key], meta
        comps = []
        moms = []
        if sigma:
            for (u, h, hist), w in zip(miners, blend.miner_weights):
                if w <= 0:
                    continue
                comps.append((hist, w))
                moms.append(binned_moments(hist, sigma, horizon))
            if not comps and miners:
                comps = [(hist, 1.0 / len(miners)) for _, _, hist in miners]
                moms = [binned_moments(hist, sigma, horizon) for _, _, hist in miners]
        dist = None
        if sigma and comps:
            dist = distribution_from_binned(
                horizon, rt, comps, moms, blend.house_weight, sigma,
                self._house_vol(asset, hour_ts), blend.mode,
            )
        if len(self._dist_cache) > 20000:
            self._dist_cache.clear()
        self._dist_cache[key] = dist
        return dist, meta

    def select(self, horizon: str, asset: str, decision_ts: int, hour_ts: int):
        rounds = self.tape.bx_rounds.get((horizon, asset), {})
        pot = pot_for(horizon, asset)
        chosen = None
        for rt in rounds_within_max_age(horizon, asset, decision_ts):
            if rounds.get(rt):
                chosen = rt
                break
        if chosen is None:
            vintage = self.weights.as_of(pot, decision_ts) if pot else None
            latest_any = eligible_rounds_desc(horizon, asset, decision_ts, 1)
            self.meta.append({
                "ts": decision_ts, "asset": asset, "horizon": horizon, "pot": pot, "round_ts": None,
                "round_age_s": (decision_ts - latest_any[0]) if latest_any else None,
                "weight_vintage": vintage.label if vintage else "none", "responders": 0,
                "responder_weight_coverage": None,
                "fallback_mode": "no_signal_stale" if latest_any else "no_signal",
                "house_weight": vintage.house_weight if vintage else None, "prev_round_ts": None,
            })
            return None, None
        dist, meta = self.build(horizon, asset, chosen, decision_ts, hour_ts)
        prev = None
        for rt in eligible_rounds_desc(horizon, asset, chosen - 60, 3):
            if rounds.get(rt):
                prev, _ = self.build(horizon, asset, rt, decision_ts, hour_ts)
                meta["prev_round_ts"] = rt
                break
        if dist is None:
            meta["fallback_mode"] = "no_signal_build_failed"
        self.meta.append(meta)
        return dist, prev


def _hl_post(payload: dict[str, Any], timeout_s: float = 20.0) -> Any:
    raw = json.dumps(payload).encode()
    for attempt in range(4):
        try:
            req = urllib.request.Request(
                HL_INFO_URL,
                data=raw,
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                return json.loads(resp.read().decode())
        except Exception:
            if attempt == 3:
                raise
            time.sleep(0.5 * (attempt + 1))


def fetch_hl_funding_history(
    assets: tuple[str, ...],
    start_ts: int,
    end_ts: int,
    timeout_s: float = 15.0,
) -> dict[str, dict[int, float]]:
    """Fetch complete paginated hourly funding history from Hyperliquid public API."""
    out: dict[str, dict[int, float]] = {}
    end_ms = (end_ts + 7200) * 1000
    for asset in assets:
        coin = HL_SYMBOLS[asset][1]
        rates: dict[int, float] = {}
        cur_ms = (start_ts - 3600) * 1000
        for _ in range(25):
            rows = _hl_post(
                {
                    "type": "fundingHistory",
                    "coin": coin,
                    "startTime": cur_ms,
                    "endTime": end_ms,
                },
                timeout_s=timeout_s,
            )
            if not rows:
                break
            max_t = cur_ms
            for row in rows:
                t_ms = int(row["time"])
                hour_ts = (t_ms // 1000 // 3600) * 3600
                rates[hour_ts] = float(row["fundingRate"])
                if t_ms > max_t:
                    max_t = t_ms
            if len(rows) < 500 or max_t <= cur_ms:
                break
            cur_ms = max_t + 1
        out[asset] = rates
    return out


def fetch_hl_candles_1m(
    assets: tuple[str, ...],
    start_ts: int,
    end_ts: int,
    cache_dir: str | None = None,
    timeout_s: float = 20.0,
) -> dict[str, dict[int, Candle]]:
    """Fetch paginated real 1m Hyperliquid OHLCV candles with optional on-disk cache."""
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)

    aligned_start = (start_ts // 60) * 60 - 60
    aligned_end = (end_ts // 60) * 60 + 60
    out: dict[str, dict[int, Candle]] = {}

    for asset in assets:
        coin = HL_SYMBOLS[asset][1]
        bars: dict[int, Candle] = {}
        cache_path = (
            os.path.join(cache_dir, f"hl_candles_1m_{asset}.json") if cache_dir else None
        )
        if cache_path and os.path.exists(cache_path):
            try:
                with open(cache_path) as f:
                    cached = json.load(f)
                for row in cached:
                    c = Candle(
                        ts=int(row[0]),
                        open=float(row[1]),
                        high=float(row[2]),
                        low=float(row[3]),
                        close=float(row[4]),
                        volume=float(row[5]),
                    )
                    bars[c.ts] = c
            except Exception:
                bars = {}

        # Determine if cache already covers [aligned_start, aligned_end]
        need_fetch = True
        if bars:
            min_ts = min(bars)
            max_ts = max(bars)
            if min_ts <= aligned_start + 120 and max_ts >= aligned_end - 120:
                need_fetch = False

        if need_fetch:
            # HL candleSnapshot returns up to 5000 1m bars (~3.47 days) per request.
            # Paginate in 3-day chunks (4320 minutes) for deterministic complete coverage.
            chunk_s = 4320 * 60
            cur = aligned_start
            while cur <= aligned_end:
                chunk_end = min(aligned_end, cur + chunk_s)
                rows = _hl_post(
                    {
                        "type": "candleSnapshot",
                        "req": {
                            "coin": coin,
                            "interval": "1m",
                            "startTime": int(cur * 1000),
                            "endTime": int(chunk_end * 1000),
                        },
                    },
                    timeout_s=timeout_s,
                )
                if isinstance(rows, list):
                    for r in rows:
                        bar_ts = (int(r["t"]) // 1000 // 60) * 60
                        bars[bar_ts] = Candle(
                            ts=bar_ts,
                            open=float(r["o"]),
                            high=float(r["h"]),
                            low=float(r["l"]),
                            close=float(r["c"]),
                            volume=float(r.get("v", 0.0)),
                        )
                cur = chunk_end + 60
                time.sleep(0.05)

            if cache_path and bars:
                fd, tmp = tempfile.mkstemp(dir=cache_dir, prefix=f".candles_{asset}.")
                with os.fdopen(fd, "w") as f:
                    json.dump(
                        [
                            [c.ts, c.open, c.high, c.low, c.close, c.volume]
                            for _, c in sorted(bars.items())
                        ],
                        f,
                        separators=(",", ":"),
                    )
                os.chmod(tmp, 0o644)
                os.replace(tmp, cache_path)

        out[asset] = bars
    return out


def _distribution_stats_from_bx_counts(
    blobs: list[bytes],
    sigma_1h: float,
) -> tuple[dict[str, float], float, float, float] | None:
    """Compute (quantiles, skew, left_tail_prob, right_tail_prob) from bx.sqlite 1h counts.

    Each blob in bx.sqlite ens(comp='1h') is a (4, 32) uint16 array for horizons
    [5, 15, 30, 60] minutes; slice [96:128] is the 60-minute (1h) 32-bin histogram
    over standardized log returns z = log(P_{t+60}/P_t) / sigma_1h.
    """
    if not blobs or sigma_1h <= 0.0:
        return None
    agg = [0.0] * 32
    n_valid = 0
    for blob in blobs:
        if len(blob) != 256:
            continue
        vals = struct.unpack("<128H", blob)
        c60 = vals[96:128]
        s = sum(c60)
        if s > 0:
            inv_s = 1.0 / s
            for j in range(32):
                agg[j] += c60[j] * inv_s
            n_valid += 1
    tot = sum(agg)
    if n_valid == 0 or tot <= 0.0:
        return None

    probs = [x / tot for x in agg]
    sr = [math.expm1(m * sigma_1h) for m in _BX_MID]
    mu = sum(p * r for p, r in zip(probs, sr))
    var = sum(p * (r - mu) ** 2 for p, r in zip(probs, sr))
    vol = math.sqrt(max(var, 1e-12))
    m3 = sum(p * (r - mu) ** 3 for p, r in zip(probs, sr))
    skew = (m3 / (vol ** 3)) if vol > 1e-12 else 0.0

    # Tail mass is measured around the distribution MEAN (centered), matching runner aggregate_ensemble
    left_tail = sum(p for p, r in zip(probs, sr) if (r - mu) < -2.0 * vol)
    right_tail = sum(p for p, r in zip(probs, sr) if (r - mu) > 2.0 * vol)

    # Interpolate empirical quantiles on bin midpoints
    cdf: list[float] = []
    acc = 0.0
    for p in probs:
        acc += p
        cdf.append(acc)
    quantiles: dict[str, float] = {}
    for k, qp in zip(QUANTILE_KEYS, QUANTILE_PROBS):
        q_val = sr[-1]
        for idx, c_val in enumerate(cdf):
            if c_val >= qp:
                if idx == 0:
                    q_val = sr[0]
                else:
                    c0 = cdf[idx - 1]
                    frac = (qp - c0) / max(c_val - c0, 1e-12)
                    q_val = sr[idx - 1] + frac * (sr[idx] - sr[idx - 1])
                break
        quantiles[k] = float(q_val)

    return quantiles, float(skew), float(left_tail), float(right_tail)


def load_bx_tail_stats(
    bx_db_path: str,
    assets: tuple[str, ...],
    needed_keys: set[tuple[str, int]],
) -> dict[tuple[str, int], tuple[dict[str, float], float, float, float]]:
    """Load real empirical 1h quantiles, skew, and tail probabilities from bx.sqlite."""
    if not bx_db_path or not os.path.exists(bx_db_path) or not needed_keys:
        return {}

    min_t = min(t for _, t in needed_keys)
    max_t = max(t for _, t in needed_keys)
    placeholders = ",".join("?" for _ in assets)

    conn = sqlite3.connect(f"file:{bx_db_path}?mode=ro", uri=True, timeout=30)
    try:
        sigma_map: dict[tuple[str, int], float] = {}
        for asset, round_t, sigma in conn.execute(
            f"""SELECT asset, T, sigma FROM rmeta
                WHERE comp='1h' AND asset IN ({placeholders})
                  AND T >= ? AND T <= ? AND sigma IS NOT NULL AND sigma > 0""",
            (*assets, min_t, max_t),
        ):
            key = (str(asset), int(round_t))
            if key in needed_keys:
                sigma_map[key] = float(sigma)

        blobs_by_key: dict[tuple[str, int], list[bytes]] = defaultdict(list)
        for asset, round_t, blob in conn.execute(
            f"""SELECT asset, T, counts FROM ens
                WHERE comp='1h' AND asset IN ({placeholders})
                  AND T >= ? AND T <= ?""",
            (*assets, min_t, max_t),
        ):
            key = (str(asset), int(round_t))
            if key in sigma_map and blob is not None:
                blobs_by_key[key].append(bytes(blob))
    finally:
        conn.close()

    out: dict[tuple[str, int], tuple[dict[str, float], float, float, float]] = {}
    for key, blobs in blobs_by_key.items():
        stats = _distribution_stats_from_bx_counts(blobs, sigma_map[key])
        if stats is not None:
            out[key] = stats
    return out


def _make_distribution(
    round_ts: int,
    n_miners: int,
    weight_mode: str,
    mu: float,
    vol: float,
    p_up: float,
    house_vol: float | None,
    house_p_up: float | None,
    real_stats: tuple[dict[str, float], float, float, float] | None = None,
) -> EnsembleDistribution:
    if real_stats is not None:
        quantiles, skew, left_tail, right_tail = real_stats
    else:
        quantiles = {k: mu + z * vol for k, z in _NORMAL_Z.items()}
        skew = 0.0
        left_tail = _NORMAL_2SIGMA_TAIL
        right_tail = _NORMAL_2SIGMA_TAIL

    return EnsembleDistribution(
        horizon="1h",
        round_ts=round_ts,
        n_miners=n_miners,
        weight_mode=weight_mode or "credit",
        mean_ret=mu,
        vol=vol,
        p_up=p_up,
        skew=skew,
        quantiles=quantiles,
        left_tail_prob=left_tail,
        right_tail_prob=right_tail,
        dispersion=0.0,
        house_vol=house_vol,
        house_p_up=house_p_up,
    )


def load_tape_from_paper_db(
    paper_db_path: str,
    assets: tuple[str, ...] = ASSETS_1H,
    fetch_hl_funding: bool = True,
    fetch_hl_candles: bool = True,
    half_spread_bps: float = 1.0,
    bx_db_path: str | None = "/srv/sn50/bx/data/bx.sqlite",
    cache_dir: str | None = None,
    em_weights_dir: str | None = DEFAULT_EM_WEIGHTS_DIR,
    em_weights_csv: str | None = DEFAULT_EM_WEIGHTS_CSV,
) -> HistoricalTape:
    """Load real 1m Hyperliquid mids/candles, hourly ensemble signals (+BX tails), and funding."""
    conn = sqlite3.connect(f"file:{paper_db_path}?mode=ro", uri=True, timeout=30)
    try:
        placeholders = ",".join("?" for _ in assets)
        mids_by_ts: dict[int, dict[str, float]] = defaultdict(dict)
        for ts, asset, mid in conn.execute(
            f"""SELECT ts, asset, mid FROM asset_marks
                WHERE book='ensemble' AND asset IN ({placeholders})
                ORDER BY ts ASC""",
            assets,
        ):
            if mid and mid > 0:
                mids_by_ts[int(ts)][str(asset)] = float(mid)

        timestamps = sorted(mids_by_ts.keys())
        if not timestamps:
            raise ValueError(f"No asset_marks found in {paper_db_path}")

        raw_signals = conn.execute(
            f"""SELECT round_T, asset, n_miners, weight_mode, mu, vol, p_up, house_vol, house_p_up
                FROM signals
                WHERE book='ensemble' AND asset IN ({placeholders})
                ORDER BY round_T ASC""",
            assets,
        ).fetchall()

        # Load DB funding as fallback / baseline
        funding_by_asset: dict[str, dict[int, float]] = defaultdict(dict)
        for ts, asset, rate in conn.execute(
            f"""SELECT ts, asset, rate FROM funding_events
                WHERE asset IN ({placeholders})
                ORDER BY ts ASC""",
            assets,
        ):
            hour_ts = (int(ts) // 3600) * 3600
            funding_by_asset[str(asset)][hour_ts] = float(rate)
    finally:
        conn.close()

    # Load real ensemble tail probabilities & quantiles from bx.sqlite when present
    needed_keys = {
        (str(row[1]), int(row[0]))
        for row in raw_signals
        if row[5] is not None and row[5] > 0 and row[4] is not None
    }
    bx_stats = (
        load_bx_tail_stats(bx_db_path, assets, needed_keys)
        if (bx_db_path and os.path.exists(bx_db_path))
        else {}
    )

    house_vol_by_asset: dict[str, dict[int, float]] = defaultdict(dict)
    for row in raw_signals:
        if row[7] is not None and row[7] > 0:
            house_vol_by_asset[str(row[1])][(int(row[0]) // 3600) * 3600] = float(row[7])

    signals_by_asset: dict[str, list[tuple[int, EnsembleDistribution]]] = defaultdict(list)
    n_total = 0
    n_real = 0
    for row in raw_signals:
        round_t, asset, n_miners, wmode, mu, vol, p_up, h_vol, h_pup = row
        if vol is None or vol <= 0 or mu is None:
            continue
        key = (str(asset), int(round_t))
        real_s = bx_stats.get(key)
        n_total += 1
        if real_s is not None:
            n_real += 1
        dist = _make_distribution(
            round_ts=int(round_t),
            n_miners=int(n_miners or 0),
            weight_mode=str(wmode or "credit"),
            mu=float(mu),
            vol=float(vol),
            p_up=float(p_up if p_up is not None else 0.5),
            house_vol=float(h_vol) if h_vol is not None else None,
            house_p_up=float(h_pup) if h_pup is not None else None,
            real_stats=real_s,
        )
        signals_by_asset[str(asset)].append((int(round_t), dist))

    if fetch_hl_funding:
        try:
            hl_rates = fetch_hl_funding_history(assets, timestamps[0], timestamps[-1])
            for a, rmap in hl_rates.items():
                if rmap:
                    funding_by_asset[a].update(rmap)
        except Exception as exc:
            print(f"[backtest] warning: HL fundingHistory fetch failed ({exc}); using DB funding fallback")

    bx_rounds, bx_sigma = (
        load_bx_eligible_rounds(bx_db_path, tuple(assets))
        if (bx_db_path and os.path.exists(bx_db_path))
        else ({}, {})
    )

    candles_by_asset: dict[str, dict[int, Candle]] = {}
    candle_source = "synthetic_mids"
    if fetch_hl_candles:
        try:
            candles_by_asset = fetch_hl_candles_1m(
                assets, timestamps[0], timestamps[-1], cache_dir=cache_dir
            )
            if any(candles_by_asset.values()):
                candle_source = "hl_candleSnapshot_1m"
        except Exception as exc:
            print(f"[backtest] warning: HL candleSnapshot fetch failed ({exc}); using synthetic bars")

    return HistoricalTape(
        timestamps=timestamps,
        assets=assets,
        mids_by_ts=dict(mids_by_ts),
        signals_by_asset=dict(signals_by_asset),
        funding_by_asset=dict(funding_by_asset),
        half_spread_bps=half_spread_bps,
        candles_by_asset=candles_by_asset,
        candle_source=candle_source,
        n_signals_total=n_total,
        bx_rounds=bx_rounds,
        bx_sigma=bx_sigma,
        house_vol_by_asset=dict(house_vol_by_asset),
        weights=PotWeightStore.from_sources(em_weights_dir, em_weights_csv),
        n_signals_real_tails=n_real,
        n_signals_normal_fallback=n_total - n_real,
    )


def _hourly_series(marks: list[Mark], start_equity: float) -> dict[str, Any]:
    hourly: dict[int, float] = {}
    for m in marks:
        hourly[(int(m.ts) // 3600) * 3600] = float(m.equity)
    ts_sorted = sorted(hourly)
    last_m = marks[-1]
    return {
        "t": ts_sorted,
        "r": [round(hourly[t] / start_equity - 1.0, 5) for t in ts_sorted],
        "last_t": int(last_m.ts),
        "last_r": round(last_m.equity / start_equity - 1.0, 5),
    }


def run_backtest(
    version: str,
    tape: HistoricalTape,
    risk: RiskConfig | None = None,
    record_signal_meta: list | None = None,
) -> dict[str, Any]:
    """Run one registered strategy deterministically over the historical tape."""
    risk = risk or RiskConfig()
    strat = build_strategy(version)
    sim = Simulator(strategy=strat, risk=risk, assets=tape.assets)

    # Pre-index signal timestamps per asset for O(log N) lookup
    selector = ReplaySignalSelector(tape) if tape.bx_rounds else None
    sig_ts_map: dict[str, list[int]] = {
        a: [t for t, _ in tape.signals_by_asset.get(a, [])] for a in tape.assets
    }
    sig_list_map = tape.signals_by_asset
    half_sp = tape.half_spread_bps * 1e-4

    prev_mids: dict[str, float] = {}
    recent_bars: dict[str, list[Candle]] = {a: [] for a in tape.assets}
    # Dedupe: each bar_ts is fed at most once per asset, even when several marks
    # fall in the same minute (mark ts drift) or no new candle exists.
    last_fed_bar_ts: dict[str, int] = {}
    last_funding_rate: dict[str, float] = {a: 0.0 for a in tape.assets}
    last_decision_rate: dict[str, float] = {a: 0.0 for a in tape.assets}
    settled_keys: dict[str, list[int]] = {
        a: sorted(tape.funding_by_asset.get(a, {})) for a in tape.assets
    }

    for ts in tape.timestamps:
        aligned_ts = (ts // 60) * 60
        cur_mids = tape.mids_by_ts.get(ts, {})
        hour_ts = (aligned_ts // 3600) * 3600
        next_hour_ts = hour_ts + 3600

        markets: dict[str, MarketState] = {}
        completed_bars: dict[str, Candle] = {}
        signals: dict[str, AssetSignal] = {}

        for a in tape.assets:
            mid = cur_mids.get(a)
            if mid is None or mid <= 0:
                continue

            # SETTLEMENT rate: the rate that will settle at next_hour_ts (HL stamps
            # fundingHistory at the settlement hour boundary). When aligned_ts rolls
            # over to next_hour_ts, Simulator._process_funding settles using the prior
            # tick's settlement_funding_rate (no lookahead).
            f_map = tape.funding_by_asset.get(a, {})
            if next_hour_ts in f_map:
                last_funding_rate[a] = f_map[next_hour_ts]
            elif hour_ts in f_map:
                last_funding_rate[a] = f_map[hour_ts]
            settle_rate = last_funding_rate[a]

            # DECISION-TIME rate: the last SETTLED rate at or before the current hour
            # (never the upcoming next-hour settlement, which is future information).
            # Mirrors the live runner, which sees only the current predicted quote.
            keys = settled_keys.get(a, [])
            k_idx = bisect.bisect_right(keys, hour_ts) - 1
            if k_idx >= 0:
                last_decision_rate[a] = f_map[keys[k_idx]]
            f_rate = last_decision_rate[a]

            # Real 1m HL OHLCV bar for the just-completed minute (aligned_ts - 60)
            bar_ts = aligned_ts - 60
            real_bar = tape.candles_by_asset.get(a, {}).get(bar_ts)
            already_fed = a in last_fed_bar_ts and bar_ts <= last_fed_bar_ts[a]
            if already_fed:
                pass  # duplicate mark in the same minute: do not re-feed this candle
            elif real_bar is not None:
                bar = real_bar
                completed_bars[a] = bar
                last_fed_bar_ts[a] = bar_ts
                buf = recent_bars[a]
                buf.append(bar)
                if len(buf) > 30:
                    del buf[:-30]
            else:
                prev_mid = prev_mids.get(a)
                if prev_mid is not None and prev_mid > 0:
                    bar = Candle(
                        ts=bar_ts,
                        open=prev_mid,
                        high=max(prev_mid, mid),
                        low=min(prev_mid, mid),
                        close=mid,
                        volume=0.0,
                    )
                    completed_bars[a] = bar
                    last_fed_bar_ts[a] = bar_ts
                    buf = recent_bars[a]
                    buf.append(bar)
                    if len(buf) > 30:
                        del buf[:-30]

            prev_mids[a] = mid
            bid = mid * (1.0 - half_sp)
            ask = mid * (1.0 + half_sp)
            markets[a] = MarketState(
                asset=a,
                hl_symbol=HL_SYMBOLS[a][1],
                tradable=True,
                bid=bid,
                ask=ask,
                mid=mid,
                oracle_px=mid,
                spread_bps=2.0 * tape.half_spread_bps,
                funding_rate=f_rate,
                next_funding_ts=next_hour_ts,
                settlement_funding_rate=settle_rate,
                open_interest=0.0,
                recent_bars=tuple(recent_bars[a]),
                bids=(),
                asks=(),
            )

            if selector is None:
                # Synthetic tapes without BX rounds (unit tests): legacy hourly signal series,
                # still bounded by the 1h max age.
                ts_list = sig_ts_map.get(a, [])
                idx = bisect.bisect_right(ts_list, ts) - 1
                h1 = sig_list_map[a][idx][1] if idx >= 0 else None
                prev_h1 = sig_list_map[a][idx - 1][1] if idx >= 1 else None
                if h1 is not None and aligned_ts - h1.round_ts > MAX_AGE_S["1h"]:
                    h1, prev_h1 = None, None
                h24, prev_h24 = None, None
            else:
                # Latest complete BX-eligible round within max age, pot-specific weights (same as runner)
                h1, prev_h1 = selector.select("1h", a, aligned_ts, hour_ts) if a in ASSETS_1H else (None, None)
                h24, prev_h24 = selector.select("24h", a, aligned_ts, hour_ts)
            signals[a] = AssetSignal(asset=a, h1=h1, prev_h1=prev_h1, h24=h24, prev_h24=prev_h24)

        # Real unfloored mark ts = activation/cancellation time of this decision's
        # orders: an order decided at M:45 is first eligible on the (M+1):00 bar.
        sim.step(aligned_ts, signals, markets, completed_bars=completed_bars, activated_ts=int(ts))

    metrics = compute_metrics(sim.marks, start_equity=risk.start_equity)
    if record_signal_meta is not None and selector is not None:
        record_signal_meta.extend(selector.meta)
    series = _hourly_series(sim.marks, start_equity=risk.start_equity)
    t0_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(tape.timestamps[0]))
    t1_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(tape.timestamps[-1]))

    n_maker = sum(1 for f in sim.fills if f.liquidity == "maker")
    n_taker = sum(1 for f in sim.fills if f.liquidity == "taker")

    return {
        "version": strat.version,
        "name": strat.name,
        "description": strat.description,
        "source_path": strat.source_path,
        "github_url": github_source_url(strat),
        "live_since_utc": strat.live_since_utc,
        "backtest_window_utc": [t0_utc, t1_utc],
        "start_equity_usd": risk.start_equity,
        "source": "backtest",
        "execution_assumptions": {
            "fee_schedule": {a: list(HL_FEE_SCHEDULE[a]) for a in tape.assets if a in HL_FEE_SCHEDULE},
            "passive_volume_cap_frac": risk.passive_volume_cap_frac,
            "taker_execution_model": "touch_fallback_no_historical_l2book",
            "half_spread_bps": tape.half_spread_bps,
            "candle_source": tape.candle_source,
            "signals_total": tape.n_signals_total,
            "signals_real_tails": tape.n_signals_real_tails,
            "signals_normal_fallback": tape.n_signals_normal_fallback,
        },
        "metrics": {
            **metrics,
            "n_maker_fills": n_maker,
            "n_taker_fills": n_taker,
        },
        "series": series,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Backtest versioned SN50 Hyperliquid strategies")
    ap.add_argument("--paper-db", default="/var/lib/sn50-paper/paper.sqlite")
    ap.add_argument("--bx-db", default="/srv/sn50/bx/data/bx.sqlite")
    ap.add_argument("--cache-dir", default="/srv/sn50/strategy-runner/cache")
    ap.add_argument("--versions", nargs="*", default=list(list_versions()))
    ap.add_argument("--half-spread-bps", type=float, default=1.0)
    ap.add_argument("--no-hl-funding", action="store_true")
    ap.add_argument("--no-hl-candles", action="store_true")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    tape = load_tape_from_paper_db(
        args.paper_db,
        assets=ASSETS_1H,
        fetch_hl_funding=not args.no_hl_funding,
        fetch_hl_candles=not args.no_hl_candles,
        half_spread_bps=args.half_spread_bps,
        bx_db_path=args.bx_db,
        cache_dir=args.cache_dir or None,
    )
    t0_s = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime(tape.timestamps[0]))
    t1_s = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime(tape.timestamps[-1]))
    print(
        f"Tape loaded: {len(tape.timestamps)} 1m marks ({t0_s} .. {t1_s}), "
        f"assets={list(tape.assets)}, candles={tape.candle_source}, "
        f"real_tails={tape.n_signals_real_tails}/{tape.n_signals_total}"
    )

    results: list[dict[str, Any]] = []
    for ver in args.versions:
        res = run_backtest(ver, tape)
        results.append(res)
        m = res["metrics"]
        print(
            f"  {ver:22s} | eq=${m['equity']:10,.2f} | net=${m['net_pnl']:+9,.2f} "
            f"({m['return_pct']*100:+6.2f}%) | gross=${m['gross_pnl']:+9,.2f} | "
            f"fees=${m['fees']:+8,.2f} | fund=${m['funding']:+7,.2f} | "
            f"sharpe={str(m['sharpe']):>6s} | dd={m['max_dd']*100:5.2f}% | "
            f"trades={m['n_trades']} (M={m['n_maker_fills']}, T={m['n_taker_fills']})"
        )

    if args.out:
        payload = {
            "schema": "synth-strategy-backtests-1",
            "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "window_utc": [
                time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(tape.timestamps[0])),
                time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(tape.timestamps[-1])),
            ],
            "n_ticks": len(tape.timestamps),
            "half_spread_bps": args.half_spread_bps,
            "candle_source": tape.candle_source,
            "taker_execution_model": "touch_fallback_no_historical_l2book",
            "passive_volume_cap_frac": RiskConfig().passive_volume_cap_frac,
            "tails_coverage": {
                "total": tape.n_signals_total,
                "real_bx": tape.n_signals_real_tails,
                "normal_fallback": tape.n_signals_normal_fallback,
            },
            "versions": results,
        }
        out_dir = os.path.dirname(os.path.abspath(args.out))
        os.makedirs(out_dir, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=out_dir, prefix=".backtests.")
        with os.fdopen(fd, "w") as f:
            json.dump(payload, f, separators=(",", ":"))
        os.chmod(tmp, 0o644)
        os.replace(tmp, args.out)
        print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
