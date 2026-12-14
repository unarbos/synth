"""BX data assembly for the density credit: binned ensembles + prices + house regressors -> per-block RowSets. UTC.

Red-team fixes (2026-11-26):
- Stride: one 1h round per asset per 15 min (T % 900 < 60 with 1-minute rounds), one 24h round per asset per hour
  (T % 3600 < 300 with the 5-minute 24h grid). on_stride() is the single definition.
- Player-independent rows: the row set of a block is every stride round with a price and a house sigma, whether or not
  anyone submitted (DensityPanel.grid_meta); absent players have feature 0.
- Thin venues (Hyperliquid: HYPE and every 24h_eq asset): the outcome is settled on a robust reference, the median of
  the 1-minute closes in [t - 2 min, t + 2 min], falling back to the last close in the 60 minutes before t; realised
  sigma uses the trailing median of the same closes. The row set is fixed at T: a missing T + h candle settles from the
  window and never drops the row. Binance assets (BTC ETH SOL XRP) keep the single 1-minute close.
- Published forecasts in the house: for every published player its FRESHEST publication with lag >= PUB_LAG_S (24 h,
  nearest-earlier lookup, up to POOL_MAX_LAG_S), plus one pooled all-miners column = equal-weight average of every
  miner's publications at lags 1..7 days (same asset and time of day).
"""
import bisect
import datetime as _dt
import os

import numpy as np

from sn50 import bx, bx_density as D

POT_COMP = {"1h": "1h", "24h_crypto": "24h", "24h_eq": "24h"}
CRYPTO = ("BTC", "ETH", "SOL", "XRP", "HYPE")
EQ = ("XAU", "NVDAX", "GOOGLX", "TSLAX", "AAPLX", "WTIOIL", "SPCX", "SP500")
POT_ASSETS = {"1h": CRYPTO, "24h_crypto": CRYPTO, "24h_eq": EQ}
STRIDE_S = {"1h": 900, "24h": 3600}          # rows used for credit: one 1h round per asset per 15 min, one 24h round per asset per hour
STRIDE_WIN_S = {"1h": 60, "24h": 300}       # 1h rounds start every minute, 24h rounds of one asset every 5 min
THIN = frozenset(("HYPE",) + EQ)            # Hyperliquid venues: robust settlement
SETTLE_HALF_MIN = 2                         # median of 1-min closes in [t - 2, t + 2] minutes
SETTLE_FALLBACK_MIN = 60                    # else the last close in the 60 minutes before t
POOL_LAGS_D = tuple(range(1, 8))            # pooled column: publications 1..7 days old
POOL_MAX_LAG_S = 7 * 86400                  # freshest-publication lookup goes back at most 7 days
# 2.14 (miner reports by charliers and Nikola, #50 synth 2026-12-10; SYN-72 shadow, 23 final blocks): the house base H0 was
# fitted on the mixture fit rows [b0 - 3 d, b0), the same rows that then fit the mixture weights, so H0 was scored in-sample
# there and its weight was inflated (24h_crypto). For 24h_crypto blocks whose start b0 >= H0_WIN_FROM, H0 is fitted on the
# light rows (outcome bin, horizon and house regressors only; no miner or published column) of the stride rounds with
# T in [b0 - 10 d, b0 - 3 d) and outcomes known at b0, strictly before the 3-day fit window. The mixture weights are still
# fitted on [b0 - 3 d, b0). 1h, 24h_eq and every block before the cut keep H0 on the fit rows (unchanged).
# If that window has no row at all, H0 falls back to the fit rows (the pre-2.14 rule).
H0_BASE_WIN_S = {"24h_crypto": (10 * 86400, 3 * 86400)}   # pot -> (lo, hi): H0 rows T in [b0 - lo, b0 - hi)
H0_WIN_FROM = int(_dt.datetime.fromisoformat((os.environ.get("BX_H0_WIN_FROM") or "2026-12-13T00:00:00Z")
                                             .replace("Z", "+00:00")).timestamp())   # 2.16 cut (2.14 had 2026-12-18); BX_H0_WIN_FROM overrides (tests, replays)


def h0_base_win(pot, b0):
    """2.14: (lo_s, hi_s) when the house base H0 of block (pot, b0) is fitted on rounds T in [b0 - lo_s, b0 - hi_s), else None
    (H0 on the block's fit rows). Only 24h_crypto, only blocks with start b0 >= H0_WIN_FROM."""
    w = H0_BASE_WIN_S.get(pot)
    return w if (w is not None and int(b0) >= H0_WIN_FROM) else None


def on_stride(comp, T):
    return T % STRIDE_S[comp] < STRIDE_WIN_S[comp]


# ---------------------------------------------------------------- prices
def settle_price(P: dict, minute: int, thin: bool):
    """Settlement price at `minute`. Binance: the 1-minute close. Thin venue: median of the closes in
    [minute - 2, minute + 2]; if none, the last close in the previous 60 minutes; None only if the feed is dead."""
    if not thin:
        return P.get(minute) or None
    w = [P[m] for m in range(minute - SETTLE_HALF_MIN, minute + SETTLE_HALF_MIN + 1) if P.get(m)]
    if w:
        return float(np.median(w))
    for m in range(minute - SETTLE_HALF_MIN - 1, minute - SETTLE_FALLBACK_MIN - 1, -1):
        if P.get(m):
            return P[m]
    return None


def settle_lag_min(thin: bool):
    """Minutes after t until the settlement price at t is known."""
    return SETTLE_HALF_MIN if thin else 0


def robust_trailing(P: dict, lo_min: int, hi_min: int) -> dict:
    """{minute: median of the closes in [minute - 4, minute]} for minutes in [lo, hi] with a close: a trailing,
    F_t-measurable de-noised series (a single print moves it only if it is the median of 5 minutes)."""
    out = {}
    for m in range(lo_min, hi_min + 1):
        if P.get(m):
            w = [P[j] for j in range(m - 2 * SETTLE_HALF_MIN, m + 1) if P.get(j)]
            out[m] = float(np.median(w))
    return out


def house_px(asset: str, P: dict, t_min: int) -> dict:
    """Price series the house features at T use: raw closes on Binance, the trailing robust series on thin venues."""
    if asset not in THIN:
        return P
    return robust_trailing(P, t_min - bx.RV_MIN - 60, t_min)


def row_meta(px_asset: dict, T: int, dvol, asset: str = None):
    """(sigma_1h, x[N_X]) for round start T from prices at or before T; None if not computable."""
    src = house_px(asset, px_asset, T // 60) if asset is not None else px_asset
    s, h = bx.house_row(src, T // 60, dvol)
    return None if s is None else (s, h[1:])


def sigma_at(asset: str, P: dict, T: int):
    """Realised 1 h vol at T (same series as row_meta)."""
    src = house_px(asset, P, T // 60)
    return bx.realised_sigma_1h(src, T // 60)


# ---------------------------------------------------------------- published columns
def pooled_probs(pooled: list, n_h: int):
    """Equal-weight mean of the KT probabilities of the publications in `pooled` ([(H, B) counts]), per horizon:
    (H, B) float, rows of zeros where no publication has that horizon."""
    out = np.zeros((n_h, D.B))
    if not pooled:
        return out
    A = np.asarray(pooled, np.float64)                        # (m, H, B)
    n = A.sum(-1, keepdims=True); pres = n > 0
    P = np.where(pres, (A + 0.5) / (n + 0.5 * D.B), 0.0)
    cnt = pres.sum(0)                                         # (H, 1)
    return np.where(cnt > 0, P.sum(0) / np.maximum(cnt, 1), 0.0)


def published_columns(pub_by_key: dict, pooled_p, n: int, ki: dict, hi: int):
    """pub_by_key: {key: (H, B) counts of that key's freshest publication}; pooled_p: (H, B) pooled probabilities or None.
    Returns (n + 1, B) uint16: n player columns + the pooled column (as counts of 1000 pseudo-paths; 0 if empty)."""
    Cp = np.zeros((n + 1, D.B), np.uint16)
    for key, c in pub_by_key.items():
        i = ki.get(key)
        if i is not None:
            Cp[i] = c[hi]
    if pooled_p is not None and pooled_p[hi].sum() > 0:
        Cp[n] = np.round(pooled_p[hi] * 1000).astype(np.uint16)
    return Cp


class DensityPanel:
    """subs: {(asset, T): {key: counts (H, B) uint16}} for one competition, binned with meta[(asset, T)][0].
    meta: {(asset, T): (sigma, x)}: every stride round with a price and a sigma (player-independent).
    px: {asset: {minute: price}}."""

    def __init__(self, comp, subs, meta, px, keys=None, pool=True, mixture=False):
        self.comp, self.subs, self.meta, self.px = comp, subs, meta, px
        self.hz = D.HORIZONS[comp]
        self.keys = list(keys) if keys is not None else sorted({k for d in subs.values() for k in d}, key=str)
        self.ki = {k: i for i, k in enumerate(self.keys)}
        self.pool, self.mixture = pool, mixture
        self._idx = {}                       # asset -> {key: sorted array of T with a submission}
        for (a, T), d in subs.items():
            for k in d:
                self._idx.setdefault(a, {}).setdefault(k, []).append(T)
        for a in self._idx:
            for k in self._idx[a]:
                self._idx[a][k].sort()

    def kstar(self, a, T, hi):
        m = self.meta.get((a, T)); P = self.px.get(a, {}); tm = T // 60; hm = self.hz[hi]; thin = a in THIN
        if m is None:
            return None
        p0, p1 = settle_price(P, tm, thin), settle_price(P, tm + hm, thin)
        if not p0 or not p1:
            return None
        return int(D.zbin(np.log(p1 / p0) / (m[0] * np.sqrt(hm / 60.0))))

    def freshest(self, a, T):
        """{key: counts} of each key's most recent publication with T' <= T - PUB_LAG_S and T' >= T - POOL_MAX_LAG_S."""
        hi_t, lo_t = T - bx.PUB_LAG_S, T - POOL_MAX_LAG_S; out = {}
        for k, ts in self._idx.get(a, {}).items():
            j = bisect.bisect_right(ts, hi_t) - 1
            if j >= 0 and ts[j] >= lo_t:
                out[k] = self.subs[(a, ts[j])][k]
        return out

    def pooled(self, a, T):
        out = []
        for d in POOL_LAGS_D:
            out.extend(self.subs.get((a, T - d * 86400), {}).values())
        return out

    def rowset(self, rounds, t_known, light=False):
        """Rows (asset, T, h) for the given rounds whose outcome is known by t_known. light=True: outcome, horizon and
        regressors only (for the house base fit; no miner or published columns)."""
        n = len(self.keys); ks, hs, xs, Cs, Ps, ts = [], [], [], [], [], []; nh = len(self.hz)
        for a, T in rounds:
            if (a, T) not in self.meta:
                continue
            if not light:
                cur = self.subs.get((a, T), {})
                pub = self.freshest(a, T)
                pool_p = pooled_probs(self.pooled(a, T), nh) if self.pool else None
                mix_p = pooled_probs(list(pub.values()), nh) if self.mixture else None
            for hi, hm in enumerate(self.hz):
                if T + 60 * (hm + settle_lag_min(a in THIN)) > t_known:
                    continue
                k = self.kstar(a, T, hi)
                if k is None:
                    continue
                ks.append(k); hs.append(hi); xs.append(self.meta[(a, T)][1]); ts.append(T)
                if light:
                    continue
                C = np.zeros((n, D.B), np.uint16)
                for key, c in cur.items():
                    i = self.ki.get(key)
                    if i is not None:
                        C[i] = c[hi]
                Cp = published_columns(pub, pool_p, n, self.ki, hi) if self.pool else published_columns(pub, None, n, self.ki, hi)[:n]
                if self.mixture:     # shadow: equal-weight linear mixture of the published player columns (A3)
                    mix = np.zeros((1, D.B), np.uint16)
                    if mix_p[hi].sum() > 0:
                        mix[0] = np.round(mix_p[hi] * 1000).astype(np.uint16)
                    Cp = np.concatenate([Cp, mix])
                Cs.append(C); Ps.append(Cp)
        if not ks:
            return None
        if light:
            z = np.zeros((len(ks), 0, D.B), np.uint16)
            return D.RowSet(np.array(ks), np.array(hs), np.array(xs, float), z, z, nh, np.array(ts))
        return D.RowSet(np.array(ks), np.array(hs), np.array(xs, float), np.array(Cs), np.array(Ps), nh, np.array(ts))

    def block(self, b0, rng, nco=None, fit_s=None, block_s=None, min_fit_rows=600, stride=None, spec=None,
              base_fit_s=None, min_fit_eval=None, min_fit_share=0.0, pub_min_fit_share=0.0, recent_fit_share=0.0,
              absent_fit=None, base_win=None):
        """Credit for rounds in [b0, b0+block_s), blend fitted on rounds in [b0-fit_s, b0) with outcomes known by b0.
        Needs >= min_fit_rows fit rows (~25 per house parameter; fewer over-fit the house density). Returns ({key: nats}, info).
        Shadow options: spec (bx_density.HouseSpec), base_fit_s (house base fitted on rounds in [b0 - base_fit_s, b0)),
        min_fit_eval (full-fit-window rule: skip unless fit rows >= min_fit_eval x the block's full eval rows).
        base_win (2.14, live for 24h_crypto from H0_WIN_FROM, see h0_base_win): (lo, hi) seconds; the house base is fitted on the
        light rows of the stride rounds in [b0 - lo, b0 - hi) with outcomes known by b0 (falls back to the fit rows if none)."""
        nco = max(nco or D.NCO, D.NCO_MIN); fit_s = fit_s or bx.FIT_S; block_s = block_s or bx.BLOCK_S
        stride = stride or STRIDE_S[self.comp]; win = STRIDE_WIN_S[self.comp] if stride == STRIDE_S[self.comp] else 300
        allr = sorted(k for k in self.meta if k[1] % stride < win)      # one round per asset per stride
        fit = [k for k in allr if b0 - fit_s <= k[1] < b0]
        ev = [k for k in allr if b0 <= k[1] < b0 + block_s]
        F = self.rowset(fit, b0); E = self.rowset(ev, float("inf"))
        info0 = dict(rows_fit=0 if F is None else len(F), rows_eval=0 if E is None else len(E))
        if F is None or E is None or len(F) < min_fit_rows:
            return {}, dict(skipped=True, **info0)
        if min_fit_eval:
            n_assets = len({a for a, _ in fit}) or 1
            full_eval = (block_s // stride) * n_assets * len(self.hz)
            if len(F) < min_fit_eval * full_eval:
                return {}, dict(skipped=True, reason="fit_window", full_eval=int(full_eval), **info0)
        if not self.keys:   # no players in this pot window: nothing to credit (the game needs at least one feature)
            return {}, dict(skipped=False, players=0, **info0)
        Fb = None
        if base_win is not None:   # 2.14: H0 on rounds strictly before the fit window (out of sample for the weight fit)
            lo, hi = base_win
            Fb = self.rowset([k for k in allr if b0 - lo <= k[1] < b0 - hi], b0, light=True)
        elif base_fit_s and base_fit_s > fit_s:
            base = [k for k in allr if b0 - base_fit_s <= k[1] < b0]
            Fb = self.rowset(base, b0, light=True)
        rec = (F.t >= b0 - D.RECENT_FIT_S) if recent_fit_share > 0 else None   # fit rows of the last 24 h
        S, info = D.block_credit(F, E, rng, nco, spec=spec or D.LIVE, base_fit=Fb, min_fit_share=min_fit_share,
                                 pub_min_fit_share=pub_min_fit_share, recent_fit_share=recent_fit_share, fit_recent=rec,
                                 absent_fit=absent_fit)
        info.update(skipped=False, rows_base_fit=None if Fb is None else len(Fb))
        if base_win is not None:
            info["h0_base_win"] = [int(base_win[0]), int(base_win[1])]
        return {k: float(S[i]) for i, k in enumerate(self.keys) if S[i] != 0.0}, info
