"""BX significance gate - SHADOW ONLY (red-team rank 2, approved 2026-11-26 for shadow; never changes live weights).

Port of the overnight package pay layer (research/overnight/redteam_bx/r14_common.pay3, rule w360_mx12), per pot, on
12 h blocks of credit. Pure math, no I/O. UTC.
  - Blocks are the SCORED blocks of the pot (skipped blocks do not count); age m of a registration = its number of
    scored blocks since birth.
  - Gate statistic: t = sum(x) / sqrt(LRV0) over the registration's own credit in the trailing W_TEST = 360 blocks,
    LRV0 = zero-mean (null-imposed, NOT demeaned) Bartlett long-run variance with bandwidth
    L = max(12, min(24, floor(m / 15))) (capped at m - 1). One-sided p = 1 - Phi(t).
  - Eligible only with m >= N_MIN = 8 scored blocks. BH FDR at ALPHA = 0.05 with N = 256 fixed (absent registrations
    count as p = 1). z_BH = Phi^-1(1 - ALPHA k / N), k = number of BH discoveries (>= 1).
  - Pay (pot budget per block = 1): v = D + trail - z_BH * trail / t over the L90 trail (180 blocks), D = D1 debt over
    180-block windows from -d0; p = ramp * max(0, v) * eligible; paid pro rata to p. Unpaid budget burns.
  - Capped escrow (90 d = 180 blocks, FIFO): the unpaid budget of a block is earmarked to registrations not paid in that
    block, pro rata to ramp * max(0, D + trail); a registration that passes later is released at most its current
    block's BH pay from its earmarks per block. Expired earmarks burn.
Variants the overnight runs found to BREAK are deliberately NOT implemented (pooled / prior SE, in-block SE, pooled LRV,
own AR(1), demeaned HAC, self-normalised, LRV guard, e-process, m/15 without the 12 floor, EB shrinkage, v_all escrow,
uncapped escrow).
"""
import math

import numpy as np

from sn50 import bx

ALPHA = 0.05
N_FIX = 256
N_MIN = 8
W_TEST = 360        # blocks in the gate window
W_PAY = 180         # L90 pay trail and debt window, blocks
ESCROW = 180        # earmark expiry, blocks
RAMP_B = bx.RAMP_S / bx.BLOCK_S


def _sf(t):
    return 0.5 * math.erfc(t / math.sqrt(2.0))


def _isf(q):
    """Inverse survival of N(0, 1) (Acklam / bisection; q in (0, 1))."""
    lo, hi = -10.0, 10.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if _sf(mid) > q:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def bandwidth(m):
    return int(max(12, min(24, math.floor(m / 15))))


def lrv0(x, L):
    """Zero-mean Bartlett long-run variance (sum scale) of the 1-D series x with bandwidth L (capped at len - 1)."""
    x = np.asarray(x, float); m = len(x); L = min(int(L), max(m - 1, 0))
    s = float((x ** 2).sum())
    for l in range(1, L + 1):
        s += 2 * (1 - l / (L + 1)) * float((x[l:] * x[:-l]).sum())
    return max(s, 0.0)


def bh_count(p, alpha=ALPHA, n_fix=N_FIX):
    o = np.sort(np.r_[np.asarray(p, float), np.ones(max(0, n_fix - len(p)))])
    ok = np.where(o <= alpha * np.arange(1, len(o) + 1) / n_fix)[0]
    return int(ok.max() + 1) if len(ok) else 0


def gate_pay(C, born, d0, ramp_b=RAMP_B, track=False, ramp_born=None):
    """C: (nb, n) credit per scored block (0 before birth / when absent). born: (n,) block index of birth (may be
    negative = before the first block). d0: (n,) entry debt. Returns paid (nb, n) in pot-budget units (row sums <= 1),
    and if track: dict(passed (nb, n) bool, t (nb, n), burned (nb,), bh (nb, n) = BH pay before escrow release).
    With the escrow a row can sum to up to 2 (release <= BH pay): the release is earlier unpaid budget."""
    C = np.asarray(C, float); nb, n = C.shape; born = np.asarray(born, float); d0 = np.asarray(d0, float)
    rb = born if ramp_born is None else np.asarray(ramp_born, float)      # ramp start (block index; inf = not started)
    cum = np.vstack([np.zeros(n), np.cumsum(C, 0)])
    paid = np.zeros((nb, n)); bh = np.zeros((nb, n)); E = np.zeros((nb, n)); passed = np.zeros((nb, n), bool); T = np.zeros((nb, n)); burned = np.zeros(nb)
    for i in range(nb):
        lo = max(0, i - W_PAY + 1); trail = cum[i + 1] - cum[lo]; w = i + 1 - lo
        age = np.clip(i - born + 1, 0, None); m = np.minimum(w, age)
        D = -d0.copy(); nwin = int(np.ceil(lo / W_PAY)) if lo > 0 else 0
        for j in range(nwin, 0, -1):
            a, b = max(0, lo - j * W_PAY), lo - (j - 1) * W_PAY; D = np.minimum(0.0, D + (cum[b] - cum[a]))
        lo2 = max(0, i - W_TEST + 1); m2 = np.minimum(i + 1 - lo2, age)
        ok_m = (m2 >= N_MIN) & (age > 0)
        tr2 = cum[i + 1] - cum[lo2]
        t = np.full(n, -np.inf)
        for r in range(n):
            if age[r] <= 0:
                continue
            seg = C[max(lo2, int(max(0, math.ceil(born[r])))):i + 1, r]
            s2 = lrv0(seg, bandwidth(m2[r]))
            if s2 > 0:
                t[r] = tr2[r] / math.sqrt(s2)
        T[i] = t
        pv = np.where(ok_m, [_sf(x) if np.isfinite(x) else 1.0 for x in t], 1.0)
        k = bh_count(pv)
        zb = _isf(ALPHA * max(1, k) / N_FIX)
        se = np.where((t > 0) & (trail > 0), trail / np.maximum(t, 1e-9), np.inf)
        v = D + trail - zb * np.where(np.isfinite(se), se, 0.0)
        rp = np.where(np.isfinite(rb), np.clip((i - np.where(np.isfinite(rb), rb, 0)) / ramp_b, 0, 1), 0.0) if ramp_b else np.ones(n)
        p = rp * np.maximum(0.0, v) * ok_m * np.isfinite(se); p0 = rp * np.maximum(0.0, D + trail) * ok_m
        if p.sum() > 0:
            paid[i] = p / p.sum()
        bh[i] = paid[i]; rest = 1.0 - paid[i].sum(); ps = p > 0; passed[i] = ps
        if ps.any():                       # capped escrow release: <= this block's BH pay, FIFO over unexpired earmarks
            lo_e = max(0, i - ESCROW); cl = np.where(ps)[0]
            avail = E[lo_e:i][:, cl].sum(0); rel = np.minimum(avail, paid[i, cl]); need = rel.copy()
            for jj in range(lo_e, i):
                take = np.minimum(E[jj, cl], need); E[jj, cl] -= take; need -= take
            paid[i, cl] += rel
        q = p0 * (~ps)
        if q.sum() > 0 and rest > 0:
            E[i] = rest * q / q.sum()
        else:
            burned[i] += rest
        if i - ESCROW - 1 >= 0:            # earmarks older than ESCROW blocks expire (burn)
            burned[i] += E[i - ESCROW - 1].sum(); E[i - ESCROW - 1] = 0.0
    return (paid, dict(passed=passed, t=T, burned=burned, bh=bh)) if track else paid


def gate_weights(regs: dict, credits: dict, now: float, pot=None):
    """Shadow gate weights of one pot at `now` from its per-block credit history {block_start: {key: nats}} (scored
    blocks only). Returns ({key: BH pay} summing to <= 1, info); info["escrow_release"] = capped escrow released on
    top (earlier unpaid budget; it needs carried emission, which the chain cannot hold - reported separately)."""
    keys = list(regs); blocks = sorted(b for b in credits if b < now)
    if not keys or not blocks:
        return {k: 0.0 for k in keys}, dict(blocks=0, passed=[], unpaid=1.0, escrow_release={}, t_max=None)
    C = np.array([[credits[b].get(k, 0.0) for k in keys] for b in blocks])
    born = np.array([float(np.searchsorted(blocks, regs[k].born - bx.BLOCK_S, side="right")) if regs[k].born > blocks[0] else -1e9
                     for k in keys])
    d0 = np.array([bx._d0(regs[k], pot) for k in keys])
    def idx(t):
        if t is None:
            return None
        if not np.isfinite(t):
            return np.inf
        return float(np.searchsorted(blocks, t - bx.BLOCK_S, side="right")) if t > blocks[0] else -1e9
    rb = np.array([idx(regs[k].ramp_start) if regs[k].ramp_start is not None else born[i] for i, k in enumerate(keys)])
    P, tr = gate_pay(C, born, d0, track=True, ramp_born=rb)
    w = tr["bh"][-1]; esc = P[-1] - w
    tl = tr["t"][-1]
    return ({k: float(w[i]) for i, k in enumerate(keys)},
            dict(blocks=len(blocks), passed=[keys[i] for i in np.where(tr["passed"][-1])[0]], unpaid=float(1 - w.sum()),
                 escrow_release={keys[i]: float(esc[i]) for i in np.where(esc > 0)[0]},
                 t_max=float(np.max(tl[np.isfinite(tl)])) if np.isfinite(tl).any() else None))
