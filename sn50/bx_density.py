"""BX credit on the FULL predictive distribution (adopted follow-up 2026-11-25 ~20:20Z). Pure math. UTC.

Outcome. A row is (competition, asset, T, horizon h). The realised log return over h is standardised by the house
  scale s = sigma_1h(T) * sqrt(h / 60 min) and falls in one bin k* of a FIXED grid in z (edges -6..6 step 0.4, plus
  two open tail bins: B = 32). The log score of a predictive distribution is log p(k*): the log score on a fixed
  partition, a strictly proper scoring rule for the binned outcome.
Miner predictive. Each miner's path ensemble gives bin counts c (N paths) per horizon; p = (c + 1/2) / (N + B/2)
  (Krichevsky-Trofimov estimator: no hand-set smoothing).
House predictive (never paid).
  (a) base: p_H0(k | row) = softmax_k(theta . g(k, row)), g = [z, z^2, z^3, z^4, left/right tail indicators,
      z*x_j, z^2*x_j for the house regressors x (60-min return, log RV, log DVOL, log DVOL/RV, dvol_missing),
      z^2 and z^4 per horizon]: a flexible exponential family in z, fitted by Newton on the fit rows.
  (b) published forecasts (submitted >= 24 h before, same asset and horizon): features
      f_pub_j(k) = log p_pub_j(k) - log p_H0(k); the house adds them as a log-linear pool with one Fisher-scoring
      step from p_H0 (ridge LAM): p_H = p_H0 * exp(f_pub . theta_pub) / Z.
Miner features. f_i(k) = log p_i(k) - log p_H0(k), residualised (Fisher metric under p_H0, row-centred) on the
  span of the house features [g, f_pub]. A forecast whose log density ratio lies in that span (e.g. an exact copy
  of a published forecast, or a location/scale tilt by house regressors) has residual exactly 0: not a player.
Blend and value. For coalition S the blended predictive is the log-linear pool
  p_S(k) = p_H(k) * exp(sum_{i in S} w_i f~_i(k)) / Z,  w_S = (F_SS + LAM I)^-1 b_S,
  b = score and F = Fisher information of the residual features under p_H on the fit rows (one Fisher-scoring step
  from the house). v(S) = held-out sum over eval rows of log p_S(k*) - log p_H(k*): exact log-score gain of the
  blended density over the house model. Credit = Banzhaf value of v (least squares over antithetic coalitions).
"""
import multiprocessing as mp
import os
from dataclasses import dataclass

import numpy as np

EDGES = np.concatenate([[-np.inf], np.round(np.arange(-6.0, 6.0001, 0.4), 6), [np.inf]])
B = len(EDGES) - 1
MID = np.concatenate([[-6.2], (EDGES[1:-2] + EDGES[2:-1]) / 2, [6.2]])
LAM = 15.0
LAM_PUB = 1000.0  # red-team 2026-11-30 (1h 11-30 00Z: 94 published columns, house step held-out -111.6 nats at LAM 15, +255.7 in-sample):
                  # ridge of the published-column house step only (miner weights keep LAM). Held-out gain 1h 11-29 12Z / 11-30 00Z: +51.6/-111.6 -> +32.0/+9.2.
NCO = 2048     # red-team 2026-11-30: 4x the launch 512 pairs halves the Banzhaf seed sd (1h block sd 0.42 -> 0.22 nats)
NCO_MIN = 2048                                                         # never sample fewer antithetic pairs (red-team D-sim)
HORIZONS = {"1h": [5, 15, 30, 60], "24h": [5, 30, 180, 1440]}          # minutes (Synth scoring intervals)
STEP_MIN = {"1h": 1, "24h": 5}                                         # path time increment
N_X = 5                                                                # house regressors (no constant)
UA = (0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75)                           # uniform-mixture directions (shadow house widening)
MIN_FIT_SHARE = 1 / 24     # minimum fit presence (red-team 2026-11-28, cold-start sibling): when the rule is on (bx_shadow
                           # MIN_FIT_FROM), a key plays only with fit-window presence on >= 1/24 of the fit rows (a quarter
                           # of one 12 h block of a full 3-day window); otherwise it is cold (credit 0).
PUB_MIN_FIT_SHARE = 1 / 2  # published-column fit presence (red-team 2026-11-29, miner question on the 1h pot): when the rule is on
                           # (bx_shadow PUB_MIN_FIT_FROM), a published column enters the house (pool and residualisation span)
                           # only if it is present on >= 1/2 of the fit rows. A column present on a few % of the fit rows and
                           # on most eval rows gets its pool weight and the miners' projection coefficients from those few rows,
                           # then extrapolates them to every eval row: 1h block 2026-11-28T00:00Z v(all) -1,532 nats with
                           # 34 such columns (<= 5.3% fit presence, 74% eval presence) vs -137 without them.
RECENT_FIT_S = 24 * 3600   # recent fit presence (red-team 2026-11-30, miner report gumen0391 on the 1h pot): when the rule is on
RECENT_FIT_SHARE = 1 / 2   # (bx_shadow RECENT_FIT_FROM), a key plays only if its presence rate on the fit rows of the last 24 h
                           # (rounds T >= block start - 24 h) is at least 1/2 of its presence rate on all the fit rows;
                           # otherwise it is cold (credit 0). Steady and new keys have a ratio >= 1, a key that only forecasts
                           # some assets the same ratio as a full one. A key whose fit rows sit in an old slice of the window
                           # gets its blend weight from that slice and applies it to every eval row: in the 1h blocks of
                           # 2026-11-29/30 such keys took -32.5, -43.9, -9.8, -7.7 and (six keys of one coldkey) +55 of +120;
                           # a copy of a steady key kept on its first 14 h of fit rows only scored -25..+10 vs -3..+1 for a
                           # full copy (noise of either sign, not skill).


@dataclass(frozen=True)
class HouseSpec:
    """House options. The default is the live house. SHADOW ONLY (red-team rank 4, not live): bins = per-horizon bin
    intercepts in the base family (and so in the residualisation span); u7 = the 7 uniform-mixture directions
    log(1 - a + a / (B p_H0)) added to the residualisation span; eps = floor every house density at
    (1 - eps) p + eps / B; ridge = ridge of the base fit; base_max_rows = row cap of the (>= 30 d) base fit."""
    bins: bool = False
    u7: bool = False
    eps: float = 0.0
    ridge: float = 1e-3
    base_max_rows: int = 20000


LIVE = HouseSpec()
WIDE = HouseSpec(bins=True, u7=True, eps=1e-3, ridge=1.0)


def zbin(z):
    return np.clip(np.searchsorted(EDGES, z, side="right") - 1, 0, B - 1)


def counts_from_paths(paths, sigma_1h, comp):
    """paths: (N, L) prices with paths[:, 0] = start. Returns (H, B) uint16 bin counts of standardised log returns."""
    P = np.asarray(paths, dtype=np.float64)
    out = np.zeros((len(HORIZONS[comp]), B), np.uint16)
    for hi, hm in enumerate(HORIZONS[comp]):
        j = hm // STEP_MIN[comp]
        r = np.log(P[:, j] / P[:, 0]) / (sigma_1h * np.sqrt(hm / 60.0))
        out[hi] = np.bincount(zbin(r[np.isfinite(r)]), minlength=B)
    return out


def counts_from_logret(L, sigma_1h, horizons_min):
    """L: (N, H) log returns at the horizons (e.g. the r10 200-path subsample). Returns (H, B) counts."""
    out = np.zeros((len(horizons_min), B), np.uint16)
    for hi, hm in enumerate(horizons_min):
        r = L[:, hi] / (sigma_1h * np.sqrt(hm / 60.0))
        out[hi] = np.bincount(zbin(r[np.isfinite(r)]), minlength=B)
    return out


def kt(counts):
    """counts (..., B) -> KT probabilities; all-zero rows (missing) give NaN."""
    c = counts.astype(np.float64); n = c.sum(-1, keepdims=True)
    p = (c + 0.5) / (n + 0.5 * B)
    return np.where(n > 0, p, np.nan)


def basis(x, hidx, n_h):
    """House sufficient statistics g(k, row): (R, B, d)."""
    R = len(x); z = MID[None, :]
    cols = [np.broadcast_to(z, (R, B)), np.broadcast_to(z ** 2, (R, B)), np.broadcast_to(z ** 3, (R, B)),
            np.broadcast_to(z ** 4, (R, B)) / 10.0,
            np.broadcast_to((np.arange(B) == 0).astype(float), (R, B)), np.broadcast_to((np.arange(B) == B - 1).astype(float), (R, B))]
    for j in range(x.shape[1]):
        cols.append(z * x[:, j:j + 1]); cols.append(z ** 2 * x[:, j:j + 1] / 4.0)
    for h in range(n_h):
        m = (hidx == h).astype(float)[:, None]
        cols.append(z ** 2 * m); cols.append(z ** 4 * m / 10.0)
    return np.stack(cols, -1)


def basis_spec(x, hidx, n_h, spec: HouseSpec):
    G = basis(x, hidx, n_h)
    if not spec.bins:
        return G
    R = len(x); E = np.zeros((R, B, n_h * B))
    for h in range(n_h):
        m = hidx == h; E[m, :, h * B:(h + 1) * B] = 0.5 * np.eye(B)[None]
    return np.concatenate([G, E], -1)


def floor_lp(lp, eps):
    return lp if not eps else np.log((1 - eps) * np.exp(lp) + eps / B).astype(lp.dtype)


def u7_dirs(lp):
    """(R, B, 7) uniform-mixture directions log(1 - a + a / (B p)) of the (floored) base house."""
    p = np.exp(lp.astype(np.float64))
    return np.stack([np.log(1 - a + a / (B * p)) for a in UA], -1).astype(np.float32)


def _logsoftmax(L):
    m = L.max(-1, keepdims=True); return L - m - np.log(np.exp(L - m).sum(-1, keepdims=True))


def _softmax(L):
    return np.exp(_logsoftmax(L))


def fit_house_base(G, kstar, iters=50, ridge=1e-3):
    """Multinomial-logit fit of theta on the fit rows (damped Newton with backtracking). Returns theta."""
    R, _, d = G.shape; idx = np.arange(R)
    th = np.zeros(d); th[1] = -0.5                                  # start at N(0, 1) in z

    def ll(t):
        return float(_logsoftmax(G @ t)[idx, kstar].sum() - 0.5 * ridge * t @ t)
    cur = ll(th)
    for _ in range(iters):
        pi = _softmax(G @ th)
        Eg = np.einsum("rk,rkd->rd", pi, G)
        grad = (G[idx, kstar] - Eg).sum(0) - ridge * th
        Gc = G - Eg[:, None, :]
        Hs = np.einsum("rk,rkd,rke->de", pi, Gc, Gc, optimize=True) + ridge * np.eye(d)
        step = np.linalg.solve(Hs, grad); t = 1.0
        while t > 1e-6:
            new = ll(th + t * step)
            if np.isfinite(new) and new >= cur - 1e-12:
                break
            t /= 2
        th = th + t * step; done = abs(new - cur) < 1e-9 * max(1.0, abs(cur)); cur = new
        if done:
            break
    return th


def _centre(F, pi):
    """Row-centre features (R, B, n) under pi (R, B)."""
    return F - np.einsum("rk,rkn->rn", pi, F)[:, None, :]


def _gram(Xa, Xb, pi):
    """sum_r sum_k pi Xa Xb^T for row-centred (R, B, .) arrays, via one matmul."""
    sq = np.sqrt(pi)[:, :, None]
    A = (Xa * sq).reshape(-1, Xa.shape[2]); Bm = A if Xb is Xa else (Xb * sq).reshape(-1, Xb.shape[2])
    return A.T @ Bm


def score_fisher(F, pi, kstar):
    """b (n,) and Fisher (n, n) of features F (R, B, n) under pi at the observed bins."""
    Fc = _centre(F, pi)
    b = Fc[np.arange(len(kstar)), kstar].sum(0)
    return b.astype(np.float64), _gram(Fc, Fc, pi).astype(np.float64)


class RowSet:
    """kstar (R,), hidx (R,), x (R, N_X), C (R, n, B) miner counts (0 = missing), Cp (R, n, B) published counts."""

    def __init__(self, kstar, hidx, x, C, Cp, n_h, t=None):
        self.kstar, self.hidx, self.x, self.C, self.Cp, self.n_h = kstar, hidx, x, C, Cp, n_h
        self.t = t   # optional (R,) round start (unix s) of each row; needed by the recent fit presence rule

    def __len__(self):
        return len(self.kstar)


def _logratio(counts, lp0):
    """(R, n, B) counts -> (R, B, n) float32 log p_KT - log p_H0, 0 where missing; and presence (R, n)."""
    c = counts.astype(np.float32); n = c.sum(-1, keepdims=True)
    lp = np.log((c + 0.5) / (n + 0.5 * B))
    f = np.moveaxis(lp, 1, 2) - lp0[:, :, None].astype(np.float32)
    pres = n[:, :, 0] > 0
    f *= pres[:, None, :]
    return f, pres


def _subsample(rs: RowSet, cap: int):
    if rs is None or len(rs) <= cap:
        return rs
    idx = np.linspace(0, len(rs) - 1, cap).round().astype(int)
    return RowSet(rs.kstar[idx], rs.hidx[idx], rs.x[idx], rs.C[idx], rs.Cp[idx], rs.n_h, None if rs.t is None else rs.t[idx])


class DensityGame:
    def __init__(self, fit: RowSet, ev: RowSet, lam=LAM, spec: HouseSpec = LIVE, base_fit: RowSet = None,
                 min_fit_share: float = 0.0, pub_min_fit_share: float = 0.0, recent_fit_share: float = 0.0, fit_recent=None,
                 lam_pub=None):
        spec = spec or LIVE
        lam_pub = LAM_PUB if lam_pub is None else lam_pub
        bf = _subsample(base_fit, spec.base_max_rows) if base_fit is not None else fit
        th = fit_house_base(basis_spec(bf.x, bf.hidx, bf.n_h, spec), bf.kstar, ridge=spec.ridge)
        Gf = basis_spec(fit.x, fit.hidx, fit.n_h, spec); Ge = basis_spec(ev.x, ev.hidx, ev.n_h, spec)
        lpf = floor_lp(_logsoftmax(Gf @ th), spec.eps); lpe = floor_lp(_logsoftmax(Ge @ th), spec.eps)
        p0f = np.exp(lpf)
        fmf, prf = _logratio(fit.C, lpf); fme, pre = _logratio(ev.C, lpe)
        fpf, ppf = _logratio(fit.Cp, lpf); fpe, _ = _logratio(ev.Cp, lpe)
        keep = np.abs(fpf).sum((0, 1)) > 0                          # published columns with fit data
        self.pub_cols_fit = int(keep.sum())
        if pub_min_fit_share > 0:                                   # thin published columns stay out of the house
            keep &= ppf.sum(0) >= pub_min_fit_share * len(fit)
        self.pub_cols = int(keep.sum())
        fpf = fpf[:, :, keep]; fpe = fpe[:, :, keep]
        lpf_h, lpe_h = lpf, lpe
        if keep.any():   # (b) house with published forecasts: one Fisher-scoring step from p_H0
            bp, Fp = score_fisher(fpf, p0f, fit.kstar)
            tp = np.linalg.solve(Fp + lam_pub * np.eye(len(bp)), bp).astype(np.float32)
            lpf_h = floor_lp(_logsoftmax(lpf + fpf @ tp), spec.eps); lpe_h = floor_lp(_logsoftmax(lpe + fpe @ tp), spec.eps)
        ie = np.arange(len(ev))                                     # held-out gain of H over H0 (house effect, no miner)
        self.v_house_pub = float((lpe_h[ie, ev.kstar] - lpe[ie, ev.kstar]).sum())
        # residualise miner features on the house span [g, f_pub] (Fisher metric under p_H0, row-centred), fit rows
        Sf = np.concatenate([Gf.astype(np.float32), fpf], -1); Se = np.concatenate([Ge.astype(np.float32), fpe], -1)
        if spec.u7:
            Sf = np.concatenate([Sf, u7_dirs(lpf)], -1); Se = np.concatenate([Se, u7_dirs(lpe)], -1)
        Sc = _centre(Sf, p0f); Fc = _centre(fmf, p0f)
        M = _gram(Sc, Sc, p0f).astype(np.float64); Cr = _gram(Sc, Fc, p0f).astype(np.float64)
        raw = np.einsum("rk,rkn->n", p0f, Fc.astype(np.float64) ** 2)
        rid = 1e-9 * np.trace(M) / len(M) * np.eye(len(M))
        coef = np.linalg.solve(M + rid, Cr)
        # A miner absent on some fit rows is projected on the house span over ITS present rows only (Gram downdate),
        # so a copy of a house column restricted to any subset of rows is still exactly in span (residual 0).
        sq = np.sqrt(p0f)[:, :, None]
        for i in np.where(~prf.all(0) & prf.any(0))[0]:
            miss = ~prf[:, i]
            A = (Sc[miss] * sq[miss]).reshape(-1, Sc.shape[2]).astype(np.float64)
            coef[:, i] = np.linalg.solve(M - A.T @ A + rid, Cr[:, i])
        coef = coef.astype(np.float32)
        del Sc, Fc
        Rf = (fmf - Sf @ coef) * prf[:, None, :]; del fmf, Sf
        Re = (fme - Se @ coef) * pre[:, None, :]; del fme, Se
        res = np.einsum("rk,rkn->n", p0f, _centre(Rf, p0f).astype(np.float64) ** 2)
        small = (res <= 1e-8 * np.maximum(1e-12, raw)) & (raw > 1e-12)     # in-span copies: residual ~0 vs raw energy
        Rf[:, :, small] = 0.0; Re[:, :, small] = 0.0
        self.b, self.F = score_fisher(Rf, np.exp(lpf_h), fit.kstar)
        have_fit = np.abs(Rf).sum((0, 1)) > 0
        have_eval = np.abs(Re).sum((0, 1)) > 0
        # Cold start: a miner with eval rows but no fit rows has no out-of-sample blend weight, so it is not a player in
        # this block (credit 0, neither gain nor debt). It plays from its first block with fit-window rows. (An in-sample
        # eval-Fisher weight here gave unbounded debts from the KT floor where the house density is tiny.)
        # Thin fit presence (same rule, red-team 2026-11-28; on when min_fit_share > 0): a key present on fewer than
        # min_fit_share of the fit rows is cold too. Its joint blend weight comes from a few rows on which it barely
        # overlaps the other players, while on the eval rows it overlaps all of them.
        warm = have_fit & (prf.sum(0) >= min_fit_share * len(fit)) if min_fit_share > 0 else have_fit
        # Recent fit presence (red-team 2026-11-30; on when recent_fit_share > 0): the key's presence rate on the recent fit
        # rows (fit_recent: the last RECENT_FIT_S) must be >= recent_fit_share x its presence rate on all fit rows. A key
        # whose fit rows sit in an old slice of the window is cold.
        if recent_fit_share > 0 and fit_recent is not None and np.any(fit_recent):
            rec = np.asarray(fit_recent, bool)
            warm &= prf[rec].sum(0) * len(fit) >= recent_fit_share * prf.sum(0) * int(rec.sum())
        self.cold = np.where(have_eval & ~warm)[0]
        self.players = np.where(have_eval & warm)[0]
        E = Re.shape[0]; self.ReT = np.ascontiguousarray(np.moveaxis(Re, 2, 0).reshape(Re.shape[2], E * B)); self.E = E
        self.lpe = lpe_h; self.ke = ev.kstar; self.lam = lam
        self.n = Rf.shape[2]; self._idx = np.arange(len(ev))

    def value(self, idx):
        """Held-out log-score gain (nats) of the pooled density of coalition idx over the house density."""
        if len(idx) == 0:
            return 0.0
        w = np.linalg.solve(self.F[np.ix_(idx, idx)] + self.lam * np.eye(len(idx)), self.b[idx])
        L = (w.astype(np.float32) @ self.ReT[idx]).astype(np.float64).reshape(self.E, B)   # (E, B) log tilt
        A = self.lpe + L; m = A.max(1)
        logZ = m + np.log(np.exp(A - m[:, None]).sum(1))             # lpe is normalised, so log Z(0) = 0
        return float((L[self._idx, self.ke] - logZ).sum())


# ----------------------------------------------------------------------------------------------- mixture value (2.0)
# Linear-mixture value function (red-team 2026-11-30 blend gap, Jacob: build, not deploy). v(S) = held-out log score of
# the mixture of the house components (base house H0 + every published column that passes the fit-presence gate) and the
# miners in S, weights on the simplex fitted by EM on the block's fit rows, minus the house mixture alone.
#  - a key absent on an EVAL row contributes the house-mixture density on that row (no gain, no loss there); on a FIT row
#    it counts as the typical answering miner capped by its own record (ABSENT_FIT "median", llm.txt 2.7);
#  - identical columns are redundant in a mixture: a copy of a key or of a published (>= 24 h old) column adds nothing;
#  - a confidently wrong key gets weight -> 0 instead of dragging the blend down.
# Deterministic: fixed iteration counts, fixed starting points, no randomness other than the Banzhaf coalition sample.
VALUE_FN = "mixture"        # "mixture" (2.0) or "loglinear" (<= 1.18)
# Thin eval presence (red-team 2026-12-01T12:10Z, llm.txt 2.2): a player whose presence rate on the block's eval rows
# is below THIN_EVAL_SHARE of its presence rate on the fit rows keeps min(0, credit): it can lose but not gain. Its weight is
# fitted on the full fit window and applied to a few eval rows, so its credit is one short market episode, not skill:
# 24h_crypto 2026-11-29T12:00Z, uid 9 (fit 920/1307 rows, eval 40/240) +3.00 = 47% of the block's positive credit, while
# its exact copy uid 24 (same coldkey, full eval presence) scores the same model at -0.87 alone; 1h 2026-11-30T00:00Z uid 63
# (eval/fit presence ratio 0.16) -6.50. min(0, .) instead of 0 so that leaving a block early never erases a loss.
THIN_EVAL_SHARE = 0.5
# Absent fit rows (llm.txt 2.7, miner report knight 2026-12-04, re-run by Nick; Jacob approved 2026-12-05). In the FIT of the
# mixture weights a key's absent row used to count at the house-mixture density. On shock rows the house is much better
# than an answering miner, so keys that were offline during a shock skipped a cost every answering key paid, and took the
# weight for the next 3 days (1h 2026-11-30T12Z .. 2026-12-02T00Z: keys present on < 1/2 of the 2026-11-29 05:00-12:00Z rows
# held 0.44-0.71 of the weight, answering keys other than the widest 0.00-0.09). "median": a key's absent FIT row counts
# at the median realised-bin density of the players present on that row (the typical answering miner; the house where
# nobody answered), times min(1, exp(the key's own mean log ratio to that median over its present fit rows)): absence is
# never scored above the typical answering miner, nor above the key's own record against it. Eval rows are unchanged
# (absent -> house mixture: no gain, no loss). "house" = the rule before 2.7 (stored blocks without absent_fit).
ABSENT_FIT = "median"
ABSENT_FITS = ("house", "median")
MIX_ITERS = 2000            # SQUAREM cycles: house mixture and the all-player mixture (warm-start source)
MIX_WARM_ITERS = 800        # SQUAREM cycles per Banzhaf coalition, from the all-player weights restricted to the coalition
# 2.0 deploy: raised from 1000/200 so the 1h credit error vs 3000/1200 is <= 1/3 of the nco-2048 seed noise (measured on
# 1h 29N00, 29N12, 30N00; redteam/2026-11-30_mixture_scorer.md, addendum 2).
MIX_FLOOR = 1e-3            # warm start floor (share of 1 / components) so no member starts at weight 0
MIX_CHUNK = 512             # coalitions per batched EM
MIX_WORKERS = max(1, int(os.environ.get("BX_MIX_WORKERS", "1") or 1))   # 2.0 deploy: forked processes for the coalition
# chunks (compute only; values do not depend on it). The validator unit sets BX_MIX_WORKERS with 1 BLAS thread per worker.
_FORK = None                # (game, masks) inherited by forked workers; set only while a pool runs


def _chunk_job(span):
    s, e = span
    g, M = _FORK
    return s, e, g._values_chunk(M[s:e])


def value_rule(value_fn=None, mix_iters=None, absent_fit=None):
    """The value-function part of the rescore rule: a change (value_fn, the mixture iteration counts or the absent fit row
    rule) rescores every non-final block once. Stored info -> value_rule(info.get("value_fn") or "loglinear",
    info.get("mix_iters"), info.get("absent_fit") or "house")."""
    current = value_fn is None and mix_iters is None and absent_fit is None
    value_fn = VALUE_FN if value_fn is None else value_fn
    if value_fn != "mixture":
        return value_fn
    it = [MIX_ITERS, MIX_WARM_ITERS] if mix_iters is None and value_fn == VALUE_FN else (mix_iters or [])
    af = ABSENT_FIT if (absent_fit is None and current) else (absent_fit or "house")
    return "mixture:" + "/".join(str(int(x)) for x in it) + ("" if af == "house" else ":absent=" + af)


def _kt_at(C, kstar):
    """(R, n, B) counts -> (R, n) KT probability of the realised bin, presence (R, n)."""
    r = np.arange(len(kstar)); c = C[r, :, kstar].astype(np.float64); n = C.sum(-1, dtype=np.float64)
    return (c + 0.5) / (n + 0.5 * B), n > 0


def _em(P, W, iters):
    """Batched mixture-weight fit (max sum_r log P[r] . w on the simplex). P (R, C) component densities at the realised
    bin, W (N, C) starting weights (rows on the simplex; zeros stay zero). A fixed number of SQUAREM-accelerated EM
    cycles (Varadhan and Roland 2008; 3 EM maps per cycle, monotone safeguard). Deterministic."""
    R = P.shape[0]; PT = np.ascontiguousarray(P.T); mask = W > 0

    def em(W):
        return W * (PT @ (1.0 / (P @ W.T))).T / R

    def ll(W):
        return np.log(P @ W.T).sum(0)
    for _ in range(iters):
        W1 = em(W); W2 = em(W1)
        r = W1 - W; v = W2 - 2 * W1 + W
        nr = np.sqrt((r * r).sum(1)); nv = np.sqrt((v * v).sum(1))
        a = np.where(nv > 0, -nr / np.maximum(nv, 1e-300), -1.0); a = np.minimum(a, -1.0)[:, None]
        Wn = W - 2 * a * r + a * a * v
        Wn = np.where(mask, np.maximum(Wn, 1e-12), 0.0); Wn /= Wn.sum(1, keepdims=True)
        Wn = em(Wn)
        worse = ll(Wn) < ll(W2)
        W = np.where(worse[:, None], em(W2), Wn)
    return W


class MixtureGame:
    """Same interface as DensityGame (players, cold, n, value, v_house_pub, pub_cols, pub_cols_fit) plus values(Z)."""

    def __init__(self, fit: RowSet, ev: RowSet, spec: HouseSpec = LIVE, base_fit: RowSet = None, min_fit_share: float = 0.0,
                 pub_min_fit_share: float = 0.0, recent_fit_share: float = 0.0, fit_recent=None, iters=None, warm_iters=None,
                 absent_fit=None, **_):
        spec = spec or LIVE
        self.absent_fit = ABSENT_FIT if absent_fit is None else absent_fit
        assert self.absent_fit in ABSENT_FITS, self.absent_fit
        self.iters = MIX_ITERS if iters is None else iters; self.warm_iters = MIX_WARM_ITERS if warm_iters is None else warm_iters
        bf = _subsample(base_fit, spec.base_max_rows) if base_fit is not None else fit
        th = fit_house_base(basis_spec(bf.x, bf.hidx, bf.n_h, spec), bf.kstar, ridge=spec.ridge)
        rf, re = np.arange(len(fit)), np.arange(len(ev))
        p0f = np.exp(floor_lp(_logsoftmax(basis_spec(fit.x, fit.hidx, fit.n_h, spec) @ th), spec.eps)[rf, fit.kstar]).astype(np.float64)
        p0e = np.exp(floor_lp(_logsoftmax(basis_spec(ev.x, ev.hidx, ev.n_h, spec) @ th), spec.eps)[re, ev.kstar]).astype(np.float64)
        # house mixture: H0 + published columns with enough fit presence (absent on a row -> H0 there)
        qf, ppf = _kt_at(fit.Cp, fit.kstar); qe, ppe = _kt_at(ev.Cp, ev.kstar)
        keep = ppf.any(0); self.pub_cols_fit = int(keep.sum())
        if pub_min_fit_share > 0:
            keep &= ppf.sum(0) >= pub_min_fit_share * len(fit)
        self.pub_cols = int(keep.sum())
        Hf = np.column_stack([p0f, np.where(ppf[:, keep], qf[:, keep], p0f[:, None])])
        He = np.column_stack([p0e, np.where(ppe[:, keep], qe[:, keep], p0e[:, None])])
        nh = Hf.shape[1]
        wh = _em(Hf, np.full((1, nh), 1.0 / nh), self.iters)[0]
        phf, phe = Hf @ wh, He @ wh
        self.v_house_pub = float(np.log(phe).sum() - np.log(p0e).sum())
        self.w_house = wh
        # miners: KT density at the realised bin; absent -> house mixture density on that row
        mf, prf = _kt_at(fit.C, fit.kstar); me, pre = _kt_at(ev.C, ev.kstar)
        have_fit, have_eval = prf.any(0), pre.any(0)
        warm = have_fit & (prf.sum(0) >= min_fit_share * len(fit)) if min_fit_share > 0 else have_fit.copy()
        if recent_fit_share > 0 and fit_recent is not None and np.any(fit_recent):
            rec = np.asarray(fit_recent, bool)
            warm &= prf[rec].sum(0) * len(fit) >= recent_fit_share * prf.sum(0) * int(rec.sum())
        self.cold = np.where(have_eval & ~warm)[0]
        self.players = np.where(have_eval & warm)[0]
        self.n = fit.C.shape[1]; self.nh = nh
        pl = self.players; k = len(pl)
        self.col = {int(i): nh + j for j, i in enumerate(pl)}
        self.Pf = np.column_stack([Hf, np.where(prf[:, pl], mf[:, pl], phf[:, None])])
        self.Pe = np.column_stack([He, np.where(pre[:, pl], me[:, pl], phe[:, None])])
        if self.absent_fit == "median" and k:   # 2.7: absent FIT row = typical answering miner, capped by the key's own record
            P = prf[:, pl]; Pm = self.Pf[:, nh:]
            med = np.nanmedian(np.where(P.any(1)[:, None], np.where(P, Pm, np.nan), phf[:, None]), axis=1)
            e = np.minimum((np.log(np.where(P, Pm, 1.0) / med[:, None]) * P).sum(0) / np.maximum(1, P.sum(0)), 0.0)
            self.Pf[:, nh:] = np.where(P, Pm, med[:, None] * np.exp(e)[None, :])
        self.base = float(np.log(phe).sum())
        w0 = np.concatenate([0.5 * wh, np.full(k, 0.5 / max(k, 1))]) if k else wh.copy()
        self.w_full = _em(self.Pf, w0[None, :], self.iters)[0]

    def _values_chunk(self, m):
        """One chunk of coalition masks -> held-out values. Warm start: all-player weights restricted to house + coalition.
        Each coalition's fit is independent of the others in its chunk, so chunking and workers do not change values."""
        C = self.nh + len(self.players); fl = MIX_FLOOR / C
        W = np.tile(np.maximum(self.w_full, fl), (len(m), 1)); W[:, self.nh:] *= m
        W /= W.sum(1, keepdims=True)
        W = _em(self.Pf, W, self.warm_iters)
        return np.log(self.Pe @ W.T).sum(0) - self.base

    def _values_cols(self, M):
        """M (N, players) bool -> held-out values. Chunks of MIX_CHUNK coalitions, in MIX_WORKERS forked processes when
        MIX_WORKERS > 1 (compute only: the same values as one process)."""
        global _FORK
        out = np.zeros(len(M))
        ch = MIX_CHUNK if MIX_WORKERS <= 1 else max(1, min(MIX_CHUNK, -(-len(M) // MIX_WORKERS)))   # one chunk per worker
        spans = [(s, min(s + ch, len(M))) for s in range(0, len(M), ch)]
        nw = min(MIX_WORKERS, len(spans))
        if nw > 1:
            _FORK = (self, M)
            try:
                with mp.get_context("fork").Pool(nw) as pool:
                    for s, e, v in pool.imap_unordered(_chunk_job, spans):
                        out[s:e] = v
            finally:
                _FORK = None
        else:
            for s, e in spans:
                out[s:e] = self._values_chunk(M[s:e])
        return out

    def values(self, Z):
        """Z (N, len(players)) bool coalition masks over self.players -> v."""
        return self._values_cols(np.asarray(Z, bool))

    def value(self, idx):
        idx = np.asarray(idx, int)
        if len(idx) == 0:
            return 0.0
        pos = {int(p): j for j, p in enumerate(self.players)}
        m = np.zeros((1, len(self.players)), bool); m[0, [pos[int(i)] for i in idx]] = True
        return float(self._values_cols(m)[0])


def banzhaf(game: DensityGame, rng, nco=NCO):
    S = np.zeros(game.n); pl = game.players; k = len(pl)
    if k == 0:
        return S, 0.0
    Z = np.zeros((2 * nco, k), bool); v = np.zeros(2 * nco)
    for c in range(nco):                      # the same coalition sample (same rng draws) for every value function
        z = rng.random(k) < 0.5
        Z[2 * c] = z; Z[2 * c + 1] = ~z
    if hasattr(game, "values"):               # batched value (mixture game)
        v[:] = game.values(Z)
    else:
        for i in range(2 * nco):
            v[i] = game.value(pl[Z[i]])
    A = np.column_stack([np.ones(2 * nco), Z.astype(float)])
    S[pl] = np.linalg.lstsq(A, v, rcond=None)[0][1:]
    return S, game.value(pl)


def exact_banzhaf(game: DensityGame, players=None):
    pl = np.asarray(game.players if players is None else players); k = len(pl); S = np.zeros(game.n)
    vals = [game.value(pl[[i for i in range(k) if m >> i & 1]]) for m in range(1 << k)]
    for i in range(k):
        S[pl[i]] = sum(vals[m | 1 << i] - vals[m] for m in range(1 << k) if not m >> i & 1) / (1 << (k - 1))
    return S


def block_credit(fit: RowSet, ev: RowSet, rng, nco=NCO, spec: HouseSpec = LIVE, base_fit: RowSet = None,
                 min_fit_share: float = 0.0, pub_min_fit_share: float = 0.0, recent_fit_share: float = 0.0, fit_recent=None,
                 value_fn=None, thin_eval_share=None, absent_fit=None):
    """Production entry point: NCO_MIN (2048) antithetic pairs at least. info: v_all = v(all players) over H on the eval
    rows; v_house_pub = log score of H minus H0 on the same rows (what the published columns add to the house)."""
    nco = max(int(nco), NCO_MIN)
    value_fn = VALUE_FN if value_fn is None else value_fn
    Game = MixtureGame if value_fn == "mixture" else DensityGame
    af = (ABSENT_FIT if absent_fit is None else absent_fit) if value_fn == "mixture" else None
    g = Game(fit, ev, spec=spec, base_fit=base_fit, min_fit_share=min_fit_share, pub_min_fit_share=pub_min_fit_share,
             recent_fit_share=recent_fit_share, fit_recent=fit_recent, **({"absent_fit": af} if af else {}))
    S, vall = banzhaf(g, rng, nco)
    tes = THIN_EVAL_SHARE if thin_eval_share is None else float(thin_eval_share)
    thin = np.zeros(0, int); zeroed = 0.0
    if tes > 0 and len(g.players):
        pf = (fit.C[:, g.players, :].sum(-1) > 0).mean(0); pe = (ev.C[:, g.players, :].sum(-1) > 0).mean(0)
        thin = g.players[pe < tes * pf]
        zeroed = float(np.maximum(0.0, S[thin]).sum()); S[thin] = np.minimum(0.0, S[thin])
    return S, dict(players=int(len(g.players)), cold=int(len(g.cold)), v_all=vall, rows_fit=len(fit), rows_eval=len(ev), nco=nco,
                   thin_eval_share=tes, thin_eval=int(len(thin)), thin_eval_zeroed=zeroed,
                   min_fit_share=float(min_fit_share), pub_min_fit_share=float(pub_min_fit_share), lam_pub=float(LAM_PUB),
                   recent_fit_share=float(recent_fit_share), rows_fit_recent=None if fit_recent is None else int(np.sum(fit_recent)),
                   v_house_pub=g.v_house_pub, pub_cols=g.pub_cols, pub_cols_fit=g.pub_cols_fit, value_fn=value_fn,
                   mix_iters=[MIX_ITERS, MIX_WARM_ITERS] if value_fn == "mixture" else None, absent_fit=af)
