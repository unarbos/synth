"""Synthetic rows for BX density tests and runtime checks (no I/O). Outcomes z ~ location-scale Student-t driven by
public regressors x and private signals; miners report N-path ensembles binned on the BX grid."""
import numpy as np
from sn50 import bx_density as D


def _counts(rng, loc, scale, N, df=5.0):
    """Bin counts of N draws from a location-scale Student-t (unit variance before scaling): exactly multinomial on
    the bin probabilities, so it is drawn that way (fast)."""
    from scipy.stats import t as tdist
    u = (D.EDGES[None, :] - loc[:, None]) / (scale[:, None] * np.sqrt((df - 2) / df))
    p = np.diff(tdist.cdf(u, df), axis=1); p = np.clip(p, 0, None); p /= p.sum(1, keepdims=True)
    return rng.multinomial(N, p).astype(np.uint16)


def world(seed, R=3000, n_h=2, N=200, kinds=("loc", "vol", "pub", "gamble", "stale", "null_house"), extra=None, sig=0.35):
    """Returns (rows, names). kinds: loc = knows a location signal; vol = knows a scale signal; pub = paths from the
    public regressor only (no-work stand-in); gamble = random location; stale = exact copy of loc's published counts;
    null_house = reports exactly the public scale and location (no-work)."""
    r = np.random.default_rng(seed)
    x = r.standard_normal((R, D.N_X)) * [1, 0.3, 0.3, 0.2, 0]; hidx = r.integers(0, n_h, R)
    a = r.standard_normal(R); v = r.standard_normal(R); a_lag = 0.3 * a + np.sqrt(0.91) * r.standard_normal(R)
    loc = 0.15 * x[:, 0] + sig * a; scale = np.exp(0.25 * x[:, 1] + 0.2 * v)
    z = loc + scale * r.standard_t(5, R) * np.sqrt(3 / 5)
    kstar = D.zbin(z)
    cols, pub = {}, {}
    base_loc = 0.15 * x[:, 0]; base_scale = np.exp(0.25 * x[:, 1])
    for k in kinds:
        if k == "loc":
            cols[k] = _counts(r, base_loc + sig * a, np.exp(0.25 * x[:, 1]) * np.sqrt(np.exp(0.08)), N)
            pub[k] = _counts(r, base_loc + sig * a_lag, base_scale, N)
        elif k == "vol":
            cols[k] = _counts(r, base_loc, np.exp(0.25 * x[:, 1] + 0.2 * v), N)
        elif k in ("pub", "null_house"):
            cols[k] = _counts(r, base_loc, base_scale, N)
        elif k == "gamble":
            cols[k] = _counts(r, base_loc + 0.3 * r.standard_normal(R), base_scale, N)
        elif k == "stale":
            cols[k] = None
    if extra:
        cols.update(extra(r, cols, pub, dict(base_loc=base_loc, base_scale=base_scale, a=a, v=v, N=N, counts=_counts)))
    if "stale" in cols:
        cols["stale"] = pub["loc"].copy()          # yesterday's published forecast, submitted again
    names = list(cols)
    C = np.stack([cols[k] for k in names], 1)
    Cp = np.zeros_like(C)
    for i, k in enumerate(names):
        if k in pub:
            Cp[:, i] = pub[k]
    return D.RowSet(kstar, hidx, x, C, Cp, n_h), names


def split(rs: "D.RowSet", frac):
    m = int(len(rs) * frac)
    f = D.RowSet(rs.kstar[:m], rs.hidx[:m], rs.x[:m], rs.C[:m], rs.Cp[:m], rs.n_h)
    e = D.RowSet(rs.kstar[m:], rs.hidx[m:], rs.x[m:], rs.C[m:], rs.Cp[m:], rs.n_h)
    return f, e
