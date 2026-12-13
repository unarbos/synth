"""BX density-credit runtime + coalition-sampling noise at production size, per pot. 256 registrations: 10 location-
informed, 5 scale-informed, 6 copies of published forecasts, 235 no-skill (paths from public information or random
tilts). All 256 also have a published (24 h old) forecast column in the house. N = 1000 paths. Single thread."""
import os, sys, time, json
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
from sn50 import bx_density as D
from sn50.bx_synth import _counts

POT_ROWS = {"1h": (288 * 5 * 4, 48 * 5 * 4), "24h_crypto": (72 * 5 * 4, 12 * 5 * 4), "24h_eq": (72 * 8 * 4, 12 * 8 * 4)}


def make(seed, R, n=256, N=1000):
    r = np.random.default_rng(seed)
    x = r.standard_normal((R, D.N_X)) * [1, 0.3, 0.3, 0.2, 0]; hidx = r.integers(0, 4, R)
    a = r.standard_normal(R); v = r.standard_normal(R); a_lag = 0.3 * a + np.sqrt(0.91) * r.standard_normal(R)
    bl = 0.15 * x[:, 0]; bs = np.exp(0.25 * x[:, 1]); loc = bl + 0.3 * a; sc = bs * np.exp(0.2 * v)
    kstar = D.zbin(loc + sc * r.standard_t(5, R) * np.sqrt(3 / 5))
    C = np.zeros((R, n, D.B), np.uint16); Cp = np.zeros_like(C); kind = []
    for i in range(n):
        if i < 10:
            q = 0.5 + 0.05 * i; ai = q * a + np.sqrt(1 - q * q) * r.standard_normal(R)
            C[:, i] = _counts(r, bl + 0.3 * q * ai, bs, N); Cp[:, i] = _counts(r, bl + 0.3 * q * a_lag, bs, N); kind.append("loc")
        elif i < 15:
            C[:, i] = _counts(r, bl, bs * np.exp(0.2 * (0.7 * v + 0.71 * r.standard_normal(R))), N); Cp[:, i] = _counts(r, bl, bs, N); kind.append("vol")
        elif i < 21:
            C[:, i] = Cp[:, i - 15 if i - 15 < 10 else 0]; Cp[:, i] = _counts(r, bl, bs, N); kind.append("copy")
        else:
            tilt = 0.0 if i % 2 else 0.3 * r.standard_normal(R)
            C[:, i] = _counts(r, bl + tilt, bs, N); Cp[:, i] = _counts(r, bl, bs, N); kind.append("null")
        miss = r.random(R) < 0.05; C[miss, i] = 0
    return D.RowSet(kstar, hidx, x, C, Cp, 4), np.array(kind)


if __name__ == "__main__":
    out = {}
    for pot, (nf, ne) in POT_ROWS.items():
        rs, kind = make(0, nf + ne)
        f = D.RowSet(*(a[:nf] for a in (rs.kstar, rs.hidx, rs.x, rs.C, rs.Cp)), 4)
        e = D.RowSet(*(a[nf:] for a in (rs.kstar, rs.hidx, rs.x, rs.C, rs.Cp)), 4)
        t = time.time(); g = D.DensityGame(f, e); tg = time.time() - t
        t = time.time(); S, vall = D.banzhaf(g, np.random.default_rng(1)); tb = time.time() - t
        Cs = np.array([D.banzhaf(g, np.random.default_rng(100 + s))[0] for s in range(10)])
        m, sd = Cs.mean(0), Cs.std(0)
        W = np.maximum(Cs, 0); W /= W.sum(1, keepdims=True)
        o = dict(rows_fit=nf, rows_eval=ne, game_build_s=round(tg, 2), banzhaf_1024_s=round(tb, 2), players=int(len(g.players)),
                 v_all=round(vall, 2),
                 credit_mean={k: round(float(m[kind == k].mean()), 3) for k in ("loc", "vol", "copy", "null")},
                 copy_credit_max_abs=float(np.abs(m[kind == "copy"]).max()),
                 sampling_sd_mean=round(float(sd.mean()), 4), null_credit_sd_across=round(float(m[kind == "null"].std()), 3),
                 null_pos_share_one_block=round(float(W.mean(0)[kind == "null"].sum()), 4),
                 pay_share_sd_sampling_max=round(float(W.std(0).max()), 5))
        print(pot, json.dumps(o), flush=True); out[pot] = o
    json.dump(out, open(os.environ.get("BX_OUT", "bx_runtime.json"), "w"), indent=1)
