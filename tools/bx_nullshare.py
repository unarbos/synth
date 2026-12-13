"""Null-miner pay share with the entry-debt cap, at production scale on synthetic data WITH skill (the runtime world:
10 location-informed, 5 scale-informed, 6 copies, 235 no-skill registrations), Crypto 1h pot sizes (fit 3 d, 12 h
blocks), 12 consecutive blocks = 6 days (3-day D1 window + trailing 3-day window). Nulls are new registrations
(ramp off) with entry debt d0 = min(cap, ln(2 K P / T)), K = 3, T = 0.8 TAO; informed miners are established."""
import os, sys, json
os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
from sn50 import bx, bx_density as D
from tools.bx_runtime import make, POT_ROWS

nf, ne = POT_ROWS["1h"]; nb = 12; day = 86400.0
t0 = 1_800_000_000.0 - (1_800_000_000.0 % bx.BLOCK_S)
credits = {}
for b in range(nb):
    rs, kind = make(1000 + b, nf + ne)
    f = D.RowSet(*(a[:nf] for a in (rs.kstar, rs.hidx, rs.x, rs.C, rs.Cp)), 4)
    e = D.RowSet(*(a[nf:] for a in (rs.kstar, rs.hidx, rs.x, rs.C, rs.Cp)), 4)
    S, info = D.block_credit(f, e, np.random.default_rng(b))
    credits[t0 + b * bx.BLOCK_S] = {(i, 0): float(S[i]) for i in range(len(S)) if S[i] != 0}
    print(b, info, flush=True)
now = t0 + nb * bx.BLOCK_S; null = [i for i, k in enumerate(kind) if k == "null"]
regs0 = {(i, 0): bx.Registration((i, 0), i, now - 30 * day) for i in range(len(kind))}
_, _, P = bx.bx_weights({k: r for k, r in regs0.items() if k[0] not in null}, credits, now, pot_3d=28.4 / 3)
out = dict(P_tao_per_nat=P, T_reg=0.8, blocks=nb)
for tag, cap in (("no_debt", 0.0), ("capped_1nat", 1.0), ("uncapped", float("inf"))):
    d0 = bx.entry_debt(P, 0.8, cap=cap, K=3)
    regs = {k: bx.Registration(k, k[0], now - 30 * day, d0=d0 if k[0] in null else 0.0) for k in regs0}
    w, det, _ = bx.bx_weights(regs, credits, now, pot_3d=28.4 / 3)
    out[tag] = dict(d0=d0, null_share=round(sum(w[(i, 0)] for i in null), 4), nulls_paid=sum(1 for i in null if w[(i, 0)] > 0),
                    informed_share=round(sum(w[(i, 0)] for i, k in enumerate(kind) if k in ("loc", "vol")), 4),
                    copy_share=round(sum(w[(i, 0)] for i, k in enumerate(kind) if k == "copy"), 4))
print(json.dumps(out))
json.dump(out, open(os.environ.get("BX_OUT", "bx_nullshare.json"), "w"), indent=1)
