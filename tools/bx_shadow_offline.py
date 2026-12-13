"""Offline replay of the BX shadow epoch on a COPY of the shadow sqlite (read-only on the source; dry run). UTC.
  python tools/bx_shadow_offline.py SRC_DIR WORK_DIR [--now UNIX] [--hl1m DIR] [--no-shadow] [--repeat 2]
SRC_DIR holds bx.sqlite + dvol_*.json (a copy pulled from the shadow host); WORK_DIR is wiped and rebuilt.
--hl1m DIR loads hl1m_<ASSET>.json (Hyperliquid candleSnapshot output) into px1m (new code only).
Seeds: a deterministic fake chain (bx.FixedClockSeedSource) so blocks can become final offline."""
import argparse, json, os, shutil, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
ap = argparse.ArgumentParser(); ap.add_argument("src"); ap.add_argument("work"); ap.add_argument("--now", type=float)
ap.add_argument("--hl1m"); ap.add_argument("--no-shadow", action="store_true"); ap.add_argument("--repeat", type=int, default=2)
a = ap.parse_args()
shutil.rmtree(a.work, ignore_errors=True); os.makedirs(a.work)
for f in os.listdir(a.src):
    if f == "bx.sqlite" or f.startswith("dvol_"):
        shutil.copy(os.path.join(a.src, f), a.work)
os.environ["BX_DIR"] = a.work
from sn50 import bx, bx_shadow as S
con = S.db(); led = S.Ledger(con)
new = hasattr(bx, "PotCarry")
if new:
    if S.meta(con, "schema_rt") != "redteam1":
        con.execute("UPDATE pblocks SET final=0, matured=0"); S.meta(con, "schema_rt", "redteam1"); con.commit()
    if a.hl1m:
        for fn in os.listdir(a.hl1m):
            if fn.startswith("hl1m_") and fn.endswith(".json"):
                asset = fn[5:-5]; rows = json.load(open(os.path.join(a.hl1m, fn)))
                con.executemany("INSERT OR IGNORE INTO px1m VALUES(?,?,?)", [(asset, int(c["t"]) // 60000, float(c["c"])) for c in rows])
        con.commit()
now = a.now or (con.execute("SELECT MAX(T) FROM rmeta").fetchone()[0] + 300)
T_reg = 0.8
out = []
for i in range(a.repeat):
    t = time.time()
    if new:
        L = S.epoch(con, led, now + i * S.EPOCH_EVERY, T_reg, seeds=bx.FixedClockSeedSource(now + i * S.EPOCH_EVERY), shadow=not a.no_shadow)
    else:
        L = S.epoch(con, led, now + i * S.EPOCH_EVERY, T_reg)
    dt = time.time() - t
    out.append(dict(epoch=i, seconds=round(dt, 1), mode=L["mode"], blocks=L["blocks"], sink=L.get("unallocated_share"),
                    top=list(L["weights_by_uid"].items())[:6], shadow=L.get("shadow")))
    print(json.dumps(out[-1]), flush=True)
info = {}
for tab in ("pblocks", "pblocks_wide"):
    try:
        rows = con.execute(f"SELECT pot, start, info FROM {tab} ORDER BY pot, start").fetchall()
    except Exception:
        continue
    info[tab] = [(p, s, {k: v for k, v in json.loads(i).items() if k in ("skipped", "rows_fit", "rows_eval", "players", "v_all", "seconds", "seed_kind", "reason", "rows_base_fit")}) for p, s, i in rows]
print(json.dumps(info))
