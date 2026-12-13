"""Scorer: matures prompts, fetches realized prices with Synth's PriceDataProvider,
scores with Synth's CRPS worker + compute_prompt_scores, applies partial-outage voiding,
and recomputes per-competition rewards (no owner burn, 1/3 per competition after L1 norm).
"""
import json
import os
import statistics
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from multiprocessing import shared_memory
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import orjson
import pandas as pd
import zstandard

from synth.validator import competition_config as CC
from synth.validator.price_data_provider import PriceDataProvider
from synth.validator.reward import _crps_worker, compute_prompt_scores

from sn50 import config as C
from sn50.db import connect
from sn50.submission_rules import pick_counted
from sn50.scoring_adapter import UidResolver, combine_moving_averages, competition_rewards

POOL = ProcessPoolExecutor(max_workers=int(os.environ.get("SN50_SCORER_PROCS", "8")))
PDP = PriceDataProvider()
DZ = zstandard.ZstdDecompressor()
COMP_CFG = {"1h": CC.CRYPTO_1H}
COMPETITIONS = [("1h", CC.CRYPTO_1H), ("24h", CC.CRYPTO_24H), ("24h", CC.COM_EQU_24H)]
PRICE_GIVE_UP_S = {"1h": 2 * 3600, "24h": 6 * 3600}


def comp_cfg(comp, asset):
    if comp == "1h":
        return CC.CRYPTO_1H
    return CC.CRYPTO_24H if asset in CC.CRYPTO_24H.asset_list else CC.COM_EQU_24H


def utcnow():
    return datetime.now(timezone.utc)


def snapshot_at(T: int) -> dict:
    """Latest metagraph snapshot taken at or before T (falls back to the oldest after T)."""
    dt = datetime.fromtimestamp(T, timezone.utc)
    best = None
    for day in sorted(C.METAGRAPH_DIR.glob("*"), reverse=True)[:2]:
        for f in sorted(day.glob("*.json"), reverse=True):
            ts = datetime.strptime(f"{day.name} {f.stem}", "%Y-%m-%d %H%M").replace(tzinfo=timezone.utc)
            if ts <= dt:
                return C.load_json(f, {})
            best = f
    return C.load_json(best, {}) if best else {"hotkeys": {}, "block": None}


def identities(T: int, snap: dict) -> list[dict]:
    ids = []
    if C.SCORE_REAL_UIDS:
        ids += [{"hotkey": h, **v} for h, v in snap.get("hotkeys", {}).items()]
    if C.TEST_MODE:
        for h, v in C.load_json(C.TEST_ALLOWLIST_FILE, {}).items():
            if v.get("role") != "loadtest":
                ids.append({"hotkey": h, **v})
    return ids


def miner_id(con, ident) -> int:
    row = con.execute("SELECT miner_id FROM miners WHERE uid=? AND coldkey=? AND hotkey=?",
                      (ident["uid"], ident["coldkey"], ident["hotkey"])).fetchone()
    if row:
        return row[0]
    cur = con.execute("INSERT INTO miners(uid, coldkey, hotkey, source, first_seen) VALUES(?,?,?,?,?)",
                      (ident["uid"], ident["coldkey"], ident["hotkey"], ident.get("source"), utcnow().isoformat()))
    return cur.lastrowid


def load_subs(pdir: Path, loadtest: set) -> dict[str, list[dict]]:
    by_hk: dict[str, list[dict]] = {}
    for f in pdir.glob("*.meta.json"):
        m = orjson.loads(f.read_bytes())
        if m["hotkey"] in loadtest:
            continue
        m["_stem"] = f.name[: -len(".meta.json")]
        by_hk.setdefault(m["hotkey"], []).append(m)
    for v in by_hk.values():
        v.sort(key=lambda m: m["arrival_ts_ns"])
    return by_hk


def fetch_prices(asset, T, comp: C.Comp):
    req = SimpleNamespace(id=f"{comp.name}:{asset}:{T}", asset=asset,
                          start_time=datetime.fromtimestamp(T, timezone.utc),
                          time_length=comp.time_length, time_increment=comp.time_increment)
    return PDP.fetch_data(req)


def score_prompt(con, comp_name: str, asset: str, T: int, pdir: Path, loadtest: set):
    comp = C.COMPS[comp_name]
    cfg = comp_cfg(comp_name, asset)
    scored_time = T + comp.time_length
    subs = load_subs(pdir, loadtest)
    n_acc = len(subs)
    # D5 voiding: accepted count vs trailing median for this (competition, asset)
    hist = [r[0] for r in con.execute(
        "SELECT n_accepted FROM prompts WHERE competition=? AND asset=? AND start_time>=? AND start_time<? "
        "AND n_accepted IS NOT NULL", (comp_name, asset, T - comp.trailing_void_s, T))]
    med = statistics.median(hist) if len(hist) >= 10 else None
    voided = int(med is not None and n_acc < C.VOID_RATIO * med)

    try:
        real = fetch_prices(asset, T, comp)
    except Exception as e:
        if time.time() > scored_time + PRICE_GIVE_UP_S[comp_name]:
            mark(con, comp_name, asset, T, "no_price", scored_time, n_acc, med, voided, str(e)[:300])
        return "pending"

    snap = snapshot_at(T)
    ids = identities(T, snap)
    rows, items = [], []
    for ident in ids:
        mid = miner_id(con, ident)
        cand = subs.get(ident["hotkey"], [])
        counted = pick_counted(cand)   # first accepted counts (one per hotkey per round)
        fmt = counted["format_validation"] if counted else "no submission (miss)"
        pred = None
        if counted is not None and fmt == "CORRECT":
            body = orjson.loads(DZ.decompress((pdir / f"{counted['_stem']}.body.zst").read_bytes()))
            pred = list(body["simulation_output"])
        rows.append((ident, mid, counted, fmt))
        items.append((ident["uid"], pred, fmt))

    prices = np.array(real, dtype=np.float64)
    shm = shared_memory.SharedMemory(create=True, size=prices.nbytes)
    try:
        np.ndarray(prices.shape, dtype=np.float64, buffer=shm.buf)[:] = prices
        work = [(uid, pred, shm.name, prices.shape, comp.time_increment, cfg.scoring_intervals,
                 cfg.vol_scoring_blocks, fmt if fmt == "CORRECT" else str(fmt), i, 0.0)
                for i, (uid, pred, fmt) in enumerate(items)]
        results = list(POOL.map(_crps_worker, work, chunksize=4))
    finally:
        shm.close()
        shm.unlink()
    scores = np.array([r[1] for r in results], dtype=float)
    ps, p95, low, capped = compute_prompt_scores(scores)
    now_iso = utcnow().isoformat()
    for grid_i, p in enumerate(real):
        con.execute("INSERT INTO prices VALUES(?,?,?,?,?,?,?,?)",
                    (comp_name, asset, T, T + grid_i * comp.time_increment, None if np.isnan(p) else float(p),
                     "binance" if asset in PDP.BINANCE_ASSET_MAP else "hyperliquid",
                     PDP.BINANCE_ASSET_MAP.get(asset) or PDP.HYPERLIQUID_ASSET_MAP.get(asset), now_iso))
    if ps is None:
        mark(con, comp_name, asset, T, "all_invalid", scored_time, n_acc, med, voided, "every row -1; skipped as Synth does")
        write_counted(pdir, rows)
        return "all_invalid"
    for (ident, mid, counted, fmt), r, s, c in zip(rows, results, ps, capped):
        con.execute("INSERT INTO prompt_scores VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (comp_name, asset, T, scored_time, mid, ident["uid"], ident["hotkey"], ident.get("source"),
                     float(r[1]), json.dumps(r[2], default=float), float(s), float(p95), float(low), int(bool(c)),
                     fmt, voided, counted["_stem"] if counted else None, snap.get("block")))
    mark(con, comp_name, asset, T, "voided" if voided else "scored", scored_time, n_acc, med, voided, None)
    write_counted(pdir, rows)
    return "voided" if voided else "scored"


def write_counted(pdir, rows):
    C.atomic_write(pdir / "_counted.json", orjson.dumps(
        {ident["hotkey"]: counted["_stem"] for ident, _, counted, fmt in rows if counted and fmt == "CORRECT"}))


def mark(con, comp, asset, T, status, scored_time, n_acc, med, voided, note):
    con.execute("INSERT OR REPLACE INTO prompts VALUES(?,?,?,?,?,?,?,?,?,?)",
                (comp, asset, T, status, scored_time, n_acc, med, voided, note, utcnow().isoformat()))
    con.commit()


def recompute_rewards(con):
    now = utcnow()
    now_s = int(now.timestamp())
    test = C.load_json(C.TEST_ALLOWLIST_FILE, {}) if C.TEST_MODE else {}
    current = dict(C.load_json(C.REGISTERED_FILE, {}).get("hotkeys", {}))
    current.update({h: v for h, v in test.items() if v.get("role") != "loadtest"})
    mid_uid = {}
    for mid, uid, ck, hk in con.execute("SELECT miner_id, uid, coldkey, hotkey FROM miners"):
        cur = current.get(hk)
        mid_uid[mid] = uid if cur and cur["uid"] == uid and cur["coldkey"] == ck else None
    resolver = UidResolver(mid_uid)
    per_comp = {}
    for comp_name, cfg in COMPETITIONS:
        lo = now_s - cfg.window_days * 86400
        q = ("SELECT miner_id, prompt_score_v3, scored_time, asset, percentile95, lowest_score FROM prompt_scores "
             f"WHERE competition=? AND voided=0 AND scored_time>? AND scored_time<=? AND start_time>? "
             f"AND asset IN ({','.join('?' * len(cfg.asset_list))})")
        df = pd.read_sql_query(q, con, params=[comp_name, lo, now_s, lo - cfg.time_length, *cfg.asset_list])
        r = competition_rewards(df, now, cfg, resolver)
        if r:
            per_comp[cfg.label] = r
    combined = combine_moving_averages(per_comp) if per_comp else []
    total = sum(r["reward_weight"] for r in combined) or 1.0
    hk_by_mid = {m: h for m, h in con.execute("SELECT miner_id, hotkey FROM miners")}
    out = {"at": now.isoformat(), "owner_burn": 0.0, "competitions": {}, "combined": []}
    for label, rs in per_comp.items():
        out["competitions"][label] = [{**r, "hotkey": hk_by_mid.get(r["miner_id"])} for r in rs]
        for r in rs:
            con.execute("INSERT INTO rewards VALUES(?,?,?,?,?,?,?)", (now.isoformat(), label, r["miner_id"],
                        r["miner_uid"], hk_by_mid.get(r["miner_id"]), r["smoothed_score"], r["reward_weight"]))
    for r in combined:
        out["combined"].append({"miner_id": r["miner_id"], "uid": r["miner_uid"], "hotkey": hk_by_mid.get(r["miner_id"]),
                                "weight": r["reward_weight"] / total})
    con.commit()
    C.atomic_write(C.STATE / "rewards_latest.json", orjson.dumps(out, option=orjson.OPT_SERIALIZE_NUMPY))
    print(f"{now.isoformat()} rewards recomputed: comps={list(per_comp)} miners={len(combined)}", flush=True)


def main():
    con = connect()
    print("scorer started", flush=True)
    while True:
        try:
            now = time.time()
            done = {(c, a, t) for c, a, t in con.execute(
                "SELECT competition, asset, start_time FROM prompts WHERE status!='pending'")}
            loadtest = {h for h, v in C.load_json(C.TEST_ALLOWLIST_FILE, {}).items() if v.get("role") == "loadtest"}
            n_new = 0
            for comp_name, comp in C.COMPS.items():
                base = C.SPOOL / comp_name
                if not base.exists():
                    continue
                for tdir in sorted(base.iterdir(), key=lambda p: int(p.name)):
                    T = int(tdir.name)
                    if T + comp.time_length + C.SCORING_GATE_S > now:
                        break
                    for adir in sorted(tdir.iterdir()):
                        if (comp_name, adir.name, T) in done:
                            continue
                        t0 = time.time()
                        st = score_prompt(con, comp_name, adir.name, T, adir, loadtest)
                        if st != "pending":
                            n_new += 1
                            print(f"{utcnow().isoformat()} {comp_name} {adir.name} "
                                  f"{datetime.fromtimestamp(T, timezone.utc):%Y-%m-%dT%H:%M}Z -> {st} "
                                  f"({time.time()-t0:.2f}s)", flush=True)
            if n_new:
                recompute_rewards(con)
        except Exception:
            traceback.print_exc()
        time.sleep(10)


if __name__ == "__main__":
    main()
