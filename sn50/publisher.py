"""Publisher: latest/*.json every minute (local web root + bucket), hourly Parquet
partitions + signed manifest. Raw submissions are published only after their prompts
are >= 24h old and already in the BX house model: start-time hour H is published at H+25h05m for both
competitions (config.SUB_PUBLISH_DELAY_S). Prunes the spool after publishing.
"""
import hashlib
import io
import json
import os
import shutil
import subprocess
import time
import traceback
from collections import Counter, deque
from datetime import datetime, timedelta, timezone
from pathlib import Path

import boto3
import orjson
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import zstandard
from bittensor_wallet import Keypair

from sn50 import bx_binned_export
from sn50 import config as C
from sn50.db import connect

S3 = boto3.client("s3", region_name=C.BUCKET_REGION) if C.BUCKET else None
PUB_KP = Keypair.create_from_mnemonic((C.KEYS_DIR / "publisher.mnemonic").read_text().strip())
RECEIPT_KP = Keypair.create_from_mnemonic((C.KEYS_DIR / "receipt.mnemonic").read_text().strip())
DZ = zstandard.ZstdDecompressor()
CODE_DIR = Path(__file__).resolve().parent
PUBLISHED = C.STATE / "published.json"
SUB_DELAY = {c: timedelta(seconds=C.SUB_PUBLISH_DELAY_S) for c in ("1h", "24h")}
EMBARGO = C.STATE / "embargo"   # private copies of bucket objects pulled back before maturity: <comp>/<YYYY-mm-ddTHH>/<key>
NGINX_LOG = Path("/var/log/nginx/sn50_submit.log")


def code_hash():
    h = hashlib.sha256()
    for f in sorted(CODE_DIR.rglob("*.py")):
        h.update(f.read_bytes())
    return h.hexdigest()


def put(key, data: bytes, ctype, cache):
    if S3:
        S3.put_object(Bucket=C.BUCKET, Key=C.BUCKET_PREFIX + key, Body=data, ContentType=ctype, CacheControl=cache)


def put_latest(name, obj):
    data = orjson.dumps(obj, option=orjson.OPT_SERIALIZE_NUMPY | orjson.OPT_NON_STR_KEYS)
    C.atomic_write(C.WWW / "latest" / name, data)
    put(f"latest/{name}", data, "application/json", "public, max-age=30")


def parquet_bytes(df: pd.DataFrame) -> bytes:
    buf = io.BytesIO()
    pq.write_table(pa.Table.from_pandas(df, preserve_index=False), buf, compression="zstd")
    return buf.getvalue()


def nginx_status_counts(window_s=300):
    c = Counter()
    cutoff = time.time() - window_s
    try:   # the log is root/adm-owned after logrotate; status.json must not depend on it
        with open(NGINX_LOG, "rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - 8_000_000))
            lines = deque(f.read().splitlines(), maxlen=50000)
    except OSError:
        return {}
    for line in lines:
        try:
            d = json.loads(line)
            if float(d["t"]) >= cutoff:
                c[d["status"]] += 1
        except Exception:
            pass
    return dict(c)


def latest(con):
    now = datetime.now(timezone.utc)
    reg = C.load_json(C.REGISTERED_FILE, {})
    test = C.load_json(C.TEST_ALLOWLIST_FILE, {}) if C.TEST_MODE else {}
    rewards = C.load_json(C.STATE / "rewards_latest.json", {})
    weights = C.load_json(C.STATE / "weights_latest.json", {})
    # push coverage over the last 60 1h prompts
    cov = Counter()
    base = C.SPOOL / "1h"
    tnow = int(now.timestamp()) // 60 * 60
    for T in range(tnow - 3600 + 60, tnow + 61, 60):
        for adir in (base / str(T)).glob("*"):
            for hk in {p.name.split("_")[1] for p in adir.glob("*.meta.json")}:
                cov[hk] += 1
    per_comp = {}
    for label, rows in rewards.get("competitions", {}).items():
        for r in rows:
            per_comp.setdefault(r["hotkey"], {})[label] = r["smoothed_score"]
    lb = []
    for r in rewards.get("combined", []):
        hk = r["hotkey"]
        lb.append({"uid": r["uid"], "hotkey": hk, "weight": r["weight"],
                   "test_identity": hk in test, "label": test.get(hk, {}).get("label"),
                   "smoothed": per_comp.get(hk, {}), "push_coverage_1h_60min": cov.get(hk, 0) / 300})
    lb.sort(key=lambda x: -x["weight"])
    put_latest("leaderboard.json", {"at": now.isoformat(), "owner_burn": 0.0, "rewards_at": rewards.get("at"),
                                    "n": len(lb), "rows": lb,
                                    "dry_run_weights": True, "weight_kind": "dry_run_crps_reference",
                                    "bx_pay_vector": "latest/bx_leaderboard.json",
                                    "note": "rows[].weight is the dry-run CRPS reference weight and is NOT what is set "
                                            "on chain. The BX pay vector is in latest/bx_leaderboard.json and the "
                                            "applied vector history is in applied_weights/applied_weights.parquet."})
    pr = pd.read_sql_query("SELECT * FROM prompts ORDER BY updated_at DESC LIMIT 100", con)
    put_latest("prompts_recent.json", {"at": now.isoformat(), "rows": pr.to_dict("records")})
    du = shutil.disk_usage(C.SPOOL)
    head = C.load_json(C.CHAIN_HEAD_FILE, {})
    put_latest("status.json", {
        "at": now.isoformat(), "test_mode": C.TEST_MODE, "dry_run_weights": True,
        "validator_hotkey": C.VALIDATOR_SS58_FILE.read_text().strip(),
        "metagraph": {"block": reg.get("block"), "fetched_at": reg.get("fetched_at"), "n": reg.get("n"),
                      "test_identities": len(test)},
        "chain_head": head, "submit_status_last_5min": nginx_status_counts(),
        "accepted_hotkeys_by_prompt_last_10min": {
            f"{c}/{T}": {a.name: len({p.name.split('_')[1] for p in a.glob('*.meta.json')})
                         for a in (C.SPOOL / c / str(T)).glob("*")}
            for c in ("1h",) for T in range(tnow - 540, tnow + 61, 60) if (C.SPOOL / c / str(T)).exists()},
        "spool_disk_used_pct": round(100 * du.used / du.total, 1),
        "weights_latest": {k: weights.get(k) for k in ("at", "block", "epoch", "dry_run", "note")},
        "bucket": f"https://{C.BUCKET}.s3.{C.BUCKET_REGION}.amazonaws.com/{C.BUCKET_PREFIX}" if C.BUCKET else None,
    })


def hour_span(h: datetime):
    return int(h.timestamp()), int((h + timedelta(hours=1)).timestamp())


def publish_hour_tables(con, h: datetime, files: list):
    a, b = hour_span(h)
    ha, hb = h.isoformat(), (h + timedelta(hours=1)).isoformat()
    part = f"date={h:%Y-%m-%d}/hour={h:%H}"
    tables = {
        f"prices/{part}/prices.parquet": pd.read_sql_query(
            "SELECT * FROM prices WHERE fetched_at>=? AND fetched_at<?", con, params=[ha, hb]),
        f"scores/{part}/prompt_scores.parquet": pd.read_sql_query(
            "SELECT * FROM prompt_scores WHERE scored_time>=? AND scored_time<?", con, params=[a, b]),
        f"scores/{part}/voided.parquet": pd.read_sql_query(
            "SELECT * FROM prompts WHERE status='voided' AND scored_time>=? AND scored_time<?", con, params=[a, b]),
        f"scores/{part}/prompts.parquet": pd.read_sql_query(
            "SELECT * FROM prompts WHERE scored_time>=? AND scored_time<?", con, params=[a, b]),
        f"rewards/{part}/rewards.parquet": pd.read_sql_query(
            "SELECT * FROM rewards WHERE pass_time>=? AND pass_time<?", con, params=[ha, hb]),
        f"weights/date={h:%Y-%m-%d}/weights.parquet": pd.read_sql_query(
            "SELECT * FROM weights WHERE substr(at,1,10)=?", con, params=[f"{h:%Y-%m-%d}"]),
    }
    mrows = []
    for f in sorted((C.METAGRAPH_DIR / f"{h:%Y-%m-%d}").glob(f"{h:%H}*.json")):
        s = C.load_json(f, {})
        mrows += [{"snapshot": f"{h:%Y-%m-%d}T{f.stem[:2]}:{f.stem[2:]}Z", "block": s.get("block"),
                   "uid": v["uid"], "hotkey": k, "coldkey": v["coldkey"]} for k, v in s.get("hotkeys", {}).items()]
    tables[f"metagraph/{part}/metagraph.parquet"] = pd.DataFrame(mrows)
    for key, df in tables.items():
        data = parquet_bytes(df)
        put(key, data, "application/vnd.apache.parquet", "public, max-age=300")
        files.append({"path": C.BUCKET_PREFIX + key, "sha256": hashlib.sha256(data).hexdigest(), "rows": len(df)})


def publish_submissions(comp, h: datetime, files: list):
    a, b = hour_span(h)
    base = C.SPOOL / comp
    by_asset = {}
    tdirs = [d for d in base.glob("*") if d.name.isdigit() and a <= int(d.name) < b] if base.exists() else []
    for tdir in tdirs:
        for adir in tdir.glob("*"):
            counted = C.load_json(adir / "_counted.json", {})
            for mf in adir.glob("*.meta.json"):
                m = orjson.loads(mf.read_bytes())
                stem = mf.name[: -len(".meta.json")]
                body = DZ.decompress((adir / f"{stem}.body.zst").read_bytes())
                m.pop("ip_hash", None)
                m.update({"start_time": datetime.fromtimestamp(m["start_time"], timezone.utc).isoformat(),
                          "body": body, "counted": counted.get(m["hotkey"]) == stem})
                by_asset.setdefault(adir.name, []).append(m)
    for asset, rows in by_asset.items():
        df = pd.DataFrame(rows)
        key = f"submissions/competition={comp}/date={h:%Y-%m-%d}/hour={h:%H}/asset={asset}/part-00000.parquet"
        data = parquet_bytes(df)
        put(key, data, "application/vnd.apache.parquet", "public, max-age=86400, immutable")
        files.append({"path": C.BUCKET_PREFIX + key, "sha256": hashlib.sha256(data).hexdigest(), "rows": len(df)})
    return tdirs


def write_manifest(h: datetime, files: list, kind: str):
    man = {"hour": h.isoformat(), "kind": kind, "published_at": datetime.now(timezone.utc).isoformat(),
           "files": files, "scorer_code_sha256": code_hash(), "synth_reference_commit": "8e91962",
           "test_mode": C.TEST_MODE, "publisher_pubkey": PUB_KP.ss58_address}
    body = orjson.dumps(man, option=orjson.OPT_SORT_KEYS)
    man_signed = {"manifest": man, "sha256": hashlib.sha256(body).hexdigest(),
                  "signature": "0x" + PUB_KP.sign(body).hex(),
                  "signature_note": "sr25519 by publisher_pubkey over orjson(manifest, sort_keys) bytes"}
    put(f"manifests/date={h:%Y-%m-%d}/hour={h:%H}/manifest-{kind}.json", orjson.dumps(man_signed, option=orjson.OPT_INDENT_2),
        "application/json", "public, max-age=300")


def release_embargo(comp, h: datetime, files: list):
    """Re-release objects pulled back from the bucket before maturity, byte-identical (signed manifest included)."""
    edir = EMBARGO / comp / f"{h:%Y-%m-%dT%H}"
    if not edir.exists():
        return False
    for f in sorted(p for p in edir.rglob("*") if p.is_file()):
        key = f.relative_to(edir).as_posix()
        js = key.endswith(".json")
        put(key, f.read_bytes(), "application/json" if js else "application/vnd.apache.parquet",
            "public, max-age=300" if js else "public, max-age=86400, immutable")
        files.append({"path": C.BUCKET_PREFIX + key, "rows": 0})
    edir.rename(edir.with_name(edir.name + ".released"))
    return True


def hourly(con, state):
    now = datetime.now(timezone.utc)
    cur_h = now.replace(minute=0, second=0, microsecond=0)
    # derived tables for the previous hour(s), once :05 has passed
    for back in range(1, 4):
        h = cur_h - timedelta(hours=back)
        key = f"tables:{h:%Y-%m-%dT%H}"
        if now >= h + timedelta(hours=1, minutes=5) and key not in state and h >= datetime.fromisoformat(state["since"]):
            files = []
            publish_hour_tables(con, h, files)
            write_manifest(h, files, "tables")
            state[key] = now.isoformat()
            print(f"{now.isoformat()} published {key} ({len(files)} files)", flush=True)
    for comp, delay in SUB_DELAY.items():
        for back in range(0, 30):
            h = cur_h - timedelta(hours=back)
            key = f"subs:{comp}:{h:%Y-%m-%dT%H}"
            if now < h + delay or key in state or h < datetime.fromisoformat(state["since"]) - timedelta(hours=1):
                continue
            files = []
            if release_embargo(comp, h, files):   # spool for this hour was pruned at the old 2h05m publication
                tdirs = []
            else:
                tdirs = publish_submissions(comp, h, files)
                write_manifest(h, files, f"submissions-{comp}")
            state[key] = now.isoformat()
            print(f"{now.isoformat()} published {key} ({len(files)} files, {sum(f['rows'] for f in files)} rows)", flush=True)
            for d in tdirs:  # prune spool once published (scorer has marked _counted)
                shutil.rmtree(d, ignore_errors=True)
    try:   # daily binned forecast counts (bx_pot_credit/binned/): a day's file only once all its submissions hours are public
        bx_binned_export.publish_pending(state, now, put, write_manifest,
                                         base_url=f"https://{C.BUCKET}.s3.{C.BUCKET_REGION}.amazonaws.com/{C.BUCKET_PREFIX}")
    except Exception:
        traceback.print_exc()
    C.atomic_write(PUBLISHED, orjson.dumps(state))


def main():
    con = connect()
    state = C.load_json(PUBLISHED, None) or {"since": datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0).isoformat()}
    put("keys/receipt_pubkey.txt", RECEIPT_KP.ss58_address.encode(), "text/plain", "public, max-age=300")
    put("keys/publisher_pubkey.txt", PUB_KP.ss58_address.encode(), "text/plain", "public, max-age=300")
    for f in ("llm.txt",):
        p = C.WWW / f
        if p.exists():
            put(f, p.read_bytes(), "text/plain; charset=utf-8", "public, max-age=300")
    print("publisher started", flush=True)
    while True:
        t0 = time.time()
        try:
            latest(con)
        except Exception:
            traceback.print_exc()
        try:
            hourly(con, state)
        except Exception:
            traceback.print_exc()
        time.sleep(max(5, 60 - (time.time() - t0)))


if __name__ == "__main__":
    main()
