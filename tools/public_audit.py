"""Read-only public archive: the weight vector applied on chain and the BX pay leaderboard. UTC.

Does not modify the setter, scorer, validator, ingest or submit service, or any setter file.
Reads last_good.json, the chain, and the already-public credit tables.

  python tools/public_audit.py applied-weights    # append the current vectors to applied_weights/applied_weights.parquet
  python tools/public_audit.py bx-leaderboard     # write latest/bx_leaderboard.json
  python tools/public_audit.py backfill-chain     # one-off: add past vectors read from an archive node (--days, --step)
  python tools/public_audit.py run                # systemd entrypoint: applied-weights, then bx-leaderboard

Environment (the service unit sets these): SN50_BUCKET, SN50_BUCKET_REGION, SN50_WWW, SN50_LAST_GOOD,
SN50_BUCKET_URL, optionally SN50_VALIDATOR_UID (default 1) and SN50_ARCHIVE_URL. AWS credentials come from the same
publisher env file as the credit tables, never from this file.
"""
from __future__ import annotations

import argparse, datetime as dt, hashlib, io, json, os, sys, time, urllib.request
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from sn50 import config as C
from sn50.bx_data import POT_ASSETS, POT_COMP
from sn50 import bx, bx_data
from sn50 import bx_density as D

LAST_GOOD = Path(os.environ["SN50_LAST_GOOD"]) if os.environ.get("SN50_LAST_GOOD") else None
SCHEMA_W = "synth-applied-weights-1"
SCHEMA_LB = "synth-bx-leaderboard-1"


def utc(t=None):
    return dt.datetime.fromtimestamp(time.time() if t is None else t, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _s3():
    if not C.BUCKET:
        return None
    import boto3
    return boto3.client("s3", region_name=C.BUCKET_REGION)


def put_s3(s3, key, data, ctype, cache="public, max-age=60"):
    if s3 is None:
        return
    s3.put_object(Bucket=C.BUCKET, Key=C.BUCKET_PREFIX + key, Body=data, ContentType=ctype, CacheControl=cache)


def write_www(rel, data):
    p = C.WWW / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, p)


def parquet_bytes(rows):
    if not rows:
        return None
    buf = io.BytesIO()
    pq.write_table(pa.Table.from_pylist(rows), buf)
    return buf.getvalue()


def load_last_good():
    if LAST_GOOD is None or not LAST_GOOD.is_file():
        return None
    d = json.loads(LAST_GOOD.read_text())
    w = d.get("weights") or {}
    # keys may be str uids
    vec = {int(k): float(v) for k, v in w.items()}
    epoch_id = d.get("epoch_id") or ""
    block = None
    if ":" in str(epoch_id):
        parts = str(epoch_id).split(":")
        for p in parts:
            if p.isdigit():
                block = int(p); break
    return dict(at_utc=d.get("at_utc") or utc(), bx_mode=d.get("bx_mode"), epoch_id=epoch_id,
                source="last_good", chain_block=block, weights=vec)


VALIDATOR_UID = int(os.environ.get("SN50_VALIDATOR_UID", "1"))
ARCHIVE_URL = os.environ.get("SN50_ARCHIVE_URL", "wss://archive.chain.opentensor.ai:443")


def _chain_vec(sub, block_hash=None):
    """The validator's weight row exactly as stored on chain (u16 values normalised to sum 1)."""
    kw = {"block_hash": block_hash} if block_hash else {}
    v = sub.query("SubtensorModule", "Weights", [50, VALIDATOR_UID], **kw).value
    tot = sum(int(w) for _, w in (v or []))
    if tot <= 0:
        return None
    return {int(u): int(w) / tot for u, w in v if int(w) > 0}


def _block_utc(sub, block_hash):
    for _ in range(4):
        ms = int(sub.query("Timestamp", "Now", block_hash=block_hash).value)
        if ms > 0:
            return dt.datetime.fromtimestamp(ms / 1000, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        time.sleep(1)
    raise RuntimeError("block timestamp unreadable")


def load_chain_weights():
    """The validator's weight row on chain right now. None on any failure. Read-only."""
    try:
        import bittensor as bt
        st = bt.Subtensor(network="finney")
        head = int(st.get_current_block())
        vec = _chain_vec(st.substrate)
    except Exception as e:
        print(f"{utc()} chain weights read failed: {type(e).__name__}: {str(e)[:120]}", flush=True)
        return None
    if not vec:
        return None
    return dict(at_utc=utc(), bx_mode=None, epoch_id=None, source="chain_weights",
                chain_block=head, weights=vec)


def chain_backfill(from_block, to_block, step=60):
    """Walk the archive node between two blocks and return one record per change of the validator's row.
    Every sampled pair of blocks whose rows differ is bisected, so each change is located to the block
    (a vector that appears and disappears between two samples is not seen). Read-only."""
    import bittensor as bt
    sub = bt.Subtensor(network=ARCHIVE_URL).substrate
    cache = {}

    def at(b):
        if b not in cache:
            for attempt in range(3):
                try:
                    bh = sub.get_block_hash(b)
                    cache[b] = (bh, _chain_vec(sub, bh))
                    break
                except Exception as e:
                    if attempt == 2:
                        raise
                    time.sleep(2)
        return cache[b]

    def sha_at(b):
        v = at(b)[1]
        return vector_sha(v) if v else None

    found = {}

    def walk(lo, hi, slo, shi):
        if slo == shi:
            return
        if hi - lo <= 1:
            if shi:
                found[hi] = at(hi)
            return
        mid = (lo + hi) // 2
        smid = sha_at(mid)
        walk(lo, mid, slo, smid)
        walk(mid, hi, smid, shi)

    b, prev_b, prev_sha = from_block, None, None
    while b <= to_block:
        try:
            cur = sha_at(b)
        except Exception as e:
            print(f"{utc()} backfill: block {b} unreadable ({type(e).__name__}); skipping", flush=True)
            b += step
            continue
        if prev_b is None:
            if cur:
                found[b] = at(b)
        else:
            walk(prev_b, b, prev_sha, cur)
        prev_b, prev_sha = b, cur
        if ((b - from_block) // step) % 100 == 0:
            print(f"{utc()} backfill: at block {b}, {len(found)} changes", flush=True)
        b += step
        cache.pop(b - 2 * step, None)
    out = []
    for blk in sorted(found):
        bh, vec = found[blk]
        out.append(dict(at_utc=_block_utc(sub, bh), bx_mode=None, epoch_id=None, source="chain_weights",
                        chain_block=blk, weights=vec))
    return out


def vector_sha(vec):
    payload = json.dumps({str(k): vec[k] for k in sorted(vec)}, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def row_from(rec):
    vec = rec["weights"]
    return dict(schema=SCHEMA_W, at_utc=rec["at_utc"], chain_block=rec.get("chain_block"),
                epoch_id=rec.get("epoch_id"), source=rec["source"], n_uids=len(vec),
                vector_sha256=vector_sha(vec),
                weights_json=json.dumps({str(k): vec[k] for k in sorted(vec)}, separators=(",", ":")))


def load_existing_parquet(s3, key, local):
    p = C.WWW / local
    if p.is_file():
        try:
            return pq.read_table(p).to_pydict()
        except Exception:
            pass
    if s3 is not None and C.BUCKET:
        try:
            obj = s3.get_object(Bucket=C.BUCKET, Key=C.BUCKET_PREFIX + key, RequestPayer="requester")
            return pq.read_table(io.BytesIO(obj["Body"].read())).to_pydict()
        except Exception:
            return None
    return None


def applied_rows_existing(s3):
    d = load_existing_parquet(s3, "applied_weights/applied_weights.parquet", "data/applied_weights.parquet")
    if not d:
        return []
    n = len(d["at_utc"])
    return [{k: d[k][i] for k in d} for i in range(n)]


def already_have(rows, rec):
    sha = vector_sha(rec["weights"])
    src = rec["source"]
    same = [r for r in rows if r.get("source") == src]
    if src == "chain_weights":
        # one row per change of the on-chain vector: compare with the newest row at or before this block
        blk = rec.get("chain_block") or 0
        before = [r for r in same if (r.get("chain_block") or 0) <= blk]
        if before:
            newest = max(before, key=lambda r: r.get("chain_block") or 0)
            return newest.get("vector_sha256") == sha
        return False
    block = rec.get("chain_block")
    return any(r.get("vector_sha256") == sha and r.get("chain_block") == block for r in same)


def cmd_applied_weights(upload=True, extra=()):
    s3 = _s3() if upload else None
    rows = applied_rows_existing(s3)
    added = []
    for rec in sorted(list(extra), key=lambda r: r["chain_block"]) + [load_last_good(), load_chain_weights()]:
        if not rec or not rec.get("weights"):
            continue
        if already_have(rows, rec):
            continue
        row = row_from(rec)
        rows.append(row)
        added.append(row)
    if not rows:
        print(f"{utc()} applied-weights: nothing to write (no last_good, no chain)", flush=True)
        return 0
    # stable order
    rows.sort(key=lambda r: (str(r.get("at_utc") or ""), str(r.get("source") or "")))
    payload = parquet_bytes(rows)
    latest = dict(schema=SCHEMA_W, generated_utc=utc(), n=len(rows),
                  latest={k: rows[-1][k] for k in rows[-1] if k != "weights_json"},
                  note="Append-only archive of the weight vector applied on chain, read from last_good.json "
                       "(source=last_good, the setter's last accepted vector) and from the chain (source=chain_weights, the "
                       "validator's weight row as stored on chain, one row per change; chain_block is the block "
                       "where the change was located). Rows before this job started were backfilled from an "
                       "archive node. Read-only: the setter is never modified.")
    # include the latest vector in the json for convenience
    latest["latest"]["weights"] = json.loads(rows[-1]["weights_json"])
    data = json.dumps(latest, separators=(",", ":")).encode()
    write_www("data/applied_weights.parquet", payload)
    write_www("latest/applied_weights.json", data)
    put_s3(s3, "applied_weights/applied_weights.parquet", payload, "application/vnd.apache.parquet")
    put_s3(s3, "latest/applied_weights.json", data, "application/json", "public, max-age=30")
    print(f"{utc()} applied-weights: {len(rows)} rows, added {len(added)}", flush=True)
    return len(added)


def _s3_get_bytes(key, s3=None):
    """Signed requester-pays read of one small bucket object."""
    if s3 is None:
        import boto3
        s3 = boto3.client("s3", region_name=C.BUCKET_REGION)
    obj = s3.get_object(Bucket=C.BUCKET, Key=C.BUCKET_PREFIX + key, RequestPayer="requester")
    body = obj["Body"]
    try:
        return body.read()
    finally:
        body.close()


def _uid_map_from_table(t):
    out = {}
    n = len(t["uid"])
    for i in range(n):
        uid = int(t["uid"][i])
        # one row per (uid, pot); final_weight is the same on each
        if uid in out:
            continue
        out[uid] = dict(uid=uid, hotkey=t.get("hotkey", [None] * n)[i],
                        bx_weight=float(t["final_weight"][i] or 0),
                        credit_trailing=float(t["credit_trailing"][i] or 0),
                        debt=float(t["debt"][i] or 0),
                        ramp=float(t["ramp"][i] or 0),
                        at_utc=t.get("at_utc", [None] * n)[i],
                        chain_block=t.get("chain_block", [None] * n)[i])
    return out, t.get("at_utc", [None])[0], t.get("chain_block", [None])[0]


def _uid_map_from_current(path_or_url, s3=None):
    if str(path_or_url).startswith("http"):
        if C.BUCKET:
            raw = _s3_get_bytes("bx_pot_credit/current.parquet", s3)
        else:
            raw = urllib.request.urlopen(path_or_url, timeout=60).read()
        t = pq.read_table(io.BytesIO(raw)).to_pydict()
    else:
        t = pq.read_table(path_or_url).to_pydict()
    return _uid_map_from_table(t)


def _uid_map_from_local_credit(path):
    """Read the public JSON the credit publisher writes alongside current.parquet."""
    doc = json.loads(Path(path).read_text())
    rows = doc["rows"]
    if not isinstance(rows, list) or not rows:
        raise ValueError("local credit file has no rows")
    generated = dt.datetime.fromisoformat(doc["generated_utc"].replace("Z", "+00:00"))
    age = time.time() - generated.timestamp()
    if age > 3600:
        raise ValueError(f"local credit file is stale ({int(age)} s old)")
    fields = ("uid", "hotkey", "final_weight", "credit_trailing", "debt", "ramp", "at_utc", "chain_block")
    t = {k: [r.get(k) for r in rows] for k in fields}
    for k in ("uid", "final_weight", "credit_trailing", "debt", "ramp"):
        if any(k not in r for r in rows):
            raise ValueError(f"local credit file is missing {k}")
    return _uid_map_from_table(t)


def cmd_bx_leaderboard(upload=True):
    s3 = _s3() if upload else None
    # Prefer the local copy written by the credit publisher; fall back to a signed bucket read.
    local = C.WWW / "latest" / "bx_pot_credit.json"
    src = C.WWW / "data" / "current.parquet"
    url = os.environ.get("SN50_BUCKET_URL") or (
        f"https://{C.BUCKET}.s3.{C.BUCKET_REGION}.amazonaws.com/{C.BUCKET_PREFIX}" if C.BUCKET else "")
    result = None
    if local.is_file():
        try:
            result = _uid_map_from_local_credit(local)
            print(f"{utc()} bx_leaderboard: read local {local}", flush=True)
        except Exception as e:
            print(f"{utc()} local credit read failed: {type(e).__name__}: {e}", flush=True)
    if result is None and src.is_file() and time.time() - src.stat().st_mtime <= 3600:
        try:
            result = _uid_map_from_current(src)
        except Exception as e:
            print(f"{utc()} local current.parquet read failed: {type(e).__name__}: {e}", flush=True)
    if result is None:
        if not url:
            print(f"{utc()} no local credit data and no bucket URL for current.parquet", flush=True)
            return 0
        try:
            result = _uid_map_from_current(url.rstrip("/") + "/bx_pot_credit/current.parquet", s3=s3)
        except Exception as e:
            print(f"{utc()} current.parquet read failed: {type(e).__name__}: {e}", flush=True)
            return 0
    by_uid, at, block = result
    applied = load_last_good() or {}
    avec = applied.get("weights") or {}
    rows = []
    for uid in range(256):
        r = by_uid.get(uid) or dict(uid=uid, hotkey=None, bx_weight=0.0, credit_trailing=0.0, debt=0.0, ramp=0.0)
        r = dict(r)
        r["applied_weight"] = float(avec.get(uid, 0.0)) if avec else None
        rows.append(r)
    rows.sort(key=lambda x: -x["bx_weight"])
    doc = dict(schema=SCHEMA_LB, generated_utc=utc(), data_as_of_utc=at, chain_block=block,
               applied_at_utc=applied.get("at_utc"), applied_epoch_id=applied.get("epoch_id"),
               applied_chain_block=applied.get("chain_block"),
               n=len(rows), earners=sum(1 for r in rows if r["bx_weight"] > 0),
               note="BX pay vector (final_weight) and the trailing credit / debt / ramp of the current epoch. "
                    "applied_weight is the vector last accepted by the setter when available. "
                    "This file is additive. latest/leaderboard.json is the dry-run CRPS reference board: its weight column is not what is set on chain.",
               rows=rows)
    data = json.dumps(doc, separators=(",", ":"), allow_nan=False).encode()
    write_www("latest/bx_leaderboard.json", data)
    put_s3(s3, "latest/bx_leaderboard.json", data, "application/json", "public, max-age=30")
    print(f"{utc()} bx_leaderboard: {doc['earners']} earners of {doc['n']}, chain_block={block}", flush=True)
    return doc["earners"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["applied-weights", "backfill-chain", "bx-leaderboard", "run"])
    ap.add_argument("--no-upload", action="store_true")
    ap.add_argument("--days", type=float, default=10.0, help="backfill-chain: how far back to look")
    ap.add_argument("--step", type=int, default=60, help="backfill-chain: sampling stride in blocks")
    a = ap.parse_args()
    upload = not a.no_upload
    if a.cmd == "backfill-chain":
        import bittensor as bt
        head = int(bt.Subtensor(network="finney").get_current_block())
        recs = chain_backfill(head - int(a.days * 7200), head, a.step)
        print(f"{utc()} backfill-chain: {len(recs)} vector changes found", flush=True)
        cmd_applied_weights(upload=upload, extra=recs)
        return
    if a.cmd in ("applied-weights", "run"):
        cmd_applied_weights(upload=upload)
    if a.cmd in ("bx-leaderboard", "run"):
        cmd_bx_leaderboard(upload=upload)


if __name__ == "__main__":
    main()
