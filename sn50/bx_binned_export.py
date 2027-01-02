"""Public daily binned forecast counts (miner request, #50 synth 2026-12-10).

One Parquet file per competition and UTC day of round start:
    bx_pot_credit/binned/competition=<1h|24h>/date=<YYYY-MM-DD>/counts.parquet
One row per counted forecast of an extracted stride round (the scorer's `ens` rows, src='spool'): the (4 horizons x 32 bins)
uint16 bin counts of the standardised log returns of the key's 1000 paths, binned by sn50.bx_density.counts_from_paths with the
round's sigma_1h (rmeta). The same counts and sigma the BX scorer reads; no other forecast data.

Publication rule: a round is in a file only if its raw submissions partition
    submissions/competition=<c>/date=<d>/hour=<hh>/asset=<a>/part-00000.parquet
is already public (its hour is past SUB_PUBLISH_DELAY_S, checked against the public bucket). A day's file is written once all 24 of
its hours are past that delay, so nothing is released before the raw forecasts it is made from.

Read-only on bx.sqlite. Pure functions + one entry point (publish_pending) that the publisher calls.
"""
from __future__ import annotations

import hashlib
import io
import json
import sqlite3
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from sn50 import bx_density as D
from sn50 import config as C

SCHEMA = "bx_pot_credit_binned/v1"
PREFIX = "bx_pot_credit/binned"
COMPS = ("1h", "24h")
FIRST_DAY = date(2026, 11, 23)          # first day with published submissions
BX_DB = Path(C.ROOT) / "bx" / "data" / "bx.sqlite"
ZSTD_LEVEL = 9
ROW_GROUP = 131072
RETRY_S = 3600                          # a day that skipped rounds (partition not public) is retried hourly ...
RETRY_DAYS = 4                          # ... for this many days after it ended

KEY_COLS = ("competition", "asset", "start_time", "start_utc", "uid", "hotkey", "n", "sigma")


def count_cols(comp: str) -> list[str]:
    """h<minutes>_b<bin 00..31>, horizon-major: the column order of counts.reshape(4, 32)."""
    return [f"h{hm}_b{b:02d}" for hm in D.HORIZONS[comp] for b in range(D.B)]


def file_key(comp: str, day: date) -> str:
    return f"{PREFIX}/competition={comp}/date={day:%Y-%m-%d}/counts.parquet"


def utc(t: int) -> str:
    return datetime.fromtimestamp(int(t), timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def day_start(day: date) -> datetime:
    return datetime(day.year, day.month, day.day, tzinfo=timezone.utc)


def hour_public_at(h: datetime) -> datetime:
    """When the publisher releases the raw submissions of start-time hour h (same rule as publisher.hourly)."""
    return h + timedelta(seconds=C.SUB_PUBLISH_DELAY_S)


def day_complete(day: date, now: datetime) -> bool:
    """All 24 hours of the day are past the submissions delay (the last one is hour 23)."""
    return now >= hour_public_at(day_start(day) + timedelta(hours=23))


def submissions_key(comp: str, h: datetime, asset: str) -> str:
    return f"submissions/competition={comp}/date={h:%Y-%m-%d}/hour={h:%H}/asset={asset}/part-00000.parquet"


def make_public_checker(base_url: str, workers: int = 16, timeout: float = 30.0):
    """part_ok(comp, h, asset) -> bool: partition is past its publication delay and exists in the bucket.

    The bucket is requester-pays, so existence is checked with signed HEAD requests (no object download).
    """
    base = base_url if base_url.endswith("/") else base_url + "/"
    from urllib.parse import urlparse
    parsed = urlparse(base)
    own_bucket = bool(C.BUCKET) and parsed.netloc in (
        f"{C.BUCKET}.s3.{C.BUCKET_REGION}.amazonaws.com",
        f"{C.BUCKET}.s3.amazonaws.com",
    ) and parsed.path == "/" + C.BUCKET_PREFIX
    client = None
    if own_bucket:
        import boto3
        from botocore.config import Config
        client = boto3.client("s3", region_name=C.BUCKET_REGION,
                              config=Config(connect_timeout=timeout, read_timeout=timeout,
                                            max_pool_connections=max(10, workers),
                                            retries={"max_attempts": 3, "mode": "standard"}))

    def one(args):
        comp, h, asset = args
        if datetime.now(timezone.utc) < hour_public_at(h):
            return False
        if client is not None:
            from botocore.exceptions import ClientError
            try:
                client.head_object(Bucket=C.BUCKET, Key=C.BUCKET_PREFIX + submissions_key(comp, h, asset),
                                   RequestPayer="requester")
                return True
            except ClientError as e:
                code = str(e.response.get("Error", {}).get("Code", ""))
                status = e.response.get("ResponseMetadata", {}).get("HTTPStatusCode")
                if code in ("404", "NoSuchKey", "NotFound") or status == 404:
                    return False
                # Do not silently treat an access or credential failure as an unpublished partition.
                raise
        req = urllib.request.Request(base + submissions_key(comp, h, asset), method="HEAD")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.status == 200
        except urllib.error.HTTPError as e:
            if e.code in (403, 404):
                return False
            raise

    def check_many(items):
        with ThreadPoolExecutor(workers) as ex:
            return dict(zip(items, ex.map(one, items)))
    return check_many


def _ro(path: Path = BX_DB):
    return sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=30)


def fetch_day_rows(con, comp: str, day: date):
    t0 = int(day_start(day).timestamp())
    cur = con.execute(
        "SELECT e.asset, e.T, e.uid, e.hotkey, e.n, e.counts, r.sigma FROM ens e "
        "JOIN rmeta r ON r.comp = e.comp AND r.asset = e.asset AND r.T = e.T "
        "WHERE e.comp = ? AND e.T >= ? AND e.T < ? AND e.src = 'spool' AND r.sigma IS NOT NULL "
        "ORDER BY e.asset, e.T, e.uid", (comp, t0, t0 + 86400))
    return cur.fetchall()


def schema_doc() -> dict:
    inner = [round(float(x), 6) for x in D.EDGES[1:-1]]
    return {
        "schema": SCHEMA,
        "path": f"{PREFIX}/competition=<1h|24h>/date=<YYYY-MM-DD>/counts.parquet",
        "rows": "one per counted forecast (hotkey) of a stride round; sorted by asset, start_time, uid",
        "key_columns": {"competition": "1h | 24h", "asset": "string", "start_time": "int64 unix s, round start (UTC)",
                        "start_utc": "string, ISO-8601 Z", "uid": "int32", "hotkey": "string",
                        "n": "int32, paths counted (finite log returns) at the first horizon, normally 1000",
                        "sigma": "float64, sigma_1h the round was binned with (= rounds.parquet sigma)"},
        "count_columns": {"dtype": "uint16", "name": "h<horizon minutes>_b<bin, 2 digits>",
                          "order": "horizon-major: counts.reshape(n_horizons, 32) == the 4 x 32 matrix",
                          "horizons_min": D.HORIZONS},
        "binning": {"nbins": D.B, "edges_inner": inner,
                    "bin_k": "edges[k] <= z < edges[k+1] with edges = [-inf] + edges_inner + [+inf] "
                             "(bin 0 = z < -6, bin 31 = z >= 6); np.searchsorted(EDGES, z, side='right') - 1, clipped",
                    "z": "log(P[:, h_min / step] / P[:, 0]) / (sigma_1h * sqrt(h_min / 60)); step 1 min (1h), 5 min (24h); "
                         "paths = simulation_output[2:] of the submission body",
                    "reproduce": "sn50.bx_density.counts_from_paths(paths, sigma, competition)"},
        "inclusion": "rounds of the scorer's stride (1h: start minute % 15 == 0; 24h: one round per asset per hour at minute 0-4) whose "
                     "counted forecast was extracted; rounds whose raw submissions partition is not public are never included",
    }


def day_table(con, comp: str, day: date, part_ok_many) -> tuple[pa.Table | None, dict]:
    """The public counts of (comp, day). part_ok_many(items) -> {(comp, hour_dt, asset): bool}; a round is kept only if its
    raw partition is public. Returns (table or None when empty, info)."""
    rows = fetch_day_rows(con, comp, day)
    parts = sorted({(comp, datetime.fromtimestamp(r[1] - r[1] % 3600, timezone.utc), r[0]) for r in rows},
                   key=lambda x: (x[2], x[1]))
    ok = part_ok_many(parts) if parts else {}
    keep = [r for r in rows if ok.get((comp, datetime.fromtimestamp(r[1] - r[1] % 3600, timezone.utc), r[0]), False)]
    skipped = sorted({(r[0], r[1]) for r in rows} - {(r[0], r[1]) for r in keep})
    info = {"competition": comp, "date": f"{day:%Y-%m-%d}", "rows": len(keep), "rows_skipped_not_public": len(rows) - len(keep),
            "rounds": len({(r[0], r[1]) for r in keep}), "rounds_skipped_not_public": len(skipped),
            "partitions_public": sum(1 for v in ok.values() if v), "partitions_missing": sum(1 for v in ok.values() if not v)}
    if not keep:
        return None, info
    blob = b"".join(r[5] for r in keep)
    cnt = np.frombuffer(blob, dtype="<u2").reshape(len(keep), -1)
    ncols = len(D.HORIZONS[comp]) * D.B
    if cnt.shape[1] != ncols:
        raise ValueError(f"counts blob has {cnt.shape[1]} cells, expected {ncols}")
    arrays = [pa.array([comp] * len(keep), pa.string()),
              pa.array([r[0] for r in keep], pa.string()),
              pa.array([int(r[1]) for r in keep], pa.int64()),
              pa.array([utc(r[1]) for r in keep], pa.string()),
              pa.array([int(r[2]) for r in keep], pa.int32()),
              pa.array([r[3] for r in keep], pa.string()),
              pa.array([int(r[4]) for r in keep], pa.int32()),
              pa.array([float(r[6]) for r in keep], pa.float64())]
    names = list(KEY_COLS)
    for j, name in enumerate(count_cols(comp)):
        arrays.append(pa.array(np.ascontiguousarray(cnt[:, j]), pa.uint16()))
        names.append(name)
    meta = {b"bx_binned_schema": SCHEMA.encode(),
            b"horizons_min": json.dumps(D.HORIZONS[comp]).encode(),
            b"nbins": str(D.B).encode(),
            b"edges_inner": json.dumps([round(float(x), 6) for x in D.EDGES[1:-1]]).encode()}
    return pa.Table.from_arrays(arrays, names=names).replace_schema_metadata(meta), info


def table_bytes(table: pa.Table) -> bytes:
    buf = io.BytesIO()
    pq.write_table(table, buf, compression="zstd", compression_level=ZSTD_LEVEL, row_group_size=ROW_GROUP)
    return buf.getvalue()


def publish_pending(state: dict, now: datetime, put, write_manifest=None, base_url: str | None = None,
                    db_path: Path = BX_DB, max_days: int = 1, part_ok_many=None) -> int:
    """Called by the publisher after the submissions loop. For each competition, every complete day from FIRST_DAY not yet in
    state['binned:<comp>:<day>'] is built and put (at most max_days per call, so the publisher loop is never held up).
    A day that skipped rounds because a partition was not public is rebuilt hourly for RETRY_DAYS days and re-put only if
    the bytes changed. put(key, data, ctype, cache) and write_manifest(h, files, kind) are the publisher's own."""
    if part_ok_many is None:
        part_ok_many = make_public_checker(base_url or f"https://{C.BUCKET}.s3.{C.BUCKET_REGION}.amazonaws.com/{C.BUCKET_PREFIX}")
    done = 0
    if "binned:schema" not in state:
        put(f"{PREFIX}/schema.json", json.dumps(schema_doc(), indent=1, sort_keys=True).encode(), "application/json",
            "public, max-age=300")
        state["binned:schema"] = now.isoformat()
    for comp in COMPS:
        day = FIRST_DAY
        while day_complete(day, now):
            k = f"binned:{comp}:{day:%Y-%m-%d}"
            rec = state.get(k)
            retry = (isinstance(rec, dict) and rec.get("skipped", 0) > 0 and (now - day_start(day)).days <= RETRY_DAYS + 1
                     and now - datetime.fromisoformat(rec["at"]) >= timedelta(seconds=RETRY_S))
            if rec is None or retry:
                if done >= max_days:
                    return done
                con = _ro(db_path)
                try:
                    table, info = day_table(con, comp, day, part_ok_many)
                finally:
                    con.close()
                sha = None
                if table is not None:
                    data = table_bytes(table)
                    sha = hashlib.sha256(data).hexdigest()
                    if not (retry and rec.get("sha256") == sha):
                        put(file_key(comp, day), data, "application/vnd.apache.parquet", "public, max-age=3600")
                        if write_manifest:
                            write_manifest(day_start(day), [{"path": C.BUCKET_PREFIX + file_key(comp, day), "sha256": sha,
                                                             "rows": info["rows"]}], f"binned-{comp}")
                state[k] = {"at": now.isoformat(), "sha256": sha, "rows": info["rows"], "skipped": info["rounds_skipped_not_public"]}
                print(f"{now.isoformat()} binned {comp} {day}: rows={info['rows']} rounds={info['rounds']} "
                      f"skipped_rounds={info['rounds_skipped_not_public']}", flush=True)
                done += 1
            day += timedelta(days=1)
    return done
