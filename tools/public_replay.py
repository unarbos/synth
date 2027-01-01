"""Build a local bx.sqlite from the public bucket and recompute per-block BX credit. UTC.

Never talks to the live validator, scorer, setter or spool. Reads only the public bucket (and
already-fetched files) plus the scoring code in this tree.

  python tools/public_replay.py fetch --bucket URL --work DIR --pot 1h --block-start 2026-12-02T00:00:00Z
  python tools/public_replay.py score --work DIR --pot 1h --block-start 2026-12-02T00:00:00Z
  python tools/public_replay.py run   --bucket URL --work DIR --pot 1h --block-start 2026-12-02T00:00:00Z
  python tools/public_replay.py round-scores --work DIR --csv DIR/round_scores.csv

Window. The default lookback is 10 days (3-day fit window + 7-day house-publication lookback) plus
the 12 h block itself. That is the window the live scorer uses, and the one that can reproduce a
published block. --lookback-days N shortens it (N < 10 will not match published credit; use it to
test a model with less download).

Disk and time (measured 2026-12-03). Submission bodies are streamed one partition at a time and
discarded after binning. Peak disk is one parquet (up to about 200 MB) plus a small sqlite and the
price / credit tables (tens of MB). Download dominates: about 13 GB per day for the five 1h crypto
assets, about 16.5 GB per day for the five 24h crypto assets (2026-12-01 sizes). An exact 1h-crypto
block is therefore about 130 GB of download; a 24h-crypto block about 165 GB. Binning one day of
1h-crypto stride rounds is a few minutes of CPU; scoring one 1h block with BX_MIX_WORKERS=8 is
typically a few minutes. A --lookback-days 3 run is about 40% of the download and will not match
published credit.

Needs: pip install numpy pyarrow
"""
from __future__ import annotations

import argparse, datetime as dt, json, os, sqlite3, sys, time, urllib.error, urllib.request
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
import pyarrow.parquet as pq

from sn50 import bx, bx_data, bx_shadow
from sn50 import bx_density as D
from sn50.bx_data import POT_ASSETS, POT_COMP, DensityPanel


def utc(t=None):
    return dt.datetime.fromtimestamp(time.time() if t is None else t, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_utc(s):
    return dt.datetime.fromisoformat(s.replace("Z", "+00:00")).astimezone(dt.timezone.utc)


def hour_range(t0: dt.datetime, t1: dt.datetime):
    t = t0.replace(minute=0, second=0, microsecond=0)
    while t < t1:
        yield t
        t += dt.timedelta(hours=1)



# --- requester-pays (since 2027-01-01 21:19 UTC): anonymous reads of the SN50 bucket return 403.
# Bucket URLs are read with signed requests using the caller's own AWS credentials (boto3 if
# installed, otherwise the AWS CLI), with the requester as payer. Other URLs use plain HTTPS.
def _sn50_bucket_key(url):
    from urllib.parse import urlsplit, unquote
    u = urlsplit(url)
    host = u.netloc.lower()
    if host.startswith("sn50-validator-test-450480.s3.") and host.endswith("amazonaws.com"):
        return "sn50-validator-test-450480", unquote(u.path.lstrip("/"))
    return None


def _sn50_signed_download(bucket, key, tmp):
    try:
        import boto3
    except ImportError:
        boto3 = None
    if boto3 is not None:
        import botocore.exceptions
        try:
            boto3.client("s3", region_name="us-east-2").download_file(bucket, key, tmp, ExtraArgs={"RequestPayer": "requester"})
            return True
        except botocore.exceptions.ClientError as e:
            code = str(e.response.get("Error", {}).get("Code", ""))
            status = e.response.get("ResponseMetadata", {}).get("HTTPStatusCode", 400)
            if code in ("404", "NoSuchKey", "NotFound"):
                status = 404
            raise urllib.error.HTTPError(key, status, code or "s3 error", None, None)
    import shutil, subprocess
    if shutil.which("aws"):
        p = subprocess.run(["aws", "s3api", "get-object", "--bucket", bucket, "--key", key,
                            "--request-payer", "requester", "--region", "us-east-2", tmp],
                           capture_output=True, text=True)
        if p.returncode == 0:
            return True
        err = p.stderr or ""
        if "NoSuchKey" in err or "Not Found" in err or "(404)" in err:
            raise urllib.error.HTTPError(key, 404, "missing", None, None)
        raise SystemExit("signed S3 download failed (the SN50 bucket is requester-pays; configure your AWS credentials): " + err.strip()[:300])
    raise SystemExit("the SN50 bucket is requester-pays: install boto3 or the AWS CLI and configure AWS credentials")
# --- end requester-pays

def _get(url, dest, timeout=180):
    Path(dest).parent.mkdir(parents=True, exist_ok=True)
    tmp = dest + ".part"
    bk = _sn50_bucket_key(url)
    if bk is not None:
        try:
            _sn50_signed_download(bk[0], bk[1], tmp)
        except urllib.error.HTTPError as e:
            if os.path.exists(tmp):
                os.remove(tmp)
            if e.code == 404:
                return False
            raise
        os.replace(tmp, dest)
        return True
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r, open(tmp, "wb") as f:
            while True:
                b = r.read(1 << 20)
                if not b:
                    break
                f.write(b)
    except urllib.error.HTTPError as e:
        if os.path.exists(tmp):
            os.remove(tmp)
        if e.code == 404:
            return False
        raise
    os.replace(tmp, dest)
    return True


def connect(work):
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    bx_shadow.BX_DIR = work
    return bx_shadow.db()


def window_for(block_start, lookback_days, pot):
    b0 = int(parse_utc(block_start).timestamp()) if isinstance(block_start, str) else int(block_start)
    comp = POT_COMP[pot]
    t0 = b0 - int(lookback_days) * 86400
    t1 = b0 + bx.BLOCK_S
    # prices need a few hours of sigma history before t0 and settlement after the block
    p0 = t0 - 8 * 3600
    p1 = t1 + (2 * 3600 if comp == "1h" else 26 * 3600)
    return b0, t0, t1, p0, p1, comp


def fetch_small(bucket, work):
    """Price, DVOL, rounds, credit tables, keys. These are a few MB."""
    work = Path(work)
    n = 0
    for rel in ("bx_pot_credit/rounds.parquet", "bx_pot_credit/px1m.parquet", "bx_pot_credit/dvol.parquet",
                "bx_pot_credit/blocks.parquet", "bx_pot_credit/blocks_meta.parquet",
                "bx_pot_credit/epochs.parquet", "bx_pot_credit/current.parquet",
                "keys/publisher_pubkey.txt", "keys/receipt_pubkey.txt"):
        if _get(bucket + rel, str(work / rel)):
            n += 1
        else:
            print("missing", rel, flush=True)
    return n


def fetch_prices(bucket, work, p0, p1):
    work = Path(work)
    n = 0
    t = dt.datetime.fromtimestamp(p0, dt.timezone.utc).replace(minute=0, second=0, microsecond=0)
    end = dt.datetime.fromtimestamp(p1, dt.timezone.utc)
    while t <= end:
        rel = f"prices/date={t:%Y-%m-%d}/hour={t:%H}/prices.parquet"
        if _get(bucket + rel, str(work / rel)):
            n += 1
        t += dt.timedelta(hours=1)
    return n


# px1m.minute in bx.sqlite is a Unix minute (seconds // 60). The published bx_pot_credit/px1m.parquet stores
# minute_ts in Unix seconds (minute x 60). Values >= 1e8 cannot be Unix minutes of any date before the year 2160,
# while Unix seconds passed 1e8 in 1973, so the magnitude tells the unit (older minute-based files still load as-is).
PX1M_SECONDS_MIN = 100_000_000


def px1m_to_minute(v) -> int:
    """Unix minute for a px1m timestamp given in Unix seconds (published parquet) or Unix minutes."""
    v = int(v)
    return v // 60 if v >= PX1M_SECONDS_MIN else v


def load_prices_into_db(con, work):
    n = 0
    for path in Path(work).glob("prices/date=*/hour=*/prices.parquet"):
        t = pq.read_table(path, columns=["asset", "grid_ts", "price"]).to_pydict()
        rows = [(a, int(g) // 60, float(p)) for a, g, p in zip(t["asset"], t["grid_ts"], t["price"]) if p is not None]
        con.executemany("INSERT OR IGNORE INTO px VALUES(?,?,?)", rows)
        n += len(rows)
    p1m = Path(work) / "bx_pot_credit/px1m.parquet"
    if p1m.exists():
        t = pq.read_table(p1m, columns=["asset", "minute_ts", "close"]).to_pydict()
        rows = [(a, px1m_to_minute(m), float(p)) for a, m, p in zip(t["asset"], t["minute_ts"], t["close"]) if p is not None]
        con.executemany("INSERT OR IGNORE INTO px1m VALUES(?,?,?)", rows)
        n += len(rows)
    con.commit()
    return n


def write_dvol_json(work):
    """DvolSeries.load_dir reads dvol_{ccy}.json as [[ts_ms, value], ...]."""
    src = Path(work) / "bx_pot_credit/dvol.parquet"
    if not src.exists():
        return 0
    t = pq.read_table(src).to_pydict()
    by = {}
    for ccy, ts, v in zip(t["ccy"], t["ts_ms"], t["value"]):
        if v is None:
            continue
        by.setdefault(ccy, []).append((int(ts), float(v)))
    n = 0
    for ccy, pts in by.items():
        pts.sort()
        (Path(work) / f"dvol_{ccy}.json").write_text(json.dumps(pts))
        n += len(pts)
    return n


def load_rounds_into_db(con, work, comp, assets, t0, t1):
    src = Path(work) / "bx_pot_credit/rounds.parquet"
    t = pq.read_table(src).to_pydict()
    n = 0
    want = set(assets)
    for c, a, T, sig, st, nc in zip(t["competition"], t["asset"], t["start_time"], t["sigma"], t["status"], t["n_counted"]):
        if c != comp or a not in want:
            continue
        T = int(T)
        if T < t0 - 3600 or T >= t1 + 3600:
            continue
        con.execute("INSERT OR REPLACE INTO rmeta VALUES(?,?,?,?,?)", (c, a, T, float(sig) if sig else None, st or ""))
        n += 1
    con.commit()
    return n


def load_regs(con, work):
    """Rebuild the registration ledger from the public credit tables (uid, reg_block, hotkey)."""
    hks = {}  # (uid, reg_block) -> list of hotkeys in first-seen order
    born = {}
    for rel in ("bx_pot_credit/current.parquet", "bx_pot_credit/epochs.parquet", "bx_pot_credit/blocks.parquet"):
        p = Path(work) / rel
        if not p.exists():
            continue
        cols = [c.name for c in pq.ParquetFile(p).schema_arrow]
        need = [c for c in ("uid", "reg_block", "hotkey", "at_utc", "block_start") if c in cols]
        t = pq.read_table(p, columns=need).to_pydict()
        n = len(t["uid"])
        for i in range(n):
            uid = int(t["uid"][i])
            rb_raw, hk = t.get("reg_block", [None] * n)[i], t.get("hotkey", [None] * n)[i]
            try:
                rb = int(rb_raw) if rb_raw is not None and str(rb_raw) not in ("", "None") else 0
            except (TypeError, ValueError):
                rb = 0
            key = (uid, rb)
            if hk:
                hks.setdefault(key, [])
                if hk not in hks[key]:
                    hks[key].append(hk)
            ts = t.get("at_utc") or t.get("block_start")
            if ts and key not in born:
                v = ts[i]
                if isinstance(v, str):
                    try:
                        born[key] = parse_utc(v).timestamp()
                    except ValueError:
                        born[key] = 0
                else:
                    born[key] = float(v or 0)
    for (uid, rb), hotkeys in hks.items():
        key = json.dumps([uid, rb])
        con.execute(
            "INSERT OR REPLACE INTO regs(key, uid, born, d0, hotkeys, coldkey, reg_block, ramp_start) VALUES(?,?,?,?,?,?,?,?)",
            (key, uid, born.get((uid, rb), 0), json.dumps(0.0), json.dumps(hotkeys), "", rb, born.get((uid, rb), 0)),
        )
    con.commit()
    return len(hks)


def sigma_map(con, comp, asset):
    return {int(T): float(s) for T, s in con.execute(
        "SELECT T, sigma FROM rmeta WHERE comp=? AND asset=? AND sigma IS NOT NULL", (comp, asset))}


def paths_of(body):
    if isinstance(body, memoryview):
        body = body.tobytes()
    doc = json.loads(body)
    return np.asarray(doc["simulation_output"][2:], dtype=np.float64)


def bin_partition(con, path, comp, asset, sigs):
    """Bin counted, format-valid, stride-round rows; write ens; return n written.

    Reads the file in small batches so a 100 MB parquet does not have to be fully decompressed.
    """
    pf = pq.ParquetFile(path)
    cols = ["hotkey", "uid", "start_time", "counted", "format_validation", "body"]
    rows = []
    for batch in pf.iter_batches(columns=cols, batch_size=32):
        d = batch.to_pydict()
        for i in range(len(d["hotkey"])):
            T = int(dt.datetime.fromisoformat(d["start_time"][i]).timestamp())
            if not (d["counted"][i] and d["format_validation"][i] == "CORRECT" and bx_data.on_stride(comp, T) and T in sigs):
                continue
            try:
                body = d["body"][i]
                if hasattr(body, "as_py"):
                    body = body.as_py()
                c = D.counts_from_paths(paths_of(body), sigs[T], comp)
            except Exception:
                continue
            rows.append((comp, asset, T, int(d["uid"][i]), d["hotkey"][i], int(c[0].sum()), c.tobytes(), "bucket"))
    if rows:
        con.executemany("INSERT OR REPLACE INTO ens VALUES(?,?,?,?,?,?,?,?)", rows)
        con.commit()
    return len(rows)


def fetch_key(con, comp, asset, day, hour):
    return f"fetched:{comp}:{asset}:{day}:{hour}"


def fetch_submissions(bucket, work, con, comp, assets, t0, t1):
    work = Path(work)
    n_files = n_rows = n_skip = n_miss = 0
    t_start = time.time()
    bytes_dl = 0
    for t in hour_range(dt.datetime.fromtimestamp(t0, dt.timezone.utc),
                        dt.datetime.fromtimestamp(t1, dt.timezone.utc) + dt.timedelta(seconds=1)):
        day, hour = t.strftime("%Y-%m-%d"), t.strftime("%H")
        for asset in assets:
            k = fetch_key(con, comp, asset, day, hour)
            if bx_shadow.meta(con, k) is not None:
                n_skip += 1
                continue
            rel = f"submissions/competition={comp}/date={day}/hour={hour}/asset={asset}/part-00000.parquet"
            dest = work / "_tmp.parquet"
            if not _get(bucket + rel, str(dest)):
                bx_shadow.meta(con, k, "missing")
                con.commit()
                n_miss += 1
                continue
            bytes_dl += dest.stat().st_size
            sigs = sigma_map(con, comp, asset)
            try:
                wrote = bin_partition(con, dest, comp, asset, sigs)
            finally:
                try:
                    dest.unlink()
                except FileNotFoundError:
                    pass
            bx_shadow.meta(con, k, str(wrote))
            con.commit()
            n_files += 1
            n_rows += wrote
            if n_files % 10 == 0:
                dt_s = time.time() - t_start
                print(f"{utc()} fetched {n_files} partitions, {n_rows} ensembles, "
                      f"{bytes_dl/1e9:.2f} GB in {dt_s/60:.1f} min (skip {n_skip}, miss {n_miss}), last {rel}",
                      flush=True)
    print(f"{utc()} submissions done: {n_files} partitions, {n_rows} ensembles, "
          f"{bytes_dl/1e9:.2f} GB, skip {n_skip}, miss {n_miss}, {time.time()-t_start:.0f}s", flush=True)
    return n_files, n_rows


def cmd_fetch(a):
    work = Path(a.work)
    b0, t0, t1, p0, p1, comp = window_for(a.block_start, a.lookback_days, a.pot)
    assets = POT_ASSETS[a.pot]
    print(f"{utc()} fetch pot={a.pot} block={utc(b0)} lookback={a.lookback_days}d "
          f"submissions {utc(t0)} .. {utc(t1)} assets={','.join(assets)}", flush=True)
    bucket = a.bucket.rstrip("/") + "/"
    fetch_small(bucket, work)
    fetch_prices(bucket, work, p0, p1)
    con = connect(work)
    npx = load_prices_into_db(con, work)
    ndv = write_dvol_json(work)
    nr = load_rounds_into_db(con, work, comp, assets, t0, t1)
    nreg = load_regs(con, work)
    print(f"{utc()} loaded prices/px1m {npx} rows, dvol {ndv}, rmeta {nr}, regs {nreg}", flush=True)
    fetch_submissions(bucket, work, con, comp, assets, t0, t1)
    nens = con.execute("SELECT COUNT(*) FROM ens WHERE comp=?", (comp,)).fetchone()[0]
    print(f"{utc()} sqlite {work/'bx.sqlite'} ens rows for {comp}: {nens}", flush=True)


def published_meta(work, pot, b0):
    p = Path(work) / "bx_pot_credit/blocks_meta.parquet"
    t = pq.read_table(p).to_pydict()
    for i, (po, st) in enumerate(zip(t["pot"], t["block_start"])):
        if po == pot and int(st) == int(b0):
            return {k: t[k][i] for k in t}
    raise SystemExit(f"no blocks_meta row for pot={pot} block_start={b0}")


def published_credits(work, pot, b0):
    p = Path(work) / "bx_pot_credit/blocks.parquet"
    t = pq.read_table(p).to_pydict()
    out = {}
    for i, (po, st) in enumerate(zip(t["pot"], t["block_start"])):
        if po == pot and int(st) == int(b0):
            uid = int(t["uid"][i])
            rb = t["reg_block"][i]
            try:
                rb = int(rb) if rb is not None and str(rb) not in ("", "None") else 0
            except (TypeError, ValueError):
                rb = 0
            out[(uid, rb)] = float(t["credit"][i])
    return out


def compare_credits(got, pub):
    """got and pub are {(uid, reg_block): credit}. Returns a result dict and prints a summary."""
    keys = set(got) | set(pub)
    # also match by uid when reg_block disagrees
    got_u = {}
    for (u, r), v in got.items():
        got_u.setdefault(u, []).append((r, v))
    pub_u = {}
    for (u, r), v in pub.items():
        pub_u.setdefault(u, []).append((r, v))
    paired, only_got, only_pub = [], [], []
    used = set()
    for k, v in got.items():
        if k in pub:
            paired.append((k, v, pub[k])); used.add(k)
        elif k[0] in pub_u and k not in pub:
            # uid match, pick the published row with closest credit
            cand = min(pub_u[k[0]], key=lambda x: abs(x[1] - v))
            paired.append(((k[0], cand[0]), v, cand[1])); used.add((k[0], cand[0]))
        else:
            only_got.append((k, v))
    for k, v in pub.items():
        if k not in used and not any(p[0][0] == k[0] for p in paired):
            only_pub.append((k, v))
    if paired:
        err = np.array([abs(a - b) for _, a, b in paired])
        rel = np.array([abs(a - b) / max(1e-12, abs(b)) for _, a, b in paired])
    else:
        err = rel = np.array([np.nan])
    res = dict(n_published=len(pub), n_recomputed=len(got), n_paired=len(paired),
               n_only_recomputed=len(only_got), n_only_published=len(only_pub),
               max_abs=float(np.nanmax(err)), median_abs=float(np.nanmedian(err)),
               share_1e_9=float(np.mean(err < 1e-9)) if paired else 0.0,
               share_1e_6=float(np.mean(err < 1e-6)) if paired else 0.0,
               share_1e_3=float(np.mean(err < 1e-3)) if paired else 0.0,
               max_rel=float(np.nanmax(rel)), sum_abs=float(np.nansum(err)))
    print(f"credit vs published blocks.parquet: paired {res['n_paired']} of {res['n_published']} published "
          f"({res['n_recomputed']} recomputed); max abs {res['max_abs']:.3e}, median {res['median_abs']:.3e}, "
          f"share within 1e-9 {res['share_1e_9']:.3f}, 1e-6 {res['share_1e_6']:.3f}, 1e-3 {res['share_1e_3']:.3f}; "
          f"only recomputed {res['n_only_recomputed']}, only published {res['n_only_published']}", flush=True)
    if only_got[:5]:
        print("  only recomputed (first 5):", only_got[:5], flush=True)
    if only_pub[:5]:
        print("  only published (first 5):", only_pub[:5], flush=True)
    if paired:
        worst = sorted(paired, key=lambda x: -abs(x[1] - x[2]))[:5]
        print("  largest abs diffs:", [(k, g, p, abs(g - p)) for k, g, p in worst], flush=True)
    return res


def set_aside_unregistered(con):
    """The scorer's ledger had no key for a hotkey that never appears in the public credit tables, so its
    forecasts were not columns of the panel. Move those ens rows to ens_unregistered (kept, not scored).
    Verified on the 2026-12-02T00:00Z 1h block: with this rule the credit matches the published one to 4e-15;
    without it 21 extra hotkeys change the house fit and the credits (max difference 0.107)."""
    known = set()
    for key, hks in con.execute("SELECT uid, hotkeys FROM regs"):
        for h in json.loads(hks):
            known.add((int(key), h))
    con.execute("CREATE TABLE IF NOT EXISTS ens_unregistered AS SELECT * FROM ens WHERE 0")
    bad = [(u, h) for u, h in con.execute("SELECT DISTINCT uid, hotkey FROM ens") if (int(u), h) not in known]
    for u, h in bad:
        con.execute("INSERT INTO ens_unregistered SELECT * FROM ens WHERE uid=? AND hotkey=?", (u, h))
        con.execute("DELETE FROM ens WHERE uid=? AND hotkey=?", (u, h))
    con.commit()
    if bad:
        print(f"{utc()} set aside {len(bad)} (uid, hotkey) pairs with no registration in the public credit tables", flush=True)
    return len(bad)


def cmd_score(a):
    work = Path(a.work)
    b0, t0, t1, p0, p1, comp = window_for(a.block_start, a.lookback_days, a.pot)
    con = connect(work)
    led = bx_shadow.Ledger(con)
    set_aside_unregistered(con)
    meta = published_meta(work, a.pot, b0)
    seed = int(meta["seed"])
    kw = {}
    if meta.get("min_fit_share"):
        kw["min_fit_share"] = float(meta["min_fit_share"])
    if meta.get("pub_min_fit_share"):
        kw["pub_min_fit_share"] = float(meta["pub_min_fit_share"])
    if meta.get("recent_fit_share"):
        kw["recent_fit_share"] = float(meta["recent_fit_share"])
    # 2.7: absent-row rule the block was scored with ("median" from 2.7; null/"house" before)
    if meta.get("value_fn") == "mixture":
        kw["absent_fit"] = meta.get("absent_fit") or "house"
    # 2.14: 24h_crypto blocks from bx_data.H0_WIN_FROM fit the house base on [b0 - 10 d, b0 - 3 d) (needs --lookback-days >= 10)
    bw = bx_data.h0_base_win(a.pot, b0)
    if bw is not None:
        kw["base_win"] = bw
    print(f"{utc()} score pot={a.pot} block={utc(b0)} seed={seed} kind={meta.get('seed_kind')} "
          f"value_fn={meta.get('value_fn')} nco={meta.get('nco')} rules={kw} "
          f"published players={meta.get('players')} rows_fit={meta.get('rows_fit')} "
          f"rows_eval={meta.get('rows_eval')} sum_credit={meta.get('sum_credit')}", flush=True)
    since = b0 - a.lookback_days * 86400 - bx.BLOCK_S
    t_known = t1 + (2 * 3600 if comp == "1h" else 26 * 3600)
    pan = bx_shadow.panel(con, led, a.pot, since, t_known, mixture=False, spec_sig=bool(meta.get("spec_sigma")))
    t0s = time.time()
    credits, info = pan.block(b0, np.random.default_rng(seed), **kw)
    info["seconds"] = round(time.time() - t0s, 2)
    print(f"{utc()} recomputed in {info['seconds']}s: skipped={info.get('skipped')} "
          f"players={info.get('players')} rows_fit={info.get('rows_fit')} rows_eval={info.get('rows_eval')} "
          f"n_credit={len(credits)} v_all={info.get('v_all')} sum_credit={sum(credits.values()) if credits else 0}",
          flush=True)
    got = {}
    for k, v in credits.items():
        if isinstance(k, tuple) and len(k) >= 2:
            uid, rb = int(k[0]), k[1]
            try:
                rb = int(rb) if rb not in ("unmapped", None, "") else 0
            except (TypeError, ValueError):
                rb = 0
            got[(uid, rb)] = float(v)
        else:
            print("unexpected key", k, flush=True)
    pub = published_credits(work, a.pot, b0)
    res = compare_credits(got, pub)
    out = work / f"replay_{a.pot}_{utc(b0).replace(':','')}.json"
    out.write_text(json.dumps(dict(pot=a.pot, block_start=b0, block_start_utc=utc(b0),
                                   seed=seed, info=info, compare=res,
                                   recomputed={f"{u}:{r}": v for (u, r), v in got.items()},
                                   published={f"{u}:{r}": v for (u, r), v in pub.items()}), indent=2, default=str))
    print("wrote", out, flush=True)
    return res


def cmd_round_scores(a):
    """Per-miner, per-round, per-horizon KT log-score on matured stride rows already in the sqlite."""
    work = Path(a.work)
    con = connect(work)
    led = bx_shadow.Ledger(con)
    set_aside_unregistered(con)
    pots = [a.pot] if a.pot else list(POT_ASSETS)
    rows = []
    for pot in pots:
        comp = POT_COMP[pot]
        assets = POT_ASSETS[pot]
        # Use a wide panel so k* can be settled.
        first = con.execute("SELECT MIN(T) FROM rmeta WHERE comp=? AND sigma IS NOT NULL", (comp,)).fetchone()[0]
        last = con.execute("SELECT MAX(T) FROM rmeta WHERE comp=? AND sigma IS NOT NULL", (comp,)).fetchone()[0]
        if first is None:
            continue
        pan = bx_shadow.panel(con, led, pot, first, last + 26 * 3600, mixture=False, spec_sig=True)
        hz = D.HORIZONS[comp]
        for (asset, T), subs in pan.subs.items():
            if asset not in assets or not bx_data.on_stride(comp, T):
                continue
            # matured: longest horizon settled
            last_h = hz[-1]
            if T + 60 * (last_h + bx_data.settle_lag_min(asset in bx_data.THIN)) > time.time():
                continue
            ks = [pan.kstar(asset, T, hi) for hi in range(len(hz))]
            if any(k is None for k in ks):
                continue
            sig = pan.meta.get((asset, T), (None,))[0]
            for key, counts in subs.items():
                uid = int(key[0]) if isinstance(key, tuple) else key
                rb = key[1] if isinstance(key, tuple) else None
                p = D.kt(counts)
                hk = led.t.regs.get(key).hotkeys[-1] if key in led.t.regs and led.t.regs[key].hotkeys else None
                for hi, kstar in enumerate(ks):
                    lp = float(np.log(p[hi, kstar])) if p[hi, kstar] > 0 else float("-inf")
                    rows.append(dict(competition=comp, pot=pot, asset=asset, start_time=int(T),
                                     start_utc=utc(T), uid=uid, reg_block=None if rb is None else str(rb), hotkey=hk,
                                     horizon_min=int(hz[hi]), kstar=int(kstar), ln_p=lp,
                                     sigma=float(sig) if sig else None))
    if not rows:
        print("no matured stride rows to score (fetch a window first)", flush=True)
        return 0
    import pyarrow as pa
    table = pa.Table.from_pylist(rows)
    dest = a.csv or str(Path(a.work) / "round_scores.parquet")
    Path(dest).parent.mkdir(parents=True, exist_ok=True)
    if dest.endswith(".csv"):
        import csv
        with open(dest, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader(); w.writerows(rows)
    else:
        pq.write_table(table, dest)
    print(f"{utc()} wrote {len(rows)} matured per-miner per-round log-score rows to {dest}", flush=True)
    return len(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    def add_win(p):
        p.add_argument("--bucket", default=os.environ.get("SN50_BUCKET_URL", ""), help="public bucket URL ending in /v1/")
        p.add_argument("--work", required=True, help="working directory (holds bx.sqlite and fetched tables)")
        p.add_argument("--pot", required=True, choices=list(POT_ASSETS))
        p.add_argument("--block-start", required=True, help="12 h block start, UTC, e.g. 2026-12-02T00:00:00Z")
        p.add_argument("--lookback-days", type=int, default=10, help="days of submissions before the block (default 10 = exact window)")
    f = sub.add_parser("fetch", help="download public data and bin it into bx.sqlite")
    add_win(f)
    s = sub.add_parser("score", help="recompute one block and compare to published credit")
    add_win(s)
    r = sub.add_parser("run", help="fetch and then score")
    add_win(r)
    rs = sub.add_parser("round-scores", help="write matured per-miner per-round BX log-scores from the sqlite")
    rs.add_argument("--work", required=True)
    rs.add_argument("--pot", choices=list(POT_ASSETS))
    rs.add_argument("--csv", help="output path (.parquet or .csv)")
    a = ap.parse_args()
    if a.cmd in ("fetch", "run", "score") and a.cmd != "score":
        if not a.bucket:
            raise SystemExit("need --bucket (or SN50_BUCKET_URL)")
    if a.cmd == "fetch":
        cmd_fetch(a)
    elif a.cmd == "score":
        cmd_score(a)
    elif a.cmd == "run":
        cmd_fetch(a)
        cmd_score(a)
    elif a.cmd == "round-scores":
        cmd_round_scores(a)


if __name__ == "__main__":
    main()
