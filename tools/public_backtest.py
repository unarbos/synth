"""SN50 public backtest kit: fetch public data, check it, and score a forecast model with the scorer's own binning. UTC.

Everything here uses only public data (the bucket named in llm.txt section 0) and the scoring code in this tree
(sn50.bx_density: bins, Krichevsky-Trofimov probabilities; sn50.bx_data: stride rows and settlement prices; sn50.bx: house sigma).
Needs: pip install numpy pyarrow     (bittensor-wallet is optional: only for `verify --signatures`).

  python tools/public_backtest.py fetch  --bucket URL --out DIR --comp 1h --day 2026-12-02 --hours 10-11 --assets BTC
  python tools/public_backtest.py verify --out DIR [--signatures]
  python tools/public_backtest.py score  --out DIR --comp 1h --asset BTC [--model naive | --model mymodule:forecast]

What `score` computes. For every stride round (section 4.1 of llm.txt) inside the fetched hours it takes the settlement
outcome, bins it as z = ln(P(T+h)/P(T)) / (sigma_1h(T) sqrt(h/60)), and reports the mean log score ln p(k*) of
  * your model (any callable, see below), with the same 1000-path binning and KT estimator as the scorer,
  * every published counted forecast in the fetched partitions (public once 25 h 05 min old),
  * two references: a Gaussian on z (random walk at the house sigma) and the equal-weight average of the published keys.
This is the log score the paid credit is built on. It is NOT the credit: credit is the out-of-sample gain of a fitted
mixture over the house model, shared by Banzhaf value over a 3-day fit window plus the 12 h block (sections 4.3-4.5);
reproducing that needs every key's forecasts for about 3.5 days (tens of GB per day, section 5), see section 5.3.

A model is `forecast(asset, comp, T, history) -> array (1000, L)`: T = round start (unix s), history = {unix minute: price}
for minutes <= T//60 (public prices only), L = 61 (1h, 60 s grid) or 289 (24h, 300 s grid), column 0 = the start price.
Look-ahead note (2.11): a price at minute m is the close of the candle that OPENS at m, final at (m + 1) min. The entry at
minute T//60 is therefore only final at T + 60 s: it is the settlement reference P(T) (column 0) but a live forecast
submitted by T cannot have seen it. The house features follow this from bx.SIGMA_PREV_FROM (2.11): sigma and the 60-minute
momentum end at minute T//60 - 1, and the DVOL regressors read the last DVOL point stamped at or before T - 60 s
(bx.dvol_asof_ms(T); a Deribit 1-minute candle is stamped by its open minute). A model that wants to match a live submission should
do the same.
"""
import argparse, glob, hashlib, importlib, json, math, os, sys, urllib.error, urllib.request
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
import pyarrow.parquet as pq

from sn50 import bx, bx_data, bx_density as D

SMALL = ["bx_pot_credit/rounds.parquet", "bx_pot_credit/px1m.parquet", "bx_pot_credit/dvol.parquet",
         "bx_pot_credit/blocks.parquet", "bx_pot_credit/blocks_meta.parquet", "bx_pot_credit/epochs.parquet",
         "keys/publisher_pubkey.txt", "keys/receipt_pubkey.txt"]
CRYPTO = ("BTC", "ETH", "SOL", "XRP", "HYPE")
ASSETS_24H = ["BTC", "ETH", "SOL", "XRP", "HYPE", "XAU", "SP500", "NVDAX", "GOOGLX", "TSLAX", "AAPLX", "WTIOIL", "SPCX"]
THIN = bx_data.THIN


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


# ------------------------------------------------------------------ fetch
def _get(url, dest, sha=None):
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    if os.path.exists(dest) and (sha is None or _sha256_file(dest) == sha):
        return False
    tmp = dest + ".part"
    h = hashlib.sha256()
    bk = _sn50_bucket_key(url)
    if bk is not None:
        _sn50_signed_download(bk[0], bk[1], tmp)
        if sha and _sha256_file(tmp) != sha:
            os.remove(tmp); raise SystemExit(f"sha256 mismatch for {url}")
        os.replace(tmp, dest); return True
    with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as f:
        while True:
            b = r.read(1 << 20)
            if not b:
                break
            h.update(b); f.write(b)
    if sha and h.hexdigest() != sha:
        os.remove(tmp); raise SystemExit(f"sha256 mismatch for {url}")
    os.replace(tmp, dest); return True


def _sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _hours(spec):
    a, _, b = spec.partition("-")
    return list(range(int(a), int(b or a) + 1))


def cmd_fetch(a):
    base = a.bucket.rstrip("/") + "/"
    for rel in SMALL:
        if _get(base + rel, os.path.join(a.out, rel)):
            print("fetched", rel)
    assets = a.assets.split(",") if a.assets else (list(CRYPTO) if a.comp == "1h" else ASSETS_24H)
    for hh in _hours(a.hours):
        part = f"date={a.day}/hour={hh:02d}"
        man_rel = f"manifests/{part}/manifest-submissions-{a.comp}.json"
        _get(base + man_rel, os.path.join(a.out, man_rel))
        man = json.load(open(os.path.join(a.out, man_rel)))["manifest"]
        shas = {f["path"]: f["sha256"] for f in man["files"]}
        for asset in assets:
            rel = f"submissions/competition={a.comp}/{part}/asset={asset}/part-00000.parquet"
            if "v1/" + rel not in shas:
                print("not published (yet):", rel); continue
            print("fetching", rel, flush=True)
            _get(base + rel, os.path.join(a.out, rel), shas["v1/" + rel])
    # prices are partitioned by the hour a round was scored (about start + 1 h): take 6 h of sigma history before the
    # first start-time hour and the settlement window after the last one (1 h or 24 h later)
    import datetime as dt
    h0 = dt.datetime.fromisoformat(a.day).replace(tzinfo=dt.timezone.utc) + dt.timedelta(hours=_hours(a.hours)[0])
    h1 = dt.datetime.fromisoformat(a.day).replace(tzinfo=dt.timezone.utc) + dt.timedelta(hours=_hours(a.hours)[-1])
    t = h0 - dt.timedelta(hours=5)
    while t <= h1 + dt.timedelta(hours=3 if a.comp == "1h" else 27):
        rel = f"prices/date={t:%Y-%m-%d}/hour={t:%H}/prices.parquet"
        try:
            _get(base + rel, os.path.join(a.out, rel))
        except Exception as e:
            print("no prices for", rel, e)
        t += dt.timedelta(hours=1)
    print("done")


# ------------------------------------------------------------------ data
def load_prices(out):
    """{asset: {unix minute: price}}: scored grid for Binance assets, Hyperliquid 1-minute closes for thin venues."""
    px = {}
    for f in glob.glob(os.path.join(out, "prices", "*", "*", "prices.parquet")):
        t = pq.read_table(f, columns=["asset", "grid_ts", "price"]).to_pydict()
        for asset, ts, p in zip(t["asset"], t["grid_ts"], t["price"]):
            if asset not in THIN and ts % 60 == 0:
                px.setdefault(asset, {})[ts // 60] = p
    f = os.path.join(out, "bx_pot_credit", "px1m.parquet")
    if os.path.exists(f):
        t = pq.read_table(f, columns=["asset", "minute_ts", "close"]).to_pydict()
        for asset, ts, p in zip(t["asset"], t["minute_ts"], t["close"]):
            px.setdefault(asset, {})[ts // 60] = p
    return px


def load_rounds(out):
    f = os.path.join(out, "bx_pot_credit", "rounds.parquet")
    t = pq.read_table(f).to_pylist()
    return {(r["competition"], r["asset"], r["start_time"]): r for r in t}


def sigma_for(asset, px, T, rounds, comp):
    r = rounds.get((comp, asset, T))
    if r and r.get("sigma") and str(r.get("status", "")).startswith("ok"):
        return float(r["sigma"]), "published"
    s = bx_data.sigma_at(asset, px.get(asset, {}), T)
    return s, "recomputed"


def kstar(asset, px, T, sigma, comp):
    P = px.get(asset, {}); out = []
    for hm in D.HORIZONS[comp]:
        p0 = bx_data.settle_price(P, T // 60, asset in THIN); p1 = bx_data.settle_price(P, T // 60 + hm, asset in THIN)
        if not p0 or not p1 or not sigma:
            out.append(None); continue
        out.append(int(D.zbin(np.log(p1 / p0) / (sigma * np.sqrt(hm / 60.0)))))
    return out


def stride_rounds_in(rows, comp):
    return [r for r in rows if bx_data.on_stride(comp, r["T"])]


def iter_partition(path, comp, asset):
    """Yield dict rows (without the body) and a lazy body loader for counted, format-valid, stride-round rows."""
    pf = pq.ParquetFile(path)
    meta_cols = ["hotkey", "uid", "start_time", "counted", "format_validation", "body_sha256", "epistula_uuid",
                 "epistula_timestamp_ms", "signed_for", "signature"]
    meta = pf.read(columns=meta_cols).to_pydict()
    n = len(meta["hotkey"])
    want = []
    import datetime as dt
    for i in range(n):
        T = int(dt.datetime.fromisoformat(meta["start_time"][i]).timestamp())
        want.append(bool(meta["counted"][i]) and meta["format_validation"][i] == "CORRECT" and bx_data.on_stride(comp, T))
    idx = [i for i in range(n) if want[i]]
    if not idx:
        return
    bodies = pf.read(columns=["body"]).column("body")
    for i in idx:
        T = int(dt.datetime.fromisoformat(meta["start_time"][i]).timestamp())
        yield {k: meta[k][i] for k in meta_cols} | {"T": T, "asset": asset}, bodies[i].as_py()


def paths_of(body):
    doc = json.loads(body)
    return np.asarray(doc["simulation_output"][2:], dtype=np.float64)


# ------------------------------------------------------------------ models
def naive(asset, comp, T, history, seed=None):
    """Random walk at the house sigma, no drift: the reference baseline. Deterministic per (asset, comp, T)."""
    s = bx_data.sigma_at(asset, history, T)
    p0 = bx_data.settle_price(history, T // 60, asset in THIN) or history.get(T // 60)
    step = D.STEP_MIN[comp]; L = (60 if comp == "1h" else 1440) // step + 1
    rng = np.random.default_rng(int(hashlib.sha256(f"{asset}{comp}{T}".encode()).hexdigest()[:12], 16) if seed is None else seed)
    z = rng.standard_normal((1000, L - 1)) * s * math.sqrt(step / 60.0)
    return p0 * np.exp(np.concatenate([np.zeros((1000, 1)), np.cumsum(z, axis=1)], axis=1))


def _load_model(spec):
    if spec == "naive":
        return naive
    mod, _, fn = spec.partition(":")
    sys.path.insert(0, os.getcwd())
    return getattr(importlib.import_module(mod), fn or "forecast")


def _gauss_logp():
    from math import erf, sqrt
    cdf = lambda x: 0.5 * (1 + erf(x / sqrt(2))) if np.isfinite(x) else (1.0 if x > 0 else 0.0)
    return np.log(np.array([max(cdf(D.EDGES[k + 1]) - cdf(D.EDGES[k]), 1e-300) for k in range(D.B)]))


# ------------------------------------------------------------------ score
def cmd_score(a):
    px = load_prices(a.out); rounds = load_rounds(a.out); model = _load_model(a.model); gl = _gauss_logp()
    parts = sorted(glob.glob(os.path.join(a.out, "submissions", f"competition={a.comp}", "*", "*", f"asset={a.asset}", "part-*.parquet")))
    if not parts:
        raise SystemExit("no submissions fetched for this competition/asset; run fetch first")
    per_key, row_probs, rows = {}, {}, {}
    for path in parts:
        for m, body in iter_partition(path, a.comp, a.asset):
            T = m["T"]
            if (a.comp, a.asset, T) not in rows:
                s, src = sigma_for(a.asset, px, T, rounds, a.comp)
                rows[(a.comp, a.asset, T)] = (s, kstar(a.asset, px, T, s, a.comp))
            s, ks = rows[(a.comp, a.asset, T)]
            if not s or any(k is None for k in ks):
                continue
            p = D.kt(D.counts_from_paths(paths_of(body), s, a.comp))      # (H, B)
            lp = [float(np.log(p[h, k])) for h, k in enumerate(ks)]
            key = (m["uid"], m["hotkey"])
            per_key.setdefault(key, {})[T] = lp
            row_probs.setdefault(T, []).append(p)
    Ts = sorted(t for t in rows if rows[t][0] and all(k is not None for k in rows[t][1]))
    Ts = [t[2] for t in Ts]
    mine, gauss, crowd, used = [], [], [], []
    for T in Ts:
        s, ks = rows[(a.comp, a.asset, T)]
        hist = {m: v for m, v in px.get(a.asset, {}).items() if T // 60 - 7 * 24 * 60 <= m <= T // 60}
        paths = np.asarray(model(a.asset, a.comp, T, hist), dtype=np.float64)
        if paths.shape[0] < 2 or not np.isfinite(paths).all() or (paths <= 0).any():
            raise SystemExit(f"model returned invalid paths for T={T}")
        p = D.kt(D.counts_from_paths(paths, s, a.comp))
        mine.append([float(np.log(p[h, k])) for h, k in enumerate(ks)])
        gauss.append([float(gl[k]) for k in ks])
        pm = np.mean(row_probs[T], axis=0) if row_probs.get(T) else None
        crowd.append([float(np.log(pm[h, k])) for h, k in enumerate(ks)] if pm is not None else [float("nan")] * len(ks))
        used.append(T)
    mine, gauss, crowd = map(np.array, (mine, gauss, crowd))
    print(f"competition {a.comp}  asset {a.asset}  stride rounds scored: {len(used)}  horizons (min): {D.HORIZONS[a.comp]}")
    if not used:
        raise SystemExit("no scorable stride rounds (check prices were fetched and the rounds are matured)")
    need = max(1, (len(used) + 1) // 2)          # rank only keys present on at least half of the scored rows
    keyscores = {k: np.mean([np.mean(v[T]) for T in used if T in v]) for k, v in per_key.items() if sum(T in v for T in used) >= need}
    mm = float(np.mean(mine))
    print(f"mean ln p(k*) over rows x horizons (higher is better; a perfect-ignorance uniform-bin forecast scores {-math.log(D.B):.3f})")
    print(f"  your model            {mm:8.4f}")
    print(f"  Gaussian on z         {float(np.mean(gauss)):8.4f}")
    print(f"  published crowd mean  {float(np.nanmean(crowd)):8.4f}   (equal-weight average of the {len(keyscores)} published keys' probabilities)")
    if keyscores:
        ranked = sorted(keyscores.items(), key=lambda kv: -kv[1])
        better = sum(1 for _, v in ranked if v > mm)
        print(f"  best published key    {ranked[0][1]:8.4f}   (uid {ranked[0][0][0]})")
        print(f"  median published key  {float(np.median([v for _, v in ranked])):8.4f}")
        print(f"  your model would rank {better + 1} of {len(ranked) + 1} against the published keys on these rows")
    print("per-horizon mean ln p(k*): " + "  ".join(f"{hm}m {float(np.mean(mine[:, i])):.4f}" for i, hm in enumerate(D.HORIZONS[a.comp])))
    if a.csv:
        with open(a.csv, "w") as f:
            f.write("T,h_min,model,gaussian,crowd\n")
            for T, r1, r2, r3 in zip(used, mine, gauss, crowd):
                for i, hm in enumerate(D.HORIZONS[a.comp]):
                    f.write(f"{T},{hm},{r1[i]:.6f},{r2[i]:.6f},{r3[i]:.6f}\n")
        print("wrote", a.csv)


# ------------------------------------------------------------------ verify
def cmd_verify(a):
    ok = bad = 0
    for man in glob.glob(os.path.join(a.out, "manifests", "*", "*", "manifest-submissions-*.json")):
        for f in json.load(open(man))["manifest"]["files"]:
            p = os.path.join(a.out, f["path"][len("v1/"):])
            if os.path.exists(p):
                good = _sha256_file(p) == f["sha256"]; ok += good; bad += not good
                print(("ok   " if good else "BAD  ") + f["path"])
    print(f"manifest sha256: {ok} ok, {bad} bad")
    px = load_prices(a.out); rounds = load_rounds(a.out)
    errs, n = [], 0
    for (comp, asset, T), r in rounds.items():
        P = px.get(asset)
        if not P or not r.get("sigma") or asset in THIN or not bx_data.on_stride(comp, T):
            continue
        if all(P.get(m) for m in range(T // 60 - bx.RV_MIN - 1, T // 60 + 1)):   # only rounds with a full 1-minute 6 h history fetched (2.11: either window)
            s = bx_data.sigma_at(asset, P, T)
            if s:
                errs.append(abs(s / r["sigma"] - 1)); n += 1
    if errs:
        e = np.array(errs)
        print(f"sigma_1h recomputed from the public price grid vs rounds.parquet: {n} rounds, median rel diff {np.median(e):.2e}, "
              f"share within 1e-6: {np.mean(e < 1e-6):.3f}, max {e.max():.2e}")
    else:
        print("no overlapping rounds/prices to compare sigma (fetch more prices)")
    import datetime as dt
    same = diff = 0
    for path in glob.glob(os.path.join(a.out, "submissions", "*", "*", "*", "*", "part-*.parquet")):
        comp = path.split("competition=")[1].split("/")[0]; asset = path.split("asset=")[1].split("/")[0]
        t = pq.ParquetFile(path).read(columns=["start_time", "counted"]).to_pydict()
        cnt = {}
        for st, c in zip(t["start_time"], t["counted"]):
            T = int(dt.datetime.fromisoformat(st).timestamp())
            if c and bx_data.on_stride(comp, T):
                cnt[T] = cnt.get(T, 0) + 1
        for T, n in cnt.items():
            r = rounds.get((comp, asset, T))
            if r and r.get("n_counted") is not None:
                if int(r["n_counted"]) == n: same += 1
                else: diff += 1
    if same + diff:
        print(f"counted forecasts per stride round, partition vs rounds.parquet n_counted: {same} equal, {diff} different")
    if a.signatures:
        from bittensor_wallet import Keypair
        good = bad = 0
        for path in glob.glob(os.path.join(a.out, "submissions", "*", "*", "*", "*", "part-*.parquet")):
            pf = pq.ParquetFile(path)
            for batch in pf.iter_batches(batch_size=64, columns=["hotkey", "epistula_uuid", "epistula_timestamp_ms", "signed_for", "signature", "body_sha256", "body"]):
                for r in batch.to_pylist():
                    if hashlib.sha256(r["body"]).hexdigest() != r["body_sha256"]:
                        bad += 1; continue
                    msg = f'{r["body_sha256"]}.{r["epistula_uuid"]}.{r["epistula_timestamp_ms"]}.{r["signed_for"]}'.encode()
                    sig = bytes.fromhex(r["signature"][2:] if r["signature"].startswith("0x") else r["signature"])
                    if Keypair(ss58_address=r["hotkey"]).verify(msg, sig):
                        good += 1
                    else:
                        bad += 1
                if good + bad >= a.max_sigs:
                    break
            if good + bad >= a.max_sigs:
                break
        print(f"body sha256 + sr25519 signature (Epistula v2) re-verified: {good} ok, {bad} bad (first {a.max_sigs})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch"); f.add_argument("--bucket", default=os.environ.get("SN50_BUCKET_URL", ""), required=not os.environ.get("SN50_BUCKET_URL"))
    f.add_argument("--out", required=True); f.add_argument("--comp", choices=["1h", "24h"], default="1h")
    f.add_argument("--day", required=True, help="UTC date of the round start-time hour, YYYY-MM-DD")
    f.add_argument("--hours", required=True, help="start-time hours, e.g. 10 or 10-12"); f.add_argument("--assets")
    v = sub.add_parser("verify"); v.add_argument("--out", required=True); v.add_argument("--signatures", action="store_true")
    v.add_argument("--max-sigs", type=int, default=2000)
    s = sub.add_parser("score"); s.add_argument("--out", required=True); s.add_argument("--comp", choices=["1h", "24h"], default="1h")
    s.add_argument("--asset", required=True); s.add_argument("--model", default="naive"); s.add_argument("--csv")
    a = ap.parse_args()
    {"fetch": cmd_fetch, "verify": cmd_verify, "score": cmd_score}[a.cmd](a)


if __name__ == "__main__":
    main()
