#!/usr/bin/env python3
"""Build anonymized matured-round replay JSON for the homepage forecast animation.

Reads only already-public submissions (published at hour H + 25 h 05 min) and
the public price grid. Strips hotkeys, uids, coldkeys and signatures. Refuses
to emit a round that is not yet past the publication delay and, for 24h rounds,
past the forecast horizon.

  # Multi-asset bundle (what the site timer runs):
  python3 tools/build_hero_replay.py --bundle --out fixtures/hero/replay.json

  # Single round (debug):
  python3 tools/build_hero_replay.py --round-start 2026-12-03T13:30:00Z --asset BTC --out /tmp/one.json
"""
from __future__ import annotations

import argparse, gzip, json, math, sys, urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

BUCKET = "https://sn50-validator-test-450480.s3.us-east-2.amazonaws.com/v1"
PUBLISH_DELAY = timedelta(hours=25, minutes=5)
Q = (10, 25, 50, 75, 90)
BASKETS = {
    "1h": ["BTC", "ETH", "HYPE", "SOL", "XRP"],
    "24h": ["BTC", "ETH", "HYPE", "SOL", "XRP", "AAPLX", "GOOGLX", "NVDAX", "SP500", "SPCX", "TSLAX", "WTIOIL", "XAU"],
}
DEFAULT_PANELS = [("1h", "BTC"), ("1h", "ETH"), ("1h", "SOL"), ("1h", "HYPE"), ("1h", "XRP"), ("24h", "SP500")]
LEAKS = ("hotkey", "coldkey", '"uid"', "signature", "127.0.0.1", "sn50" "v", "Cost" "a Rica", "America/Cost" "a", "computeinstance")


def utcnow():
    return datetime.now(timezone.utc)


def iso(t: datetime) -> str:
    return t.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_utc(s: str) -> datetime:
    return datetime.fromisoformat(s.replace("Z", "+00:00")).astimezone(timezone.utc)


def rprice(x: float) -> float:
    ax = abs(x)
    if ax >= 1000:
        return round(x, 2)
    if ax >= 10:
        return round(x, 3)
    if ax >= 1:
        return round(x, 4)
    return round(x, 6)


def downsample_idx(n: int, max_n: int) -> list[int]:
    if n <= max_n:
        return list(range(n))
    return [round(i * (n - 1) / (max_n - 1)) for i in range(max_n)]


def take(arr, idx):
    return [rprice(float(arr[i])) for i in idx]


def decode_body(body, enc):
    if hasattr(body, "as_py"):
        body = body.as_py()
    if isinstance(body, memoryview):
        body = body.tobytes()
    if isinstance(body, str):
        if body.lstrip().startswith("{"):
            return json.loads(body)
        body = body.encode()
    if isinstance(body, bytes) and body[:1] == b"{":
        return json.loads(body)
    if enc == "gzip" or (isinstance(body, bytes) and body[:2] == b"\x1f\x8b"):
        return json.loads(gzip.decompress(body))
    return json.loads(body)


def fetch(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "synth-hero-replay", "Accept": "*/*"})
    with urllib.request.urlopen(req, timeout=180) as r, open(tmp, "wb") as f:
        while True:
            chunk = r.read(1024 * 1024)
            if not chunk:
                break
            f.write(chunk)
    tmp.replace(dest)
    return dest


def head_ok(url: str) -> bool:
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "synth-hero-replay"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return 200 <= r.status < 300
    except Exception:
        return False


def latest_public_hour(now: datetime) -> datetime:
    t = now - PUBLISH_DELAY
    return t.replace(minute=0, second=0, microsecond=0)


def leak_check(blob: str) -> None:
    for bad in LEAKS:
        if bad in blob:
            raise SystemExit(f"refusing to write: leak {bad!r}")


def atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    tmp.replace(path)


def load_prices(work: Path, competition: str, asset: str, start: datetime, horizon_s: int):
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    T = int(start.timestamp())
    hour0 = start.replace(minute=0, second=0, microsecond=0)
    end = start + timedelta(seconds=horizon_s)
    tables = []
    h = hour0
    # Include the hour that contains the last grid point.
    last_hour = end.replace(minute=0, second=0, microsecond=0)
    while h <= last_hour:
        d, H = h.strftime("%Y-%m-%d"), h.strftime("%H")
        url = f"{BUCKET}/prices/date={d}/hour={H}/prices.parquet"
        p = fetch(url, work / f"prices-{d}-{H}.parquet")
        tables.append(pq.read_table(p))
        h += timedelta(hours=1)
    prices = pa.concat_tables(tables)
    pm = pc.and_(
        pc.and_(pc.equal(prices.column("competition"), competition), pc.equal(prices.column("asset"), asset)),
        pc.equal(prices.column("start_time"), T),
    )
    pr = prices.filter(pm).to_pydict()
    grid = sorted(zip(pr["grid_ts"], pr["price"]))
    return [int(t) for t, _ in grid], [float(p) for _, p in grid]



def counted_starts(sub_path: Path) -> dict[int, int]:
    """Counted+correct forecasts per start_time, no body decode."""
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(sub_path)
    cols = ["start_time", "counted", "format_validation"]
    out = {}
    for batch in pf.iter_batches(columns=cols, batch_size=64):
        d = batch.to_pydict()
        for i in range(len(d["start_time"])):
            if not d["counted"][i] or d["format_validation"][i] != "CORRECT":
                continue
            Ts = int(datetime.fromisoformat(d["start_time"][i]).timestamp())
            out[Ts] = out.get(Ts, 0) + 1
    return out


def extract_rounds(sub_path: Path, targets: set[int], samples_n: int, sample_miners: int, max_points: int, ens_snaps: int):
    """Return {T: {arrivals (compact), n_miners, realized placeholder later, ensemble}}."""
    import numpy as np
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(sub_path)
    cols = ["start_time", "counted", "format_validation", "arrival_ts_ns", "body", "content_encoding"]
    bucket = {T: [] for T in targets}  # list of (arr_s, paths)
    for batch in pf.iter_batches(columns=cols, batch_size=24):
        d = batch.to_pydict()
        for i in range(len(d["start_time"])):
            if not d["counted"][i] or d["format_validation"][i] != "CORRECT":
                continue
            Ts = int(datetime.fromisoformat(d["start_time"][i]).timestamp())
            if Ts not in targets:
                continue
            arr = d["arrival_ts_ns"][i] / 1e9 - Ts
            try:
                paths = np.asarray(decode_body(d["body"][i], d["content_encoding"][i])["simulation_output"][2:], dtype=np.float64)
            except Exception:
                continue
            if paths.ndim != 2 or paths.shape[1] < 16:
                continue
            paths = paths[np.isfinite(paths).all(axis=1)]
            if paths.shape[0] < 8:
                continue
            bucket[Ts].append((round(float(arr), 3), paths))

    out = {}
    for T, rows in bucket.items():
        rows.sort(key=lambda x: x[0])
        if len(rows) < 2:
            continue
        n = rows[0][1].shape[1]
        idx = downsample_idx(n, max_points)
        # sample miners evenly, always include first and last
        pick = downsample_idx(len(rows), min(sample_miners, len(rows)))
        pick_set = set(pick)
        arrivals = []
        ens_at = set(downsample_idx(len(rows), min(ens_snaps, len(rows))))
        ens_at.add(len(rows) - 1)
        ens_at.add(0)
        ensemble = []
        stacked = None
        for k, (arr_s, paths) in enumerate(rows):
            slim = paths[:, idx]
            stacked = slim if stacked is None else np.vstack([stacked, slim])
            rec = {"arr_s": arr_s}
            if k in pick_set:
                stride = max(1, slim.shape[0] // samples_n)
                sidx = [min(j * stride, slim.shape[0] - 1) for j in range(samples_n)]
                rec["samples"] = [take(slim[j], range(slim.shape[1])) for j in sidx]
            arrivals.append(rec)
            if k in ens_at:
                step = {f"p{q}": take(np.quantile(stacked, q / 100.0, axis=0), range(stacked.shape[1])) for q in Q}
                step["n"] = k + 1
                step["arr_s"] = arr_s
                ensemble.append(step)
        out[T] = {
            "n_miners": len(rows),
            "n_grid_native": n,
            "arrivals": arrivals,
            "ensemble": ensemble,
        }
    return out


def build_panel(work: Path, competition: str, asset: str, hour: datetime, n_rounds: int, samples_n: int, sample_miners: int, max_points: int, ens_snaps: int, now: datetime):
    horizon_s = 3600 if competition == "1h" else 24 * 3600
    earliest_public = hour + PUBLISH_DELAY
    if now < earliest_public:
        raise RuntimeError(f"hour {iso(hour)} not public until {iso(earliest_public)}")

    # 24h rounds are not on the 15-minute 1h stride; discover starts from the parquet.
    # Look back extra public hours when a single hour does not have enough populated rounds.
    lookback = 4 if competition != "1h" else 1
    extracted = {}
    pub_by_T = {}
    for back in range(lookback):
        h = hour - timedelta(hours=back)
        pub = h + PUBLISH_DELAY
        if now < pub:
            continue
        day, hh = h.strftime("%Y-%m-%d"), h.strftime("%H")
        sub_url = f"{BUCKET}/submissions/competition={competition}/date={day}/hour={hh}/asset={asset}/part-00000.parquet"
        dest = work / f"{asset}-{competition}-{day}-{hh}.parquet"
        if not dest.exists() and not head_ok(sub_url):
            continue
        sub_path = fetch(sub_url, dest)
        found = counted_starts(sub_path)
        usable_T = []
        for T, n in found.items():
            if n < 2:
                continue
            s = datetime.fromtimestamp(T, timezone.utc)
            mature_at = max(pub, s + timedelta(seconds=horizon_s))
            if now >= mature_at:
                usable_T.append(T)
                pub_by_T[T] = pub
        if not usable_T:
            continue
        # Prefer well-populated starts in this hour; take extra, trim later.
        usable_T.sort(key=lambda T: found[T], reverse=True)
        targets = set(usable_T[: max(n_rounds, 4)])
        part = extract_rounds(sub_path, targets, samples_n, sample_miners, max_points, ens_snaps)
        extracted.update(part)
        if competition == "1h" or sum(1 for T in extracted if extracted[T]["n_miners"] >= 16) >= n_rounds:
            break
    if not extracted:
        raise RuntimeError(f"no matured starts for {competition} {asset} around {iso(hour)}")

    rounds = []
    step_s = None
    n_grid = None
    for T in sorted(extracted):
        s = datetime.fromtimestamp(T, timezone.utc)
        # 24h (and 1h) realized must exist for the full horizon
        try:
            grid_ts, realized = load_prices(work, competition, asset, s, horizon_s)
        except Exception as e:
            print(f"skip prices {competition} {asset} {iso(s)}: {e}", file=sys.stderr)
            continue
        if len(realized) < 16:
            print(f"skip short grid {competition} {asset} {iso(s)} n={len(realized)}", file=sys.stderr)
            continue
        rec = extracted[T]
        # Align downsample to realized length if it matches native path length; else independent.
        idx_r = downsample_idx(len(realized), max_points)
        realized_d = take(realized, idx_r)
        # If path length != price length, still ok — client uses each series' own length.
        # Prefer matching: if native path length equals realized, reuse same idx by already having
        # downsampled paths against native n. If lengths differ, leave as-is.
        if rec["n_grid_native"] == len(realized) and len(rec["ensemble"][0]["p50"]) != len(realized_d):
            # Should not happen if we used the same max_points; fix by re-indexing is unnecessary.
            pass
        step = None
        if len(grid_ts) >= 2:
            # downsampled step is the typical gap
            gaps = [grid_ts[idx_r[i + 1]] - grid_ts[idx_r[i]] for i in range(len(idx_r) - 1)]
            step = int(round(sum(gaps) / len(gaps))) if gaps else horizon_s // max(1, len(realized_d) - 1)
        rounds.append({
            "round_start_utc": iso(s),
            "published_after_utc": iso(pub_by_T.get(T, earliest_public)),
            "n_miners": rec["n_miners"],
            "realized": realized_d,
            "realized_start": realized_d[0],
            "realized_end": realized_d[-1],
            "arrivals": rec["arrivals"],
            "ensemble": rec["ensemble"],
        })
        step_s = step_s or step
        n_grid = n_grid or len(realized_d)

    # Prefer well-populated stride rounds; keep the most recent n_rounds that have enough miners.
    rounds.sort(key=lambda r: (r["n_miners"] < 16, r["round_start_utc"]))
    # Keep best-populated, but present in chronological order for playback.
    if len(rounds) > n_rounds:
        # take the n_rounds with the most miners, breaking ties toward later starts
        ranked = sorted(rounds, key=lambda r: (r["n_miners"], r["round_start_utc"]), reverse=True)[:n_rounds]
        rounds = sorted(ranked, key=lambda r: r["round_start_utc"])
    if len(rounds) < 1:
        raise RuntimeError(f"no usable rounds for {competition} {asset} {iso(hour)}")

    return {
        "asset": asset,
        "competition": competition,
        "horizon_s": horizon_s,
        "step_s": step_s or (60 if competition == "1h" else 900),
        "n_grid": n_grid or len(rounds[0]["realized"]),
        "accept_window_s": 120,
        "rounds": rounds,
    }


def parse_panels(s: str | None):
    if not s:
        return list(DEFAULT_PANELS)
    out = []
    for part in s.split(";"):
        part = part.strip()
        if not part:
            continue
        if ":" not in part:
            raise SystemExit(f"bad --panels item {part!r}")
        comp, assets = part.split(":", 1)
        for a in assets.split(","):
            a = a.strip().upper()
            if a:
                out.append((comp.strip(), a))
    return out


def bundle(args) -> dict:
    now = utcnow()
    hour = latest_public_hour(now) if not args.hour else parse_utc(args.hour).replace(minute=0, second=0, microsecond=0)
    work = Path(args.work)
    panels = []
    used_hour = hour
    # If the latest hour is missing a core 1h asset, step back one hour once.
    for attempt in range(3):
        h = hour - timedelta(hours=attempt)
        if now < h + PUBLISH_DELAY:
            continue
        try_panels = []
        ok = True
        for comp, asset in parse_panels(args.panels):
            try:
                p = build_panel(work, comp, asset, h, args.rounds, args.samples, args.sample_miners, args.points, args.snaps, now)
                print(f"panel {comp} {asset} hour={iso(h)} rounds={len(p['rounds'])} miners={[r['n_miners'] for r in p['rounds']]}", file=sys.stderr)
                try_panels.append(p)
            except Exception as e:
                print(f"panel fail {comp} {asset} {iso(h)}: {e}", file=sys.stderr)
                if comp == "1h" and asset in ("BTC", "ETH"):
                    ok = False
                    break
        if ok and len(try_panels) >= 4:
            panels = try_panels
            used_hour = h
            break
        if len(try_panels) > len(panels):
            panels = try_panels
            used_hour = h
    if len(panels) < 4:
        raise SystemExit(f"not enough panels ({len(panels)}) to publish")

    published_after = used_hour + PUBLISH_DELAY
    out = {
        "schema": "synth-hero-replay-2",
        "kind": "matured_replay",
        "note": "Replay of fully matured rounds. Miner identities are stripped. Submissions are public only after the 25 hour 5 minute delay; this file contains no live or unmatured forecasts.",
        "generated_utc": iso(now),
        "source_hour_utc": iso(used_hour),
        "published_after_utc": iso(published_after),
        "baskets": BASKETS,
        "panels": panels,
    }
    return out


def single(args) -> dict:
    # Kept for debugging one round; still maturity-gated and anonymized.
    now = utcnow()
    start = parse_utc(args.round_start)
    hour = start.replace(minute=0, second=0, microsecond=0)
    panel = build_panel(Path(args.work), args.competition, args.asset, hour, 4, args.samples, args.sample_miners, args.points, args.snaps, now)
    # filter to the requested start if present
    want = iso(start)
    panel["rounds"] = [r for r in panel["rounds"] if r["round_start_utc"] == want] or panel["rounds"]
    return {
        "schema": "synth-hero-replay-2",
        "kind": "matured_replay",
        "note": "Replay of fully matured rounds. Miner identities are stripped. Submissions are public only after the 25 hour 5 minute delay; this file contains no live or unmatured forecasts.",
        "generated_utc": iso(now),
        "source_hour_utc": iso(hour),
        "published_after_utc": iso(hour + PUBLISH_DELAY),
        "baskets": BASKETS,
        "panels": [panel],
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bundle", action="store_true", help="build the multi-asset homepage bundle")
    ap.add_argument("--panels", default="", help="e.g. '1h:BTC,ETH,SOL,HYPE,XRP;24h:SP500'")
    ap.add_argument("--hour", default="", help="UTC hour to read (default: latest public)")
    ap.add_argument("--round-start", default="", help="single-round debug start")
    ap.add_argument("--asset", default="BTC")
    ap.add_argument("--competition", default="1h")
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", default="/tmp/hero-data")
    ap.add_argument("--rounds", type=int, default=4, help="max matured rounds kept per asset")
    ap.add_argument("--samples", type=int, default=2, help="sample paths per selected miner")
    ap.add_argument("--sample-miners", type=int, default=18)
    ap.add_argument("--points", type=int, default=31, help="max points per path after downsample")
    ap.add_argument("--snaps", type=int, default=8, help="ensemble snapshots per round")
    args = ap.parse_args()

    if not args.bundle and not args.round_start:
        args.bundle = True

    if args.bundle:
        out = bundle(args)
    else:
        out = single(args)

    blob = json.dumps(out, separators=(",", ":"))
    leak_check(blob)
    dest = Path(args.out)
    atomic_write(dest, blob)
    n_rounds = sum(len(p["rounds"]) for p in out["panels"])
    print(f"wrote {dest} {len(blob)} bytes panels={len(out['panels'])} rounds={n_rounds} hour={out['source_hour_utc']}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
