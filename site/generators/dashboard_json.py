#!/usr/bin/env python3
"""Write /var/www/sn50/data/dashboard.json from the Grafana metrics SQLite (read-only open).

Public, no miner IDs, no hostnames, no paths. Hourly series for the last 14 days.
Usage: dashboard_json.py [--db PATH] [--out PATH] [--skill PATH]
"""
import argparse, calendar, json, os, sqlite3, sys, time, tempfile, urllib.error, urllib.request

DAY = 14 * 86400
# min_burn for netuid 50 was set from 0.8 to 0 at this block/time; burn then
# decays toward 0 with a 1000-block half-life, unless a registration lifts it.
MIN_BURN_ZERO_BLOCK = 9650370
MIN_BURN_ZERO_TS = calendar.timegm(time.strptime("2026-12-04T18:24:00", "%Y-%m-%dT%H:%M:%S"))
HALF_LIFE_BLOCKS = 1000
BLOCK_S = 12.0
FLOOR_TAO_BEFORE = 0.8
RAO = 1_000_000_000
RPCS = (
    "https://entrypoint-finney.opentensor.ai",
    "https://entrypoint.finney.opentensor.ai:443",
    "https://api.subquery.network/rpc/bittensor",
)
CG_CHART = "https://api.coingecko.com/api/v3/coins/bittensor/market_chart?vs_currency=usd&days=8"
CG_PRICE = "https://api.coingecko.com/api/v3/simple/price?ids=bittensor&vs_currencies=usd"


def _http_json(url, timeout=20, data=None, headers=None):
    h = {"User-Agent": "synth-arbos-life-dashboard/1", "Accept": "application/json"}
    if headers:
        h.update(headers)
    req = urllib.request.Request(url, data=data, headers=h)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def load_cache(path):
    if path and os.path.isfile(path):
        try:
            return json.load(open(path))
        except Exception:
            return {}
    return {}


def save_cache(path, obj):
    if not path:
        return
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path) or ".", prefix=".reg-cache.")
    with os.fdopen(fd, "w") as f:
        json.dump(obj, f, separators=(",", ":"))
    os.chmod(tmp, 0o644)
    os.replace(tmp, path)


def fetch_tao_usd_series(cache, now):
    """Hourly TAO/USD from CoinGecko, cached ~1h. Returns (ts, px) list and last px."""
    prices = (cache.get("tao_usd_series") or [])
    fetched = int(cache.get("tao_usd_fetched") or 0)
    if now - fetched > 3500 or len(prices) < 8:
        try:
            j = _http_json(CG_CHART, timeout=25)
            rows = []
            for ms, px in j.get("prices") or []:
                if px and px > 0:
                    rows.append((int(ms / 1000), float(px)))
            if rows:
                prices = rows
                cache["tao_usd_series"] = prices
                cache["tao_usd_fetched"] = now
                cache["tao_usd_source"] = "CoinGecko"
        except Exception as e:
            sys.stderr.write(f"reg-cost: CoinGecko chart failed: {e}\n")
    last = prices[-1][1] if prices else cache.get("tao_usd")
    try:
        j = _http_json(CG_PRICE, timeout=12)
        px = float(((j or {}).get("bittensor") or {}).get("usd") or 0)
        if px > 0:
            last = px
            cache["tao_usd"] = px
            cache["tao_usd_source"] = "CoinGecko"
    except Exception as e:
        sys.stderr.write(f"reg-cost: CoinGecko price failed: {e}\n")
    return prices, (float(last) if last else None)


def tao_usd_at(series, t, last=None):
    if not series:
        return last
    # last price with ts <= t, else first, else last known
    lo, hi = 0, len(series) - 1
    if t <= series[0][0]:
        return series[0][1]
    if t >= series[hi][0]:
        return series[hi][1]
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if series[mid][0] <= t:
            lo = mid
        else:
            hi = mid
    return series[lo][1]


def rpc_json(method, params=None):
    body = json.dumps({"id": 1, "jsonrpc": "2.0", "method": method, "params": params or []}).encode()
    last_err = None
    for url in RPCS:
        try:
            return _http_json(url, timeout=12, data=body, headers={"Content-Type": "application/json"})
        except Exception as e:
            last_err = e
            continue
    if last_err:
        raise last_err
    return None


def decode_u64(hexv):
    if not hexv or hexv == "0x":
        return None
    h = hexv[2:] if hexv.startswith("0x") else hexv
    if len(h) % 2:
        h = "0" + h
    b = bytes.fromhex(h)
    # SCALE compact or little-endian u64 in 8 bytes for plain u64 storage
    if len(b) >= 8:
        return int.from_bytes(b[:8], "little")
    return int.from_bytes(b, "little")


# SubtensorModule.Burn(netuid 50): Twox128("SubtensorModule") ++ Twox128("Burn")
# ++ Identity(u16 LE 50). The map uses Identity, not Twox64Concat — the previous
# precomputed key was truncated/wrong and state_getStorage always missed.
BURN_KEY_NETUID_50 = "0x658faa385070e074c85bf6b568cf055501be1755d08418802946bca51b6863253200"

def fetch_current_burn_and_block():
    """Return (burn_tao, block, source) or (None, None, None)."""
    try:
        hdr = rpc_json("chain_getHeader")
        num_hex = ((hdr or {}).get("result") or {}).get("number")
        block = int(num_hex, 16) if num_hex else None
    except Exception as e:
        sys.stderr.write(f"reg-cost: header failed: {e}\n")
        block = None
    # Try several storage keys / methods
    keys = [BURN_KEY_NETUID_50]
    try:
        # Also try state_getStorage with standard metadata if the precomputed key fails
        for key in keys:
            j = rpc_json("state_getStorage", [key])
            raw = (j or {}).get("result")
            rao = decode_u64(raw) if raw else None
            if rao is not None:
                return rao / RAO, block, "Subtensor Burn (netuid 50)"
    except Exception as e:
        sys.stderr.write(f"reg-cost: Burn storage failed: {e}\n")
    return None, block, None


def modeled_burn(ts, block=None):
    """0.8 TAO floor until min_burn went to 0, then half-life decay of 1000 blocks."""
    if ts <= MIN_BURN_ZERO_TS:
        return FLOOR_TAO_BEFORE
    if block is not None and block >= MIN_BURN_ZERO_BLOCK:
        db = block - MIN_BURN_ZERO_BLOCK
    else:
        db = (ts - MIN_BURN_ZERO_TS) / BLOCK_S
    if db <= 0:
        return FLOOR_TAO_BEFORE
    return FLOOR_TAO_BEFORE * (0.5 ** (db / HALF_LIFE_BLOCKS))


def build_reg_cost(now, since, cache, observed_burn=None, observed_block=None):
    series, last_px = fetch_tao_usd_series(cache, now)
    burn, block, burn_src = fetch_current_burn_and_block()
    if observed_burn is not None:
        burn = observed_burn
    if observed_block is not None:
        block = observed_block
    if burn is None:
        burn = modeled_burn(now, block)
        burn_src = burn_src or "modeled (0.8 TAO floor until block 9650370, then 1000-block half-life)"
    if last_px is None:
        last_px = cache.get("tao_usd")
    # USD is always burn_TAO × TAO/USD (CoinGecko). Never a stored usd alone.
    usd_now = (burn * last_px) if (burn is not None and last_px) else None

    SAMPLE_KEEP_S = 300  # 5-min published cadence after min_burn → 0

    def point_usd(ts, burn_tao=None, tao_usd=None):
        b = FLOOR_TAO_BEFORE if burn_tao is None else burn_tao
        if burn_tao is None:
            b = modeled_burn(ts, None)
        px = tao_usd if tao_usd else tao_usd_at(series, ts, last_px)
        if not px:
            return None
        return b * px, b, px

    samples = list(cache.get("samples") or [])
    recomputed = []
    for s in samples:
        ts = s.get("t")
        if not ts:
            continue
        b = s.get("burn_tao")
        px = s.get("tao_usd")
        if px is None:
            px = tao_usd_at(series, int(ts), last_px)
        if b is None:
            b = modeled_burn(int(ts), s.get("block"))
        if b is None or not px:
            continue
        # Recompute USD from the point's burn and the TAO price at that time
        # (current CoinGecko spot only if no historical price exists).
        recomputed.append({
            "t": int(ts),
            "usd": float(b) * float(px),
            "burn_tao": float(b),
            "tao_usd": float(px),
            "block": s.get("block"),
        })
    if usd_now is not None:
        recomputed.append({"t": int(now), "usd": usd_now, "burn_tao": burn, "tao_usd": last_px, "block": block})
    cut = now - 3 * 86400
    recomputed = [s for s in recomputed if s["t"] >= cut]
    recomputed.sort(key=lambda s: s["t"])
    cache["samples"] = recomputed
    samples = recomputed

    # Published series: hourly on the pre-change plateau, then 5-min points
    # from the min_burn → 0 instant so the genuine decay is a curve, not a
    # 1-min hairball crushed into a one-pixel cliff. Overlay observed samples.
    by_t = {}
    t = (int(since) // 3600) * 3600
    zero_hour = (int(MIN_BURN_ZERO_TS) // 3600) * 3600
    while t <= zero_hour:
        pt = point_usd(t)
        if pt:
            by_t[t] = pt[0]
        t += 3600
    # 5-min modeled points only until the first observed sample, so the
    # gap between min_burn → 0 and when we started recording is filled,
    # and later we don't mix a stale chart price with live spot samples.
    t = int(MIN_BURN_ZERO_TS)
    first_s = min((s["t"] for s in samples), default=int(now) + 1)
    while t < first_s:
        pt = point_usd(t)
        if pt:
            by_t[t] = pt[0]
        t += SAMPLE_KEEP_S
    # Bucket by wall-clock 5-min, not a sliding "300s since last kept"
    # timestamp: replacing the kept point's t would otherwise reset the
    # window every minute and collapse the series to a single last sample.
    thinned = []
    for s in samples:
        if not thinned or s["t"] // SAMPLE_KEEP_S != thinned[-1]["t"] // SAMPLE_KEEP_S:
            thinned.append(s)
        else:
            thinned[-1] = s
    if samples and (not thinned or thinned[-1]["t"] != samples[-1]["t"]):
        thinned.append(samples[-1])
    for s in thinned:
        by_t[int(s["t"])] = s["usd"]
    if usd_now is not None:
        by_t[int(now)] = usd_now
    ts = sorted(by_t)
    ys = [by_t[x] for x in ts]

    cache["burn_tao"] = burn
    cache["block"] = block
    cache["reg_cost_usd"] = usd_now
    cache["burn_source"] = burn_src
    cache["updated"] = now

    return {
        "series": {"t": ts, "y": ys},
        "reg_cost_usd": usd_now,
        "burn_tao": burn,
        "tao_usd": last_px,
        "block": block,
        "burn_source": burn_src,
        "tao_usd_source": cache.get("tao_usd_source") or "CoinGecko",
        "min_burn_zero_block": MIN_BURN_ZERO_BLOCK,
    }

def utc(ts):
    return time.strftime("%Y-%m-%dT%H:%MZ", time.gmtime(int(ts)))

def hourly(rows):
    """rows: (ts, value) -> (hours, values), last point kept per UTC hour."""
    h = {}
    for ts, v in rows:
        if ts is None or v is None:
            continue
        h[int(ts) // 3600 * 3600] = v
    t = sorted(h)
    return t, [h[x] for x in t]

def one(c, sql, args=()):
    r = c.execute(sql, args).fetchone()
    return r[0] if r else None

def build(db, skill_path, cache_path=None):
    c = sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=30)
    now = int(time.time())
    CLEAN = 1795824000
    since = max(now - DAY, CLEAN)

    earners, submitting = {}, {}
    for ts, e, s in c.execute(
        "SELECT (ts/3600)*3600, SUM(CASE WHEN weight>0 THEN 1 ELSE 0 END), "
        "SUM(CASE WHEN coverage>0 THEN 1 ELSE 0 END) FROM miner_hist "
        "WHERE ts IN (SELECT MAX(ts) FROM miner_hist WHERE ts>=? GROUP BY (ts/3600)*3600) "
        "GROUP BY 1 ORDER BY 1",
        (since,),
    ):
        # Skip hours where every UID looks like an earner (a known scrape artefact: spikes of 255–256).
        ev, sv = int(e or 0), int(s or 0)
        if ev and ev < 200:
            earners[int(ts)] = ev
        if sv > 0:
            submitting[int(ts)] = sv

    acc = {}
    for ts, n in c.execute(
        "SELECT ts, accepted FROM submit_http WHERE ts>=? ORDER BY ts",
        (since,),
    ):
        acc[int(ts)] = int(n or 0)

    uniq = {}
    for ts, n in c.execute(
        "SELECT ts, n_hotkeys FROM submit_unique_hour WHERE ts>=? ORDER BY ts",
        (since,),
    ):
        uniq[int(ts)] = int(n or 0)

    a1, a24 = {}, {}
    for ts, pot, n in c.execute(
        "SELECT (ts/3600)*3600, pot, SUM(n_accepted) FROM rounds WHERE ts>=? GROUP BY 1, 2 ORDER BY 1",
        (since,),
    ):
        (a1 if pot == "1h" else a24).setdefault(int(ts), 0)
        if pot == "1h":
            a1[int(ts)] = int(n or 0)
        else:
            a24[int(ts)] = int(n or 0)

    def pack(d):
        t = sorted(d)
        return {"t": t, "y": [d[x] for x in t]}

    def complete(d, lag_s=0):
        """Drop the still-open UTC hour, plus lag_s, so last points are finished hours.
        1h forecast pots need the following hour to score; 24h pots need ~25h."""
        if not d:
            return d
        cutoff = (now // 3600 * 3600) - lag_s
        c = {k: v for k, v in d.items() if k < cutoff}
        return c or d

    price_lag = one(c, "SELECT CAST(v AS INTEGER) FROM meta WHERE k='price_lag_s'")
    def last(d, fallback=None):
        return int(d[max(d)]) if d else fallback
    # "now" figures can include the current hour; chart series use complete hours only.
    earners_now = last(earners, one(c, "SELECT CAST(v AS INTEGER) FROM meta WHERE k='published_earners'"))
    submitting_now = last(submitting)
    unique_now = last(complete(uniq))
    accepted_last_hour = last(complete(acc))
    earners, submitting = complete(earners), complete(submitting)
    acc, uniq = complete(acc), complete(uniq)
    a1, a24 = complete(a1, 3600), complete(a24, 24 * 3600)

    weights_ts = one(c, "SELECT MAX(ts) FROM weights_hist")
    prices_ts = one(c, "SELECT MAX(ts) FROM prices")

    skill_asof = None
    if skill_path and os.path.isfile(skill_path):
        try:
            skill_asof = json.load(open(skill_path)).get("data_as_of_utc")
        except Exception:
            skill_asof = None

    data_as_of = max([i for i in (weights_ts, prices_ts, (max(earners) if earners else None)) if i] or [now])
    out = {
        "schema": "synth-dash-1",
        "generated_utc": utc(now),
        "data_as_of_utc": utc(data_as_of),
        "earners_now": int(earners_now or 0),
        "submitting_now": int(submitting_now or 0),
        "unique_now": int(unique_now or 0),
        "accepted_last_hour": accepted_last_hour,
        "price_lag_s": int(price_lag) if price_lag is not None else (int(now - prices_ts) if prices_ts else None),
        "prices_at_utc": utc(prices_ts) if prices_ts else None,
        "weights_at_utc": utc(weights_ts) if weights_ts else None,
        "skill_as_of_utc": skill_asof,
        "series": {
            "earners": pack(earners),
            "submitting": pack(submitting),
            "accepted": pack(acc),
            "unique": pack(uniq),
            "accepted_1h": pack(a1),
            "accepted_24h": pack(a24),
        },
    }
    cache_path = cache_path or os.path.join(os.path.dirname(os.environ.get("REG_COST_CACHE") or "/var/www/sn50/data/dashboard.json"), "reg-cost-cache.json")
    cache = load_cache(cache_path)
    try:
        reg = build_reg_cost(now, since, cache)
        save_cache(cache_path, cache)
        if reg["series"]["t"]:
            out["series"]["reg_cost_usd"] = {"t": reg["series"]["t"], "y": reg["series"]["y"]}
            out["reg_cost_usd"] = reg["reg_cost_usd"]
            out["burn_tao"] = reg["burn_tao"]
            out["tao_usd"] = reg["tao_usd"]
            out["burn_source"] = reg["burn_source"]
            out["tao_usd_source"] = reg["tao_usd_source"]
            out["min_burn_zero_block"] = reg["min_burn_zero_block"]
            if reg.get("block") is not None:
                out["block"] = reg["block"]
    except Exception as e:
        sys.stderr.write("reg-cost: attach failed: %s\n" % e)
        # Keep a previously published series if the refresh fails.
        prev = cache.get("last_pub")
        if prev and prev.get("t"):
            out["series"]["reg_cost_usd"] = {"t": prev["t"], "y": prev["y"]}
            out["reg_cost_usd"] = cache.get("reg_cost_usd")
            out["burn_tao"] = cache.get("burn_tao")
            out["tao_usd"] = cache.get("tao_usd")
            out["burn_source"] = cache.get("burn_source")
            out["tao_usd_source"] = cache.get("tao_usd_source")
            out["min_burn_zero_block"] = MIN_BURN_ZERO_BLOCK
            if cache.get("block") is not None:
                out["block"] = cache.get("block")
    if out["series"].get("reg_cost_usd") and out["series"]["reg_cost_usd"].get("t"):
        cache["last_pub"] = out["series"]["reg_cost_usd"]
        try:
            save_cache(cache_path, cache)
        except Exception:
            pass
    if not out["series"]["earners"]["t"]:
        raise SystemExit("no earners series; refusing to write")
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="/var/lib/sn50-grafana/sn50.sqlite")
    ap.add_argument("--out", default="/var/www/sn50/data/dashboard.json")
    ap.add_argument("--skill", default="/var/www/sn50/skill/skill.json")
    ap.add_argument("--cache", default="/var/www/sn50/data/reg-cost-cache.json")
    a = ap.parse_args()
    d = build(a.db, a.skill, a.cache)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(a.out) or ".", prefix=".dash.")
    with os.fdopen(fd, "w") as f:
        json.dump(d, f, separators=(",", ":"))
    os.chmod(tmp, 0o644)
    os.replace(tmp, a.out)

if __name__ == "__main__":
    main()
