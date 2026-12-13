#!/usr/bin/env python3
"""Write /var/www/sn50/data/payouts.json: daily miner payouts for Synth (netuid 50), from on-chain emissions.

Method (all read-only chain queries, Subtensor finney; archive node only for blocks older than ~200 blocks (the public node prunes state after ~256)):
  * every tempo ("epoch") the chain stores SubtensorModule.Emission[50] = alpha paid to each UID for that epoch.
    Validators earn dividends only (Dividends>0, Incentive==0) and miners incentive only (Incentive>0, Dividends==0).
    Miner payout = Emission[uid] for UIDs with Dividends==0 (a UID with both gets Emission minus the dividend rate x its dividends).
  * an epoch's emission covers the window (previous step block, this step block]; it is split across UTC days by time overlap,
    so a day always totals ~20 epochs. Block times come from Timestamp.Now at the step blocks.
  * UID 0 (subnet owner) and UID 1 (validator) are excluded. No other UID is singled out.
  * USD = alpha x pool price (SubnetTAO / SubnetAlphaIn, now) x TAO/USD (CoinGecko, read from dashboard.json or fetched).
  * cross-check: sum of miners' alpha per day vs 50% of the subnet's total distributed emission (protocol split between incentive and dividends).
Usage: payouts_json.py [--out PATH] [--state PATH] [--days 8] [--dash PATH]
"""
import argparse, json, os, sys, tempfile, time, urllib.request, datetime

RAO = 10 ** 9
NETUID = 50
EXCLUDE = {0, 1}
DAY = 86400
LITE = "finney"
ARCHIVE = "wss://archive.chain.opentensor.ai:443"
SS = "SubtensorModule"


def log(*a):
    sys.stderr.write(" ".join(str(x) for x in a) + "\n"); sys.stderr.flush()


def load(path, default):
    try:
        return json.load(open(path))
    except Exception:
        return default


def atomic_write(path, obj, mode=0o644):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path) or ".", prefix=".payouts.")
    with os.fdopen(fd, "w") as f:
        json.dump(obj, f, separators=(",", ":"))
    os.chmod(tmp, mode)
    os.replace(tmp, path)


class Chain:
    def __init__(self):
        import bittensor as bt
        self.bt = bt
        self.lite = bt.Subtensor(LITE)
        self.arch = None

    def sub(self, recent):
        if recent:
            return self.lite.substrate
        if self.arch is None:
            self.arch = self.bt.Subtensor(ARCHIVE)
        return self.arch.substrate

    def q(self, sub, mod, name, params, blk):
        return sub.query(mod, name, params, block_hash=sub.get_block_hash(blk) if blk else None).value

    def head(self):
        return self.lite.get_current_block()


def fetch_epoch(ch, B, head):
    """Return a cache record for the epoch whose step ran at block B."""
    sub = ch.sub(head - B < 200)
    h = sub.get_block_hash(B)
    ge = lambda mod, name, params: sub.query(mod, name, params, block_hash=h).value
    last = ge(SS, "LastMechansimStepBlock", [NETUID])
    if last != B:
        raise RuntimeError(f"block {B} is not a step block (last step {last})")
    E = ge(SS, "Emission", [NETUID])
    I = ge(SS, "Incentive", [NETUID])
    D = ge(SS, "Dividends", [NETUID])
    if not E or len(E) != len(I) or len(E) != len(D):
        raise RuntimeError(f"block {B}: empty/mismatched vectors ({len(E or [])},{len(I or [])},{len(D or [])})")
    t = ge("Timestamp", "Now", []) // 1000
    hp = sub.get_block_hash(B - 1)
    prev = sub.query(SS, "LastMechansimStepBlock", [NETUID], block_hash=hp).value
    htp = sub.get_block_hash(prev)
    tp = sub.query("Timestamp", "Now", [], block_hash=htp).value // 1000
    n = len(E)
    # dividend rate from validators that earn dividends only
    dv_e = sum(E[u] for u in range(n) if D[u] > 0 and I[u] == 0)
    dv_d = sum(D[u] for u in range(n) if D[u] > 0 and I[u] == 0)
    rate = (dv_e / dv_d) if dv_d else 0.0
    miner = {}
    for u in range(n):
        if D[u] == 0:
            m = E[u]
        else:
            m = max(0, int(E[u] - rate * D[u])) if I[u] > 0 else 0
        if m > 0:
            miner[u] = m
    uids = sorted(u for u in miner if u not in EXCLUDE)
    hk = {}
    if uids:
        want = set(uids)
        for k, v in sub.query_map(SS, "Keys", [NETUID], block_hash=h, page_size=512):
            u = int(getattr(k, "value", k))
            if u in want:
                hk[u] = str(getattr(v, "value", v))
    return {"b": B, "p": prev, "t": t, "tp": tp, "e_all": sum(E), "e_miner": sum(miner.values()),
            "m": {str(u): miner[u] for u in uids}, "hk": {str(u): hk.get(u, "") for u in uids}}


def epoch_chain(ch, head, since_ts, cache):
    """Walk step blocks backwards from the newest until the window start is before since_ts."""
    sub = ch.lite.substrate
    B = sub.query(SS, "LastMechansimStepBlock", [NETUID]).value
    out = []
    while True:
        rec = cache.get(str(B))
        if rec is None:
            rec = fetch_epoch(ch, B, head)
            cache[str(B)] = rec
            log("fetched epoch", B, "t", rec["t"], "miners", len(rec["m"]))
        out.append(rec)
        if rec["tp"] <= since_ts:
            break
        B = rec["p"]
        if B <= 0:
            break
    return out


def short(hk):
    return (hk[:6] + "\u2026" + hk[-4:]) if hk and len(hk) > 12 else hk


def aggregate(recs, day_starts, alpha_usd):
    days = []
    for d0 in day_starts:
        d1 = d0 + DAY
        per = {}
        hk = {}
        tot_all = tot_miner = 0.0
        cov = 0.0
        newest = max(r["t"] for r in recs)
        for r in sorted(recs, key=lambda r: r["t"]):
            w = r["t"] - r["tp"]
            ov = min(r["t"], d1) - max(r["tp"], d0)
            if w <= 0 or ov <= 0:
                continue
            f = ov / w
            cov += ov
            tot_all += r["e_all"] * f
            tot_miner += r["e_miner"] * f
            for u, v in r["m"].items():
                key = (u, r["hk"].get(u, ""))  # a recycled UID with a new hotkey counts as a different miner
                per[key] = per.get(key, 0.0) + v * f
        complete = cov >= DAY - 1
        rows = sorted(per.items(), key=lambda kv: -kv[1])
        vals = [v / RAO for _, v in rows]
        sum_m = sum(vals)
        med = (sorted(vals)[len(vals) // 2] if len(vals) % 2 else (sorted(vals)[len(vals) // 2 - 1] + sorted(vals)[len(vals) // 2]) / 2) if vals else 0
        days.append({
            "day": datetime.datetime.fromtimestamp(d0, datetime.timezone.utc).strftime("%Y-%m-%d"),
            "complete": complete, "coverage": round(cov / DAY, 4),
            "miners_paid": len(vals), "miner_alpha": sum_m, "miner_usd": sum_m * alpha_usd,
            "top_alpha": vals[0] if vals else 0, "top_usd": (vals[0] * alpha_usd) if vals else 0,
            "median_alpha": med, "median_usd": med * alpha_usd,
            "top": [[int(k[0]), short(k[1]), v / RAO, v / RAO * alpha_usd] for k, v in rows[:30]],
            "all_usd": [round(v * alpha_usd, 4) for v in vals],
            "check": {"subnet_distributed_alpha": tot_all / RAO, "miner_pool_expected_alpha": tot_all / RAO / 2.0,
                      "miners_incl_excluded_alpha": tot_miner / RAO, "miners_listed_alpha": sum_m,
                      "diff_pct": round(100.0 * (tot_miner - tot_all / 2.0) / (tot_all / 2.0), 6) if tot_all else None},
        })
    return days


def tao_usd(dash_path):
    try:
        j = json.load(open(dash_path))
        px = float(j.get("tao_usd") or 0)
        gen = j.get("generated_utc")
        if px > 0:
            return px, (j.get("tao_usd_source") or "CoinGecko"), gen
    except Exception:
        pass
    req = urllib.request.Request("https://api.coingecko.com/api/v3/simple/price?ids=bittensor&vs_currencies=usd",
                                 headers={"User-Agent": "synth-arbos-life-payouts/1"})
    with urllib.request.urlopen(req, timeout=15) as r:
        px = float(json.load(r)["bittensor"]["usd"])
    return px, "CoinGecko", None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/var/www/sn50/data/payouts.json")
    ap.add_argument("--state", default="/var/lib/synth-payouts/epochs.json")
    ap.add_argument("--dash", default="/var/www/sn50/data/dashboard.json")
    ap.add_argument("--days", type=int, default=7)
    a = ap.parse_args()
    now = int(time.time())
    today0 = now - now % DAY
    first_day = today0 - a.days * DAY
    ch = Chain()
    head = ch.head()
    cache = load(a.state, {}).get("epochs", {})
    # the chain walk only fetches missing epochs; save progress as we go so a long first backfill can resume
    recs = []
    try:
        recs = epoch_chain(ch, head, first_day, cache)
    finally:
        atomic_write(a.state, {"epochs": {k: v for k, v in cache.items() if v["t"] >= first_day - 3 * 86400}}, 0o600)
    sub = ch.lite.substrate
    tao_in = sub.query(SS, "SubnetTAO", [NETUID]).value
    alpha_in = sub.query(SS, "SubnetAlphaIn", [NETUID]).value
    alpha_tao = tao_in / alpha_in
    px, src, px_gen = tao_usd(a.dash)
    alpha_usd = alpha_tao * px
    starts = [first_day + i * DAY for i in range(a.days + 1)]
    days = aggregate(recs, starts, alpha_usd)
    done = [d for d in days if d["complete"]]
    if not done:
        log("no complete day yet"); return 1
    latest = done[-1]["day"]
    out = {
        "schema": "synth-payouts-1",
        "generated_utc": datetime.datetime.fromtimestamp(now, datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "netuid": NETUID, "block": head, "latest_day": latest,
        "price": {"alpha_tao": alpha_tao, "tao_usd": px, "alpha_usd": alpha_usd, "tao_usd_source": src,
                  "alpha_price_source": "Subtensor pool (SubnetTAO / SubnetAlphaIn)"},
        "excluded_uids": sorted(EXCLUDE),
        "days": done,
    }
    atomic_write(a.out, out)
    d = done[-1]
    log(f"wrote {a.out}: {latest} miners={d['miners_paid']} alpha={d['miner_alpha']:.3f} usd={d['miner_usd']:.2f} top=${d['top_usd']:.2f} diff%={d['check']['diff_pct']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
