#!/usr/bin/env python3
"""Write /var/www/sn50/data/payouts.json: daily miner payouts for Synth (netuid 50), from on-chain emissions.

Method (all read-only chain queries, Subtensor finney; archive node only for blocks older than ~200 blocks (the public node prunes state after ~256)):
  * every tempo ("epoch") the chain stores SubtensorModule.Emission[50] = alpha paid to each UID for that epoch.
    Validators earn dividends only (Dividends>0, Incentive==0) and miners incentive only (Incentive>0, Dividends==0).
    Miner payout = Emission[uid] for UIDs with Dividends==0 (a UID with both gets Emission minus the dividend rate x its dividends).
  * an epoch's emission covers the window (previous step block, this step block]; it is split across UTC days by time overlap,
    so a day always totals ~20 epochs. Block times come from Timestamp.Now at the step blocks.
  * UID 0 (subnet owner) and UID 1 (validator) are excluded. No other UID is singled out.
  * an epoch whose entire miner emission went to UID 0 is reported as burned (burned_alpha, burned_epochs); those funds are not
    reassigned to miners. A longer epoch is accepted only if its exact window matches a recorded chain stall.
  * USD = alpha x pool price (SubnetTAO / SubnetAlphaIn, now) x TAO/USD (dashboard.json if fresh, else CoinGecko, else Binance TAOUSDT).
    If a price can't be read, the last good one (state file, then the previous payouts.json) is used, flagged "stale" with its timestamp,
    and an error is logged. Nothing is published with a zero/invalid price.
  * every cached epoch must have a plausible window (prev step timestamp > 0 and duration ~ blocks x 12 s); bad records are refetched.
    (SYN-88: on 2026-12-15 a record with tp=0, read from pruned state on the lite node, spread one epoch over 1970..now and every day showed ~$0.)
  * publish guard: a day is published only if its miners' alpha is ~50% of distributed emission, every window is plausible and its total is
    not a collapse vs the other days; if the latest day fails, the previous file is kept and the run exits non-zero.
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
BLOCK_S = 12
PRICE_STATE = "last_price.json"  # in the --state directory
DASH_MAX_AGE = 3 * 3600


# Recorded Finney stalls. The 2026-12-30 halt happened between blocks 9833943 and 9833944.
# On-chain Timestamp.Now changed from 06:22:48Z to 09:50:36Z between those two consecutive blocks;
# the chain then caught up, so later on-chain timestamps differ from when the blocks were observed.
# Only this exact epoch window is allowed. The remaining time must still pass the normal duration check.
KNOWN_STALLS = (
    {"p": 9833817, "b": 9834177, "tp": 1798610256, "t": 1798628160,
     "before_block": 9833943, "after_block": 9833944,
     "before_t": 1798611768, "after_t": 1798624236},
)


def window_ok(r):
    """An epoch record is usable only if its window (tp, t] is plausible for its block span (p, b]."""
    try:
        nb = int(r["b"]) - int(r["p"])
        w = int(r["t"]) - int(r["tp"])
        if not (int(r["tp"]) > 1_600_000_000 and nb > 0):
            return False
        lo, hi = 0.5 * nb * BLOCK_S, 3 * nb * BLOCK_S + 600
        if lo <= w <= hi:
            return True
        for st in KNOWN_STALLS:
            if all(r[k] == st[k] for k in ("p", "b", "tp", "t")):
                if (st["p"] <= st["before_block"] and st["after_block"] == st["before_block"] + 1
                        and st["after_block"] <= st["b"]
                        and st["tp"] <= st["before_t"] < st["after_t"] <= st["t"]):
                    stalled = st["after_t"] - st["before_t"] - BLOCK_S
                    return stalled > 0 and lo <= w - stalled <= hi
        return False
    except Exception:
        return False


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
    t = ts_at(ch, B, head)
    hp = sub.get_block_hash(B - 1)
    prev = sub.query(SS, "LastMechansimStepBlock", [NETUID], block_hash=hp).value
    # the previous step block is ~360 blocks older than B: the lite node may have pruned it (it then returns 0), so read it where it exists
    tp = ts_at(ch, prev, head)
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
    rec = {"b": B, "p": prev, "t": t, "tp": tp, "e_all": sum(E), "e_miner": sum(miner.values()),
            "m": {str(u): miner[u] for u in uids}, "hk": {str(u): hk.get(u, "") for u in uids},
            "burn_uid0": miner.get(0, 0)}
    if not window_ok(rec):
        raise RuntimeError(f"block {B}: implausible window prev={prev} t={t} tp={tp}")
    return rec


def ts_at(ch, blk, head):
    """Timestamp.Now (s) at block blk; falls back to the archive node when the lite node returns nothing/0 (pruned state)."""
    for recent in ([True, False] if head - blk < 200 else [False]):
        sub = ch.sub(recent)
        try:
            v = sub.query("Timestamp", "Now", [], block_hash=sub.get_block_hash(blk)).value
        except Exception as e:
            log("timestamp read failed at", blk, "recent" if recent else "archive", repr(e)[:200]); v = None
        if v and int(v) > 1_600_000_000_000:
            return int(v) // 1000
    raise RuntimeError(f"no timestamp for block {blk}")


def epoch_chain(ch, head, since_ts, cache):
    """Walk step blocks backwards from the newest until the window start is before since_ts."""
    sub = ch.lite.substrate
    B = sub.query(SS, "LastMechansimStepBlock", [NETUID]).value
    out = []
    while True:
        rec = cache.get(str(B))
        if rec is not None and not window_ok(rec):
            log("ERROR: cached epoch", B, "has an implausible window (tp", rec.get("tp"), "); refetching")
            rec = None
        # Older cache records did not store UID 0 separately. Reread a full-looking burn epoch once to verify its recipient.
        if rec is not None and "burn_uid0" not in rec and not rec.get("m") and rec.get("e_miner", 0) > 0:
            rec = None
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


def burned_epoch(r):
    """True when the whole miner emission of an epoch went to the burn UID 0 and no listed miner was paid."""
    b = r.get("burn_uid0", 0)
    return b > 0 and not r["m"] and b == r["e_miner"]


def aggregate(recs, day_starts, alpha_usd):
    days = []
    for d0 in day_starts:
        d1 = d0 + DAY
        per = {}
        hk = {}
        tot_all = tot_miner = 0.0
        cov = 0.0
        n_ep = 0
        bad_win = 0
        tot_burn = 0.0
        burns = []
        stalls = []
        for r in sorted(recs, key=lambda r: r["t"]):
            w = r["t"] - r["tp"]
            ov = min(r["t"], d1) - max(r["tp"], d0)
            if w <= 0 or ov <= 0:
                continue
            f = ov / w
            n_ep += 1
            bad_win += 0 if window_ok(r) else 1
            cov += ov
            tot_all += r["e_all"] * f
            tot_miner += r["e_miner"] * f
            if burned_epoch(r):
                burned = r["burn_uid0"] * f / RAO
                tot_burn += burned
                burns.append({"block": r["b"], "prev_block": r["p"], "start_utc": utc(r["tp"]), "end_utc": utc(r["t"]),
                              "uid": 0, "alpha": burned, "usd": burned * alpha_usd,
                              "epoch_alpha": r["burn_uid0"] / RAO})
            for st in KNOWN_STALLS:
                if all(r[k] == st[k] for k in ("p", "b", "tp", "t")):
                    stalls.append({"block": r["b"], "prev_block": r["p"],
                                   "halt_prev_block": st["before_block"], "resume_block": st["after_block"],
                                   "before_block_utc": utc(st["before_t"]), "resume_block_utc": utc(st["after_t"])})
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
            "complete": complete, "coverage": round(cov / DAY, 4), "epochs": n_ep, "bad_windows": bad_win,
            "miners_paid": len(vals), "miner_alpha": sum_m, "miner_usd": sum_m * alpha_usd,
            "top_alpha": vals[0] if vals else 0, "top_usd": (vals[0] * alpha_usd) if vals else 0,
            "median_alpha": med, "median_usd": med * alpha_usd,
            "burned_alpha": tot_burn, "burned_usd": tot_burn * alpha_usd, "burned_epochs": burns,
            **({"chain_stalls": stalls} if stalls else {}),
            "top": [[int(k[0]), short(k[1]), v / RAO, v / RAO * alpha_usd] for k, v in rows[:30]],
            "all_usd": [round(v * alpha_usd, 4) for v in vals],
            "check": {"subnet_distributed_alpha": tot_all / RAO, "miner_pool_expected_alpha": tot_all / RAO / 2.0,
                      "miners_incl_excluded_alpha": tot_miner / RAO, "miners_listed_alpha": sum_m,
                      "diff_pct": round(100.0 * (tot_miner - tot_all / 2.0) / (tot_all / 2.0), 6) if tot_all else None},
        })
    return days


def utc(ts):
    return datetime.datetime.fromtimestamp(int(ts), datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_utc(s):
    for fmt in ("%Y-%m-%dT%H:%M:%SZ", "%Y-%m-%dT%H:%MZ", "%Y-%m-%dT%H:%M:%S.%fZ"):
        try:
            return int(datetime.datetime.strptime(s, fmt).replace(tzinfo=datetime.timezone.utc).timestamp())
        except Exception:
            pass
    return None


def good(x):
    try:
        x = float(x)
        return x if x > 0 and x < 1e9 and x == x else None
    except Exception:
        return None


def http_json(url):
    req = urllib.request.Request(url, headers={"User-Agent": "synth-arbos-life-payouts/2"})
    with urllib.request.urlopen(req, timeout=15) as r:
        return json.load(r)


def tao_usd_live(dash_path, now):
    """(price, source, as_of_ts) from the freshest working source, or None."""
    try:
        j = json.load(open(dash_path))
        px = good(j.get("tao_usd"))
        gen = parse_utc(j.get("generated_utc") or "")
        if px and gen and now - gen <= DASH_MAX_AGE:
            return px, (j.get("tao_usd_source") or "CoinGecko") + " via dashboard.json", gen
        log("dashboard.json TAO/USD unusable (price", j.get("tao_usd"), "generated", j.get("generated_utc"), ")")
    except Exception as e:
        log("dashboard.json unreadable:", repr(e)[:200])
    for name, url, pick in (
        ("CoinGecko", "https://api.coingecko.com/api/v3/simple/price?ids=bittensor&vs_currencies=usd", lambda j: j["bittensor"]["usd"]),
        ("Binance TAOUSDT", "https://api.binance.com/api/v3/ticker/price?symbol=TAOUSDT", lambda j: j["price"]),
    ):
        try:
            px = good(pick(http_json(url)))
            if px:
                return px, name, now
            log("ERROR:", name, "returned no usable TAO/USD price")
        except Exception as e:
            log("ERROR:", name, "TAO/USD fetch failed:", repr(e)[:200])
    return None


def alpha_tao_live(ch, now):
    try:
        sub = ch.lite.substrate
        tao_in = sub.query(SS, "SubnetTAO", [NETUID]).value
        alpha_in = sub.query(SS, "SubnetAlphaIn", [NETUID]).value
        px = good(tao_in / alpha_in) if alpha_in else None
        if px:
            return px, "Subtensor pool (SubnetTAO / SubnetAlphaIn)", now
        log("ERROR: pool price unusable: SubnetTAO", tao_in, "SubnetAlphaIn", alpha_in)
    except Exception as e:
        log("ERROR: pool price read failed:", repr(e)[:200])
    return None


def last_good_prices(state_dir, prev_out):
    """Last good prices: our state file first, then the price block of the previously published payouts.json."""
    lg = load(os.path.join(state_dir, PRICE_STATE), {}) or {}
    p = (load(prev_out, {}) or {}).get("price") or {}
    gen = parse_utc((load(prev_out, {}) or {}).get("generated_utc") or "")
    if "alpha_tao" not in lg and good(p.get("alpha_tao")):
        lg["alpha_tao"] = [p["alpha_tao"], p.get("alpha_price_source") or "Subtensor pool", parse_utc(p.get("alpha_tao_as_of") or "") or gen]
    if "tao_usd" not in lg and good(p.get("tao_usd")):
        lg["tao_usd"] = [p["tao_usd"], p.get("tao_usd_source") or "CoinGecko", parse_utc(p.get("tao_usd_as_of") or "") or gen]
    return lg


def prices(ch, a, now):
    state_dir = os.path.dirname(a.state) or "."
    lg = last_good_prices(state_dir, a.out)
    out, stale = {}, []
    for key, live in (("alpha_tao", alpha_tao_live(ch, now)), ("tao_usd", tao_usd_live(a.dash, now))):
        if live:
            out[key] = list(live)
        elif lg.get(key) and good(lg[key][0]) and lg[key][2]:
            out[key] = list(lg[key])
            stale.append(key)
            log(f"ERROR: {key} unavailable; using last good {lg[key][0]} from {lg[key][1]} as of {utc(lg[key][2])}")
        else:
            raise RuntimeError(f"{key} unavailable and no last good price")
    if not stale:
        try:
            atomic_write(os.path.join(state_dir, PRICE_STATE), out, 0o600)
        except Exception as e:
            log("could not save last good prices:", repr(e)[:200])
    return out, stale


def day_ok(d, others):
    why = []
    if not (d["miners_paid"] > 0 and d["miner_alpha"] > 0 and d["miner_usd"] > 0):
        why.append("no payouts")
    if d.get("bad_windows"):
        why.append(f"{d['bad_windows']} implausible epoch windows")
    if d.get("epochs", 0) < 12:
        why.append(f"only {d.get('epochs')} epochs")
    dp = d["check"].get("diff_pct")
    if dp is None or abs(dp) > 5:
        why.append(f"miner alpha vs 50% of emission off by {dp}%")
    ref = sorted(o["miner_alpha"] for o in others if o is not d and o["miner_alpha"] > 0)
    if len(ref) >= 3 and d["miner_alpha"] < 0.2 * ref[len(ref) // 2]:
        why.append(f"total {d['miner_alpha']:.3f} alpha collapsed vs median day {ref[len(ref) // 2]:.3f}")
    return why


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
    P, stale = prices(ch, a, now)
    alpha_tao, px = P["alpha_tao"][0], P["tao_usd"][0]
    alpha_usd = alpha_tao * px
    if not good(alpha_usd):
        log("ERROR: alpha_usd invalid", alpha_usd, "- keeping the previous file"); return 1
    starts = [first_day + i * DAY for i in range(a.days + 1)]
    days = aggregate(recs, starts, alpha_usd)
    done = [d for d in days if d["complete"]]
    if not done:
        log("no complete day yet"); return 1
    keep = []
    for d in done:
        why = day_ok(d, done)
        if why:
            log("ERROR: not publishing", d["day"], "-", "; ".join(why))
        else:
            keep.append(d)
    if not keep or keep[-1]["day"] != done[-1]["day"]:
        log("ERROR: latest complete day", done[-1]["day"], "failed checks - keeping the previous", a.out); return 1
    done = keep
    latest = done[-1]["day"]
    out = {
        "schema": "synth-payouts-1",
        "generated_utc": utc(now),
        "netuid": NETUID, "block": head, "latest_day": latest,
        "price": {"alpha_tao": alpha_tao, "tao_usd": px, "alpha_usd": alpha_usd,
                  "tao_usd_source": P["tao_usd"][1], "tao_usd_as_of": utc(P["tao_usd"][2]),
                  "alpha_price_source": P["alpha_tao"][1], "alpha_tao_as_of": utc(P["alpha_tao"][2]),
                  "stale": bool(stale), "stale_fields": stale},
        "excluded_uids": sorted(EXCLUDE),
        "days": done,
    }
    atomic_write(a.out, out)
    d = done[-1]
    log(f"wrote {a.out}: {latest} miners={d['miners_paid']} alpha={d['miner_alpha']:.3f} usd={d['miner_usd']:.2f} top=${d['top_usd']:.2f} diff%={d['check']['diff_pct']} alpha_usd={alpha_usd:.4f} stale={stale}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
