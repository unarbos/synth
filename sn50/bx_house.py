"""BX house feeds (SN50 launch rule, adopted 2026-11-25). Public data only, all timestamps UTC (ms since epoch).

House model v1 (credited to nobody, conditioned on in every coalition):
  constant, the scored asset's own price (last 60 min return) and realised vol (prior 6 h of 1-min returns),
  Deribit DVOL (BTC DVOL for BTC, ETH DVOL for ETH, BTC DVOL as the crypto-wide implied vol for SOL/XRP/HYPE),
  and every forecast already published (submitted >= 24 h before the round).
LOGGED ONLY (not in the house model; kept for later leak checks): Hyperliquid funding/OI/premium, Binance funding/OI/
  basis (mark vs index), Deribit options skew and ATM term structure.

FeedCollector.poll() snapshots every feed once; each feed fails independently (a missing feed is written as
{"ok": false, "err": ...}, never blocks the others). DvolSeries gives the house value at a time with fallback:
last observation if <= DVOL_MAX_AGE_S old, else None (the house model then uses realised vol and sets dvol_missing=1).
"""
import bisect
import json
import math
import os
import time
import urllib.request
from pathlib import Path

DERIBIT = "https://www.deribit.com/api/v2/public"
HL = "https://api.hyperliquid.xyz/info"
BINANCE = "https://fapi.binance.com/fapi/v1"
ASSETS = ["BTC", "ETH", "SOL", "XRP", "HYPE"]
DVOL_CCY = {"BTC": "BTC", "ETH": "ETH", "SOL": "BTC", "XRP": "BTC", "HYPE": "BTC"}
DVOL_MAX_AGE_S = 6 * 3600
TIMEOUT = 10


def _get(url, data=None):
    req = urllib.request.Request(url, data=None if data is None else json.dumps(data).encode(),
                                 headers={"Content-Type": "application/json", "User-Agent": "sn50-bx-house/1"})
    with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
        return json.loads(r.read())


def fetch_dvol(ccy, start_ms, end_ms, resolution=60):
    """Deribit DVOL candles [(ts_ms, close)] in [start_ms, end_ms], paging via continuation."""
    out, end = [], end_ms
    while True:
        r = _get(f"{DERIBIT}/get_volatility_index_data?currency={ccy}&start_timestamp={start_ms}"
                 f"&end_timestamp={end}&resolution={resolution}")["result"]
        out += [(int(d[0]), float(d[4])) for d in r["data"]]
        c = r.get("continuation")
        if not c or c <= start_ms or not r["data"]:
            break
        end = c
    return sorted(set(out))


def _deribit_options(ccy, now_ms):
    """ATM implied-vol term structure and 25-delta-like skew proxy from the option book (mark IVs)."""
    rows = _get(f"{DERIBIT}/get_book_summary_by_currency?currency={ccy}&kind=option")["result"]
    by_exp = {}
    for r in rows:
        try:
            _, exp, strike, cp = r["instrument_name"].split("-")
            iv, und = r.get("mark_iv"), r.get("underlying_price")
            if iv is None or not und:
                continue
            by_exp.setdefault(exp, []).append((float(strike), cp, float(iv), float(und)))
        except ValueError:
            continue
    term, skew = {}, {}
    for exp, L in by_exp.items():
        und = L[0][3]
        atm = min(L, key=lambda x: abs(math.log(x[0] / und)))
        term[exp] = atm[2]
        puts = [x for x in L if x[1] == "P" and 0.85 <= x[0] / und <= 0.95]
        calls = [x for x in L if x[1] == "C" and 1.05 <= x[0] / und <= 1.15]
        if puts and calls:
            skew[exp] = sum(x[2] for x in puts) / len(puts) - sum(x[2] for x in calls) / len(calls)
    return {"atm_iv_by_expiry": term, "put_minus_call_iv_10pct_otm": skew}


class FeedCollector:
    """One snapshot of every house and logged feed. Never raises; each feed has its own ok/err."""

    def __init__(self, out_dir):
        self.out = Path(out_dir)

    def _try(self, fn):
        try:
            return {"ok": True, **fn()}
        except Exception as e:  # missing feed: record and keep going
            return {"ok": False, "err": f"{type(e).__name__}: {str(e)[:200]}"}

    def poll(self, now_ms=None):
        now_ms = now_ms or int(time.time() * 1000)
        snap = {"ts_ms": now_ms, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now_ms / 1000))}
        for ccy in ("BTC", "ETH"):
            snap[f"dvol_{ccy}"] = self._try(lambda c=ccy: {"v": fetch_dvol(c, now_ms - 10 * 60_000, now_ms)[-1][1]})
            snap[f"deribit_opt_{ccy}"] = self._try(lambda c=ccy: _deribit_options(c, now_ms))

        def hl():
            meta, ctx = _get(HL, {"type": "metaAndAssetCtxs"})
            names = [u["name"] for u in meta["universe"]]
            return {a: {k: ctx[names.index(a)].get(k) for k in ("funding", "openInterest", "premium", "oraclePx", "markPx")}
                    for a in ASSETS if a in names}
        snap["hyperliquid"] = self._try(hl)

        def bn():
            d = {}
            for a in ASSETS:
                try:
                    p = _get(f"{BINANCE}/premiumIndex?symbol={a}USDT")
                    oi = _get(f"{BINANCE}/openInterest?symbol={a}USDT")
                    mk, ix = float(p["markPrice"]), float(p["indexPrice"])
                    d[a] = {"funding": p["lastFundingRate"], "openInterest": oi["openInterest"], "mark": mk, "index": ix,
                            "basis": mk / ix - 1 if ix else None}
                except Exception as e:
                    d[a] = {"err": f"{type(e).__name__}"}
            return d
        snap["binance"] = self._try(bn)
        return snap

    def write(self, snap):
        day = time.strftime("%Y-%m-%d", time.gmtime(snap["ts_ms"] / 1000))
        p = self.out / "feeds" / f"{day}.jsonl"
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "a") as f:
            f.write(json.dumps(snap, separators=(",", ":")) + "\n")


class DvolSeries:
    """Point-in-time DVOL lookup with fallback. Only observations at or before t are used (no look-ahead)."""

    def __init__(self, points=None):
        self.t, self.v = [], []
        for t, v in sorted(points or []):
            self.add(t, v)

    def add(self, t_ms, v):
        if self.t and t_ms <= self.t[-1]:
            if t_ms == self.t[-1]:
                self.v[-1] = v
            return
        self.t.append(int(t_ms)); self.v.append(float(v))

    def at(self, t_ms, max_age_s=DVOL_MAX_AGE_S):
        i = bisect.bisect_right(self.t, t_ms) - 1
        if i < 0 or t_ms - self.t[i] > max_age_s * 1000:
            return None
        return self.v[i]

    @classmethod
    def load_dir(cls, out_dir, ccy):
        """Backfill file (dvol_{ccy}.json, [[ts_ms, close], ...]) plus every logged snapshot."""
        pts = []
        bf = Path(out_dir) / f"dvol_{ccy}.json"
        if bf.exists():
            pts += [tuple(x) for x in json.loads(bf.read_text())]
        for f in sorted((Path(out_dir) / "feeds").glob("*.jsonl")) if (Path(out_dir) / "feeds").exists() else []:
            for line in open(f):
                try:
                    s = json.loads(line); d = s.get(f"dvol_{ccy}", {})
                    if d.get("ok"):
                        pts.append((s["ts_ms"], d["v"]))
                except Exception:
                    continue
        return cls(pts)


def backfill_dvol(out_dir, start_ms, end_ms):
    for ccy in ("BTC", "ETH"):
        p = Path(out_dir) / f"dvol_{ccy}.json"
        old = [tuple(x) for x in json.loads(p.read_text())] if p.exists() else []
        new = fetch_dvol(ccy, start_ms, end_ms)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(sorted(set(old) | set(new))))


if __name__ == "__main__":  # one-off: python -m sn50.bx_house OUT_DIR [days_back]
    import sys
    od = sys.argv[1]; days = float(sys.argv[2]) if len(sys.argv) > 2 else 7
    now = int(time.time() * 1000)
    backfill_dvol(od, now - int(days * 86400_000), now)
    fc = FeedCollector(od); s = fc.poll(); fc.write(s)
    print(json.dumps({k: (v.get("ok") if isinstance(v, dict) else v) for k, v in s.items()}))
