#!/usr/bin/env python3
"""Write /var/www/sn50/paper/equity.json from the paper trader's SQLite file (read-only open).

Public, static, ~15 kB. Hourly points (last mark in each UTC hour) of return since start for three books.
Reads only table `marks` and `summary`; never opens the DB for writing; no keys, no network.
Usage: paper_equity_json.py [--db PATH] [--out PATH]
"""
import argparse, json, os, sqlite3, sys, time, tempfile
BOOKS = [("ensemble", "Miner ensemble"), ("house", "House model only"), ("hold_btc", "Hold BTC")]
START_EQUITY = 1000000.0

def build(db):
    c = sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=20)
    out = {"schema": "synth-paper-1", "mode": "paper: simulated fills on public data, no real orders",
           "start_equity_usd": START_EQUITY, "books": {}}
    for book, label in BOOKS:
        rows = c.execute("SELECT ts, equity FROM marks WHERE book=? ORDER BY ts", (book,)).fetchall()
        if not rows:
            continue
        hourly = {}
        for ts, eq in rows:
            hourly[int(ts) // 3600 * 3600] = float(eq)
        ts_l = sorted(hourly)
        out["books"][book] = {"label": label, "t": ts_l,
                              "r": [round(hourly[t] / START_EQUITY - 1, 5) for t in ts_l],
                              "last_t": int(rows[-1][0]), "last_r": round(float(rows[-1][1]) / START_EQUITY - 1, 5)}
    if "ensemble" not in out["books"]:
        raise SystemExit("no ensemble book in marks; refusing to write")
    out["start_utc"] = time.strftime("%Y-%m-%dT%H:%MZ", time.gmtime(out["books"]["ensemble"]["t"][0]))
    out["generated_utc"] = time.strftime("%Y-%m-%dT%H:%MZ", time.gmtime())
    out["data_as_of_utc"] = time.strftime("%Y-%m-%dT%H:%MZ", time.gmtime(out["books"]["ensemble"]["last_t"]))
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="/var/lib/sn50-paper/paper.sqlite")
    ap.add_argument("--out", default="/var/www/sn50/paper/equity.json")
    a = ap.parse_args()
    d = build(a.db)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(a.out), prefix=".equity.")
    with os.fdopen(fd, "w") as f:
        json.dump(d, f, separators=(",", ":"))
    os.chmod(tmp, 0o644)
    os.replace(tmp, a.out)

if __name__ == "__main__":
    main()
