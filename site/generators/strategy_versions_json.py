#!/usr/bin/env python3
"""Export per-version forward + backtest performance JSON for synth.arbos.life.

Reads only SQLite databases in read-only URI mode and optional backtests JSON;
never writes to any DB; no keys, no network. Outputs compact static JSON atomically.

Usage:
  python3 site/generators/strategy_versions_json.py \
    [--db /var/lib/sn50-strategy/strategy.sqlite] \
    [--legacy-paper-db /var/lib/sn50-paper/paper.sqlite] \
    [--backtests /srv/sn50/strategy-runner/backtests.json] \
    [--out /var/www/sn50/paper/versions.json] \
    [--fills-dir /var/www/sn50/paper/fills]
"""
from __future__ import annotations

import argparse
import calendar
import csv
import json
import math
import os
import sqlite3
import tempfile
import time
from typing import Any

GITHUB_REPO_URL = "https://github.com/unarbos/synth"
V0_META = {
    "version": "v0_baseline",
    "name": "v0 Baseline (Hourly Ensemble Taker)",
    "description": (
        "Live SN50 baseline: hourly 1h-ensemble z-score rebalance on BTC/ETH/SOL/XRP/HYPE "
        "with hysteresis (z_min=0.01, z_exit=0.005, z_full=0.02), 25% asset cap, 100% gross cap."
    ),
    "source_path": "strategy/strategies/v0_baseline.py",
    "github_url": f"{GITHUB_REPO_URL}/blob/main/strategy/strategies/v0_baseline.py",
}


def _compute_hourly_and_metrics(
    rows: list[tuple[int, float, float, float, float, float, int]],
    start_equity: float,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """rows: [(ts, equity, gross_pnl, fees, funding, turnover, n_trades), ...] sorted by ts."""
    hourly: dict[int, float] = {}
    peak = start_equity
    max_dd = 0.0
    for ts, eq, *_ in rows:
        if eq > peak:
            peak = eq
        if peak > 0:
            dd = (peak - eq) / peak
            if dd > max_dd:
                max_dd = dd
        hourly[(int(ts) // 3600) * 3600] = float(eq)

    ts_sorted = sorted(hourly)
    rets: list[float] = []
    for t0, t1 in zip(ts_sorted[:-1], ts_sorted[1:]):
        e0, e1 = hourly[t0], hourly[t1]
        if e0 > 0:
            rets.append(e1 / e0 - 1.0)

    sharpe: float | None = None
    if len(rets) >= 2:
        mean_r = sum(rets) / len(rets)
        var_r = sum((r - mean_r) ** 2 for r in rets) / (len(rets) - 1)
        std_r = math.sqrt(var_r)
        if std_r > 1e-12:
            sharpe = round((mean_r / std_r) * math.sqrt(8760.0), 3)

    last_ts, last_eq, last_gross, last_fees, last_funding, last_turnover, last_trades = rows[-1]
    net_pnl = last_eq - start_equity
    series = {
        "t": ts_sorted,
        "r": [round(hourly[t] / start_equity - 1.0, 5) for t in ts_sorted],
        "last_t": int(last_ts),
        "last_r": round(last_eq / start_equity - 1.0, 5),
    }
    metrics = {
        "equity": round(last_eq, 2),
        "net_pnl": round(net_pnl, 2),
        "return_pct": round(net_pnl / start_equity, 5) if start_equity > 0 else 0.0,
        "sharpe": sharpe,
        "max_dd": round(max_dd, 5),
        "gross_pnl": round(last_gross, 2),
        "fees": round(last_fees, 2),
        "funding": round(last_funding, 2),
        "turnover": round(last_turnover, 2),
        "n_trades": int(last_trades),
        "n_hours": len(ts_sorted),
    }
    return series, metrics


def _load_from_strategy_db(db_path: str) -> list[dict[str, Any]]:
    if not db_path or not os.path.exists(db_path):
        return []
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=20)
    try:
        metas = conn.execute(
            """SELECT version, name, description, source_path, github_url, live_since_utc,
                      started_ts, start_equity
               FROM strategy_meta ORDER BY started_ts ASC, version ASC"""
        ).fetchall()
        versions: list[dict[str, Any]] = []
        for version, name, desc, src_path, gh_url, live_since, started_ts, start_eq in metas:
            rows = conn.execute(
                """SELECT ts, equity, gross_pnl, fees, funding, turnover, n_trades
                   FROM marks WHERE version=? ORDER BY ts ASC""",
                (version,),
            ).fetchall()
            if not rows:
                continue
            series, metrics = _compute_hourly_and_metrics(rows, float(start_eq))
            versions.append({
                "version": version,
                "name": name,
                "description": desc,
                "source_path": src_path,
                "github_url": gh_url,
                "live_since_utc": live_since,
                "start_equity_usd": float(start_eq),
                "source": "strategy_runner",
                "metrics": metrics,
                "series": series,
            })
        return versions
    finally:
        conn.close()


def _load_legacy_v0(legacy_db_path: str) -> dict[str, Any] | None:
    if not legacy_db_path or not os.path.exists(legacy_db_path):
        return None
    conn = sqlite3.connect(f"file:{legacy_db_path}?mode=ro", uri=True, timeout=20)
    try:
        start_eq = 1_000_000.0
        rows_raw = conn.execute(
            """SELECT ts, equity, fees, funding, turnover
               FROM marks WHERE book='ensemble' ORDER BY ts ASC"""
        ).fetchall()
        if not rows_raw:
            return None
        n_trades_row = conn.execute(
            "SELECT n_trades FROM book_state WHERE book='ensemble'"
        ).fetchone()
        n_trades = int(n_trades_row[0]) if n_trades_row else 0
        rows = [
            (
                int(ts),
                float(eq),
                (float(eq) - start_eq) + float(fees) - float(funding),
                float(fees),
                float(funding),
                float(turnover),
                n_trades,
            )
            for ts, eq, fees, funding, turnover in rows_raw
        ]
        series, metrics = _compute_hourly_and_metrics(rows, start_eq)
        first_ts = int(rows[0][0])
        return {
            **V0_META,
            "live_since_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(first_ts)),
            "start_equity_usd": start_eq,
            "source": "legacy_paper_book",
            "metrics": metrics,
            "series": series,
        }
    finally:
        conn.close()


def _load_backtests(backtests_path: str | None) -> list[dict[str, Any]]:
    if not backtests_path or not os.path.exists(backtests_path):
        return []
    with open(backtests_path) as f:
        data = json.load(f)
    out: list[dict[str, Any]] = []
    for entry in data.get("versions", []):
        if not isinstance(entry, dict) or not entry.get("version"):
            continue
        ver = dict(entry)
        name = str(ver.get("name", ver["version"]))
        if "(Backtest" not in name:
            ver["name"] = f"{name} (Backtest)"
        ver["source"] = "backtest"
        out.append(ver)
    return out


def _stitch_backtest_and_live(bt: dict[str, Any], live: dict[str, Any]) -> dict[str, Any]:
    """Stitch historical backtest series into live forward runner marks.

    Live returns are rebased at the stitch point: the live growth applied after
    last_bt_t is live_equity(t) / live_equity(stitch), where the stitch equity is
    the live book's equity at the last live hour <= last_bt_t. If the live book
    starts after last_bt_t (e.g. after a book reset), the stitch equity is the live
    book's own start equity, so the live curve is chained from its new start.
    """
    bt_s = bt["series"]
    lv_s = live["series"]
    bt_t: list[int] = list(bt_s["t"])
    bt_r: list[float] = list(bt_s["r"])
    last_bt_t = bt_t[-1] if bt_t else 0
    base_mult = 1.0 + (bt_r[-1] if bt_r else 0.0)

    stitch_mult = 1.0  # live equity multiple vs live start at the stitch point
    for t, r in zip(lv_s["t"], lv_s["r"]):
        if t <= last_bt_t:
            stitch_mult = 1.0 + r
        else:
            break
    if stitch_mult <= 0:
        stitch_mult = 1.0

    merged_t = list(bt_t)
    merged_r = list(bt_r)
    for t, r in zip(lv_s["t"], lv_s["r"]):
        if t > last_bt_t:
            merged_t.append(t)
            merged_r.append(round(base_mult * (1.0 + r) / stitch_mult - 1.0, 5))

    base_name = str(live.get("name") or bt.get("name") or bt["version"]).replace(" (Backtest)", "")
    return {
        **bt,
        "name": f"{base_name} (Backtest -> Live)",
        "source": "backtest_to_live",
        "live_since_utc": live.get("live_since_utc", bt.get("live_since_utc")),
        "series": {
            "t": merged_t,
            "r": merged_r,
            "last_t": max(int(bt_s.get("last_t", 0)), int(lv_s.get("last_t", 0))),
            "last_r": merged_r[-1] if merged_r else 0.0,
        },
        "live_metrics": live["metrics"],
    }


FILL_COLUMNS = ("ts", "asset", "side", "liquidity", "qty", "price", "mid", "notional", "fee", "slip_bps")


def export_fills(db_path: str, fills_dir: str) -> dict[str, str]:
    """Write one CSV of paper fills per version; return {version: public relative URL}."""
    if not db_path or not os.path.exists(db_path):
        return {}
    os.makedirs(fills_dir, exist_ok=True)
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=20)
    links: dict[str, str] = {}
    try:
        versions = [r[0] for r in conn.execute("SELECT version FROM strategy_meta ORDER BY version")]
        for ver in versions:
            safe = "".join(ch for ch in ver if ch.isalnum() or ch in "_-")
            if not safe:
                continue
            rows = conn.execute(
                f"SELECT {', '.join(FILL_COLUMNS)} FROM fills WHERE version=? ORDER BY ts ASC, rowid ASC",
                (ver,),
            ).fetchall()
            fd, tmp = tempfile.mkstemp(dir=fills_dir, prefix=f".{safe}.", suffix=".csv")
            with os.fdopen(fd, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(FILL_COLUMNS)
                w.writerows(rows)
            os.chmod(tmp, 0o644)
            os.replace(tmp, os.path.join(fills_dir, f"{safe}.csv"))
            links[ver] = f"fills/{safe}.csv"
        return links
    finally:
        conn.close()


SIGNAL_META_COLUMNS = (
    "ts", "asset", "horizon", "pot", "round_ts", "round_age_s", "prev_round_ts",
    "weight_vintage", "responders", "responder_weight_coverage", "house_weight", "fallback_mode",
)


SHADOW_FILL_COLUMNS = (
    "fill_id", "quote_id", "ts_ms", "version", "asset", "side", "price", "qty", "notional", "fee",
    "trigger", "queue_ahead", "cum_vol_at_px", "touch_ts_ms", "pre_touch_mid", "mid_at_fill",
    "edge_at_fill_bps", "mid_10s", "markout_10s_bps", "markout_10s_ts_ms",
    "mid_60s", "markout_60s_bps", "markout_60s_ts_ms",
    "mid_300s", "markout_300s_bps", "markout_300s_ts_ms",
    "quote_ts_ms", "quote_z_1h", "quote_tail_mass", "quote_tail_flag",
)


def export_shadow_fills(db_path: str, fills_dir: str) -> dict[str, str]:
    """Export realistic-fill shadow fills with touch time, mid-stream markouts and quote-time signal.

    Only for shadow DBs whose shadow_fills table carries the crypto-shadow columns
    (touch_ts_ms, mid_300s, quote_z_1h); other DBs are left to export_fills.
    """
    if not db_path or not os.path.exists(db_path):
        return {}
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=20)
    links: dict[str, str] = {}
    try:
        cols = {r[1] for r in conn.execute("PRAGMA table_info(shadow_fills)")}
        if not {"touch_ts_ms", "mid_300s", "quote_z_1h"} <= cols:
            return {}
        os.makedirs(fills_dir, exist_ok=True)
        versions = [r[0] for r in conn.execute("SELECT version FROM strategy_meta ORDER BY version")]
        for ver in versions:
            safe = "".join(ch for ch in ver if ch.isalnum() or ch in "_-")
            if not safe:
                continue
            rows = conn.execute(
                f"SELECT {', '.join(SHADOW_FILL_COLUMNS)} FROM shadow_fills WHERE version=? "
                "ORDER BY ts_ms ASC, rowid ASC",
                (ver,),
            ).fetchall()
            fd, tmp = tempfile.mkstemp(dir=fills_dir, prefix=f".{safe}.", suffix=".csv")
            with os.fdopen(fd, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(SHADOW_FILL_COLUMNS)
                w.writerows(rows)
            os.chmod(tmp, 0o644)
            os.replace(tmp, os.path.join(fills_dir, f"{safe}.csv"))
            links[ver] = f"fills/{safe}.csv"
        return links
    finally:
        conn.close()


def export_signal_meta(db_path: str, fills_dir: str) -> str | None:
    """Write decision_signal_meta.csv (per-decision round/weight provenance); return relative URL."""
    if not db_path or not os.path.exists(db_path):
        return None
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=20)
    try:
        has = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='decision_signal_meta'"
        ).fetchone()
        if not has:
            return None
        rows = conn.execute(
            f"SELECT {', '.join(SIGNAL_META_COLUMNS)} FROM decision_signal_meta ORDER BY ts, asset, horizon"
        ).fetchall()
    finally:
        conn.close()
    os.makedirs(fills_dir, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=fills_dir, prefix=".decision_signal_meta.", suffix=".csv")
    with os.fdopen(fd, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(SIGNAL_META_COLUMNS)
        w.writerows(rows)
    os.chmod(tmp, 0o644)
    os.replace(tmp, os.path.join(fills_dir, "decision_signal_meta.csv"))
    return "fills/decision_signal_meta.csv"


def _add_comparison_windows(
    versions: list[dict[str, Any]],
    db_path: str,
    legacy_paper_db: str | None,
) -> None:
    """Add exact live-only comparison metrics over the same start as stitched books."""
    stitched = [v for v in versions if v.get("source") == "backtest_to_live" and v.get("live_since_utc")]
    if not stitched:
        return
    preferred = next((v for v in stitched if v["version"] == "v2_tail_gated_carry"), stitched[0])
    start_utc = preferred["live_since_utc"]
    try:
        start_ts = calendar.timegm(time.strptime(start_utc[:19], "%Y-%m-%dT%H:%M:%S"))
    except (ValueError, TypeError):
        return
    for v in versions:
        if v.get("source") not in ("legacy_paper_book", "strategy_runner"):
            continue
        live_since = v.get("live_since_utc")
        if not live_since or live_since >= start_utc:
            continue
        if v.get("source") == "legacy_paper_book":
            path, table_filter, key = legacy_paper_db, "book=?", "ensemble"
        else:
            path, table_filter, key = db_path, "version=?", v["version"]
        if not path or not os.path.exists(path):
            continue
        try:
            conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=20)
            try:
                before = conn.execute(
                    f"SELECT ts, equity FROM marks WHERE {table_filter} AND ts<=? ORDER BY ts DESC LIMIT 1",
                    (key, start_ts),
                ).fetchone()
                last = conn.execute(
                    f"SELECT ts, equity FROM marks WHERE {table_filter} ORDER BY ts DESC LIMIT 1",
                    (key,),
                ).fetchone()
            finally:
                conn.close()
        except sqlite3.Error as exc:
            print(f"comparison window export failed for {v['version']}: {exc}")
            continue
        if before and last and float(before[1]) > 0 and int(last[0]) >= start_ts:
            b, e = float(before[1]), float(last[1])
            v["comparison_live_metrics"] = {
                "start_utc": start_utc,
                "net_pnl": round(e - b, 2),
                "return_pct": round(e / b - 1.0, 5),
            }


def build_payload(
    db_path: str,
    legacy_paper_db: str | None = None,
    backtests_path: str | None = None,
    fills_links: dict[str, str] | None = None,
    signal_meta_url: str | None = None,
    extra_dbs: list[str] | None = None,
) -> dict[str, Any]:
    runner_versions = _load_from_strategy_db(db_path)
    runner_by_ver = {v["version"]: v for v in runner_versions}
    for edb in extra_dbs or ():
        if not edb or not os.path.exists(edb):
            continue
        for ev in _load_from_strategy_db(edb):
            if ev["version"] not in runner_by_ver:
                ev["source"] = "crypto_shadow" if "crypto-shadow" in edb else "equity_shadow"
                runner_versions.append(ev)
                runner_by_ver[ev["version"]] = ev
    versions: list[dict[str, Any]] = list(runner_versions)

    legacy_v0 = _load_legacy_v0(legacy_paper_db) if legacy_paper_db else None
    if legacy_v0 is not None:
        v0_runner = runner_by_ver.get("v0_baseline")
        if v0_runner is None or legacy_v0["metrics"]["n_hours"] > v0_runner["metrics"]["n_hours"]:
            versions = [v for v in versions if v["version"] != "v0_baseline"]
            versions.insert(0, legacy_v0)

    for bt in _load_backtests(backtests_path):
        ver = bt["version"]
        if ver == "v0_baseline":
            # Keep v0_baseline strictly as live paper book curve
            continue
        live = runner_by_ver.get(ver)
        if live is not None:
            stitched = _stitch_backtest_and_live(bt, live)
            versions = [stitched if v["version"] == ver else v for v in versions]
        else:
            versions.append(bt)

    if fills_links:
        for v in versions:
            link = fills_links.get(v["version"])
            if link:
                v["fills_url"] = link

    _add_comparison_windows(versions, db_path, legacy_paper_db)

    last_ts = max((v["series"]["last_t"] for v in versions), default=0)
    payload = {
        "schema": "synth-strategy-versions-1",
        "mode": "paper: simulated fills on public Hyperliquid data, no real orders",
        "default_version": "v2_tail_gated_carry",
        "repo_url": GITHUB_REPO_URL,
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "data_as_of_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(last_ts)) if last_ts else None,
        "versions": versions,
    }
    if signal_meta_url:
        payload["signal_meta_url"] = signal_meta_url
    return payload


def main() -> None:
    ap = argparse.ArgumentParser(description="Export per-version strategy performance JSON")
    ap.add_argument("--db", default="/var/lib/sn50-strategy/strategy.sqlite")
    ap.add_argument("--legacy-paper-db", default="/var/lib/sn50-paper/paper.sqlite")
    ap.add_argument("--backtests", default="/srv/sn50/strategy-runner/backtests.json")
    ap.add_argument("--out", default="/var/www/sn50/paper/versions.json")
    ap.add_argument("--fills-dir", default=None, help="default: <out dir>/fills")
    ap.add_argument(
        "--extra-db",
        action="append",
        default=None,
        help="optional extra shadow DB(s); defaults to /srv/sn50/equity-shadow/equity_shadow.sqlite if present",
    )
    args = ap.parse_args()

    extra_dbs = args.extra_db if args.extra_db is not None else [
        "/srv/sn50/equity-shadow/equity_shadow.sqlite",
        "/srv/sn50/crypto-shadow/crypto_shadow.sqlite",
    ]
    out_dir = os.path.dirname(os.path.abspath(args.out))
    fills_dir = args.fills_dir or os.path.join(out_dir, "fills")
    try:
        fills_links = export_fills(args.db, fills_dir)
    except Exception as exc:  # never block the versions export on fills
        print(f"fills export failed: {exc}")
        fills_links = {}
    for edb in extra_dbs:
        if edb and os.path.exists(edb):
            try:
                rich = export_shadow_fills(edb, fills_dir)
                for k, v in (rich or export_fills(edb, fills_dir)).items():
                    fills_links.setdefault(k, v)
            except Exception as exc:
                print(f"extra fills export failed for {edb}: {exc}")
    try:
        signal_meta_url = export_signal_meta(args.db, fills_dir)
    except Exception as exc:  # never block the versions export on fills
        print(f"signal meta export failed: {exc}")
        signal_meta_url = None
    payload = build_payload(
        args.db, args.legacy_paper_db, args.backtests, fills_links, signal_meta_url, extra_dbs=extra_dbs
    )
    os.makedirs(out_dir, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=out_dir, prefix=".versions.")
    with os.fdopen(fd, "w") as f:
        json.dump(payload, f, separators=(",", ":"))
    os.chmod(tmp, 0o644)
    os.replace(tmp, args.out)


if __name__ == "__main__":
    main()
