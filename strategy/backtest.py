"""Deterministic 1-minute historical backtester for canonical SN50 strategies.

Replays real historical SN50 ensemble signals + real 1-minute Hyperliquid mid
snapshots + real hourly Hyperliquid funding rates through the exact same
Simulator engine used in live forward paper trading.

Conservative fill assumptions:
  - Taker orders pay simulated L1 touch (default 1.0 bps half-spread = 2.0 bps
    full spread) plus 4.5 bps Hyperliquid taker fee.
  - Passive post-only limit orders fill ONLY when consecutive 1-minute recorded
    mids trade strictly through the resting limit price (bar.low < bid or
    bar.high > ask) with zero invented intrabar wicks, earning the -1.5 bps
    Hyperliquid maker rebate.
  - Hourly Hyperliquid funding accrues on every UTC hour boundary from real
    Hyperliquid fundingHistory (falling back to paper.sqlite funding_events
    when run offline).

Usage:
  PYTHONPATH=. python3 -m strategy.backtest \
    --paper-db /var/lib/sn50-paper/paper.sqlite \
    --versions v0_baseline v1_tail_gated_mm v2_tail_gated_carry \
    --out /srv/sn50/strategy-runner/backtests.json
"""
from __future__ import annotations

import argparse
import bisect
import json
import math
import os
import sqlite3
import tempfile
import time
import urllib.request
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

from .registry import build_strategy, github_source_url, list_versions
from .simulator import Mark, Simulator, compute_metrics
from .types import (
    ASSETS_1H,
    HL_SYMBOLS,
    AssetSignal,
    Candle,
    EnsembleDistribution,
    MarketState,
    RiskConfig,
)

# Standard normal quantiles for (p05, p10, p25, p50, p75, p90, p95)
_NORMAL_Z: dict[str, float] = {
    "p05": -1.6448536269514722,
    "p10": -1.2815515655446004,
    "p25": -0.6744897501960817,
    "p50": 0.0,
    "p75": 0.6744897501960817,
    "p90": 1.2815515655446004,
    "p95": 1.6448536269514722,
}
_NORMAL_2SIGMA_TAIL = 0.022750131948179195
HL_INFO_URL = "https://api.hyperliquid.xyz/info"


@dataclass
class HistoricalTape:
    """Aligned 1-minute historical replay tape."""

    timestamps: list[int]
    assets: tuple[str, ...]
    mids_by_ts: dict[int, dict[str, float]]
    # asset -> sorted list of (round_T, EnsembleDistribution)
    signals_by_asset: dict[str, list[tuple[int, EnsembleDistribution]]]
    # asset -> {hour_ts: hourly_funding_rate}
    funding_by_asset: dict[str, dict[int, float]]
    half_spread_bps: float = 1.0


def fetch_hl_funding_history(
    assets: tuple[str, ...],
    start_ts: int,
    end_ts: int,
    timeout_s: float = 15.0,
) -> dict[str, dict[int, float]]:
    """Fetch complete paginated hourly funding history from Hyperliquid public API."""
    out: dict[str, dict[int, float]] = {}
    end_ms = (end_ts + 3600) * 1000
    for asset in assets:
        coin = HL_SYMBOLS[asset][1]
        rates: dict[int, float] = {}
        cur_ms = (start_ts - 3600) * 1000
        for _ in range(20):
            payload = json.dumps({
                "type": "fundingHistory",
                "coin": coin,
                "startTime": cur_ms,
                "endTime": end_ms,
            }).encode()
            req = urllib.request.Request(
                HL_INFO_URL,
                data=payload,
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                rows = json.loads(resp.read().decode())
            if not rows:
                break
            max_t = cur_ms
            for row in rows:
                t_ms = int(row["time"])
                hour_ts = (t_ms // 1000 // 3600) * 3600
                rates[hour_ts] = float(row["fundingRate"])
                if t_ms > max_t:
                    max_t = t_ms
            if len(rows) < 500 or max_t <= cur_ms:
                break
            cur_ms = max_t + 1
        out[asset] = rates
    return out


def _make_distribution(
    round_ts: int,
    n_miners: int,
    weight_mode: str,
    mu: float,
    vol: float,
    p_up: float,
    house_vol: float | None,
    house_p_up: float | None,
) -> EnsembleDistribution:
    quantiles = {k: mu + z * vol for k, z in _NORMAL_Z.items()}
    return EnsembleDistribution(
        horizon="1h",
        round_ts=round_ts,
        n_miners=n_miners,
        weight_mode=weight_mode or "credit",
        mean_ret=mu,
        vol=vol,
        p_up=p_up,
        skew=0.0,
        quantiles=quantiles,
        left_tail_prob=_NORMAL_2SIGMA_TAIL,
        right_tail_prob=_NORMAL_2SIGMA_TAIL,
        dispersion=0.0,
        house_vol=house_vol,
        house_p_up=house_p_up,
    )


def load_tape_from_paper_db(
    paper_db_path: str,
    assets: tuple[str, ...] = ASSETS_1H,
    fetch_hl_funding: bool = True,
    half_spread_bps: float = 1.0,
) -> HistoricalTape:
    """Load real 1m Hyperliquid mids, hourly ensemble signals, and funding rates."""
    conn = sqlite3.connect(f"file:{paper_db_path}?mode=ro", uri=True, timeout=30)
    try:
        placeholders = ",".join("?" for _ in assets)
        mids_by_ts: dict[int, dict[str, float]] = defaultdict(dict)
        for ts, asset, mid in conn.execute(
            f"""SELECT ts, asset, mid FROM asset_marks
                WHERE book='ensemble' AND asset IN ({placeholders})
                ORDER BY ts ASC""",
            assets,
        ):
            if mid and mid > 0:
                mids_by_ts[int(ts)][str(asset)] = float(mid)

        timestamps = sorted(mids_by_ts.keys())
        if not timestamps:
            raise ValueError(f"No asset_marks found in {paper_db_path}")

        signals_by_asset: dict[str, list[tuple[int, EnsembleDistribution]]] = defaultdict(list)
        for row in conn.execute(
            f"""SELECT round_T, asset, n_miners, weight_mode, mu, vol, p_up, house_vol, house_p_up
                FROM signals
                WHERE book='ensemble' AND asset IN ({placeholders})
                ORDER BY round_T ASC""",
            assets,
        ):
            round_t, asset, n_miners, wmode, mu, vol, p_up, h_vol, h_pup = row
            if vol is None or vol <= 0 or mu is None:
                continue
            dist = _make_distribution(
                round_ts=int(round_t),
                n_miners=int(n_miners or 0),
                weight_mode=str(wmode or "credit"),
                mu=float(mu),
                vol=float(vol),
                p_up=float(p_up if p_up is not None else 0.5),
                house_vol=float(h_vol) if h_vol is not None else None,
                house_p_up=float(h_pup) if h_pup is not None else None,
            )
            signals_by_asset[str(asset)].append((int(round_t), dist))

        # Load DB funding as fallback / baseline
        funding_by_asset: dict[str, dict[int, float]] = defaultdict(dict)
        for ts, asset, rate in conn.execute(
            f"""SELECT ts, asset, rate FROM funding_events
                WHERE asset IN ({placeholders})
                ORDER BY ts ASC""",
            assets,
        ):
            hour_ts = (int(ts) // 3600) * 3600
            funding_by_asset[str(asset)][hour_ts] = float(rate)
    finally:
        conn.close()

    if fetch_hl_funding:
        try:
            hl_rates = fetch_hl_funding_history(assets, timestamps[0], timestamps[-1])
            for a, rmap in hl_rates.items():
                if rmap:
                    funding_by_asset[a].update(rmap)
        except Exception as exc:
            print(f"[backtest] warning: HL fundingHistory fetch failed ({exc}); using DB funding fallback")

    return HistoricalTape(
        timestamps=timestamps,
        assets=assets,
        mids_by_ts=dict(mids_by_ts),
        signals_by_asset=dict(signals_by_asset),
        funding_by_asset=dict(funding_by_asset),
        half_spread_bps=half_spread_bps,
    )


def _hourly_series(marks: list[Mark], start_equity: float) -> dict[str, Any]:
    hourly: dict[int, float] = {}
    for m in marks:
        hourly[(int(m.ts) // 3600) * 3600] = float(m.equity)
    ts_sorted = sorted(hourly)
    last_m = marks[-1]
    return {
        "t": ts_sorted,
        "r": [round(hourly[t] / start_equity - 1.0, 5) for t in ts_sorted],
        "last_t": int(last_m.ts),
        "last_r": round(last_m.equity / start_equity - 1.0, 5),
    }


def run_backtest(
    version: str,
    tape: HistoricalTape,
    risk: RiskConfig | None = None,
) -> dict[str, Any]:
    """Run one registered strategy deterministically over the historical tape."""
    risk = risk or RiskConfig()
    strat = build_strategy(version)
    sim = Simulator(strategy=strat, risk=risk, assets=tape.assets)

    # Pre-index signal timestamps per asset for O(log N) lookup
    sig_ts_map: dict[str, list[int]] = {
        a: [t for t, _ in tape.signals_by_asset.get(a, [])] for a in tape.assets
    }
    sig_list_map = tape.signals_by_asset
    half_sp = tape.half_spread_bps * 1e-4

    prev_mids: dict[str, float] = {}
    recent_bars: dict[str, list[Candle]] = {a: [] for a in tape.assets}
    last_funding_rate: dict[str, float] = {a: 0.0 for a in tape.assets}

    for ts in tape.timestamps:
        cur_mids = tape.mids_by_ts.get(ts, {})
        hour_ts = (ts // 3600) * 3600

        markets: dict[str, MarketState] = {}
        completed_bars: dict[str, Candle] = {}
        signals: dict[str, AssetSignal] = {}

        for a in tape.assets:
            mid = cur_mids.get(a)
            if mid is None or mid <= 0:
                continue

            # Funding rate for current hour (carry forward last known if missing)
            f_map = tape.funding_by_asset.get(a, {})
            if hour_ts in f_map:
                last_funding_rate[a] = f_map[hour_ts]
            f_rate = last_funding_rate[a]

            prev_mid = prev_mids.get(a)
            if prev_mid is not None and prev_mid > 0:
                bar = Candle(
                    ts=ts - 60,
                    open=prev_mid,
                    high=max(prev_mid, mid),
                    low=min(prev_mid, mid),
                    close=mid,
                    volume=0.0,
                )
                completed_bars[a] = bar
                buf = recent_bars[a]
                buf.append(bar)
                if len(buf) > 30:
                    del buf[:-30]

            prev_mids[a] = mid
            bid = mid * (1.0 - half_sp)
            ask = mid * (1.0 + half_sp)
            markets[a] = MarketState(
                asset=a,
                hl_symbol=HL_SYMBOLS[a][1],
                tradable=True,
                bid=bid,
                ask=ask,
                mid=mid,
                oracle_px=mid,
                spread_bps=2.0 * tape.half_spread_bps,
                funding_rate=f_rate,
                next_funding_ts=hour_ts + 3600,
                open_interest=0.0,
                recent_bars=tuple(recent_bars[a]),
            )

            # Latest signal with round_T <= ts (no lookahead!)
            ts_list = sig_ts_map.get(a, [])
            idx = bisect.bisect_right(ts_list, ts) - 1
            h1 = sig_list_map[a][idx][1] if idx >= 0 else None
            prev_h1 = sig_list_map[a][idx - 1][1] if idx >= 1 else None
            signals[a] = AssetSignal(asset=a, h1=h1, prev_h1=prev_h1)

        # Align tick timestamp to minute boundary so tick % N works cleanly
        aligned_ts = (ts // 60) * 60
        sim.step(aligned_ts, signals, markets, completed_bars=completed_bars)

    metrics = compute_metrics(sim.marks, start_equity=risk.start_equity)
    series = _hourly_series(sim.marks, start_equity=risk.start_equity)
    t0_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(tape.timestamps[0]))
    t1_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(tape.timestamps[-1]))

    n_maker = sum(1 for f in sim.fills if f.liquidity == "maker")
    n_taker = sum(1 for f in sim.fills if f.liquidity == "taker")

    return {
        "version": strat.version,
        "name": strat.name,
        "description": strat.description,
        "source_path": strat.source_path,
        "github_url": github_source_url(strat),
        "live_since_utc": strat.live_since_utc,
        "backtest_window_utc": [t0_utc, t1_utc],
        "start_equity_usd": risk.start_equity,
        "source": "backtest",
        "metrics": {
            **metrics,
            "n_maker_fills": n_maker,
            "n_taker_fills": n_taker,
        },
        "series": series,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Backtest versioned SN50 Hyperliquid strategies")
    ap.add_argument("--paper-db", default="/var/lib/sn50-paper/paper.sqlite")
    ap.add_argument("--versions", nargs="*", default=list(list_versions()))
    ap.add_argument("--half-spread-bps", type=float, default=1.0)
    ap.add_argument("--no-hl-funding", action="store_true")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    tape = load_tape_from_paper_db(
        args.paper_db,
        assets=ASSETS_1H,
        fetch_hl_funding=not args.no_hl_funding,
        half_spread_bps=args.half_spread_bps,
    )
    t0_s = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime(tape.timestamps[0]))
    t1_s = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime(tape.timestamps[-1]))
    print(f"Tape loaded: {len(tape.timestamps)} 1m marks ({t0_s} .. {t1_s}), assets={list(tape.assets)}")

    results: list[dict[str, Any]] = []
    for ver in args.versions:
        res = run_backtest(ver, tape)
        results.append(res)
        m = res["metrics"]
        print(
            f"  {ver:22s} | eq=${m['equity']:10,.2f} | net=${m['net_pnl']:+9,.2f} "
            f"({m['return_pct']*100:+6.2f}%) | gross=${m['gross_pnl']:+9,.2f} | "
            f"fees=${m['fees']:+8,.2f} | fund=${m['funding']:+7,.2f} | "
            f"sharpe={str(m['sharpe']):>6s} | dd={m['max_dd']*100:5.2f}% | "
            f"trades={m['n_trades']} (M={m['n_maker_fills']}, T={m['n_taker_fills']})"
        )

    if args.out:
        payload = {
            "schema": "synth-strategy-backtests-1",
            "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "window_utc": [
                time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(tape.timestamps[0])),
                time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(tape.timestamps[-1])),
            ],
            "n_ticks": len(tape.timestamps),
            "half_spread_bps": args.half_spread_bps,
            "versions": results,
        }
        out_dir = os.path.dirname(os.path.abspath(args.out))
        os.makedirs(out_dir, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=out_dir, prefix=".backtests.")
        with os.fdopen(fd, "w") as f:
            json.dump(payload, f, separators=(",", ":"))
        os.chmod(tmp, 0o644)
        os.replace(tmp, args.out)
        print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
