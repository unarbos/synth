#!/usr/bin/env python3
"""Live 1-minute forward paper runner for all registered SN50 strategy versions.

PAPER ONLY. No wallet keys, no signing, no order endpoints: uses only the public,
keyless Hyperliquid /info endpoint and read-only validator spool/BX files.
Writes exclusively to its own SQLite database (default /var/lib/sn50-strategy/strategy.sqlite),
completely separate from the legacy /var/lib/sn50-paper/paper.sqlite DB.

Usage:
  python3 -m strategy.runner [--db PATH] [--once]
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sqlite3
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np

from .registry import build_all_strategies, github_source_url
from .simulator import Fill, FundingEvent, Mark, Simulator
from .types import (
    ASSET_UNIVERSE,
    ASSETS_1H,
    ASSETS_24H,
    HL_SYMBOLS,
    QUANTILE_KEYS,
    QUANTILE_PROBS,
    AssetSignal,
    Candle,
    EnsembleDistribution,
    MarketState,
    RiskConfig,
)

HL_INFO_URL = "https://api.hyperliquid.xyz/info"
DEFAULT_SPOOL_1H = os.environ.get("SN50_SPOOL_1H", "/srv/sn50/spool/1h")
DEFAULT_SPOOL_24H = os.environ.get("SN50_SPOOL_24H", "/srv/sn50/spool/24h")
DEFAULT_BX_LATEST = os.environ.get("SN50_BX_LATEST", "/srv/sn50/bx/data/latest.json")
DEFAULT_DB = os.environ.get("SN50_STRATEGY_DB", "/var/lib/sn50-strategy/strategy.sqlite")
RV_MIN = 360  # 6h of 1m log returns for house sigma
L2_MAX_LEVELS = 20

SCHEMA = """
CREATE TABLE IF NOT EXISTS strategy_meta (
    version TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    description TEXT NOT NULL,
    source_path TEXT NOT NULL,
    github_url TEXT NOT NULL,
    live_since_utc TEXT NOT NULL,
    started_ts INTEGER NOT NULL,
    start_equity REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS book_state (
    version TEXT PRIMARY KEY,
    cash REAL NOT NULL,
    fees REAL NOT NULL,
    funding REAL NOT NULL,
    turnover REAL NOT NULL,
    n_trades INTEGER NOT NULL,
    n_maker_fills INTEGER NOT NULL,
    n_taker_fills INTEGER NOT NULL,
    last_ts INTEGER,
    last_funding_hour INTEGER
);
CREATE TABLE IF NOT EXISTS holdings (
    version TEXT NOT NULL,
    asset TEXT NOT NULL,
    qty REAL NOT NULL,
    avg_entry REAL NOT NULL,
    realized_price_pnl REAL NOT NULL,
    fees REAL NOT NULL,
    funding REAL NOT NULL,
    PRIMARY KEY (version, asset)
);
CREATE TABLE IF NOT EXISTS open_orders (
    version TEXT NOT NULL,
    asset TEXT NOT NULL,
    side TEXT NOT NULL,
    price REAL NOT NULL,
    size REAL NOT NULL,
    placed_ts INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS prev_funding_rates (
    version TEXT NOT NULL,
    asset TEXT NOT NULL,
    rate REAL NOT NULL,
    PRIMARY KEY (version, asset)
);
CREATE TABLE IF NOT EXISTS l2_snapshots (
    ts INTEGER NOT NULL,
    asset TEXT NOT NULL,
    bids_json TEXT NOT NULL,
    asks_json TEXT NOT NULL,
    PRIMARY KEY (ts, asset)
);
CREATE TABLE IF NOT EXISTS marks (
    ts INTEGER NOT NULL,
    version TEXT NOT NULL,
    equity REAL NOT NULL,
    cash REAL NOT NULL,
    gross_exposure REAL NOT NULL,
    net_exposure REAL NOT NULL,
    gross_pnl REAL NOT NULL,
    fees REAL NOT NULL,
    funding REAL NOT NULL,
    turnover REAL NOT NULL,
    n_trades INTEGER NOT NULL,
    PRIMARY KEY (ts, version)
);
CREATE TABLE IF NOT EXISTS fills (
    ts INTEGER NOT NULL,
    version TEXT NOT NULL,
    asset TEXT NOT NULL,
    side TEXT NOT NULL,
    liquidity TEXT NOT NULL,
    qty REAL NOT NULL,
    price REAL NOT NULL,
    mid REAL NOT NULL,
    notional REAL NOT NULL,
    fee REAL NOT NULL,
    slip_bps REAL NOT NULL,
    reason TEXT
);
CREATE TABLE IF NOT EXISTS funding_events (
    ts INTEGER NOT NULL,
    version TEXT NOT NULL,
    asset TEXT NOT NULL,
    rate REAL NOT NULL,
    qty REAL NOT NULL,
    oracle_px REAL NOT NULL,
    payment REAL NOT NULL
);
"""


def log(*args: Any) -> None:
    print(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), *args, flush=True)


class HyperliquidPublicFeed:
    """Read-only public Hyperliquid /info client covering main and HIP-3 dexes."""

    def __init__(self, timeout: float = 10.0) -> None:
        import requests

        self._session = requests.Session()
        self._timeout = timeout
        # Carry forward last valid top-20 L2 book per asset on transient fetch gaps
        self._last_books: dict[
            str,
            tuple[tuple[tuple[float, float], ...], tuple[tuple[float, float], ...]],
        ] = {}

    def post_info(self, payload: dict[str, Any]) -> Any:
        for attempt in range(3):
            try:
                resp = self._session.post(HL_INFO_URL, json=payload, timeout=self._timeout)
                resp.raise_for_status()
                return resp.json()
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(0.5 * (attempt + 1))

    def fetch_meta_and_ctxs(self) -> dict[str, dict[str, Any]]:
        """Return coin -> assetCtx across all dexes referenced in HL_SYMBOLS."""
        dexes = sorted({dex for dex, _ in HL_SYMBOLS.values()})
        by_coin: dict[str, dict[str, Any]] = {}
        for dex in dexes:
            body: dict[str, Any] = {"type": "metaAndAssetCtxs"}
            if dex:
                body["dex"] = dex
            meta, ctxs = self.post_info(body)
            for u, c in zip(meta.get("universe", []), ctxs):
                by_coin[u["name"]] = c
        return by_coin

    def fetch_l2_book(
        self, coin: str, max_levels: int = L2_MAX_LEVELS
    ) -> tuple[tuple[tuple[float, float], ...], tuple[tuple[float, float], ...]] | None:
        """Fetch top-N L2 bids (desc) and asks (asc) from Hyperliquid /info l2Book."""
        book = self.post_info({"type": "l2Book", "coin": coin})
        levels = book.get("levels") if isinstance(book, dict) else None
        if not levels or not levels[0] or not levels[1]:
            return None
        bids = tuple(
            (float(lvl["px"]), float(lvl["sz"]))
            for lvl in levels[0][:max_levels]
            if float(lvl.get("px", 0.0)) > 0 and float(lvl.get("sz", 0.0)) > 0
        )
        asks = tuple(
            (float(lvl["px"]), float(lvl["sz"]))
            for lvl in levels[1][:max_levels]
            if float(lvl.get("px", 0.0)) > 0 and float(lvl.get("sz", 0.0)) > 0
        )
        if not bids or not asks:
            return None
        return bids, asks

    def fetch_recent_candles(self, coin: str, start_ts: int, end_ts: int) -> tuple[Candle, ...]:
        rows = self.post_info({
            "type": "candleSnapshot",
            "req": {
                "coin": coin,
                "interval": "1m",
                "startTime": int(start_ts * 1000),
                "endTime": int(end_ts * 1000),
            },
        })
        if not isinstance(rows, list):
            return ()
        candles: list[Candle] = []
        for r in rows:
            candles.append(
                Candle(
                    ts=int(r["t"]) // 1000,
                    open=float(r["o"]),
                    high=float(r["h"]),
                    low=float(r["l"]),
                    close=float(r["c"]),
                    volume=float(r.get("v", 0.0)),
                )
            )
        candles.sort(key=lambda c: c.ts)
        return tuple(candles)

    def fetch_markets(self, now_ts: int, lookback_minutes: int = 30) -> tuple[dict[str, MarketState], dict[str, Candle]]:
        """Fetch live MarketState (with top-20 L2 book) and latest completed 1m Candle."""
        ctxs = self.fetch_meta_and_ctxs()
        next_funding_ts = ((now_ts // 3600) + 1) * 3600
        markets: dict[str, MarketState] = {}
        completed_bars: dict[str, Candle] = {}

        for asset in ASSET_UNIVERSE:
            _, coin = HL_SYMBOLS[asset]
            ctx = ctxs.get(coin)
            if ctx is None:
                markets[asset] = MarketState(
                    asset=asset,
                    hl_symbol=coin,
                    tradable=False,
                    bid=0.0,
                    ask=0.0,
                    mid=0.0,
                    oracle_px=0.0,
                    spread_bps=0.0,
                    funding_rate=0.0,
                    next_funding_ts=next_funding_ts,
                    open_interest=0.0,
                    recent_bars=(),
                    bids=(),
                    asks=(),
                )
                continue

            try:
                book = self.fetch_l2_book(coin)
                bars = self.fetch_recent_candles(coin, now_ts - lookback_minutes * 60, now_ts)
            except Exception as exc:
                log(f"WARN market fetch failed for {asset} ({coin}): {exc}")
                book = None
                bars = ()

            if book is not None:
                self._last_books[asset] = book
            else:
                book = self._last_books.get(asset)

            oracle_px = float(ctx.get("oraclePx") or ctx.get("markPx") or 0.0)
            funding_rate = float(ctx.get("funding") or 0.0)
            open_interest = float(ctx.get("openInterest") or 0.0)

            if book is not None:
                bids, asks = book
                bid = bids[0][0]
                ask = asks[0][0]
                mid = 0.5 * (bid + ask)
                spread_bps = ((ask - bid) / mid * 1e4) if mid > 0 else 0.0
                tradable = True
            else:
                bids = ()
                asks = ()
                bid = ask = mid = oracle_px
                spread_bps = 0.0
                tradable = False

            markets[asset] = MarketState(
                asset=asset,
                hl_symbol=coin,
                tradable=tradable,
                bid=bid,
                ask=ask,
                mid=mid,
                oracle_px=oracle_px,
                spread_bps=spread_bps,
                funding_rate=funding_rate,
                next_funding_ts=next_funding_ts,
                open_interest=open_interest,
                recent_bars=bars,
                bids=bids,
                asks=asks,
            )
            # Latest completed 1m bar (strictly before current tick minute)
            cur_min_ts = (now_ts // 60) * 60
            finished = [b for b in bars if b.ts < cur_min_ts]
            if finished:
                completed_bars[asset] = finished[-1]

        return markets, completed_bars


def _weighted_quantiles(values: np.ndarray, weights: np.ndarray, probs: tuple[float, ...]) -> dict[str, float]:
    order = np.argsort(values)
    v = values[order]
    w = weights[order]
    cdf = np.cumsum(w)
    if cdf[-1] <= 0:
        return {k: 0.0 for k in QUANTILE_KEYS}
    cdf = cdf / cdf[-1]
    qs = np.interp(probs, cdf, v)
    return {k: float(q) for k, q in zip(QUANTILE_KEYS, qs)}


def aggregate_ensemble(
    horizon: str,
    round_ts: int,
    subs: list[tuple[int, str, np.ndarray]],
    credit: dict[int, float],
    house_vol: float | None = None,
) -> EnsembleDistribution | None:
    """Build an aggregated EnsembleDistribution from miner log-return arrays.

    Strips all per-miner identities and raw paths; emits only mixture moments,
    quantiles, and tail probabilities.
    """
    if not subs:
        return None

    w = np.array([credit.get(uid, 0.0) for uid, _, _ in subs], dtype=np.float64)
    mode = "credit"
    if w.sum() <= 0:
        w = np.ones(len(subs), dtype=np.float64)
        mode = "equal"
    w = w / w.sum()

    mus = np.empty(len(subs), dtype=np.float64)
    pups = np.empty(len(subs), dtype=np.float64)
    vars_ = np.empty(len(subs), dtype=np.float64)
    all_sr: list[np.ndarray] = []
    all_w: list[np.ndarray] = []

    for i, (_, _, log_r) in enumerate(subs):
        sr = np.expm1(log_r)
        mus[i] = float(sr.mean())
        pups[i] = float((log_r > 0).mean())
        vars_[i] = float(sr.var())
        all_sr.append(sr)
        all_w.append(np.full(len(sr), w[i] / len(sr), dtype=np.float64))

    mu = float((w * mus).sum())
    var = float((w * (vars_ + mus ** 2)).sum() - mu ** 2)
    vol = math.sqrt(max(var, 1e-12))
    p_up = float((w * pups).sum())

    flat_sr = np.concatenate(all_sr)
    flat_w = np.concatenate(all_w)
    centered = flat_sr - mu
    m3 = float((flat_w * (centered ** 3)).sum())
    skew = float(m3 / (vol ** 3)) if vol > 1e-12 else 0.0
    left_tail = float(flat_w[flat_sr < -2.0 * vol].sum())
    right_tail = float(flat_w[flat_sr > 2.0 * vol].sum())
    quantiles = _weighted_quantiles(flat_sr, flat_w, QUANTILE_PROBS)
    house_p_up = (0.5 * math.erfc((house_vol / 2.0) / math.sqrt(2.0))) if (house_vol and house_vol > 0) else None

    return EnsembleDistribution(
        horizon=horizon,  # type: ignore[arg-type]
        round_ts=round_ts,
        n_miners=len(subs),
        weight_mode=mode,
        mean_ret=mu,
        vol=vol,
        p_up=p_up,
        skew=skew,
        quantiles=quantiles,
        left_tail_prob=left_tail,
        right_tail_prob=right_tail,
        dispersion=float(mus.std()),
        house_vol=house_vol,
        house_p_up=house_p_up,
    )


class SpoolSignalFeed:
    """Read-only loader for SN50 1h and 24h ensemble distributions from validator spool."""

    def __init__(
        self,
        spool_1h: str = DEFAULT_SPOOL_1H,
        spool_24h: str = DEFAULT_SPOOL_24H,
        bx_latest: str = DEFAULT_BX_LATEST,
    ) -> None:
        self.spool_1h = spool_1h
        self.spool_24h = spool_24h
        self.bx_latest = bx_latest
        import zstandard

        self._dctx = zstandard.ZstdDecompressor()
        self._prev_h1: dict[str, EnsembleDistribution] = {}
        self._prev_h24: dict[str, EnsembleDistribution] = {}
        self._cache: dict[tuple[str, int, str], EnsembleDistribution | None] = {}

    def _credit_weights(self) -> dict[int, float]:
        try:
            with open(self.bx_latest) as f:
                w = json.load(f).get("weights_by_uid") or {}
            return {int(k): float(v) for k, v in w.items() if float(v) > 0}
        except Exception:
            return {}

    def _round_subs(self, spool_dir: str, round_ts: int, asset: str) -> list[tuple[int, str, np.ndarray]]:
        out: list[tuple[int, str, np.ndarray]] = []
        pattern = f"{spool_dir}/{round_ts}/{asset}/*.meta.json"
        for mp in glob.glob(pattern):
            try:
                with open(mp) as f:
                    meta = json.load(f)
                if (
                    meta.get("source") != "mainnet"
                    or meta.get("format_validation") != "CORRECT"
                    or int(meta.get("uid", 999)) >= 256
                ):
                    continue
                body_path = mp[:-10] + ".body.zst"
                with open(body_path, "rb") as bf:
                    raw = self._dctx.decompress(bf.read(), max_output_size=64 << 20)
                body = json.loads(raw)
                paths = np.asarray(body["simulation_output"][2:], dtype=np.float64)
                if paths.ndim != 2 or paths.shape[0] < 100:
                    continue
                log_r = np.log(paths[:, -1] / paths[:, 0])
                log_r = log_r[np.isfinite(log_r)]
                if len(log_r) >= 100:
                    out.append((int(meta["uid"]), str(meta["hotkey"]), log_r))
            except Exception:
                continue
        seen: set[str] = set()
        uniq: list[tuple[int, str, np.ndarray]] = []
        for row in out:
            if row[1] not in seen:
                seen.add(row[1])
                uniq.append(row)
        return uniq

    def _latest_dist(
        self,
        horizon: str,
        spool_dir: str,
        asset: str,
        target_ts: int,
        credit: dict[int, float],
        max_lookback_s: int = 300,
    ) -> EnsembleDistribution | None:
        base_ts = (target_ts // 60) * 60
        for back in range(0, max_lookback_s + 1, 60):
            rt = base_ts - back
            key = (horizon, rt, asset)
            if key in self._cache:
                if self._cache[key] is not None:
                    return self._cache[key]
                continue
            subs = self._round_subs(spool_dir, rt, asset)
            if subs:
                dist = aggregate_ensemble(horizon, rt, subs, credit)
                self._cache[key] = dist
                # Bound cache size
                if len(self._cache) > 512:
                    self._cache.clear()
                return dist
        return None

    def fetch_signals(self, now_ts: int) -> dict[str, AssetSignal]:
        credit = self._credit_weights()
        hour_ts = (now_ts // 3600) * 3600
        signals: dict[str, AssetSignal] = {}

        for asset in ASSET_UNIVERSE:
            h1 = (
                self._latest_dist("1h", self.spool_1h, asset, hour_ts, credit, max_lookback_s=300)
                if asset in ASSETS_1H
                else None
            )
            h24 = (
                self._latest_dist("24h", self.spool_24h, asset, now_ts, credit, max_lookback_s=600)
                if asset in ASSETS_24H
                else None
            )
            prev_h1 = self._prev_h1.get(asset)
            prev_h24 = self._prev_h24.get(asset)
            if h1 is not None and (prev_h1 is None or prev_h1.round_ts != h1.round_ts):
                self._prev_h1[asset] = h1
            if h24 is not None and (prev_h24 is None or prev_h24.round_ts != h24.round_ts):
                self._prev_h24[asset] = h24
            signals[asset] = AssetSignal(
                asset=asset,
                h1=h1,
                h24=h24,
                prev_h1=prev_h1,
                prev_h24=prev_h24,
            )
        return signals


def open_db(db_path: str) -> sqlite3.Connection:
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path, timeout=30)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.executescript(SCHEMA)
    return conn


def load_or_init_simulators(
    conn: sqlite3.Connection,
    risk: RiskConfig,
    now_ts: int,
) -> dict[str, Simulator]:
    strategies = build_all_strategies()
    sims: dict[str, Simulator] = {}
    for ver, strat in strategies.items():
        sim = Simulator(strategy=strat, risk=risk)
        conn.execute(
            """INSERT OR IGNORE INTO strategy_meta
               (version, name, description, source_path, github_url, live_since_utc, started_ts, start_equity)
               VALUES (?,?,?,?,?,?,?,?)""",
            (
                strat.version,
                strat.name,
                strat.description,
                strat.source_path,
                github_source_url(strat),
                strat.live_since_utc,
                now_ts,
                risk.start_equity,
            ),
        )
        row = conn.execute(
            """SELECT cash, fees, funding, turnover, n_trades, n_maker_fills, n_taker_fills,
                      last_ts, last_funding_hour
               FROM book_state WHERE version=?""",
            (ver,),
        ).fetchone()
        if row is not None:
            (
                sim.cash,
                sim.fees,
                sim.funding,
                sim.turnover,
                sim.n_trades,
                sim.n_maker_fills,
                sim.n_taker_fills,
                sim.last_ts,
                sim.last_funding_hour,
            ) = row
            for asset, qty, avg_entry, r_pnl, fees, funding in conn.execute(
                "SELECT asset, qty, avg_entry, realized_price_pnl, fees, funding FROM holdings WHERE version=?",
                (ver,),
            ):
                if asset in sim._ledger:
                    led = sim._ledger[asset]
                    led.qty = qty
                    led.avg_entry = avg_entry
                    led.realized_price_pnl = r_pnl
                    led.fees = fees
                    led.funding = funding
            from .types import OpenOrder

            for asset, side, price, size, placed_ts in conn.execute(
                "SELECT asset, side, price, size, placed_ts FROM open_orders WHERE version=?",
                (ver,),
            ):
                if asset in sim._open_orders:
                    sim._open_orders[asset].append(
                        OpenOrder(asset=asset, side=side, price=price, size=size, placed_ts=placed_ts)
                    )
            for asset, rate in conn.execute(
                "SELECT asset, rate FROM prev_funding_rates WHERE version=?",
                (ver,),
            ):
                sim._prev_funding_rate[asset] = float(rate)
        sims[ver] = sim
    conn.commit()
    return sims


def persist_l2_snapshots(
    conn: sqlite3.Connection,
    ts: int,
    markets: dict[str, MarketState],
) -> None:
    """Persist each minute's top-20 L2 book snapshots for future realistic backtests."""
    for asset, m in markets.items():
        if m.bids and m.asks:
            conn.execute(
                """INSERT OR REPLACE INTO l2_snapshots (ts, asset, bids_json, asks_json)
                   VALUES (?,?,?,?)""",
                (ts, asset, json.dumps(m.bids, separators=(",", ":")), json.dumps(m.asks, separators=(",", ":"))),
            )
    conn.commit()


def persist_tick(
    conn: sqlite3.Connection,
    version: str,
    sim: Simulator,
    mark: Mark,
    fills: list[Fill],
    funding_events: list[FundingEvent],
) -> None:
    conn.execute(
        """INSERT OR REPLACE INTO book_state
           (version, cash, fees, funding, turnover, n_trades, n_maker_fills, n_taker_fills,
            last_ts, last_funding_hour)
           VALUES (?,?,?,?,?,?,?,?,?,?)""",
        (
            version,
            sim.cash,
            sim.fees,
            sim.funding,
            sim.turnover,
            sim.n_trades,
            sim.n_maker_fills,
            sim.n_taker_fills,
            sim.last_ts,
            sim.last_funding_hour,
        ),
    )
    for asset, led in sim._ledger.items():
        conn.execute(
            """INSERT OR REPLACE INTO holdings
               (version, asset, qty, avg_entry, realized_price_pnl, fees, funding)
               VALUES (?,?,?,?,?,?,?)""",
            (version, asset, led.qty, led.avg_entry, led.realized_price_pnl, led.fees, led.funding),
        )
    conn.execute("DELETE FROM open_orders WHERE version=?", (version,))
    for asset, orders in sim._open_orders.items():
        for o in orders:
            conn.execute(
                "INSERT INTO open_orders (version, asset, side, price, size, placed_ts) VALUES (?,?,?,?,?,?)",
                (version, asset, o.side, o.price, o.size, o.placed_ts),
            )
    for asset, rate in sim._prev_funding_rate.items():
        conn.execute(
            "INSERT OR REPLACE INTO prev_funding_rates (version, asset, rate) VALUES (?,?,?)",
            (version, asset, float(rate)),
        )
    conn.execute(
        """INSERT OR REPLACE INTO marks
           (ts, version, equity, cash, gross_exposure, net_exposure, gross_pnl, fees, funding, turnover, n_trades)
           VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
        (
            mark.ts,
            version,
            mark.equity,
            mark.cash,
            mark.gross_exposure,
            mark.net_exposure,
            mark.gross_pnl,
            mark.fees,
            mark.funding,
            mark.turnover,
            mark.n_trades,
        ),
    )
    for f in fills:
        conn.execute(
            """INSERT INTO fills
               (ts, version, asset, side, liquidity, qty, price, mid, notional, fee, slip_bps, reason)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                f.ts,
                version,
                f.asset,
                f.side,
                f.liquidity,
                f.qty,
                f.price,
                f.mid,
                f.notional,
                f.fee,
                f.slip_bps,
                f.reason,
            ),
        )
    for ev in funding_events:
        conn.execute(
            """INSERT INTO funding_events
               (ts, version, asset, rate, qty, oracle_px, payment)
               VALUES (?,?,?,?,?,?,?)""",
            (ev.ts, version, ev.asset, ev.rate, ev.qty, ev.oracle_px, ev.payment),
        )
    conn.commit()


def run_once(
    conn: sqlite3.Connection,
    sims: dict[str, Simulator],
    market_feed: HyperliquidPublicFeed,
    signal_feed: SpoolSignalFeed,
    now_ts: int | None = None,
) -> None:
    ts = int(now_ts if now_ts is not None else time.time())
    aligned_ts = (ts // 60) * 60
    markets, completed_bars = market_feed.fetch_markets(aligned_ts)
    persist_l2_snapshots(conn, aligned_ts, markets)
    signals = signal_feed.fetch_signals(aligned_ts)

    for ver, sim in sims.items():
        res = sim.step(
            ts=aligned_ts,
            signals=signals,
            markets=markets,
            completed_bars=completed_bars,
        )
        persist_tick(conn, ver, sim, res.mark, res.fills, res.funding_events)
        if res.fills:
            log(f"TICK {ver} eq=${res.mark.equity:,.2f} fills={len(res.fills)} gross={res.mark.gross_exposure:.2f}")


def main() -> None:
    ap = argparse.ArgumentParser(description="SN50 canonical 1m forward strategy paper runner")
    ap.add_argument("--db", default=DEFAULT_DB, help="SQLite DB path (separate from legacy paper.sqlite)")
    ap.add_argument("--spool-1h", default=DEFAULT_SPOOL_1H)
    ap.add_argument("--spool-24h", default=DEFAULT_SPOOL_24H)
    ap.add_argument("--bx-latest", default=DEFAULT_BX_LATEST)
    ap.add_argument("--once", action="store_true", help="Run one 1m tick and exit")
    args = ap.parse_args()

    risk = RiskConfig()
    conn = open_db(args.db)
    sims = load_or_init_simulators(conn, risk, int(time.time()))
    market_feed = HyperliquidPublicFeed()
    signal_feed = SpoolSignalFeed(args.spool_1h, args.spool_24h, args.bx_latest)

    log(f"SN50 strategy runner started: versions={list(sims)} db={args.db}")
    if args.once:
        run_once(conn, sims, market_feed, signal_feed)
        return

    while True:
        try:
            now = time.time()
            # Align to 45s past each minute so top-of-hour pushes have arrived
            next_tick = math.floor(now / 60.0) * 60.0 + 45.0
            if next_tick <= now:
                next_tick += 60.0
            time.sleep(max(0.5, next_tick - now))
            run_once(conn, sims, market_feed, signal_feed)
        except KeyboardInterrupt:
            log("Shutting down on KeyboardInterrupt")
            break
        except Exception:
            log("ERROR in tick loop:\n" + traceback.format_exc())
            time.sleep(5)


if __name__ == "__main__":
    main()
