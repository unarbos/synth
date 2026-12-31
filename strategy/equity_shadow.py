#!/usr/bin/env python3
"""6-day equity & commodity paper shadow runner for fixed v3/v4 strategies.

PAPER ONLY. Public, keyless Hyperliquid WebSocket (trades + l2Book) and REST /info
only; read-only on SN50 validator spool and BX metadata. Writes exclusively to its
own SQLite database (default /srv/sn50/equity-shadow/equity_shadow.sqlite), never
touching the live v0/v1/v2 paper books or /var/lib/sn50-strategy/strategy.sqlite.

Realistic maker-fill model (agreed with be_strong_23 in #50 synth):
  - Post-only crossing quotes at placement are rejected and logged.
  - A resting passive quote fills ONLY on:
      (a) a trade-through (trade px < quote px for BUY, trade px > quote px for SELL), OR
      (b) cumulative traded volume at our exact quote price exceeding the L2 queue
          resting ahead of us at placement.
    Touches that never trade through and do not clear the queue ahead do NOT fill.
  - Every fill is marked against the L2 mid immediately before the touch
    (edge_at_fill_bps), and +10s and +1m markouts are recorded from the live L2 mid
    stream once those horizons elapse.
  - Logs every gate check, quote placement/cancel/reject, and fill.

Usage:
  python3 -m strategy.equity_shadow \
    [--db /srv/sn50/equity-shadow/equity_shadow.sqlite] \
    [--duration-hours 144]
"""
from __future__ import annotations

import argparse
import asyncio
import collections
import dataclasses
import json
import math
import os
import signal
import sqlite3
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Any, Literal

from .registry import build_strategy, github_source_url
from .runner import (
    DEFAULT_BX_DB,
    DEFAULT_SPOOL_1H,
    DEFAULT_SPOOL_24H,
    HyperliquidPublicFeed,
    SpoolSignalFeed,
    house_sigma,
    log,
)
from .simulator import round_hl_price
from .types import (
    ASSET_UNIVERSE,
    ASSETS_1H,
    HL_FEE_SCHEDULE,
    HL_SYMBOLS,
    HL_SZ_DECIMALS,
    AssetSignal,
    LimitOrder,
    MarketState,
    OpenOrder,
    PortfolioState,
    Position,
    RiskConfig,
    State,
    Strategy,
)

EQUITY_COMMODITY_ASSETS: tuple[str, ...] = tuple(a for a in ASSET_UNIVERSE if a not in ASSETS_1H)
SHADOW_VERSIONS: tuple[str, ...] = (
    "v3_tail_gated_mm_hourly_vol",
    "v4_tail_gated_carry_hourly_vol",
)
DEFAULT_SHADOW_DB = os.environ.get(
    "SN50_EQUITY_SHADOW_DB", "/srv/sn50/equity-shadow/equity_shadow.sqlite"
)
HL_WS_URL = "wss://api.hyperliquid.xyz/ws"
_SQRT_24 = math.sqrt(24.0)
_PX_TOL = 1e-9

SHADOW_SCHEMA = """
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
    reason TEXT NOT NULL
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
CREATE TABLE IF NOT EXISTS gate_checks (
    ts INTEGER NOT NULL,
    version TEXT NOT NULL,
    asset TEXT NOT NULL,
    tradable INTEGER NOT NULL,
    spread_bps REAL,
    vol_1h REAL,
    house_vol_1h REAL,
    prev_vol_1h REAL,
    vol_ratio REAL,
    vol_jump REAL,
    tail_mass REAL,
    funding_rate REAL,
    passed INTEGER NOT NULL,
    reject_reason TEXT NOT NULL,
    n_orders INTEGER NOT NULL,
    PRIMARY KEY (ts, version, asset)
);
CREATE TABLE IF NOT EXISTS quotes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    quote_id TEXT NOT NULL,
    ts_ms INTEGER NOT NULL,
    version TEXT NOT NULL,
    asset TEXT NOT NULL,
    side TEXT NOT NULL,
    price REAL NOT NULL,
    size REAL NOT NULL,
    queue_ahead REAL,
    pre_touch_mid REAL,
    status TEXT NOT NULL,
    reason TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS shadow_fills (
    fill_id TEXT PRIMARY KEY,
    quote_id TEXT NOT NULL,
    ts_ms INTEGER NOT NULL,
    version TEXT NOT NULL,
    asset TEXT NOT NULL,
    side TEXT NOT NULL,
    price REAL NOT NULL,
    qty REAL NOT NULL,
    notional REAL NOT NULL,
    fee REAL NOT NULL,
    trigger TEXT NOT NULL,
    queue_ahead REAL NOT NULL,
    cum_vol_at_px REAL NOT NULL,
    pre_touch_mid REAL NOT NULL,
    mid_at_fill REAL NOT NULL,
    edge_at_fill_bps REAL NOT NULL,
    mid_10s REAL,
    markout_10s_bps REAL,
    markout_10s_ts_ms INTEGER,
    mid_60s REAL,
    markout_60s_bps REAL,
    markout_60s_ts_ms INTEGER,
    trade_tid INTEGER
);
CREATE TABLE IF NOT EXISTS shadow_run_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_gate_checks_ver_ts ON gate_checks(version, ts);
CREATE INDEX IF NOT EXISTS idx_quotes_ver_ts ON quotes(version, ts_ms);
CREATE INDEX IF NOT EXISTS idx_shadow_fills_ver_ts ON shadow_fills(version, ts_ms);
"""


@dataclasses.dataclass
class L2Book:
    asset: str
    ts_ms: int
    bids: tuple[tuple[float, float], ...]
    asks: tuple[tuple[float, float], ...]

    @property
    def bid(self) -> float:
        return self.bids[0][0] if self.bids else 0.0

    @property
    def ask(self) -> float:
        return self.asks[0][0] if self.asks else 0.0

    @property
    def mid(self) -> float:
        return 0.5 * (self.bid + self.ask) if (self.bid > 0 and self.ask > 0) else 0.0

    @property
    def spread_bps(self) -> float:
        m = self.mid
        return ((self.ask - self.bid) / m * 1e4) if m > 0 else 1e9

    def depth_at_price(self, side: Literal["BUY", "SELL"], price: float) -> float:
        levels = self.bids if side == "BUY" else self.asks
        total = 0.0
        for px, sz in levels:
            if abs(px - price) <= _PX_TOL:
                total += sz
        return total


@dataclasses.dataclass
class RestingQuote:
    quote_id: str
    version: str
    asset: str
    side: Literal["BUY", "SELL"]
    price: float
    size: float
    remaining: float
    placed_ts_ms: int
    queue_ahead: float
    cum_vol_at_px: float
    touched: bool
    pre_touch_mid: float
    reason: str


@dataclasses.dataclass
class ShadowFill:
    fill_id: str
    quote_id: str
    ts_ms: int
    version: str
    asset: str
    side: Literal["BUY", "SELL"]
    price: float
    qty: float
    notional: float
    fee: float
    trigger: Literal["trade_through", "queue_cleared"]
    queue_ahead: float
    cum_vol_at_px: float
    pre_touch_mid: float
    mid_at_fill: float
    edge_at_fill_bps: float
    trade_tid: int | None = None
    mid_10s: float | None = None
    markout_10s_bps: float | None = None
    markout_10s_ts_ms: int | None = None
    mid_60s: float | None = None
    markout_60s_bps: float | None = None
    markout_60s_ts_ms: int | None = None


@dataclasses.dataclass
class QuoteEvent:
    quote_id: str
    ts_ms: int
    version: str
    asset: str
    side: Literal["BUY", "SELL"]
    price: float
    size: float
    queue_ahead: float | None
    pre_touch_mid: float | None
    status: str
    reason: str


@dataclasses.dataclass
class _AssetLedger:
    qty: float = 0.0
    avg_entry: float = 0.0
    realized_price_pnl: float = 0.0
    fees: float = 0.0
    funding: float = 0.0


class RealisticMakerBook:
    """Paper portfolio + realistic maker-fill book for one strategy version."""

    def __init__(self, strategy: Strategy, risk: RiskConfig | None = None) -> None:
        self.strategy = strategy
        self.version = strategy.version
        self.risk = risk or RiskConfig()
        self.cash: float = self.risk.start_equity
        self.fees: float = 0.0
        self.funding: float = 0.0
        self.turnover: float = 0.0
        self.n_trades: int = 0
        self.n_maker_fills: int = 0
        self.n_taker_fills: int = 0
        self.last_funding_hour: int | None = None
        self._prev_funding_rate: dict[str, float] = {}
        self._ledger: dict[str, _AssetLedger] = {
            a: _AssetLedger() for a in EQUITY_COMMODITY_ASSETS
        }
        self._quotes: dict[str, list[RestingQuote]] = {
            a: [] for a in EQUITY_COMMODITY_ASSETS
        }
        self._seq: int = 0
        self._pending_markouts: list[ShadowFill] = []

    def _next_id(self, prefix: str) -> str:
        self._seq += 1
        return f"{prefix}-{self.version}-{int(time.time() * 1000)}-{self._seq}"

    def maker_fee_rate(self, asset: str) -> float:
        return HL_FEE_SCHEDULE.get(asset, (self.risk.taker_fee, self.risk.maker_fee))[1]

    def equity(self, mids: dict[str, float]) -> float:
        eq = self.cash
        for a, led in self._ledger.items():
            if abs(led.qty) > 1e-12:
                px = mids.get(a, led.avg_entry)
                eq += led.qty * px
        return eq

    def portfolio_state(self, mids: dict[str, float]) -> PortfolioState:
        eq = self.equity(mids)
        positions: dict[str, Position] = {}
        gross = 0.0
        net = 0.0
        for a, led in self._ledger.items():
            mid = mids.get(a, led.avg_entry)
            notional = abs(led.qty) * mid
            gross += notional
            net += led.qty * mid
            upnl = led.qty * (mid - led.avg_entry) if abs(led.qty) > 1e-12 else 0.0
            positions[a] = Position(
                asset=a,
                qty=led.qty,
                avg_entry=led.avg_entry,
                unrealized_pnl=upnl,
                notional=notional,
            )
        denom = eq if eq > 0 else self.risk.start_equity
        open_orders = {
            a: tuple(
                OpenOrder(
                    asset=q.asset,
                    side=q.side,
                    price=q.price,
                    size=q.remaining,
                    placed_ts=q.placed_ts_ms // 1000,
                )
                for q in qs
            )
            for a, qs in self._quotes.items()
            if qs
        }
        return PortfolioState(
            equity=eq,
            cash=self.cash,
            positions=positions,
            open_orders=open_orders,
            gross_exposure=gross / denom,
            net_exposure=net / denom,
        )

    def _cap_fill_qty(
        self, asset: str, side: Literal["BUY", "SELL"], size: float, mids: dict[str, float]
    ) -> float:
        mid = mids.get(asset, 0.0)
        if mid <= 0:
            return 0.0
        eq = self.equity(mids)
        if eq <= 0:
            return 0.0
        dq = size if side == "BUY" else -size
        cur_qty = self._ledger[asset].qty
        new_qty = cur_qty + dq
        if abs(new_qty) <= abs(cur_qty) + 1e-12:
            return size
        max_asset_qty = (self.risk.max_asset_weight * eq) / mid
        other_gross = sum(
            abs(led.qty) * mids.get(a, led.avg_entry)
            for a, led in self._ledger.items()
            if a != asset
        )
        max_gross_qty = max(0.0, self.risk.max_leverage * eq - other_gross) / mid
        allowed = min(max_asset_qty, max_gross_qty)
        if abs(new_qty) <= allowed + 1e-12:
            return size
        clipped_dq = math.copysign(allowed, new_qty) - cur_qty
        if (side == "BUY" and clipped_dq <= 1e-12) or (side == "SELL" and clipped_dq >= -1e-12):
            return 0.0
        return min(size, abs(clipped_dq))

    def replace_quotes(
        self,
        asset: str,
        orders: tuple[LimitOrder, ...],
        book: L2Book | None,
        ts_ms: int,
        reason: str,
    ) -> list[QuoteEvent]:
        events: list[QuoteEvent] = []
        for old in self._quotes.get(asset, []):
            events.append(
                QuoteEvent(
                    quote_id=old.quote_id,
                    ts_ms=ts_ms,
                    version=self.version,
                    asset=asset,
                    side=old.side,
                    price=old.price,
                    size=old.remaining,
                    queue_ahead=old.queue_ahead,
                    pre_touch_mid=old.pre_touch_mid,
                    status="cancelled",
                    reason="refresh",
                )
            )
        new_resting: list[RestingQuote] = []
        for lo in orders:
            if lo.size <= 0 or lo.price <= 0:
                continue
            px = round_hl_price(lo.price, HL_SZ_DECIMALS.get(asset, 3), side=lo.side)
            qid = self._next_id("q")
            if book is None or book.bid <= 0 or book.ask <= 0:
                events.append(
                    QuoteEvent(
                        quote_id=qid,
                        ts_ms=ts_ms,
                        version=self.version,
                        asset=asset,
                        side=lo.side,
                        price=px,
                        size=lo.size,
                        queue_ahead=None,
                        pre_touch_mid=None,
                        status="rejected",
                        reason="no_l2_book",
                    )
                )
                continue
            # Post-only cross check against live L2 touch
            if (lo.side == "BUY" and px >= book.ask - _PX_TOL) or (
                lo.side == "SELL" and px <= book.bid + _PX_TOL
            ):
                events.append(
                    QuoteEvent(
                        quote_id=qid,
                        ts_ms=ts_ms,
                        version=self.version,
                        asset=asset,
                        side=lo.side,
                        price=px,
                        size=lo.size,
                        queue_ahead=None,
                        pre_touch_mid=book.mid,
                        status="rejected",
                        reason="post_only_cross",
                    )
                )
                continue
            q_ahead = book.depth_at_price(lo.side, px)
            rq = RestingQuote(
                quote_id=qid,
                version=self.version,
                asset=asset,
                side=lo.side,
                price=px,
                size=lo.size,
                remaining=lo.size,
                placed_ts_ms=ts_ms,
                queue_ahead=q_ahead,
                cum_vol_at_px=0.0,
                touched=False,
                pre_touch_mid=book.mid,
                reason=reason,
            )
            new_resting.append(rq)
            events.append(
                QuoteEvent(
                    quote_id=qid,
                    ts_ms=ts_ms,
                    version=self.version,
                    asset=asset,
                    side=lo.side,
                    price=px,
                    size=lo.size,
                    queue_ahead=q_ahead,
                    pre_touch_mid=book.mid,
                    status="placed",
                    reason=reason,
                )
            )
        self._quotes[asset] = new_resting
        return events

    def on_l2_update(self, book: L2Book) -> list[ShadowFill]:
        """Update pre-touch mids on untouched quotes and resolve due +10s/+1m markouts."""
        mid = book.mid
        if mid <= 0:
            return []
        for q in self._quotes.get(book.asset, []):
            if q.touched:
                continue
            # If the opposing touch has reached or crossed our price, freeze pre_touch_mid
            if (q.side == "BUY" and book.ask <= q.price + _PX_TOL) or (
                q.side == "SELL" and book.bid >= q.price - _PX_TOL
            ):
                q.touched = True
            else:
                q.pre_touch_mid = mid

        updated: list[ShadowFill] = []
        still_pending: list[ShadowFill] = []
        for sf in self._pending_markouts:
            if sf.asset != book.asset:
                still_pending.append(sf)
                continue
            changed = False
            sign = 1.0 if sf.side == "BUY" else -1.0
            if sf.mid_10s is None and book.ts_ms >= sf.ts_ms + 10_000:
                sf.mid_10s = mid
                sf.markout_10s_bps = sign * (mid - sf.price) / sf.price * 1e4
                sf.markout_10s_ts_ms = book.ts_ms
                changed = True
            if sf.mid_60s is None and book.ts_ms >= sf.ts_ms + 60_000:
                sf.mid_60s = mid
                sf.markout_60s_bps = sign * (mid - sf.price) / sf.price * 1e4
                sf.markout_60s_ts_ms = book.ts_ms
                changed = True
            if changed:
                updated.append(sf)
            if sf.mid_60s is None:
                still_pending.append(sf)
        self._pending_markouts = still_pending
        return updated

    def on_trade(
        self,
        asset: str,
        px: float,
        sz: float,
        trade_ts_ms: int,
        mids: dict[str, float],
        trade_tid: int | None = None,
    ) -> tuple[list[ShadowFill], list[QuoteEvent]]:
        """Process one Hyperliquid trade print against resting quotes on asset."""
        quotes = self._quotes.get(asset)
        if not quotes or px <= 0 or sz <= 0:
            return [], []

        fills_out: list[ShadowFill] = []
        q_events: list[QuoteEvent] = []
        remaining_quotes: list[RestingQuote] = []
        cur_mid = mids.get(asset, px)

        for q in quotes:
            if trade_ts_ms < q.placed_ts_ms or q.remaining <= 1e-12:
                if q.remaining > 1e-12:
                    remaining_quotes.append(q)
                continue

            trigger: Literal["trade_through", "queue_cleared"] | None = None
            raw_fill_qty = 0.0

            if q.side == "BUY":
                if px < q.price - _PX_TOL:
                    q.touched = True
                    trigger = "trade_through"
                    raw_fill_qty = q.remaining
                elif abs(px - q.price) <= _PX_TOL:
                    q.touched = True
                    q.cum_vol_at_px += sz
                    if q.cum_vol_at_px > q.queue_ahead + 1e-12:
                        trigger = "queue_cleared"
                        raw_fill_qty = min(q.remaining, q.cum_vol_at_px - q.queue_ahead)
                        q.queue_ahead = q.cum_vol_at_px
            else:  # SELL
                if px > q.price + _PX_TOL:
                    q.touched = True
                    trigger = "trade_through"
                    raw_fill_qty = q.remaining
                elif abs(px - q.price) <= _PX_TOL:
                    q.touched = True
                    q.cum_vol_at_px += sz
                    if q.cum_vol_at_px > q.queue_ahead + 1e-12:
                        trigger = "queue_cleared"
                        raw_fill_qty = min(q.remaining, q.cum_vol_at_px - q.queue_ahead)
                        q.queue_ahead = q.cum_vol_at_px

            if trigger is not None and raw_fill_qty > 1e-12:
                fill_qty = self._cap_fill_qty(asset, q.side, raw_fill_qty, mids)
                if fill_qty > 1e-12:
                    sf = self._apply_maker_fill(
                        q=q,
                        fill_qty=fill_qty,
                        ts_ms=trade_ts_ms,
                        mid_at_fill=cur_mid,
                        trigger=trigger,
                        trade_tid=trade_tid,
                    )
                    fills_out.append(sf)
                    self._pending_markouts.append(sf)
                    q.remaining -= fill_qty
                    q_events.append(
                        QuoteEvent(
                            quote_id=q.quote_id,
                            ts_ms=trade_ts_ms,
                            version=self.version,
                            asset=asset,
                            side=q.side,
                            price=q.price,
                            size=fill_qty,
                            queue_ahead=q.queue_ahead,
                            pre_touch_mid=q.pre_touch_mid,
                            status="filled" if q.remaining <= 1e-12 else "partial_fill",
                            reason=trigger,
                        )
                    )
            if q.remaining > 1e-12:
                remaining_quotes.append(q)

        self._quotes[asset] = remaining_quotes
        return fills_out, q_events

    def _apply_maker_fill(
        self,
        q: RestingQuote,
        fill_qty: float,
        ts_ms: int,
        mid_at_fill: float,
        trigger: Literal["trade_through", "queue_cleared"],
        trade_tid: int | None,
    ) -> ShadowFill:
        led = self._ledger[q.asset]
        dq = fill_qty if q.side == "BUY" else -fill_qty
        notional = fill_qty * q.price
        fee = notional * self.maker_fee_rate(q.asset)

        old_qty = led.qty
        new_qty = old_qty + dq
        if abs(old_qty) < 1e-12:
            led.avg_entry = q.price if abs(new_qty) > 1e-12 else 0.0
        elif (old_qty > 0 and dq > 0) or (old_qty < 0 and dq < 0):
            led.avg_entry = (abs(old_qty) * led.avg_entry + fill_qty * q.price) / abs(new_qty)
        else:
            closed = min(abs(old_qty), fill_qty)
            direction = 1.0 if old_qty > 0 else -1.0
            led.realized_price_pnl += direction * closed * (q.price - led.avg_entry)
            if abs(new_qty) < 1e-12:
                new_qty = 0.0
                led.avg_entry = 0.0
            elif (old_qty > 0 and new_qty < 0) or (old_qty < 0 and new_qty > 0):
                led.avg_entry = q.price

        led.qty = new_qty
        led.fees += fee
        self.cash -= dq * q.price + fee
        self.fees += fee
        self.turnover += notional
        self.n_trades += 1
        self.n_maker_fills += 1

        pre_mid = q.pre_touch_mid if q.pre_touch_mid > 0 else mid_at_fill
        sign = 1.0 if q.side == "BUY" else -1.0
        edge_bps = sign * (pre_mid - q.price) / pre_mid * 1e4 if pre_mid > 0 else 0.0

        return ShadowFill(
            fill_id=self._next_id("f"),
            quote_id=q.quote_id,
            ts_ms=ts_ms,
            version=self.version,
            asset=q.asset,
            side=q.side,
            price=q.price,
            qty=fill_qty,
            notional=notional,
            fee=fee,
            trigger=trigger,
            queue_ahead=q.queue_ahead,
            cum_vol_at_px=q.cum_vol_at_px,
            pre_touch_mid=pre_mid,
            mid_at_fill=mid_at_fill,
            edge_at_fill_bps=edge_bps,
            trade_tid=trade_tid,
        )

    def process_funding(
        self, ts: int, markets: dict[str, MarketState]
    ) -> list[tuple[int, str, str, float, float, float, float]]:
        cur_hour = ts // 3600
        should_settle = False
        if self.last_funding_hour is None:
            self.last_funding_hour = cur_hour
            if ts % 3600 == 0:
                should_settle = True
        elif cur_hour > self.last_funding_hour:
            self.last_funding_hour = cur_hour
            should_settle = True

        events: list[tuple[int, str, str, float, float, float, float]] = []
        if should_settle:
            for asset, led in self._ledger.items():
                if abs(led.qty) < 1e-12:
                    continue
                m = markets.get(asset)
                if m is None or m.oracle_px <= 0:
                    continue
                fallback = (
                    m.settlement_funding_rate
                    if m.settlement_funding_rate is not None
                    else m.funding_rate
                )
                rate = self._prev_funding_rate.get(asset, fallback)
                payment = -led.qty * m.oracle_px * rate
                led.funding += payment
                self.cash += payment
                self.funding += payment
                events.append((ts, self.version, asset, rate, led.qty, m.oracle_px, payment))

        for asset, m in markets.items():
            settle = (
                m.settlement_funding_rate
                if m.settlement_funding_rate is not None
                else m.funding_rate
            )
            self._prev_funding_rate[asset] = float(settle)
        return events


def diagnose_gate_check(
    strategy: Strategy,
    asset: str,
    m: MarketState | None,
    sig: AssetSignal | None,
    n_orders: int,
    intent_reason: str,
) -> dict[str, Any]:
    """Compute gate metrics and explicit reject_reason for logging in gate_checks."""
    if m is None or not m.tradable or m.mid <= 0 or m.bid <= 0 or m.ask <= 0:
        return dict(
            tradable=0, spread_bps=None, vol_1h=None, house_vol_1h=None, prev_vol_1h=None,
            vol_ratio=None, vol_jump=None, tail_mass=None, funding_rate=None,
            passed=0, reject_reason="not_tradable", n_orders=n_orders,
        )
    max_sp = getattr(strategy, "MAX_MARKET_SPREAD_BPS", 15.0)
    if m.spread_bps > max_sp:
        return dict(
            tradable=1, spread_bps=m.spread_bps, vol_1h=None, house_vol_1h=None, prev_vol_1h=None,
            vol_ratio=None, vol_jump=None, tail_mass=None, funding_rate=m.funding_rate,
            passed=0, reject_reason="wide_spread", n_orders=n_orders,
        )
    if sig is None or sig.h24 is None or sig.h24.vol <= 0:
        return dict(
            tradable=1, spread_bps=m.spread_bps, vol_1h=None, house_vol_1h=None, prev_vol_1h=None,
            vol_ratio=None, vol_jump=None, tail_mass=None, funding_rate=m.funding_rate,
            passed=0, reject_reason="no_signal", n_orders=n_orders,
        )
    dist = sig.h24
    prev = sig.prev_h24
    vol_1h = dist.vol / _SQRT_24
    prev_vol_1h = (prev.vol / _SQRT_24) if (prev is not None and prev.vol > 0) else None
    h_vol_1h = dist.house_vol if (dist.house_vol and dist.house_vol > 0) else None
    vr = (vol_1h / h_vol_1h) if h_vol_1h else 1.0
    vj = (vol_1h / prev_vol_1h) if prev_vol_1h else 1.0
    tm = dist.left_tail_prob + dist.right_tail_prob

    vr_lim = getattr(strategy, "VOL_RATIO_PAUSE", getattr(strategy, "VOL_RATIO_HARD", 1.35))
    vj_lim = getattr(strategy, "VOL_JUMP_PAUSE", getattr(strategy, "VOL_JUMP_HARD", 1.35))
    tm_lim = getattr(strategy, "TAIL_MASS_PAUSE", getattr(strategy, "TAIL_MASS_HARD", 0.12))

    if vr > vr_lim:
        passed, reason = 0, "vol_ratio_gate"
    elif vj > vj_lim:
        passed, reason = 0, "vol_jump_gate"
    elif tm > tm_lim:
        passed, reason = 0, "tail_mass_gate"
    else:
        passed = 1
        if n_orders > 0:
            reason = "ok"
        elif intent_reason:
            reason = intent_reason
        else:
            reason = "no_order"

    return dict(
        tradable=1,
        spread_bps=m.spread_bps,
        vol_1h=vol_1h,
        house_vol_1h=h_vol_1h,
        prev_vol_1h=prev_vol_1h,
        vol_ratio=vr,
        vol_jump=vj,
        tail_mass=tm,
        funding_rate=m.funding_rate,
        passed=passed,
        reject_reason=reason,
        n_orders=n_orders,
    )


def open_shadow_db(db_path: str) -> sqlite3.Connection:
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path, timeout=30, check_same_thread=False)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.executescript(SHADOW_SCHEMA)
    conn.commit()
    return conn


class EquityShadowRunner:
    """Runs v3 & v4 fixed equity/commodity strategies on live HL WS trades + L2."""

    def __init__(
        self,
        db_path: str = DEFAULT_SHADOW_DB,
        duration_hours: float = 144.0,
        spool_1h: str = DEFAULT_SPOOL_1H,
        spool_24h: str = DEFAULT_SPOOL_24H,
        bx_db: str = DEFAULT_BX_DB,
    ) -> None:
        self.db_path = db_path
        self.duration_s = int(duration_hours * 3600)
        self.conn = open_shadow_db(db_path)
        self.risk = RiskConfig()
        self.hl_rest = HyperliquidPublicFeed()
        self.signals = SpoolSignalFeed(spool_1h=spool_1h, spool_24h=spool_24h, bx_db=bx_db)

        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._l2: dict[str, L2Book] = {}
        self._coin_to_asset: dict[str, str] = {
            HL_SYMBOLS[a][1]: a for a in EQUITY_COMMODITY_ASSETS
        }
        self._seen_tids: collections.deque[int] = collections.deque(maxlen=20_000)
        self._seen_tids_set: set[int] = set()
        self._ws_connected = False
        self._ws_trades_rx = 0
        self._ws_l2_rx = 0

        now_ts = int(time.time())
        meta_start = self._get_meta("started_ts")
        if meta_start is None:
            self.started_ts = now_ts
            self.end_ts = now_ts + self.duration_s
            self._set_meta("started_ts", str(self.started_ts))
            self._set_meta("end_ts", str(self.end_ts))
            self._set_meta("assets", ",".join(EQUITY_COMMODITY_ASSETS))
        else:
            self.started_ts = int(meta_start)
            self.end_ts = int(self._get_meta("end_ts") or (self.started_ts + self.duration_s))

        self.books: dict[str, RealisticMakerBook] = {}
        for ver in SHADOW_VERSIONS:
            strat = build_strategy(ver)
            book = RealisticMakerBook(strat, self.risk)
            self._load_or_init_book(book)
            self.books[ver] = book

    def _get_meta(self, key: str) -> str | None:
        row = self.conn.execute("SELECT value FROM shadow_run_meta WHERE key=?", (key,)).fetchone()
        return row[0] if row else None

    def _set_meta(self, key: str, value: str) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO shadow_run_meta(key, value) VALUES (?, ?)", (key, value)
        )
        self.conn.commit()

    def _load_or_init_book(self, book: RealisticMakerBook) -> None:
        ver = book.version
        row = self.conn.execute(
            "SELECT cash, fees, funding, turnover, n_trades, n_maker_fills, n_taker_fills, last_funding_hour "
            "FROM book_state WHERE version=?",
            (ver,),
        ).fetchone()
        if row is not None:
            (
                book.cash, book.fees, book.funding, book.turnover,
                book.n_trades, book.n_maker_fills, book.n_taker_fills,
                book.last_funding_hour,
            ) = row
            for a, qty, avg_e, rpnl, f, fund in self.conn.execute(
                "SELECT asset, qty, avg_entry, realized_price_pnl, fees, funding FROM holdings WHERE version=?",
                (ver,),
            ).fetchall():
                if a in book._ledger:
                    book._ledger[a] = _AssetLedger(qty, avg_e, rpnl, f, fund)
        else:
            live_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(self.started_ts))
            self.conn.execute(
                """INSERT OR REPLACE INTO strategy_meta
                   (version, name, description, source_path, github_url, live_since_utc, started_ts, start_equity)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    ver,
                    book.strategy.name,
                    book.strategy.description,
                    book.strategy.source_path,
                    github_source_url(book.strategy),
                    live_utc,
                    self.started_ts,
                    self.risk.start_equity,
                ),
            )
            self._persist_book_state(book, self.started_ts)
            self.conn.commit()

    def _persist_book_state(self, book: RealisticMakerBook, ts: int) -> None:
        self.conn.execute(
            """INSERT OR REPLACE INTO book_state
               (version, cash, fees, funding, turnover, n_trades, n_maker_fills, n_taker_fills, last_ts, last_funding_hour)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                book.version, book.cash, book.fees, book.funding, book.turnover,
                book.n_trades, book.n_maker_fills, book.n_taker_fills, ts, book.last_funding_hour,
            ),
        )
        for a, led in book._ledger.items():
            self.conn.execute(
                """INSERT OR REPLACE INTO holdings
                   (version, asset, qty, avg_entry, realized_price_pnl, fees, funding)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (book.version, a, led.qty, led.avg_entry, led.realized_price_pnl, led.fees, led.funding),
            )

    def _persist_quote_events(self, events: list[QuoteEvent]) -> None:
        if not events:
            return
        self.conn.executemany(
            """INSERT INTO quotes
               (quote_id, ts_ms, version, asset, side, price, size, queue_ahead, pre_touch_mid, status, reason)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            [
                (
                    e.quote_id, e.ts_ms, e.version, e.asset, e.side, e.price,
                    e.size, e.queue_ahead, e.pre_touch_mid, e.status, e.reason,
                )
                for e in events
            ],
        )

    def _persist_shadow_fills(self, fills: list[ShadowFill]) -> None:
        if not fills:
            return
        self.conn.executemany(
            """INSERT OR REPLACE INTO shadow_fills
               (fill_id, quote_id, ts_ms, version, asset, side, price, qty, notional, fee,
                trigger, queue_ahead, cum_vol_at_px, pre_touch_mid, mid_at_fill, edge_at_fill_bps,
                mid_10s, markout_10s_bps, markout_10s_ts_ms,
                mid_60s, markout_60s_bps, markout_60s_ts_ms, trade_tid)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            [
                (
                    f.fill_id, f.quote_id, f.ts_ms, f.version, f.asset, f.side, f.price,
                    f.qty, f.notional, f.fee, f.trigger, f.queue_ahead, f.cum_vol_at_px,
                    f.pre_touch_mid, f.mid_at_fill, f.edge_at_fill_bps,
                    f.mid_10s, f.markout_10s_bps, f.markout_10s_ts_ms,
                    f.mid_60s, f.markout_60s_bps, f.markout_60s_ts_ms, f.trade_tid,
                )
                for f in fills
            ],
        )
        self.conn.executemany(
            """INSERT INTO fills
               (ts, version, asset, side, liquidity, qty, price, mid, notional, fee, slip_bps, reason)
               VALUES (?, ?, ?, ?, 'maker', ?, ?, ?, ?, ?, ?, ?)""",
            [
                (
                    f.ts_ms // 1000, f.version, f.asset, f.side, f.qty, f.price,
                    f.pre_touch_mid, f.notional, f.fee, -f.edge_at_fill_bps, f.trigger,
                )
                for f in fills
            ],
        )

    def _update_markouts_db(self, updated: list[ShadowFill]) -> None:
        if not updated:
            return
        self.conn.executemany(
            """UPDATE shadow_fills
               SET mid_10s=?, markout_10s_bps=?, markout_10s_ts_ms=?,
                   mid_60s=?, markout_60s_bps=?, markout_60s_ts_ms=?
               WHERE fill_id=?""",
            [
                (
                    f.mid_10s, f.markout_10s_bps, f.markout_10s_ts_ms,
                    f.mid_60s, f.markout_60s_bps, f.markout_60s_ts_ms, f.fill_id,
                )
                for f in updated
            ],
        )

    def _handle_ws_message(self, raw: str) -> None:
        try:
            msg = json.loads(raw)
        except Exception:
            return
        ch = msg.get("channel")
        data = msg.get("data")
        if ch == "l2Book" and isinstance(data, dict):
            asset = self._coin_to_asset.get(str(data.get("coin", "")))
            if not asset:
                return
            levels = data.get("levels", [])
            if len(levels) < 2:
                return
            bids = tuple((float(x["px"]), float(x["sz"])) for x in levels[0] if float(x["sz"]) > 0)
            asks = tuple((float(x["px"]), float(x["sz"])) for x in levels[1] if float(x["sz"]) > 0)
            ts_ms = int(data.get("time") or int(time.time() * 1000))
            book = L2Book(asset=asset, ts_ms=ts_ms, bids=bids, asks=asks)
            with self._lock:
                self._l2[asset] = book
                self._ws_l2_rx += 1
                updated_all: list[ShadowFill] = []
                for b in self.books.values():
                    updated_all.extend(b.on_l2_update(book))
                if updated_all:
                    self._update_markouts_db(updated_all)
                    self.conn.commit()
        elif ch == "trades" and isinstance(data, list):
            with self._lock:
                mids = {a: b.mid for a, b in self._l2.items() if b.mid > 0}
                all_fills: list[ShadowFill] = []
                all_qev: list[QuoteEvent] = []
                for tr in data:
                    asset = self._coin_to_asset.get(str(tr.get("coin", "")))
                    if not asset:
                        continue
                    tid = tr.get("tid")
                    if tid is not None:
                        tid_i = int(tid)
                        if tid_i in self._seen_tids_set:
                            continue
                        if len(self._seen_tids) == self._seen_tids.maxlen:
                            evicted = self._seen_tids.popleft()
                            self._seen_tids_set.discard(evicted)
                        self._seen_tids.append(tid_i)
                        self._seen_tids_set.add(tid_i)
                    else:
                        tid_i = None
                    px = float(tr["px"])
                    sz = float(tr["sz"])
                    ts_ms = int(tr.get("time") or int(time.time() * 1000))
                    self._ws_trades_rx += 1
                    for b in self.books.values():
                        fs, qev = b.on_trade(asset, px, sz, ts_ms, mids, trade_tid=tid_i)
                        all_fills.extend(fs)
                        all_qev.extend(qev)
                if all_fills or all_qev:
                    self._persist_shadow_fills(all_fills)
                    self._persist_quote_events(all_qev)
                    now_s = int(time.time())
                    for b in self.books.values():
                        self._persist_book_state(b, now_s)
                    self.conn.commit()

    async def _ws_loop(self) -> None:
        import websockets

        backoff = 1.0
        while not self._stop.is_set():
            try:
                async with websockets.connect(
                    HL_WS_URL, ping_interval=20, ping_timeout=20, max_size=4 * 1024 * 1024
                ) as ws:
                    self._ws_connected = True
                    backoff = 1.0
                    for a in EQUITY_COMMODITY_ASSETS:
                        coin = HL_SYMBOLS[a][1]
                        await ws.send(json.dumps({"method": "subscribe", "subscription": {"type": "l2Book", "coin": coin}}))
                        await ws.send(json.dumps({"method": "subscribe", "subscription": {"type": "trades", "coin": coin}}))
                    log(f"equity_shadow WS connected and subscribed to {len(EQUITY_COMMODITY_ASSETS)} xyz assets")
                    while not self._stop.is_set():
                        try:
                            raw = await asyncio.wait_for(ws.recv(), timeout=5.0)
                            self._handle_ws_message(raw)
                        except asyncio.TimeoutError:
                            continue
            except Exception as e:
                self._ws_connected = False
                if not self._stop.is_set():
                    log(f"WARN equity_shadow WS error ({e}); reconnecting in {backoff:.0f}s")
                    await asyncio.sleep(backoff)
                    backoff = min(backoff * 2.0, 30.0)

    def _start_ws_thread(self) -> threading.Thread:
        def _run() -> None:
            asyncio.run(self._ws_loop())

        t = threading.Thread(target=_run, name="hl-equity-ws", daemon=True)
        t.start()
        return t

    def _seed_house_prices(self, now_ts: int) -> None:
        """Seed 6h of 1m closes for equity/commodity assets so house_sigma is ready at tick 0."""
        self.signals.refresh_house_prices(self.hl_rest, now_ts)

    def step_minute(self, ts: int) -> None:
        """Run one 1-minute decision + mark + funding tick across v3 and v4."""
        # Fetch REST market state (funding rates, oracle_px, OI) + fallback L2
        all_markets, _ = self.hl_rest.fetch_markets(ts)
        self.signals.refresh_house_prices(self.hl_rest, ts)
        all_sigs = self.signals.fetch_signals(ts)

        ts_ms = int(time.time() * 1000)
        eq_markets: dict[str, MarketState] = {}
        with self._lock:
            for a in EQUITY_COMMODITY_ASSETS:
                m = all_markets.get(a)
                live_l2 = self._l2.get(a)
                if m is None:
                    continue
                if live_l2 is not None and live_l2.bid > 0 and live_l2.ask > 0:
                    m = dataclasses.replace(
                        m,
                        bid=live_l2.bid,
                        ask=live_l2.ask,
                        mid=live_l2.mid,
                        spread_bps=live_l2.spread_bps,
                        bids=live_l2.bids,
                        asks=live_l2.asks,
                    )
                elif m.bids and m.asks:
                    self._l2[a] = L2Book(asset=a, ts_ms=ts_ms, bids=m.bids, asks=m.asks)
                eq_markets[a] = m

            mids = {a: m.mid for a, m in eq_markets.items() if m.mid > 0}
            eq_sigs = {a: all_sigs[a] for a in EQUITY_COMMODITY_ASSETS if a in all_sigs}
            tick_num = ts // 60

            for ver, book in self.books.items():
                # 1. Funding accrual at UTC hour rollover
                f_events = book.process_funding(ts, eq_markets)
                if f_events:
                    self.conn.executemany(
                        "INSERT INTO funding_events (ts, version, asset, rate, qty, oracle_px, payment) VALUES (?, ?, ?, ?, ?, ?, ?)",
                        f_events,
                    )

                # 2. Strategy decision
                state = State(
                    ts=ts,
                    tick=tick_num,
                    markets=eq_markets,
                    signals=eq_sigs,
                    portfolio=book.portfolio_state(mids),
                    risk=self.risk,
                )
                dec = book.strategy.decide(state)
                refresh_min = getattr(book.strategy, "REFRESH_MINUTES", 5)
                is_refresh = (tick_num % refresh_min == 0)

                if is_refresh:
                    all_qev: list[QuoteEvent] = []
                    for a in EQUITY_COMMODITY_ASSETS:
                        intent = dec.intents.get(a)
                        orders = intent.limit_orders if (intent and not intent.keep_existing) else ()
                        reason = intent.reason if intent else ""
                        if intent is None or not intent.keep_existing:
                            qev = book.replace_quotes(a, orders, self._l2.get(a), ts_ms, reason)
                            all_qev.extend(qev)
                        diag = diagnose_gate_check(
                            book.strategy, a, eq_markets.get(a), eq_sigs.get(a), len(orders), reason
                        )
                        self.conn.execute(
                            """INSERT OR REPLACE INTO gate_checks
                               (ts, version, asset, tradable, spread_bps, vol_1h, house_vol_1h,
                                prev_vol_1h, vol_ratio, vol_jump, tail_mass, funding_rate,
                                passed, reject_reason, n_orders)
                               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                            (
                                ts, ver, a, diag["tradable"], diag["spread_bps"], diag["vol_1h"],
                                diag["house_vol_1h"], diag["prev_vol_1h"], diag["vol_ratio"],
                                diag["vol_jump"], diag["tail_mass"], diag["funding_rate"],
                                diag["passed"], diag["reject_reason"], diag["n_orders"],
                            ),
                        )
                    self._persist_quote_events(all_qev)

                # 3. 1-minute mark
                ps = book.portfolio_state(mids)
                gross_pnl = (ps.equity - self.risk.start_equity) + book.fees - book.funding
                self.conn.execute(
                    """INSERT OR REPLACE INTO marks
                       (ts, version, equity, cash, gross_exposure, net_exposure, gross_pnl, fees, funding, turnover, n_trades)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        ts, ver, ps.equity, book.cash, ps.gross_exposure, ps.net_exposure,
                        gross_pnl, book.fees, book.funding, book.turnover, book.n_trades,
                    ),
                )
                self._persist_book_state(book, ts)
            self.conn.commit()

    def run(self, once: bool = False) -> None:
        def _sig_handler(signum: int, _frame: Any) -> None:
            log(f"equity_shadow received signal {signum}, shutting down cleanly")
            self._stop.set()

        signal.signal(signal.SIGTERM, _sig_handler)
        signal.signal(signal.SIGINT, _sig_handler)

        log(
            f"equity_shadow starting: db={self.db_path} versions={SHADOW_VERSIONS} "
            f"assets={EQUITY_COMMODITY_ASSETS} end_utc={time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(self.end_ts))}"
        )
        self.signals.start_background_loader()
        self._start_ws_thread()
        # Allow 3 seconds for initial WS l2Book snapshots and signal loader warmup
        time.sleep(3.0)
        self._seed_house_prices(int(time.time()))

        if once:
            ts = (int(time.time()) // 60) * 60
            self.step_minute(ts)
            log(f"equity_shadow --once complete at ts={ts} ws_l2={self._ws_l2_rx} ws_trades={self._ws_trades_rx}")
            self._stop.set()
            return

        last_min = 0
        while not self._stop.is_set():
            now = int(time.time())
            if now >= self.end_ts:
                log(f"equity_shadow reached 6-day end_ts={self.end_ts}, exiting cleanly")
                break
            cur_min = (now // 60) * 60
            if cur_min > last_min:
                try:
                    self.step_minute(cur_min)
                    last_min = cur_min
                    if (cur_min // 60) % 15 == 0:
                        counts = {v: b.n_maker_fills for v, b in self.books.items()}
                        log(
                            f"equity_shadow tick ts={cur_min} ws_ok={self._ws_connected} "
                            f"ws_l2={self._ws_l2_rx} ws_trades={self._ws_trades_rx} fills={counts}"
                        )
                except Exception:
                    log("ERROR equity_shadow step_minute failed:\n" + traceback.format_exc())
            self._stop.wait(timeout=2.0)

        self.conn.close()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="SN50 6-day equity & commodity paper shadow runner")
    ap.add_argument("--db", default=DEFAULT_SHADOW_DB)
    ap.add_argument("--duration-hours", type=float, default=144.0)
    ap.add_argument("--once", action="store_true")
    args = ap.parse_args(argv)
    runner = EquityShadowRunner(db_path=args.db, duration_hours=args.duration_hours)
    runner.run(once=args.once)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
