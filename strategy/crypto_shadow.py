#!/usr/bin/env python3
"""6-day crypto paper shadow: v1/v2 logic on 1h signals with the realistic maker-fill model.

PAPER ONLY. Public, keyless Hyperliquid WebSocket (trades + l2Book) and REST /info
only; read-only on the SN50 validator spool and BX metadata. Writes exclusively to
its own SQLite database (default /srv/sn50/crypto-shadow/crypto_shadow.sqlite).
Never touches the live v0/v1/v2 paper books, /var/lib/sn50-strategy/strategy.sqlite
or the equity shadow DB.

Reuses the realistic maker-fill model of strategy/equity_shadow.py unchanged
(post-only cross rejection; fill only on trade-through or when cumulative traded
volume at our price exceeds the L2 queue ahead at placement; pre-touch mid;
+10s/+1m markouts from the L2 mid stream). Adds the logging committed to c0prhd
in #50 synth:
  - every quote row stores the 1h ensemble z (mean_ret / vol), 1h tail mass
    (left_tail_prob + right_tail_prob) and the tail flag (tail mass above the
    strategy's tail-mass limit) of the signal current at quote time;
  - every fill stores the touch time (first L2 touch or trade at/through our
    price), the pre-touch mid, and mids at +10s, +1m and +5m after the fill, each
    with its own timestamp, taken from the Hyperliquid L2 mid stream.

Books are exported as v1_tail_gated_mm_crypto_shadow and
v2_tail_gated_carry_crypto_shadow so they sit beside (not instead of) the live
v1/v2 A/B books in /paper/versions.json.

Usage:
  python3 -m strategy.crypto_shadow \
    [--db /srv/sn50/crypto-shadow/crypto_shadow.sqlite] \
    [--duration-hours 144]
"""
from __future__ import annotations

import argparse
import asyncio
import collections
import dataclasses
import json
import os
import signal
import sqlite3
import threading
import time
import traceback
from pathlib import Path
from typing import Any

from .equity_shadow import (
    HL_WS_URL,
    L2Book,
    QuoteEvent,
    RealisticMakerBook,
    ShadowFill,
    _AssetLedger,
    diagnose_gate_check,
)
from .registry import build_strategy, github_source_url
from .runner import (
    DEFAULT_BX_DB,
    DEFAULT_SPOOL_1H,
    DEFAULT_SPOOL_24H,
    HyperliquidPublicFeed,
    SpoolSignalFeed,
    log,
)
from .types import (
    ASSETS_1H,
    HL_SYMBOLS,
    AssetSignal,
    MarketState,
    RiskConfig,
    State,
    Strategy,
)

CRYPTO_ASSETS: tuple[str, ...] = tuple(ASSETS_1H)
# (exported book version, underlying immutable strategy logic)
SHADOW_BOOKS: tuple[tuple[str, str], ...] = (
    ("v1_tail_gated_mm_crypto_shadow", "v1_tail_gated_mm"),
    ("v2_tail_gated_carry_crypto_shadow", "v2_tail_gated_carry"),
)
DEFAULT_SHADOW_DB = os.environ.get(
    "SN50_CRYPTO_SHADOW_DB", "/srv/sn50/crypto-shadow/crypto_shadow.sqlite"
)
MARKOUT_5M_MS = 300_000
_PX_TOL = 1e-9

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
    z_1h REAL,
    signal_round_ts INTEGER,
    tail_flag INTEGER,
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
    reason TEXT NOT NULL,
    z_1h REAL,
    tail_mass REAL,
    tail_flag INTEGER,
    signal_round_ts INTEGER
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
    trade_tid INTEGER,
    touch_ts_ms INTEGER,
    mid_300s REAL,
    markout_300s_bps REAL,
    markout_300s_ts_ms INTEGER,
    quote_z_1h REAL,
    quote_tail_mass REAL,
    quote_tail_flag INTEGER,
    quote_ts_ms INTEGER
);
CREATE TABLE IF NOT EXISTS shadow_run_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_gate_checks_ver_ts ON gate_checks(version, ts);
CREATE INDEX IF NOT EXISTS idx_quotes_ver_ts ON quotes(version, ts_ms);
CREATE INDEX IF NOT EXISTS idx_quotes_qid ON quotes(quote_id);
CREATE INDEX IF NOT EXISTS idx_shadow_fills_ver_ts ON shadow_fills(version, ts_ms);
"""


@dataclasses.dataclass(frozen=True)
class SignalCtx:
    """1h signal snapshot attached to quotes placed while it is current."""

    z_1h: float | None
    tail_mass: float | None
    tail_flag: int | None
    round_ts: int | None


def signal_ctx_1h(strategy: Strategy, sig: AssetSignal | None) -> SignalCtx:
    """1h z, tail mass and tail flag exactly as the v1/v2 logic reads the 1h signal."""
    if sig is None:
        return SignalCtx(None, None, None, None)
    use_24h = sig.h1 is None
    dist = sig.h24 if use_24h else sig.h1
    if dist is None or dist.vol <= 0:
        return SignalCtx(None, None, None, None)
    z = dist.mean_ret / dist.vol
    tm = dist.left_tail_prob + dist.right_tail_prob
    tm_lim = getattr(strategy, "TAIL_MASS_PAUSE", getattr(strategy, "TAIL_MASS_HARD", 0.12))
    return SignalCtx(z, tm, 1 if tm > tm_lim else 0, int(dist.round_ts))


class CryptoMakerBook(RealisticMakerBook):
    """RealisticMakerBook for the crypto assets, with touch-time and +5m tracking."""

    def __init__(self, strategy: Strategy, book_version: str, risk: RiskConfig | None = None) -> None:
        super().__init__(strategy, risk)
        self.logic_version = strategy.version
        self.version = book_version
        self._ledger = {a: _AssetLedger() for a in CRYPTO_ASSETS}
        self._quotes = {a: [] for a in CRYPTO_ASSETS}
        self.touch_ts: dict[str, int] = {}
        self.fill_touch: dict[str, int | None] = {}
        self._pending_5m: list[ShadowFill] = []
        self.done_5m: list[ShadowFill] = []
        self.quote_ctx: dict[str, SignalCtx] = {}
        self.ctx_now: dict[str, SignalCtx] = {}

    def _mark_touch(self, q: Any, ts_ms: int) -> None:
        if q.quote_id not in self.touch_ts:
            self.touch_ts[q.quote_id] = ts_ms

    def replace_quotes(self, asset, orders, book, ts_ms, reason):  # type: ignore[override]
        events = super().replace_quotes(asset, orders, book, ts_ms, reason)
        ctx = self.ctx_now.get(asset, SignalCtx(None, None, None, None))
        for e in events:
            if e.status != "cancelled":
                self.quote_ctx.setdefault(e.quote_id, ctx)
        return events

    def on_l2_update(self, book: L2Book) -> list[ShadowFill]:
        before = {q.quote_id: q.touched for q in self._quotes.get(book.asset, [])}
        updated = super().on_l2_update(book)
        if book.mid > 0:
            for q in self._quotes.get(book.asset, []):
                if q.touched and not before.get(q.quote_id, False):
                    self._mark_touch(q, book.ts_ms)
            self._resolve_5m(book)
        return updated

    def on_trade(self, asset, px, sz, trade_ts_ms, mids, trade_tid=None):  # type: ignore[override]
        before = {q.quote_id: q.touched for q in self._quotes.get(asset, [])}
        fills, qev = super().on_trade(asset, px, sz, trade_ts_ms, mids, trade_tid=trade_tid)
        filled_qids = {f.quote_id for f in fills}
        for q in self._quotes.get(asset, []):
            if q.touched and not before.get(q.quote_id, False):
                self._mark_touch(q, trade_ts_ms)
        for qid in filled_qids:
            # fully filled quotes leave the book; a trade at/through our price is itself a touch
            self.touch_ts.setdefault(qid, trade_ts_ms)
        for f in fills:
            self.fill_touch[f.fill_id] = self.touch_ts.get(f.quote_id, trade_ts_ms)
            self._pending_5m.append(f)
        return fills, qev

    def _resolve_5m(self, book: L2Book) -> list[ShadowFill]:
        done: list[ShadowFill] = []
        still: list[ShadowFill] = []
        for sf in self._pending_5m:
            if sf.asset == book.asset and book.ts_ms >= sf.ts_ms + MARKOUT_5M_MS:
                sign = 1.0 if sf.side == "BUY" else -1.0
                sf.mid_300s = book.mid  # type: ignore[attr-defined]
                sf.markout_300s_bps = sign * (book.mid - sf.price) / sf.price * 1e4  # type: ignore[attr-defined]
                sf.markout_300s_ts_ms = book.ts_ms  # type: ignore[attr-defined]
                done.append(sf)
            else:
                still.append(sf)
        self._pending_5m = still
        self.done_5m.extend(done)
        return done


def diagnose_gate_check_1h(strategy, asset, m, sig, n_orders, intent_reason) -> dict[str, Any]:
    """Gate diagnostics on the 1h signal, using the same inputs as the v1/v2 1h path."""
    base = dict(
        tradable=1, spread_bps=None, vol_1h=None, house_vol_1h=None, prev_vol_1h=None,
        vol_ratio=None, vol_jump=None, tail_mass=None, funding_rate=None,
        passed=0, reject_reason="", n_orders=n_orders,
    )
    if m is None or not m.tradable or m.mid <= 0 or m.bid <= 0 or m.ask <= 0:
        base.update(tradable=0, reject_reason="not_tradable")
        return base
    base.update(spread_bps=m.spread_bps, funding_rate=m.funding_rate)
    max_sp = getattr(strategy, "MAX_MARKET_SPREAD_BPS", 15.0)
    if m.spread_bps > max_sp:
        base.update(reject_reason="wide_spread")
        return base
    dist = sig.h1 if sig is not None else None
    if dist is None or dist.vol <= 0:
        base.update(reject_reason="no_signal")
        return base
    prev = sig.prev_h1 if sig is not None else None
    vol_1h = dist.vol
    prev_vol_1h = prev.vol if (prev is not None and prev.vol > 0) else None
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
        reason = "ok" if n_orders > 0 else (intent_reason or "no_order")
    base.update(
        vol_1h=vol_1h, house_vol_1h=h_vol_1h, prev_vol_1h=prev_vol_1h,
        vol_ratio=vr, vol_jump=vj, tail_mass=tm, passed=passed, reject_reason=reason,
    )
    return base


def open_crypto_db(db_path: str) -> sqlite3.Connection:
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path, timeout=30, check_same_thread=False)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.executescript(SCHEMA)
    conn.commit()
    return conn


class CryptoShadowRunner:
    """Runs v1 & v2 logic on BTC/ETH/SOL/XRP/HYPE with live HL WS trades + L2."""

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
        self.conn = open_crypto_db(db_path)
        self.risk = RiskConfig()
        self.hl_rest = HyperliquidPublicFeed()
        self.signals = SpoolSignalFeed(spool_1h=spool_1h, spool_24h=spool_24h, bx_db=bx_db)

        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._l2: dict[str, L2Book] = {}
        self._coin_to_asset = {HL_SYMBOLS[a][1]: a for a in CRYPTO_ASSETS}
        self._seen_tids: collections.deque[int] = collections.deque(maxlen=50_000)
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
            self._set_meta("assets", ",".join(CRYPTO_ASSETS))
        else:
            self.started_ts = int(meta_start)
            self.end_ts = int(self._get_meta("end_ts") or (self.started_ts + self.duration_s))

        self.books: dict[str, CryptoMakerBook] = {}
        for book_ver, logic_ver in SHADOW_BOOKS:
            strat = build_strategy(logic_ver)
            book = CryptoMakerBook(strat, book_ver, self.risk)
            self._load_or_init_book(book)
            self.books[book_ver] = book
        self._reload_pending_5m()

    def _get_meta(self, key: str) -> str | None:
        row = self.conn.execute("SELECT value FROM shadow_run_meta WHERE key=?", (key,)).fetchone()
        return row[0] if row else None

    def _set_meta(self, key: str, value: str) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO shadow_run_meta(key, value) VALUES (?, ?)", (key, value)
        )
        self.conn.commit()

    def _load_or_init_book(self, book: CryptoMakerBook) -> None:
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
            strat = book.strategy
            self.conn.execute(
                """INSERT OR REPLACE INTO strategy_meta
                   (version, name, description, source_path, github_url, live_since_utc, started_ts, start_equity)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    ver,
                    f"{strat.name} (crypto realistic-fill shadow)",
                    (
                        f"Paper shadow of {strat.version} logic on 1h signals for BTC/ETH/SOL/XRP/HYPE with the "
                        "realistic maker-fill model (trade-through or queue-cleared only). " + strat.description
                    ),
                    strat.source_path,
                    github_source_url(strat),
                    live_utc,
                    self.started_ts,
                    self.risk.start_equity,
                ),
            )
            self._persist_book_state(book, self.started_ts)
            self.conn.commit()

    def _reload_pending_5m(self) -> None:
        """After a restart, keep resolving +5m mids for recent fills that lack them."""
        cutoff = int(time.time() * 1000) - 3_600_000
        for row in self.conn.execute(
            "SELECT fill_id, quote_id, ts_ms, version, asset, side, price, qty, notional, fee, trigger, "
            "queue_ahead, cum_vol_at_px, pre_touch_mid, mid_at_fill, edge_at_fill_bps "
            "FROM shadow_fills WHERE mid_300s IS NULL AND ts_ms >= ?",
            (cutoff,),
        ).fetchall():
            book = self.books.get(row[3])
            if book is None:
                continue
            book._pending_5m.append(ShadowFill(*row))

    def _persist_book_state(self, book: CryptoMakerBook, ts: int) -> None:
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

    def _book_for(self, version: str) -> CryptoMakerBook | None:
        return self.books.get(version)

    def _persist_quote_events(self, events: list[QuoteEvent]) -> None:
        if not events:
            return
        rows = []
        for e in events:
            b = self._book_for(e.version)
            ctx = b.quote_ctx.get(e.quote_id) if b is not None else None
            if ctx is None and b is not None:
                ctx = b.ctx_now.get(e.asset)
            ctx = ctx or SignalCtx(None, None, None, None)
            rows.append(
                (
                    e.quote_id, e.ts_ms, e.version, e.asset, e.side, e.price,
                    e.size, e.queue_ahead, e.pre_touch_mid, e.status, e.reason,
                    ctx.z_1h, ctx.tail_mass, ctx.tail_flag, ctx.round_ts,
                )
            )
        self.conn.executemany(
            """INSERT INTO quotes
               (quote_id, ts_ms, version, asset, side, price, size, queue_ahead, pre_touch_mid, status, reason,
                z_1h, tail_mass, tail_flag, signal_round_ts)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            rows,
        )

    def _persist_shadow_fills(self, fills: list[ShadowFill]) -> None:
        if not fills:
            return
        rows = []
        base = []
        for f in fills:
            b = self._book_for(f.version)
            touch = b.fill_touch.pop(f.fill_id, None) if b is not None else None
            ctx = (b.quote_ctx.get(f.quote_id) if b is not None else None) or SignalCtx(None, None, None, None)
            qrow = self.conn.execute(
                "SELECT ts_ms FROM quotes WHERE quote_id=? AND status='placed' ORDER BY id LIMIT 1", (f.quote_id,)
            ).fetchone()
            rows.append(
                (
                    f.fill_id, f.quote_id, f.ts_ms, f.version, f.asset, f.side, f.price,
                    f.qty, f.notional, f.fee, f.trigger, f.queue_ahead, f.cum_vol_at_px,
                    f.pre_touch_mid, f.mid_at_fill, f.edge_at_fill_bps,
                    f.mid_10s, f.markout_10s_bps, f.markout_10s_ts_ms,
                    f.mid_60s, f.markout_60s_bps, f.markout_60s_ts_ms, f.trade_tid,
                    touch, ctx.z_1h, ctx.tail_mass, ctx.tail_flag, qrow[0] if qrow else None,
                )
            )
            base.append(
                (
                    f.ts_ms // 1000, f.version, f.asset, f.side, f.qty, f.price,
                    f.pre_touch_mid, f.notional, f.fee, -f.edge_at_fill_bps, f.trigger,
                )
            )
        self.conn.executemany(
            """INSERT OR REPLACE INTO shadow_fills
               (fill_id, quote_id, ts_ms, version, asset, side, price, qty, notional, fee,
                trigger, queue_ahead, cum_vol_at_px, pre_touch_mid, mid_at_fill, edge_at_fill_bps,
                mid_10s, markout_10s_bps, markout_10s_ts_ms,
                mid_60s, markout_60s_bps, markout_60s_ts_ms, trade_tid,
                touch_ts_ms, quote_z_1h, quote_tail_mass, quote_tail_flag, quote_ts_ms)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            rows,
        )
        self.conn.executemany(
            """INSERT INTO fills
               (ts, version, asset, side, liquidity, qty, price, mid, notional, fee, slip_bps, reason)
               VALUES (?, ?, ?, ?, 'maker', ?, ?, ?, ?, ?, ?, ?)""",
            base,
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

    def _update_5m_db(self, done: list[ShadowFill]) -> None:
        if not done:
            return
        self.conn.executemany(
            "UPDATE shadow_fills SET mid_300s=?, markout_300s_bps=?, markout_300s_ts_ms=? WHERE fill_id=?",
            [
                (
                    getattr(f, "mid_300s", None), getattr(f, "markout_300s_bps", None),
                    getattr(f, "markout_300s_ts_ms", None), f.fill_id,
                )
                for f in done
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
                done_all: list[ShadowFill] = []
                for b in self.books.values():
                    updated_all.extend(b.on_l2_update(book))
                    done_all.extend(b.done_5m)
                    b.done_5m = []
                if updated_all:
                    self._update_markouts_db(updated_all)
                if done_all:
                    self._update_5m_db(done_all)
                if updated_all or done_all:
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
                    tid_i: int | None = None
                    if tid is not None:
                        tid_i = int(tid)
                        if tid_i in self._seen_tids_set:
                            continue
                        if len(self._seen_tids) == self._seen_tids.maxlen:
                            evicted = self._seen_tids.popleft()
                            self._seen_tids_set.discard(evicted)
                        self._seen_tids.append(tid_i)
                        self._seen_tids_set.add(tid_i)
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
                    for a in CRYPTO_ASSETS:
                        coin = HL_SYMBOLS[a][1]
                        await ws.send(json.dumps({"method": "subscribe", "subscription": {"type": "l2Book", "coin": coin}}))
                        await ws.send(json.dumps({"method": "subscribe", "subscription": {"type": "trades", "coin": coin}}))
                    log(f"crypto_shadow WS connected and subscribed to {len(CRYPTO_ASSETS)} crypto assets")
                    while not self._stop.is_set():
                        try:
                            raw = await asyncio.wait_for(ws.recv(), timeout=5.0)
                            self._handle_ws_message(raw)
                        except asyncio.TimeoutError:
                            continue
            except Exception as e:
                self._ws_connected = False
                if not self._stop.is_set():
                    log(f"WARN crypto_shadow WS error ({e}); reconnecting in {backoff:.0f}s")
                    await asyncio.sleep(backoff)
                    backoff = min(backoff * 2.0, 30.0)

    def _start_ws_thread(self) -> threading.Thread:
        def _run() -> None:
            asyncio.run(self._ws_loop())

        t = threading.Thread(target=_run, name="hl-crypto-ws", daemon=True)
        t.start()
        return t

    def step_minute(self, ts: int) -> None:
        """One 1-minute decision + mark + funding tick across the v1 and v2 shadow books."""
        all_markets, _ = self.hl_rest.fetch_markets(ts)
        self.signals.refresh_house_prices(self.hl_rest, ts)
        all_sigs = self.signals.fetch_signals(ts)

        ts_ms = int(time.time() * 1000)
        mk: dict[str, MarketState] = {}
        with self._lock:
            for a in CRYPTO_ASSETS:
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
                mk[a] = m

            mids = {a: m.mid for a, m in mk.items() if m.mid > 0}
            sigs = {a: all_sigs[a] for a in CRYPTO_ASSETS if a in all_sigs}
            tick_num = ts // 60

            for ver, book in self.books.items():
                f_events = book.process_funding(ts, mk)
                if f_events:
                    self.conn.executemany(
                        "INSERT INTO funding_events (ts, version, asset, rate, qty, oracle_px, payment) VALUES (?, ?, ?, ?, ?, ?, ?)",
                        f_events,
                    )

                for a in CRYPTO_ASSETS:
                    book.ctx_now[a] = signal_ctx_1h(book.strategy, sigs.get(a))

                state = State(
                    ts=ts,
                    tick=tick_num,
                    markets=mk,
                    signals=sigs,
                    portfolio=book.portfolio_state(mids),
                    risk=self.risk,
                )
                dec = book.strategy.decide(state)
                refresh_min = getattr(book.strategy, "REFRESH_MINUTES", 5)
                is_refresh = (tick_num % refresh_min == 0)

                if is_refresh:
                    all_qev: list[QuoteEvent] = []
                    for a in CRYPTO_ASSETS:
                        intent = dec.intents.get(a)
                        orders = intent.limit_orders if (intent and not intent.keep_existing) else ()
                        reason = intent.reason if intent else ""
                        if intent is None or not intent.keep_existing:
                            qev = book.replace_quotes(a, orders, self._l2.get(a), ts_ms, reason)
                            all_qev.extend(qev)
                        diag = diagnose_gate_check_1h(
                            book.strategy, a, mk.get(a), sigs.get(a), len(orders), reason
                        )
                        ctx = book.ctx_now.get(a, SignalCtx(None, None, None, None))
                        self.conn.execute(
                            """INSERT OR REPLACE INTO gate_checks
                               (ts, version, asset, tradable, spread_bps, vol_1h, house_vol_1h,
                                prev_vol_1h, vol_ratio, vol_jump, tail_mass, funding_rate,
                                passed, reject_reason, n_orders, z_1h, signal_round_ts, tail_flag)
                               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                            (
                                ts, ver, a, diag["tradable"], diag["spread_bps"], diag["vol_1h"],
                                diag["house_vol_1h"], diag["prev_vol_1h"], diag["vol_ratio"],
                                diag["vol_jump"], diag["tail_mass"], diag["funding_rate"],
                                diag["passed"], diag["reject_reason"], diag["n_orders"],
                                ctx.z_1h, ctx.round_ts, ctx.tail_flag,
                            ),
                        )
                    self._persist_quote_events(all_qev)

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
            log(f"crypto_shadow received signal {signum}, shutting down cleanly")
            self._stop.set()

        signal.signal(signal.SIGTERM, _sig_handler)
        signal.signal(signal.SIGINT, _sig_handler)

        log(
            f"crypto_shadow starting: db={self.db_path} versions={tuple(self.books)} "
            f"assets={CRYPTO_ASSETS} end_utc={time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(self.end_ts))}"
        )
        self.signals.start_background_loader()
        self._start_ws_thread()
        time.sleep(3.0)
        self.signals.refresh_house_prices(self.hl_rest, int(time.time()))

        if once:
            ts = (int(time.time()) // 60) * 60
            self.step_minute(ts)
            log(f"crypto_shadow --once complete at ts={ts} ws_l2={self._ws_l2_rx} ws_trades={self._ws_trades_rx}")
            self._stop.set()
            return

        last_min = 0
        while not self._stop.is_set():
            now = int(time.time())
            if now >= self.end_ts:
                log(f"crypto_shadow reached 6-day end_ts={self.end_ts}, exiting cleanly")
                break
            cur_min = (now // 60) * 60
            if cur_min > last_min:
                try:
                    self.step_minute(cur_min)
                    last_min = cur_min
                    if (cur_min // 60) % 15 == 0:
                        counts = {v: b.n_maker_fills for v, b in self.books.items()}
                        log(
                            f"crypto_shadow tick ts={cur_min} ws_ok={self._ws_connected} "
                            f"ws_l2={self._ws_l2_rx} ws_trades={self._ws_trades_rx} fills={counts}"
                        )
                except Exception:
                    log("ERROR crypto_shadow step_minute failed:\n" + traceback.format_exc())
            self._stop.wait(timeout=2.0)

        self.conn.close()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="SN50 6-day crypto realistic-fill paper shadow runner")
    ap.add_argument("--db", default=DEFAULT_SHADOW_DB)
    ap.add_argument("--duration-hours", type=float, default=144.0)
    ap.add_argument("--once", action="store_true")
    args = ap.parse_args(argv)
    runner = CryptoShadowRunner(db_path=args.db, duration_hours=args.duration_hours)
    runner.run(once=args.once)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
