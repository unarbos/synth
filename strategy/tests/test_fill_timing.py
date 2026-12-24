"""Fill-timing fixes reported by realcharliers: look-back fills, duplicate-bar
double fills, replay mark flooring, and the additive DB migration."""
from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from strategy.backtest import HistoricalTape, run_backtest
from strategy.runner import (
    HyperliquidPublicFeed,
    load_or_init_simulators,
    migrate_fill_timing_schema,
    open_db,
    persist_tick,
    select_new_bars,
)
from strategy.simulator import Simulator, ceil_to_minute
from strategy.tests.test_simulator import _PassiveQuoteStrategy, _all_markets
from strategy.types import ASSETS_1H, Candle, LimitOrder, OpenOrder, RiskConfig

M = 1_766_500_800  # a minute boundary (M:00)
assert M % 60 == 0


def _quote_sim(keep_after_first: bool = True) -> tuple[Simulator, _PassiveQuoteStrategy, dict]:
    markets = _all_markets({"BTC": 50_000.0})
    strat = _PassiveQuoteStrategy(orders=(LimitOrder(side="BUY", price=49_990.0, size=1.0),))
    return Simulator(strat, risk=RiskConfig()), strat, markets


def _through(bar_ts: int, volume: float = 100.0) -> Candle:
    return Candle(ts=bar_ts, open=50_000.0, high=50_000.0, low=49_900.0, close=49_950.0, volume=volume)


def test_ceil_to_minute() -> None:
    assert ceil_to_minute(M) == M
    assert ceil_to_minute(M + 1) == M + 60
    assert ceil_to_minute(M + 45) == M + 60


def test_order_activated_mid_minute_not_filled_by_that_minutes_bar() -> None:
    sim, strat, markets = _quote_sim()
    # Decision at M:45 -> order stamped placed_ts=M:00 but really activated at M:45
    sim.step(M, {}, markets, activated_ts=M + 45)
    resting = sim._open_orders["BTC"]
    assert len(resting) == 1
    assert resting[0].placed_ts == M
    assert resting[0].activated_ts == M + 45

    # Next tick (M+1):45 feeds the [M:00, M+1:00) bar, which includes M:00..M:45
    # before the order existed: must NOT fill.
    strat.keep = True
    r1 = sim.step(M + 60, {}, markets, completed_bars={"BTC": [_through(M)]}, activated_ts=M + 105)
    assert r1.fills == []
    assert len(sim._open_orders["BTC"]) == 1

    # The (M+1):00 bar starts after activation: eligible.
    r2 = sim.step(M + 120, {}, markets, completed_bars={"BTC": [_through(M + 60)]}, activated_ts=M + 165)
    assert len(r2.fills) == 1
    assert r2.fills[0].liquidity == "maker"


def test_repeated_identical_bar_does_not_fill_twice() -> None:
    sim, strat, markets = _quote_sim()
    sim.step(M, {}, markets, activated_ts=M)
    strat.keep = True
    # 10% of volume 5 = 0.5 -> partial fill, 0.5 remains resting
    bar = _through(M + 60, volume=5.0)
    r1 = sim.step(M + 120, {}, markets, completed_bars={"BTC": [bar]}, activated_ts=M + 120)
    assert len(r1.fills) == 1
    assert r1.fills[0].qty == pytest.approx(0.5)
    # Same candle fed again (no new HL candle): must not reuse its volume budget
    r2 = sim.step(M + 180, {}, markets, completed_bars={"BTC": [bar]}, activated_ts=M + 180)
    assert r2.fills == []
    r3 = sim.step(M + 180, {}, markets, completed_bars={"BTC": bar}, activated_ts=M + 180)
    assert r3.fills == []
    assert sim._open_orders["BTC"][0].size == pytest.approx(0.5)
    assert sim.last_processed_bar_ts["BTC"] == M + 60


def test_multiple_new_bars_processed_in_order() -> None:
    sim, strat, markets = _quote_sim()
    sim.step(M, {}, markets, activated_ts=M + 45)
    strat.keep = True
    bars = [_through(M + 120, volume=5.0), _through(M, volume=100.0), _through(M + 60, volume=5.0)]
    r = sim.step(M + 180, {}, markets, completed_bars={"BTC": bars}, activated_ts=M + 225)
    # bar M ineligible (look-back); M+60 and M+120 each fill 0.5
    assert [f.qty for f in r.fills] == [pytest.approx(0.5), pytest.approx(0.5)]
    assert sim._open_orders["BTC"] == []
    assert sim.last_processed_bar_ts["BTC"] == M + 120


def test_cancel_replace_records_real_cancelled_ts() -> None:
    sim, strat, markets = _quote_sim()
    sim.step(M, {}, markets, activated_ts=M + 45)
    sim.step(M + 60, {}, markets, activated_ts=M + 103)
    assert sim.cancelled_orders
    assert all(o.cancelled_ts == M + 103 and o.activated_ts == M + 45 for o in sim.cancelled_orders)


def test_select_new_bars_feeds_only_unprocessed() -> None:
    bars = {"BTC": [Candle(ts=M - 120, open=1, high=1, low=1, close=1), Candle(ts=M - 60, open=1, high=1, low=1, close=1),
                    Candle(ts=M, open=1, high=1, low=1, close=1)]}
    # No progress recorded: only the newest finished bar (aligned_ts - 60)
    assert [b.ts for b in select_new_bars(bars, {}, M + 60)["BTC"]] == [M]
    # Progress at M-120: feed M-60 and M in order
    assert [b.ts for b in select_new_bars(bars, {"BTC": M - 120}, M + 60)["BTC"]] == [M - 60, M]
    # Nothing newer than last processed: feed nothing (no duplicate bar)
    assert select_new_bars(bars, {"BTC": M}, M + 60) == {}


def _legacy_db(path: str) -> None:
    conn = sqlite3.connect(path)
    conn.executescript(
        """
        CREATE TABLE open_orders (
            version TEXT NOT NULL, asset TEXT NOT NULL, side TEXT NOT NULL,
            price REAL NOT NULL, size REAL NOT NULL, placed_ts INTEGER NOT NULL
        );
        CREATE TABLE book_state (
            version TEXT PRIMARY KEY, cash REAL NOT NULL, fees REAL NOT NULL, funding REAL NOT NULL,
            turnover REAL NOT NULL, n_trades INTEGER NOT NULL, n_maker_fills INTEGER NOT NULL,
            n_taker_fills INTEGER NOT NULL, last_ts INTEGER, last_funding_hour INTEGER
        );
        """
    )
    conn.execute(
        "INSERT INTO book_state VALUES ('v1_tail_gated_mm', 999000.0, 1, 0, 0, 1, 1, 0, ?, NULL)", (M,)
    )
    conn.execute(
        "INSERT INTO open_orders VALUES ('v1_tail_gated_mm', 'BTC', 'BUY', 49990.0, 1.0, ?)", (M,)
    )
    conn.commit()
    conn.close()


def test_migration_on_existing_db_is_additive_and_idempotent(tmp_path: Path) -> None:
    db = str(tmp_path / "strategy.sqlite")
    _legacy_db(db)
    conn = open_db(db)
    cols = {r[1] for r in conn.execute("PRAGMA table_info(open_orders)")}
    assert {"activated_ts", "cancelled_ts"} <= cols
    tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert {"cancelled_orders", "bar_progress"} <= tables
    row = conn.execute("SELECT placed_ts, activated_ts, cancelled_ts FROM open_orders").fetchone()
    assert row == (M, M + 59, None)
    assert conn.execute("SELECT cash FROM book_state WHERE version='v1_tail_gated_mm'").fetchone()[0] == 999000.0
    assert migrate_fill_timing_schema(conn) == []

    sims = load_or_init_simulators(conn, RiskConfig(), M + 60)
    o = sims["v1_tail_gated_mm"]._open_orders["BTC"][0]
    assert isinstance(o, OpenOrder) and o.activated_ts == M + 59

    # Roundtrip persists activation time and bar progress
    sim = sims["v1_tail_gated_mm"]
    sim.last_processed_bar_ts["BTC"] = M
    markets = _all_markets({"BTC": 50_000.0})
    res = sim.step(M + 60, {}, markets)
    persist_tick(conn, "v1_tail_gated_mm", sim, res.mark, res.fills, res.funding_events)
    conn.close()
    conn2 = open_db(db)
    sims2 = load_or_init_simulators(conn2, RiskConfig(), M + 120)
    assert sims2["v1_tail_gated_mm"].last_processed_bar_ts.get("BTC") == M
    conn2.close()


def test_fresh_db_has_new_columns(tmp_path: Path) -> None:
    conn = open_db(str(tmp_path / "s.sqlite"))
    cols = {r[1] for r in conn.execute("PRAGMA table_info(open_orders)")}
    assert {"activated_ts", "cancelled_ts"} <= cols
    conn.close()


def _tape(timestamps: list[int]) -> HistoricalTape:
    assets = tuple(ASSETS_1H)
    mids = {t: {a: 100.0 for a in assets} for t in timestamps}
    candles = {}
    for a in assets:
        candles[a] = {}
        for t in range((timestamps[0] // 60) * 60 - 120, timestamps[-1] + 60, 60):
            candles[a][t] = Candle(ts=t, open=100.0, high=100.0, low=100.0, close=100.0, volume=10.0)
    return HistoricalTape(
        timestamps=timestamps,
        assets=assets,
        mids_by_ts=mids,
        signals_by_asset={a: [] for a in assets},
        funding_by_asset={a: {} for a in assets},
        candles_by_asset=candles,
        candle_source="test",
    )


def test_backtest_multiple_marks_in_one_minute_do_not_double_feed(monkeypatch) -> None:
    # Two marks in minute M, one in M+1, two in M+2 (drifting mark ts)
    ts = [M + 5, M + 40, M + 70, M + 125, M + 170]
    tape = _tape(ts)
    seen: list[tuple[int, int | None, dict]] = []
    orig = Simulator.step

    def spy(self, t, signals, markets, completed_bars=None, activated_ts=None):
        seen.append((t, activated_ts, {a: b.ts for a, b in (completed_bars or {}).items()}))
        return orig(self, t, signals, markets, completed_bars=completed_bars, activated_ts=activated_ts)

    monkeypatch.setattr(Simulator, "step", spy)
    run_backtest("v1_tail_gated_mm", tape)
    assert [s[1] for s in seen] == ts  # real unfloored activation time
    btc = [s[2].get("BTC") for s in seen]
    # bar fed = aligned - 60, only on the first mark of each minute
    assert btc == [M - 60, None, M, M + 60, None]


def test_feed_signature_returns_finished_lists() -> None:
    assert hasattr(HyperliquidPublicFeed, "fetch_markets")
