"""Per-version failure isolation and transactional strategy memo."""
from __future__ import annotations

import copy
import json
import sqlite3
from types import SimpleNamespace

import pytest

from strategy import runner
from strategy.runner import apply_staged_book_reset, load_or_init_simulators, open_db, run_once
from strategy.simulator import Simulator
from strategy.tests.test_simulator import _all_markets
from strategy.types import ASSET_UNIVERSE, AssetIntent, Candle, LimitOrder, RiskConfig, StrategyDecision

T = 1_766_498_400
assert T % 3600 == 0
VERSIONS = ("v0_baseline", "v1_tail_gated_mm", "v2_tail_gated_carry")


class MemoStrategy:
    def __init__(self, version: str):
        self.version = version
        self.name = version
        self.description = "test"
        self.source_path = "strategy/tests/test_runner_memo.py"
        self.live_since_utc = "2026-12-23T00:00:00Z"
        self.calls = 0
        self.seen = []
        self.action = None

    def decide(self, state):
        self.calls += 1
        self.seen.append(
            {
                "memo": copy.deepcopy(state.memo),
                "memo_error": state.memo_error,
                "is_new_book": state.is_new_book,
            }
        )
        if self.action is not None:
            return self.action(state)
        return StrategyDecision(intents={a: AssetIntent(keep_existing=True) for a in ASSET_UNIVERSE})


@pytest.fixture
def env(tmp_path, monkeypatch):
    db = str(tmp_path / "strategy.sqlite")
    monkeypatch.setattr(
        runner, "build_all_strategies", lambda: {v: MemoStrategy(v) for v in VERSIONS}
    )
    conn = open_db(db)
    sims = load_or_init_simulators(conn, RiskConfig(), T)
    e = SimpleNamespace(db=db, conn=conn, sims=sims, bars={}, markets=_all_markets(funding_rate=0.0001))

    def tick(ts):
        market_feed = SimpleNamespace(fetch_markets=lambda _: (e.markets, e.bars))
        signal_feed = SimpleNamespace(
            refresh_house_prices=lambda *args: None,
            fetch_signals=lambda _: {},
            last_meta=[],
        )
        run_once(e.conn, e.sims, market_feed, signal_feed, now_ts=ts + 45)

    def restart():
        e.conn.close()
        e.conn = open_db(db)
        e.sims = load_or_init_simulators(e.conn, RiskConfig(), T)

    e.tick = tick
    e.restart = restart
    yield e
    e.conn.close()


def book(conn, version):
    out = {}
    for table in (
        "book_state", "holdings", "open_orders", "cancelled_orders",
        "bar_progress", "prev_funding_rates", "marks", "fills",
        "funding_events", "strategy_memo",
    ):
        out[table] = conn.execute(
            f"SELECT * FROM {table} WHERE version=? ORDER BY rowid", (version,)
        ).fetchall()
    return out


def memory(sim):
    out = copy.copy(sim.__dict__)
    out["strategy"] = sim.strategy.calls
    return copy.deepcopy(out)


def initial(state):
    return StrategyDecision(
        intents={
            "BTC": AssetIntent(target_position=1.0),
            "ETH": AssetIntent(limit_orders=(LimitOrder(side="BUY", price=2990.0, size=1.0),)),
        },
        memo={"tranches": [0.1, -0.1, 0.0, 0.0], "last_processed_hour": state.ts // 3600,
              "pending": {"BTC": 0.2}},
    )


def failing_trade(state):
    return StrategyDecision(
        intents={"BTC": AssetIntent(target_position=2.0), "ETH": AssetIntent(target_position=1.0)},
        clear_memo=True,
    )


@pytest.mark.parametrize("failure", ["decision", "after_step", "memo_write"])
def test_failed_version_rolls_back_and_later_versions_continue(env, monkeypatch, failure):
    bad, good = VERSIONS[0], VERSIONS[1:]
    for v in VERSIONS:
        env.sims[v].strategy.action = initial
    env.tick(T)
    env.sims[bad].last_processed_bar_ts["ETH"] = T - 60
    env.conn.execute(
        "INSERT OR REPLACE INTO bar_progress (version, asset, last_processed_bar_ts) VALUES (?,?,?)",
        (bad, "ETH", T - 60),
    )
    env.conn.commit()

    before_db = book(env.conn, bad)
    before_mem = memory(env.sims[bad])

    # Next hour: passive fill and funding occur before the decision.
    env.bars = {"ETH": [Candle(ts=T + 3540, open=3000, high=3000, low=2980, close=2990, volume=100)]}

    def change_and_fail(state):
        if state.memo is not None:
            state.memo["pending"] = {}
        if failure == "decision":
            raise RuntimeError("decision failed")
        return failing_trade(state)

    env.sims[bad].strategy.action = change_and_fail
    for v in good:
        env.sims[v].strategy.action = lambda state: StrategyDecision(memo={"other": state.ts})

    if failure == "after_step":
        original = env.sims[bad].step

        def step_then_fail(*args, **kwargs):
            original(*args, **kwargs)
            raise RuntimeError("after step")

        # The instance attribute is deep-copied into the snapshot; remove it after restore.
        env.sims[bad].step = step_then_fail
    elif failure == "memo_write":
        env.conn.execute(
            """CREATE TRIGGER fail_memo BEFORE INSERT ON strategy_memo
               WHEN NEW.version='v0_baseline'
               BEGIN SELECT RAISE(ABORT, 'memo write failed'); END"""
        )
        env.conn.commit()
        env.sims[bad].strategy.action = lambda state: StrategyDecision(
            intents={"BTC": AssetIntent(target_position=2.0)},
            memo={"pending": {}},
        )

    env.tick(T + 3600)

    assert book(env.conn, bad) == before_db
    restored = env.sims[bad]
    if "step" in restored.__dict__:
        del restored.__dict__["step"]
    assert memory(restored) == before_mem
    assert not env.conn.in_transaction

    errors = env.conn.execute(
        "SELECT ts, version, phase, error_type, error FROM decision_errors"
    ).fetchall()
    assert len(errors) == 1
    assert errors[0][0:2] == (T + 3600, bad)
    assert errors[0][2] == ("persist" if failure == "memo_write" else "step")

    for v in good:
        assert env.sims[v].last_ts == T + 3600
        assert env.sims[v].memo == {"other": T + 3600}
        assert env.conn.execute(
            "SELECT last_ts FROM book_state WHERE version=?", (v,)
        ).fetchone()[0] == T + 3600

    # The failed version can process the same unconsumed bar on the next tick.
    env.conn.execute("DROP TRIGGER IF EXISTS fail_memo")
    env.conn.commit()
    restored.strategy.action = failing_trade
    env.tick(T + 3660)
    assert restored.last_ts == T + 3660
    assert restored.memo is None
    assert restored.last_processed_bar_ts["ETH"] == T + 3540
    assert env.conn.execute(
        "SELECT count(*) FROM strategy_memo WHERE version=?", (bad,)
    ).fetchone()[0] == 0

    env.restart()
    assert env.sims[bad].memo is None
    assert env.sims[good[0]].memo == {"other": T + 3660}


def test_multiple_failures_and_error_log_failure_do_not_stop_loop(env):
    for v in VERSIONS[:2]:
        def fail(state):
            raise ValueError("boom")
        env.sims[v].strategy.action = fail
    env.tick(T)
    assert env.sims[VERSIONS[2]].last_ts == T
    assert env.sims[VERSIONS[0]].last_ts is None
    assert [r[0] for r in env.conn.execute("SELECT version FROM decision_errors ORDER BY id")] == list(VERSIONS[:2])

    env.conn.execute("DROP TABLE decision_errors")
    env.conn.commit()
    env.tick(T + 60)
    assert env.sims[VERSIONS[2]].last_ts == T + 60
    assert not env.conn.in_transaction


def test_memo_updates_and_clears_between_hours_and_survives_restart(env):
    v = VERSIONS[0]
    env.sims[v].strategy.action = initial
    env.tick(T)
    assert env.sims[v].strategy.seen[-1]["is_new_book"] is True
    assert env.sims[v].strategy.seen[-1]["memo"] is None

    saved = copy.deepcopy(env.sims[v].memo)
    env.restart()
    assert env.sims[v].memo == saved
    assert env.sims[VERSIONS[1]].memo is None

    # Returning no memo preserves it; mutating the input copy does not.
    def preserve(state):
        state.memo["tranches"][0] = 99
        return StrategyDecision(intents={a: AssetIntent(keep_existing=True) for a in ASSET_UNIVERSE})

    env.sims[v].strategy.action = preserve
    env.tick(T + 60)
    assert env.sims[v].strategy.seen[-1] == {
        "memo": saved, "memo_error": None, "is_new_book": False
    }
    assert env.sims[v].memo == saved

    def clear_pending(state):
        memo = dict(state.memo)
        memo["pending"] = {}
        return StrategyDecision(
            intents={"BTC": AssetIntent(target_position=2.0)},
            memo=memo,
        )

    env.sims[v].strategy.action = clear_pending
    env.tick(T + 120)
    env.restart()
    assert env.sims[v].memo == {**saved, "pending": {}}
    assert env.sims[v]._ledger["BTC"].qty == pytest.approx(2.0)

    env.sims[v].strategy.action = lambda state: StrategyDecision(memo={})
    env.tick(T + 180)
    env.restart()
    assert env.sims[v].memo == {}

    env.sims[v].strategy.action = lambda state: StrategyDecision(clear_memo=True)
    env.tick(T + 240)
    env.restart()
    assert env.sims[v].memo is None


def test_each_version_commits_book_and_memo_once(env):
    for v in VERSIONS:
        env.sims[v].strategy.action = initial

    commits = []
    observer = sqlite3.connect(env.db)

    class CountingConnection(sqlite3.Connection):
        def commit(self):
            super().commit()
            commits.append(
                (
                    observer.execute("SELECT version, last_ts FROM book_state ORDER BY version").fetchall(),
                    observer.execute("SELECT version, updated_ts FROM strategy_memo ORDER BY version").fetchall(),
                )
            )

    env.conn.close()
    env.conn = sqlite3.connect(env.db, factory=CountingConnection)
    try:
        for v in VERSIONS:
            sim = env.sims[v]
            res = sim.step(T, {}, env.markets, activated_ts=T + 45)
            runner.persist_tick(env.conn, v, sim, res.mark, res.fills, res.funding_events)
        assert len(commits) == len(VERSIONS)
        for books, memos in commits:
            assert books == memos
    finally:
        observer.close()


@pytest.mark.parametrize("stored", [None, "{broken", "[]", "null", '{"x": NaN}'])
def test_required_memo_missing_or_invalid_is_detectable(env, stored):
    v = VERSIONS[0]
    env.sims[v].strategy.action = initial
    env.tick(T)
    if stored is None:
        env.conn.execute("DELETE FROM strategy_memo WHERE version=?", (v,))
    else:
        env.conn.execute("UPDATE strategy_memo SET memo_json=? WHERE version=?", (stored, v))
    env.conn.commit()
    env.restart()

    def required(state):
        if state.memo_missing and not state.is_new_book:
            return StrategyDecision(
                intents={a: AssetIntent(keep_existing=True) for a in ASSET_UNIVERSE},
                note="paused: memo missing",
            )
        raise AssertionError("missing memo was not detected")

    env.sims[v].strategy.action = required
    env.tick(T + 60)
    seen = env.sims[v].strategy.seen[-1]
    assert seen["memo"] is None
    assert seen["is_new_book"] is False
    assert (seen["memo_error"] is not None) == (stored is not None)
    assert env.sims[v]._ledger["BTC"].qty == pytest.approx(1.0)
    row = env.conn.execute("SELECT memo_json FROM strategy_memo WHERE version=?", (v,)).fetchone()
    assert row == (None if stored is None else (stored,))
    if stored is not None:
        assert env.conn.execute(
            "SELECT version, phase FROM decision_errors"
        ).fetchall() == [(v, "load_memo")]


@pytest.mark.parametrize("bad_memo", [{"x": float("nan")}, {1: "x"}, {"x": object()}, [1, 2]])
def test_invalid_memo_output_fails_only_that_version(env, bad_memo):
    v = VERSIONS[0]
    env.sims[v].strategy.action = lambda state: StrategyDecision(
        intents={"BTC": AssetIntent(target_position=1.0)}, memo=bad_memo
    )
    env.tick(T)
    assert env.sims[v].last_ts is None
    assert env.sims[v]._ledger["BTC"].qty == 0
    assert env.sims[VERSIONS[1]].last_ts == T
    assert env.conn.execute("SELECT version FROM decision_errors").fetchall() == [(v,)]


def test_memo_migration_is_additive_and_idempotent(env):
    v = VERSIONS[0]
    env.sims[v].strategy.action = initial
    env.tick(T)
    before = book(env.conn, v)
    env.conn.execute("DROP TABLE strategy_memo")
    env.conn.execute("DROP TABLE decision_errors")
    env.conn.commit()

    env.restart()
    env.restart()
    after = book(env.conn, v)
    before["strategy_memo"] = []
    assert after == before
    assert env.sims[v].memo is None
    env.tick(T + 60)
    assert env.sims[v].strategy.seen[-1]["is_new_book"] is False


def test_staged_reset_archives_memo_and_starts_new_book(env, tmp_path):
    for v in VERSIONS:
        env.sims[v].strategy.action = initial
    env.tick(T)
    v = VERSIONS[0]
    (tmp_path / "reset_books.request.json").write_text(json.dumps({"versions": [v]}))
    apply_staged_book_reset(env.conn, env.db, T + 30)
    env.restart()
    assert env.sims[v].memo is None
    assert env.sims[VERSIONS[1]].memo is not None
    assert env.conn.execute("SELECT version FROM strategy_memo_archive").fetchall() == [(v,)]
    env.tick(T + 60)
    assert env.sims[v].strategy.seen[-1]["is_new_book"] is True


def test_backtest_simulator_carries_memo():
    strat = MemoStrategy("test")
    strat.action = initial
    sim = Simulator(strat)
    markets = _all_markets()
    sim.step(T, {}, markets)
    strat.action = None
    sim.step(T + 60, {}, markets)
    assert strat.seen[-1]["memo"] == sim.memo
    assert sim.memo["last_processed_hour"] == T // 3600
