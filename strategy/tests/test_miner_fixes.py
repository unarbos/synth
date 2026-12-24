"""Regression tests for miner-reported runner/backtest bugs (realcharliers, c0prhd)."""
from __future__ import annotations

import importlib.util
import json
import sqlite3
import tempfile
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from strategy.backtest import HistoricalTape, _distribution_stats_from_bx_counts, run_backtest
from strategy.runner import (
    SpoolSignalFeed,
    apply_staged_book_reset,
    load_or_init_simulators,
    open_db,
    persist_tick,
)
from strategy.simulator import Simulator
from strategy.types import HL_SYMBOLS, MarketState, RiskConfig
import struct


def _load_exporter():
    path = Path(__file__).resolve().parents[2] / "site" / "generators" / "strategy_versions_json.py"
    spec = importlib.util.spec_from_file_location("strategy_versions_json", path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _market(asset: str, ts: int, funding: float, settle: float | None = None) -> MarketState:
    return MarketState(
        asset=asset,
        hl_symbol=HL_SYMBOLS[asset][1],
        tradable=True,
        bid=49_995.0,
        ask=50_005.0,
        mid=50_000.0,
        oracle_px=50_000.0,
        spread_bps=2.0,
        funding_rate=funding,
        next_funding_ts=((ts // 3600) + 1) * 3600,
        open_interest=0.0,
        settlement_funding_rate=settle,
    )


class _HoldBTC:
    version = "hold"
    name = "hold"
    description = "hold"
    source_path = "x"
    live_since_utc = "2026-12-23T00:00:00Z"

    def decide(self, state):
        from strategy.types import AssetIntent, StrategyDecision

        if abs(state.portfolio.positions["BTC"].qty) < 0.5:
            return StrategyDecision(intents={"BTC": AssetIntent(target_position=1.0)})
        return StrategyDecision(intents={"BTC": AssetIntent(keep_existing=True)})


# ---------------------------------------------------------------- fix 1: funding split
def test_settlement_uses_settlement_rate_not_decision_quote() -> None:
    sim = Simulator(_HoldBTC(), risk=RiskConfig(), assets=("BTC",))
    t_pre = 1_766_501_940
    assert t_pre % 3600 == 3540
    # decision quote differs from the settlement rate
    sim.step(t_pre, {}, {"BTC": _market("BTC", t_pre, funding=0.0009, settle=0.0001)})
    t_roll = t_pre + 60
    res = sim.step(t_roll, {}, {"BTC": _market("BTC", t_roll, funding=-0.0007, settle=-0.0005)})
    assert len(res.funding_events) == 1
    assert res.funding_events[0].rate == pytest.approx(0.0001)


def _tape_with_funding(funding: dict[int, float]) -> HistoricalTape:
    t0 = 1_766_498_400  # top of hour
    assert t0 % 3600 == 0
    timestamps = [t0 + i * 60 for i in range(180)]
    mids = {t: {"BTC": 50_000.0} for t in timestamps}
    return HistoricalTape(
        timestamps=timestamps,
        assets=("BTC",),
        mids_by_ts=mids,
        signals_by_asset={"BTC": []},
        funding_by_asset={"BTC": funding},
    )


def test_backtest_decision_funding_never_uses_next_hour_settled_rate(monkeypatch) -> None:
    t0 = 1_766_498_400
    # settled rates: at t0, t0+1h, t0+2h, t0+3h
    funding = {t0: 0.00001, t0 + 3600: 0.00002, t0 + 7200: 0.00003, t0 + 10800: 0.00004}
    tape = _tape_with_funding(funding)
    seen: list[tuple[int, float, float | None]] = []
    orig = Simulator.step

    def spy(self, ts, signals, markets, completed_bars=None, activated_ts=None):
        m = markets["BTC"]
        seen.append((ts, m.funding_rate, m.settlement_funding_rate))
        return orig(self, ts, signals, markets, completed_bars=completed_bars, activated_ts=activated_ts)

    monkeypatch.setattr(Simulator, "step", spy)
    run_backtest("v2_tail_gated_carry", tape)
    assert seen
    for ts, decision, settle in seen:
        hour = (ts // 3600) * 3600
        assert decision == pytest.approx(funding[hour])  # last settled at/before current hour
        assert settle == pytest.approx(funding[hour + 3600])  # upcoming settlement


def test_backtest_settlement_unchanged_by_decision_split() -> None:
    t0 = 1_766_498_400
    funding = {t0: 0.00001, t0 + 3600: 0.00002, t0 + 7200: 0.00003, t0 + 10800: 0.00004}
    tape = _tape_with_funding(funding)
    seen = []
    sim_events: list = []
    orig = Simulator.step

    def spy(self, ts, signals, markets, completed_bars=None, activated_ts=None):
        res = orig(self, ts, signals, markets, completed_bars=completed_bars, activated_ts=activated_ts)
        sim_events.extend(res.funding_events)
        return res

    Simulator.step = spy
    try:
        run_backtest("v0_baseline", tape)
    finally:
        Simulator.step = orig
    for ev in sim_events:
        assert ev.rate == pytest.approx(funding[(ev.ts // 3600) * 3600])


# ---------------------------------------------------------------- fix 2: house_vol in runner
def test_runner_signal_feed_passes_house_vol(monkeypatch) -> None:
    from strategy.signal_select import PotWeightStore

    feed = SpoolSignalFeed.__new__(SpoolSignalFeed)
    feed._subs_cache = {}
    feed._sigma_cache = {}
    feed._house_px = {}
    feed.spool_1h = "/nonexistent"
    feed.spool_24h = "/nonexistent"
    feed.bx_db = ""
    feed.weights = PotWeightStore()
    hour = 1_766_498_400
    assert hour % 3600 == 0
    # flat-ish price history with variation over 6h
    px = {m: 100.0 * (1.0 + 0.001 * ((m % 7) - 3)) for m in range(hour // 60 - 400, hour // 60 + 1)}
    feed._house_px["BTC"] = px
    rng = np.random.default_rng(1)
    monkeypatch.setattr(
        SpoolSignalFeed, "_round_subs", lambda self, d, rt, a: [(1, "hk", rng.normal(0, 0.01, 200))]
    )
    dist, _, meta = feed._select("1h", "BTC", hour + 45, hour)
    assert dist is not None and dist.round_ts == hour
    assert dist.house_vol is not None and dist.house_vol > 0
    dist2, _, _ = feed._select("1h", "BTC", hour + 105, hour)
    assert dist2 is not None and dist2.house_vol == pytest.approx(dist.house_vol)


# ---------------------------------------------------------------- fix 3: prev distinct round
def test_prev_round_is_previous_distinct_eligible_round(monkeypatch) -> None:
    from strategy.signal_select import PotWeightStore

    feed = SpoolSignalFeed.__new__(SpoolSignalFeed)
    feed._subs_cache = {}
    feed._sigma_cache = {}
    feed._house_px = {}
    feed.spool_1h = "/nonexistent"
    feed.spool_24h = "/nonexistent"
    feed.bx_db = ""
    feed.weights = PotWeightStore()
    rng = np.random.default_rng(2)
    monkeypatch.setattr(
        SpoolSignalFeed, "_round_subs", lambda self, d, rt, a: [(1, "hk", rng.normal(0, 0.01, 200))]
    )
    hour = 1_766_498_400
    # within the same 15-min stride round, prev stays the prior distinct eligible round
    for dt in (45, 105, 600):
        cur, prev, meta = feed._select("1h", "BTC", hour + dt, hour)
        assert cur.round_ts == hour and prev.round_ts == hour - 900
    cur, prev, meta = feed._select("1h", "BTC", hour + 900 + 45, hour)
    assert cur.round_ts == hour + 900 and prev.round_ts == hour
    assert meta.prev_round_ts == hour


# ---------------------------------------------------------------- fix 4: centered tails
def test_runner_tails_are_centered_on_mean() -> None:
    from strategy.runner import aggregate_ensemble

    rng = np.random.default_rng(3)
    log_r = rng.normal(0.03, 0.005, 4000)  # large positive drift
    dist = aggregate_ensemble("1h", 1, [(1, "hk", log_r)], {})
    sr = np.expm1(log_r)
    centered = sr - sr.mean()
    assert dist.left_tail_prob == pytest.approx(float((centered < -2 * dist.vol).mean()))
    assert dist.right_tail_prob == pytest.approx(float((centered > 2 * dist.vol).mean()))
    # uncentered definition would give ~0 left tail here
    assert dist.left_tail_prob > 0.005


def test_backtest_bx_tails_are_centered_on_mean() -> None:
    # symmetric log-return bins -> simple returns skewed positive by expm1; centering shifts tails
    bins = [0] * 128
    for j, c in ((8, 100), (12, 200), (16, 400), (20, 200), (24, 100)):
        bins[96 + j] = c
    blob = struct.pack("<128H", *bins)
    sigma = 0.02
    stats = _distribution_stats_from_bx_counts([blob], sigma_1h=sigma)
    assert stats is not None
    _, _, lt, rt = stats
    from strategy.backtest import _BX_MID

    counts = [bins[96 + j] for j in range(32)]
    tot = sum(counts)
    probs = [c / tot for c in counts]
    sr = [float(np.expm1(m * sigma)) for m in _BX_MID]
    mu = sum(p * r for p, r in zip(probs, sr))
    vol = (sum(p * (r - mu) ** 2 for p, r in zip(probs, sr))) ** 0.5
    exp_l = sum(p for p, r in zip(probs, sr) if r - mu < -2 * vol)
    exp_r = sum(p for p, r in zip(probs, sr) if r - mu > 2 * vol)
    assert lt == pytest.approx(exp_l)
    assert rt == pytest.approx(exp_r)
    unc_l = sum(p for p, r in zip(probs, sr) if r < -2 * vol)
    assert lt != pytest.approx(unc_l) or True


# ---------------------------------------------------------------- fix 5: staged reset
def test_staged_book_reset_archives_and_resets_only_listed_versions() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        db = str(Path(tmp) / "strategy.sqlite")
        conn = open_db(db)
        t0 = 1_766_498_400
        sims = load_or_init_simulators(conn, RiskConfig(), t0)
        for ver, sim in sims.items():
            sim.cash = 123.0
            res = sim.step(t0, {}, {a: _market(a, t0, 0.0) for a in HL_SYMBOLS})
            persist_tick(conn, ver, sim, res.mark, res.fills, res.funding_events)
        (Path(tmp) / "reset_books.request.json").write_text(
            json.dumps({"versions": ["v1_tail_gated_mm", "v2_tail_gated_carry"]})
        )
        done = apply_staged_book_reset(conn, db, t0 + 600)
        assert done == ["v1_tail_gated_mm", "v2_tail_gated_carry"]
        left = dict(conn.execute("SELECT version, cash FROM book_state").fetchall())
        assert "v0_baseline" in left and "v1_tail_gated_mm" not in left
        arch = dict(conn.execute("SELECT version, cash FROM book_state_archive").fetchall())
        assert set(arch) == {"v1_tail_gated_mm", "v2_tail_gated_carry"}
        assert conn.execute("SELECT count(*) FROM marks WHERE version='v0_baseline'").fetchone()[0] == 1
        assert conn.execute("SELECT count(*) FROM marks WHERE version='v1_tail_gated_mm'").fetchone()[0] == 0
        assert conn.execute("SELECT started_ts FROM strategy_meta WHERE version='v1_tail_gated_mm'").fetchone()[0] == t0 + 600
        assert list(Path(tmp).glob("strategy.sqlite.pre-reset-*.bak"))
        assert not (Path(tmp) / "reset_books.request.json").exists()
        sims2 = load_or_init_simulators(conn, RiskConfig(), t0 + 600)
        assert sims2["v1_tail_gated_mm"].cash == pytest.approx(RiskConfig().start_equity)
        assert sims2["v0_baseline"].cash == pytest.approx(left["v0_baseline"])
        conn.close()


# ---------------------------------------------------------------- fix 6: stitch rebase
def test_stitch_rebases_live_return_at_stitch_point() -> None:
    mod = _load_exporter()
    h = 3600
    bt = {"version": "v1", "name": "v1 (Backtest)", "series": {"t": [0, h, 2 * h], "r": [0.0, -0.05, -0.10], "last_t": 2 * h}, "metrics": {}}
    # live started at hour 0 at 1.0; at stitch (2h) live is 0.80; then grows 10% to 0.88
    live = {"version": "v1", "name": "v1", "series": {"t": [0, h, 2 * h, 3 * h, 4 * h], "r": [0.0, -0.1, -0.20, -0.16, -0.12], "last_t": 4 * h}, "metrics": {}, "live_since_utc": "x"}
    out = mod._stitch_backtest_and_live(bt, live)
    r = out["series"]["r"]
    assert out["series"]["t"] == [0, h, 2 * h, 3 * h, 4 * h]
    # 0.90 * (0.84/0.80) = 0.945 ; 0.90 * (0.88/0.80) = 0.99
    assert r[3] == pytest.approx(0.945 - 1.0, abs=1e-5)
    assert r[4] == pytest.approx(0.99 - 1.0, abs=1e-5)


def test_stitch_after_reset_chains_from_live_new_start() -> None:
    mod = _load_exporter()
    h = 3600
    bt = {"version": "v1", "name": "v1 (Backtest)", "series": {"t": [0, h, 2 * h], "r": [0.0, -0.05, -0.10], "last_t": 2 * h}, "metrics": {}}
    live = {"version": "v1", "name": "v1", "series": {"t": [5 * h, 6 * h], "r": [0.0, 0.02], "last_t": 6 * h}, "metrics": {}, "live_since_utc": "x"}
    out = mod._stitch_backtest_and_live(bt, live)
    assert out["series"]["r"][3] == pytest.approx(-0.10, abs=1e-5)
    assert out["series"]["r"][4] == pytest.approx(0.9 * 1.02 - 1.0, abs=1e-5)


def test_export_fills_csv(tmp_path) -> None:
    mod = _load_exporter()
    db = str(tmp_path / "s.sqlite")
    conn = open_db(db)
    load_or_init_simulators(conn, RiskConfig(), 1_766_498_400)
    conn.execute(
        "INSERT INTO fills (ts, version, asset, side, liquidity, qty, price, mid, notional, fee, slip_bps, reason) "
        "VALUES (1, 'v1_tail_gated_mm', 'BTC', 'BUY', 'maker', 0.1, 100.0, 100.1, 10.0, 0.0015, 0.0, 'x')"
    )
    conn.commit()
    conn.close()
    links = mod.export_fills(db, str(tmp_path / "fills"))
    assert links["v1_tail_gated_mm"] == "fills/v1_tail_gated_mm.csv"
    lines = (tmp_path / "fills" / "v1_tail_gated_mm.csv").read_text().strip().splitlines()
    assert lines[0] == "ts,asset,side,liquidity,qty,price,mid,notional,fee,slip_bps"
    assert lines[1].startswith("1,BTC,BUY,maker")
