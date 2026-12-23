"""Unit tests for the SN50 canonical strategy package and simulator."""
from __future__ import annotations

import math
import sqlite3
import tempfile
from pathlib import Path

import numpy as np
import pytest

from strategy import (
    ASSET_UNIVERSE,
    ASSETS_1H,
    HL_SYMBOLS,
    AssetIntent,
    AssetSignal,
    Candle,
    EnsembleDistribution,
    LimitOrder,
    MarketState,
    RiskConfig,
    Simulator,
    State,
    StrategyDecision,
    build_all_strategies,
    build_strategy,
    compute_metrics,
    github_source_url,
    list_versions,
)
from strategy.runner import aggregate_ensemble, load_or_init_simulators, open_db, persist_tick
from strategy.strategies.v0_baseline import V0BaselineStrategy


def _make_market(
    asset: str,
    mid: float,
    spread_bps: float = 2.0,
    funding_rate: float = 0.0001,
    tradable: bool = True,
    ts: int = 1_766_500_000,
) -> MarketState:
    half = mid * (spread_bps / 2e4)
    bid = mid - half
    ask = mid + half
    _, coin = HL_SYMBOLS[asset]
    return MarketState(
        asset=asset,
        hl_symbol=coin,
        tradable=tradable,
        bid=bid,
        ask=ask,
        mid=mid,
        oracle_px=mid,
        spread_bps=spread_bps,
        funding_rate=funding_rate,
        next_funding_ts=((ts // 3600) + 1) * 3600,
        open_interest=10_000.0,
        recent_bars=(),
    )


def _make_dist(
    mean_ret: float,
    vol: float = 0.01,
    horizon: str = "1h",
    round_ts: int = 1_766_500_000,
) -> EnsembleDistribution:
    return EnsembleDistribution(
        horizon=horizon,  # type: ignore[arg-type]
        round_ts=round_ts,
        n_miners=42,
        weight_mode="credit",
        mean_ret=mean_ret,
        vol=vol,
        p_up=0.55 if mean_ret > 0 else 0.45,
        skew=0.0,
        quantiles={
            "p05": mean_ret - 1.645 * vol,
            "p10": mean_ret - 1.282 * vol,
            "p25": mean_ret - 0.674 * vol,
            "p50": mean_ret,
            "p75": mean_ret + 0.674 * vol,
            "p90": mean_ret + 1.282 * vol,
            "p95": mean_ret + 1.645 * vol,
        },
        left_tail_prob=0.023,
        right_tail_prob=0.023,
        dispersion=0.001,
        house_vol=vol,
        house_p_up=0.5,
    )


def _all_markets(prices: dict[str, float] | None = None, funding_rate: float = 0.0) -> dict[str, MarketState]:
    defaults = {
        "BTC": 50_000.0,
        "ETH": 3_000.0,
        "SOL": 150.0,
        "XRP": 1.0,
        "HYPE": 20.0,
        "NVDAX": 135.0,
        "AAPLX": 250.0,
        "TSLAX": 390.0,
        "GOOGLX": 290.0,
        "SPCX": 150.0,
        "SP500": 7_300.0,
        "XAU": 3_580.0,
        "WTIOIL": 82.0,
    }
    if prices:
        defaults.update(prices)
    return {a: _make_market(a, p, funding_rate=funding_rate) for a, p in defaults.items()}


def test_universe_and_registry() -> None:
    assert len(ASSET_UNIVERSE) == 13
    assert set(ASSET_UNIVERSE) == set(HL_SYMBOLS.keys())
    assert set(ASSETS_1H).issubset(set(ASSET_UNIVERSE))
    assert "v0_baseline" in list_versions()
    strat = build_strategy("v0_baseline")
    assert isinstance(strat, V0BaselineStrategy)
    assert github_source_url(strat).endswith("/blob/main/strategy/strategies/v0_baseline.py")
    assert "v0_baseline" in build_all_strategies()


def _legacy_paper_trader_target_weights(
    sig: dict[str, dict | None],
    holdings: dict[str, float],
    z_min: float = 0.01,
    z_exit: float = 0.005,
    z_full: float = 0.02,
    cap_asset: float = 0.25,
    cap_gross: float = 1.00,
) -> dict[str, float]:
    """Exact target_weights() logic from live paper_trader.py for parity verification."""
    def sgn(x: float) -> int:
        return 1 if x > 0 else (-1 if x < 0 else 0)

    tw: dict[str, float] = {}
    for a, s in sig.items():
        if s is None or s["vol"] <= 0:
            tw[a] = 0.0
            continue
        z = s["edge"] / s["vol"]
        sized = float(np.clip(z / z_full, -1, 1)) * cap_asset
        qty = holdings.get(a, 0.0)
        pos = sgn(qty) if abs(qty) > 1e-12 else 0
        zsgn = sgn(z)
        if pos == 0:
            tw[a] = sized if abs(z) >= z_min else 0.0
        elif zsgn != 0 and zsgn != pos:
            tw[a] = sized if abs(z) >= z_min else 0.0
        elif abs(z) < z_exit:
            tw[a] = 0.0
        else:
            tw[a] = sized
    g = sum(abs(v) for v in tw.values())
    if g > cap_gross:
        tw = {a: v * cap_gross / g for a, v in tw.items()}
    return tw


def test_v0_baseline_parity_with_live_paper_trader() -> None:
    """Verify v0_baseline matches paper_trader.py across entry, hold, exit, reverse, and gross cap."""
    strat = V0BaselineStrategy()
    risk = RiskConfig()
    sim = Simulator(strat, risk=risk)
    t0 = 1_766_498_400  # aligned to UTC hour (multiple of 3600)
    assert t0 % 3600 == 0

    markets = _all_markets(funding_rate=0.0001)

    # Hour 0: 5 strong signals -> gross exceeds 1.00 (5 * 0.25 = 1.25), must scale to 0.20 each
    z_inputs = {"BTC": 0.03, "ETH": 0.025, "SOL": -0.025, "XRP": 0.02, "HYPE": -0.03}
    signals = {
        a: AssetSignal(asset=a, h1=_make_dist(mean_ret=z * 0.01, vol=0.01, round_ts=t0))
        for a, z in z_inputs.items()
    }
    legacy_tw = _legacy_paper_trader_target_weights(
        {a: {"edge": z * 0.01, "vol": 0.01} for a, z in z_inputs.items()},
        {a: 0.0 for a in ASSETS_1H},
    )
    res0 = sim.step(t0, signals, markets)
    assert len(res0.fills) == 5
    for a in ASSETS_1H:
        expected_qty = legacy_tw[a] * risk.start_equity / markets[a].mid
        assert sim._ledger[a].qty == pytest.approx(expected_qty, rel=1e-9)
        assert abs(legacy_tw[a]) == pytest.approx(0.20, rel=1e-9)

    # Off-hour tick (t0 + 60): v0 must no-op (zero fills)
    res_mid = sim.step(t0 + 60, signals, markets)
    assert len(res_mid.fills) == 0

    # Hour 1 (t0 + 3600): test hysteresis:
    #   BTC: z=+0.007 (between Z_EXIT=0.005 and Z_MIN=0.01, same sign) -> HOLD & resize
    #   ETH: z=+0.004 (< Z_EXIT=0.005) -> FLATTEN
    #   SOL: z=+0.008 (sign flip from short, |z| < Z_MIN) -> FLATTEN
    #   XRP: z=-0.015 (sign flip from long, |z| >= Z_MIN) -> REVERSE to short
    #   HYPE: no signal -> FLATTEN
    t1 = t0 + 3600
    z_inputs_h1 = {"BTC": 0.007, "ETH": 0.004, "SOL": 0.008, "XRP": -0.015}
    signals_h1: dict[str, AssetSignal] = {
        a: AssetSignal(asset=a, h1=_make_dist(mean_ret=z * 0.01, vol=0.01, round_ts=t1))
        for a, z in z_inputs_h1.items()
    }
    signals_h1["HYPE"] = AssetSignal(asset="HYPE", h1=None)

    # Compute expected holdings BEFORE step (funding accrues first on t1)
    held_before = {a: sim._ledger[a].qty for a in ASSETS_1H}
    legacy_tw_h1 = _legacy_paper_trader_target_weights(
        {a: ({"edge": z_inputs_h1[a] * 0.01, "vol": 0.01} if a in z_inputs_h1 else None) for a in ASSETS_1H},
        held_before,
    )

    eq_after_funding = sim.equity(markets) + sum(
        -held_before[a] * markets[a].oracle_px * markets[a].funding_rate for a in ASSETS_1H
    )
    res1 = sim.step(t1, signals_h1, markets)

    # Hourly funding must have accrued for all 5 held positions
    assert len(res1.funding_events) == 5
    for ev in res1.funding_events:
        assert ev.payment == pytest.approx(-held_before[ev.asset] * markets[ev.asset].oracle_px * 0.0001, rel=1e-9)

    # Check exact post-rebalance positions
    assert sim._ledger["BTC"].qty == pytest.approx(legacy_tw_h1["BTC"] * eq_after_funding / markets["BTC"].mid, rel=1e-9)
    assert sim._ledger["ETH"].qty == 0.0
    assert sim._ledger["SOL"].qty == 0.0
    assert sim._ledger["XRP"].qty == pytest.approx(legacy_tw_h1["XRP"] * eq_after_funding / markets["XRP"].mid, rel=1e-9)
    assert sim._ledger["XRP"].qty < 0.0
    assert sim._ledger["HYPE"].qty == 0.0


class _PassiveQuoteStrategy:
    version = "test_passive"
    name = "Test Passive"
    description = "Quotes passive bid/ask"
    source_path = "strategy/tests/test_simulator.py"
    live_since_utc = "2026-12-23T00:00:00Z"

    def __init__(self, orders: tuple[LimitOrder, ...], keep: bool = False) -> None:
        self.orders = orders
        self.keep = keep

    def decide(self, state: State) -> StrategyDecision:
        if self.keep:
            return StrategyDecision(intents={"BTC": AssetIntent(keep_existing=True)})
        return StrategyDecision(intents={"BTC": AssetIntent(limit_orders=self.orders)})


def test_passive_post_only_and_conservative_trade_through() -> None:
    markets = _all_markets({"BTC": 50_000.0})
    m_btc = markets["BTC"]  # bid=49995, ask=50005

    # Include a crossing BUY (price >= ask) and a valid passive BUY at 49990
    strat = _PassiveQuoteStrategy(
        orders=(
            LimitOrder(side="BUY", price=m_btc.ask, size=1.0),       # rejected (crosses ask)
            LimitOrder(side="BUY", price=49_990.0, size=1.0),        # accepted
            LimitOrder(side="SELL", price=m_btc.bid, size=1.0),      # rejected (crosses bid)
            LimitOrder(side="SELL", price=50_010.0, size=1.0),       # accepted
        )
    )
    sim = Simulator(strat, risk=RiskConfig())
    t0 = 1_766_500_860

    # Tick 0: places valid post-only orders, rejects crossing ones
    r0 = sim.step(t0, {}, markets)
    assert len(r0.fills) == 0
    resting = sim._open_orders["BTC"]
    assert len(resting) == 2
    assert {(o.side, o.price) for o in resting} == {("BUY", 49_990.0), ("SELL", 50_010.0)}

    # Tick 1: bar touches exact bid/ask (low == 49990, high == 50010) -> must NOT fill (strict trade-through)
    strat.keep = True
    touch_bar = Candle(ts=t0, open=50_000.0, high=50_010.0, low=49_990.0, close=50_000.0)
    r1 = sim.step(t0 + 60, {}, markets, completed_bars={"BTC": touch_bar})
    assert len(r1.fills) == 0
    assert len(sim._open_orders["BTC"]) == 2

    # Tick 2: bar strictly trades through bid (low = 49989.5 < 49990) -> BUY fills and earns maker rebate
    through_bar = Candle(ts=t0 + 60, open=50_000.0, high=50_005.0, low=49_989.5, close=49_995.0)
    r2 = sim.step(t0 + 120, {}, markets, completed_bars={"BTC": through_bar})
    assert len(r2.fills) == 1
    fill = r2.fills[0]
    assert fill.liquidity == "maker"
    assert fill.side == "BUY"
    assert fill.price == 49_990.0
    assert fill.fee < 0.0  # maker rebate is negative fee (cash credit)
    assert fill.fee == pytest.approx(-49_990.0 * 0.00015, rel=1e-9)
    assert sim._ledger["BTC"].qty == pytest.approx(1.0)
    assert sim.n_maker_fills == 1


def test_risk_caps_enforced_on_taker_and_passive() -> None:
    class _OverleveragedTaker:
        version = "test_overlev"
        name = "Overlev"
        description = "Requests 5x BTC"
        source_path = "strategy/tests/test_simulator.py"
        live_since_utc = "2026-12-23T00:00:00Z"

        def decide(self, state: State) -> StrategyDecision:
            # Try to buy $5M of BTC on $1M equity (cap is 25% = $250k = 5 BTC)
            return StrategyDecision(intents={"BTC": AssetIntent(target_position=100.0)})

    markets = _all_markets({"BTC": 50_000.0})
    sim = Simulator(_OverleveragedTaker(), risk=RiskConfig(max_asset_weight=0.25, max_leverage=1.0))
    sim.step(1_766_500_860, {}, markets)
    assert sim._ledger["BTC"].qty == pytest.approx(5.0, rel=1e-9)

    # Also test passive fill cap
    strat = _PassiveQuoteStrategy(orders=(LimitOrder(side="BUY", price=49_990.0, size=20.0),))
    sim2 = Simulator(strat, risk=RiskConfig(max_asset_weight=0.25, max_leverage=1.0))
    sim2.step(1_766_500_860, {}, markets)
    strat.keep = True
    bar = Candle(ts=1_766_500_860, open=50_000.0, high=50_000.0, low=49_900.0, close=49_950.0)
    sim2.step(1_766_500_920, {}, markets, completed_bars={"BTC": bar})
    # Clipped to max_asset_weight (25% of $1M / $50k = 5 BTC)
    assert sim2._ledger["BTC"].qty == pytest.approx(5.0, rel=1e-9)


def test_pnl_identity_and_metrics() -> None:
    strat = V0BaselineStrategy()
    risk = RiskConfig()
    sim = Simulator(strat, risk=risk)
    t0 = 1_766_498_400
    m0 = _all_markets({"BTC": 50_000.0}, funding_rate=0.0001)
    sig0 = {"BTC": AssetSignal(asset="BTC", h1=_make_dist(mean_ret=0.0003, vol=0.01, round_ts=t0))}
    sim.step(t0, sig0, m0)

    # Move BTC up +2% over next two hours
    m1 = _all_markets({"BTC": 51_000.0}, funding_rate=0.0001)
    sig1 = {"BTC": AssetSignal(asset="BTC", h1=_make_dist(mean_ret=0.0003, vol=0.01, round_ts=t0 + 3600))}
    sim.step(t0 + 3600, sig1, m1)

    m2 = _all_markets({"BTC": 52_000.0}, funding_rate=0.0001)
    sig2 = {"BTC": AssetSignal(asset="BTC", h1=_make_dist(mean_ret=0.0, vol=0.01, round_ts=t0 + 7200))}
    sim.step(t0 + 7200, sig2, m2)

    metrics = compute_metrics(sim.marks, start_equity=risk.start_equity)
    # Exact accounting identity: net_pnl == gross_pnl - fees + funding
    assert metrics["net_pnl"] == pytest.approx(
        metrics["gross_pnl"] - metrics["fees"] + metrics["funding"], abs=1e-6
    )
    assert metrics["net_pnl"] > 0.0
    assert metrics["sharpe"] is not None
    assert metrics["n_hours"] == 3


def test_aggregate_ensemble_no_miner_leak() -> None:
    rng = np.random.default_rng(42)
    subs = [
        (7, "5FakeHotkeyA", rng.normal(0.002, 0.01, size=1000)),
        (19, "5FakeHotkeyB", rng.normal(-0.001, 0.02, size=1000)),
    ]
    dist = aggregate_ensemble("1h", 1_766_498_400, subs, credit={7: 0.75, 19: 0.25}, house_vol=0.015)
    assert dist is not None
    assert dist.n_miners == 2
    assert dist.weight_mode == "credit"
    assert dist.vol > 0
    assert dist.quantiles["p05"] < dist.quantiles["p50"] < dist.quantiles["p95"]
    # Confirm no miner UIDs or hotkeys exist on the dataclass
    fields = set(dist.__dataclass_fields__.keys())
    assert "uids" not in fields and "hotkeys" not in fields and "paths" not in fields


def test_sqlite_persistence_roundtrip() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        db_path = str(Path(tmp) / "strategy.sqlite")
        conn = open_db(db_path)
        risk = RiskConfig()
        t0 = 1_766_498_400
        sims = load_or_init_simulators(conn, risk, t0)
        markets = _all_markets({"BTC": 50_000.0})
        signals = {"BTC": AssetSignal(asset="BTC", h1=_make_dist(mean_ret=0.0003, vol=0.01, round_ts=t0))}
        sim = sims["v0_baseline"]
        res = sim.step(t0, signals, markets)
        persist_tick(conn, "v0_baseline", sim, res.mark, res.fills, res.funding_events)
        conn.close()

        # Reload in fresh connection and verify state matches
        conn2 = open_db(db_path)
        sims2 = load_or_init_simulators(conn2, risk, t0 + 60)
        assert sims2["v0_baseline"].cash == pytest.approx(sim.cash)
        assert sims2["v0_baseline"]._ledger["BTC"].qty == pytest.approx(sim._ledger["BTC"].qty)
        assert sims2["v0_baseline"].n_trades == sim.n_trades
        conn2.close()
