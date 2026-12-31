"""Unit tests for v3/v4 24h house_vol units fix and realistic maker-fill equity shadow."""
from __future__ import annotations

import importlib.util
import math
import tempfile
from pathlib import Path

import pytest

from strategy import (
    AssetSignal,
    EnsembleDistribution,
    HL_SYMBOLS,
    LimitOrder,
    MarketState,
    PortfolioState,
    RiskConfig,
    State,
    build_strategy,
)
from strategy.equity_shadow import (
    EQUITY_COMMODITY_ASSETS,
    L2Book,
    RealisticMakerBook,
    diagnose_gate_check,
    open_shadow_db,
)

_SQRT_24 = math.sqrt(24.0)


def _dist(
    horizon: str,
    vol: float,
    house_vol: float | None,
    left_tail: float = 0.02,
    right_tail: float = 0.02,
    mean_ret: float = 0.0,
) -> EnsembleDistribution:
    return EnsembleDistribution(
        horizon=horizon,  # type: ignore[arg-type]
        round_ts=1_798_140_000,
        n_miners=100,
        weight_mode="credit",
        mean_ret=mean_ret,
        vol=vol,
        p_up=0.5,
        skew=0.0,
        quantiles={"p05": -vol, "p10": -0.8 * vol, "p25": -0.4 * vol, "p50": 0.0, "p75": 0.4 * vol, "p90": 0.8 * vol, "p95": vol},
        left_tail_prob=left_tail,
        right_tail_prob=right_tail,
        house_vol=house_vol,
    )


def _market(asset: str, mid: float = 100.0, funding_rate: float = 0.00003, spread_bps: float = 4.0) -> MarketState:
    half = mid * (spread_bps * 1e-4) / 2.0
    return MarketState(
        asset=asset,
        hl_symbol=HL_SYMBOLS[asset][1],
        tradable=True,
        bid=mid - half,
        ask=mid + half,
        mid=mid,
        oracle_px=mid,
        spread_bps=spread_bps,
        funding_rate=funding_rate,
        next_funding_ts=1_798_143_600,
        open_interest=50_000.0,
    )


def _state(asset: str, sig: AssetSignal, market: MarketState, tick: int = 0) -> State:
    return State(
        ts=1_798_140_000 + tick * 60,
        tick=tick,
        markets={asset: market},
        signals={asset: sig},
        portfolio=PortfolioState(
            equity=1_000_000.0,
            cash=1_000_000.0,
            positions={},
            open_orders={},
            gross_exposure=0.0,
            net_exposure=0.0,
        ),
        risk=RiskConfig(),
    )


def test_units_24h_house_vol_not_double_divided() -> None:
    """dist.house_vol is already a 1h sigma; when 24h forecast vol == house_vol * sqrt(24),
    hourly vol_ratio must be 1.0 (passing), not sqrt(24) ~= 4.90 (buggy pause)."""
    h_1h = 0.005  # 50 bps 1h realized sigma
    d24 = _dist("24h", vol=h_1h * _SQRT_24, house_vol=h_1h)
    sig = AssetSignal(asset="NVDAX", h1=None, h24=d24, prev_h24=d24)
    st = _state("NVDAX", sig, _market("NVDAX", mid=136.0, funding_rate=0.00003), tick=0)

    # Legacy v1/v2 remain untouched (buggy double-divide pauses at vr ~= 4.90)
    d_v1 = build_strategy("v1_tail_gated_mm").decide(st)
    assert d_v1.intents["NVDAX"].reason == "gated-unwind"
    assert d_v1.intents["NVDAX"].limit_orders == ()

    d_v2 = build_strategy("v2_tail_gated_carry").decide(st)
    assert d_v2.intents["NVDAX"].reason.startswith("vol-gate vr=4.90")
    assert d_v2.intents["NVDAX"].limit_orders == ()

    # Fixed v3/v4 compute vol_ratio = (h_1h * sqrt(24) / sqrt(24)) / h_1h = 1.0 and pass
    d_v3 = build_strategy("v3_tail_gated_mm_hourly_vol").decide(st)
    assert d_v3.intents["NVDAX"].reason.startswith("quote ")
    assert len(d_v3.intents["NVDAX"].limit_orders) == 2

    d_v4 = build_strategy("v4_tail_gated_carry_hourly_vol").decide(st)
    assert d_v4.intents["NVDAX"].reason.startswith("carry ")
    assert len(d_v4.intents["NVDAX"].limit_orders) == 1


def test_v3_v4_keep_vol_ratio_jump_and_tail_limits_unchanged() -> None:
    """v3/v4 must still pause on vol_ratio, vol_jump, and tail_mass above unchanged thresholds."""
    h_1h = 0.005
    # 1. Vol ratio above 1.35 (v3) / 1.40 (v4)
    d_hi_vr = _dist("24h", vol=1.45 * h_1h * _SQRT_24, house_vol=h_1h)
    st_vr = _state("TSLAX", AssetSignal(asset="TSLAX", h24=d_hi_vr, prev_h24=d_hi_vr), _market("TSLAX"))
    assert build_strategy("v3_tail_gated_mm_hourly_vol").decide(st_vr).intents["TSLAX"].reason == "gated-unwind"
    assert build_strategy("v4_tail_gated_carry_hourly_vol").decide(st_vr).intents["TSLAX"].reason.startswith("vol-gate")

    # 2. Vol jump above 1.35 (v3) / 1.40 (v4) while vol_ratio == 1.0
    d_now = _dist("24h", vol=1.0 * h_1h * _SQRT_24, house_vol=h_1h)
    d_prev = _dist("24h", vol=0.65 * h_1h * _SQRT_24, house_vol=h_1h)
    st_vj = _state("TSLAX", AssetSignal(asset="TSLAX", h24=d_now, prev_h24=d_prev), _market("TSLAX"))
    assert build_strategy("v3_tail_gated_mm_hourly_vol").decide(st_vj).intents["TSLAX"].reason == "gated-unwind"
    assert build_strategy("v4_tail_gated_carry_hourly_vol").decide(st_vj).intents["TSLAX"].reason.startswith("vol-gate")

    # 3. Tail mass above 0.12 while vol_ratio == 1.0 and vol_jump == 1.0
    d_tail = _dist("24h", vol=1.0 * h_1h * _SQRT_24, house_vol=h_1h, left_tail=0.07, right_tail=0.06)
    st_tm = _state("TSLAX", AssetSignal(asset="TSLAX", h24=d_tail, prev_h24=d_tail), _market("TSLAX"))
    assert build_strategy("v3_tail_gated_mm_hourly_vol").decide(st_tm).intents["TSLAX"].reason == "gated-unwind"
    assert build_strategy("v4_tail_gated_carry_hourly_vol").decide(st_tm).intents["TSLAX"].reason.startswith("vol-gate")


def test_v3_v4_identical_to_v1_v2_on_1h_crypto_path() -> None:
    d1 = _dist("1h", vol=0.008, house_vol=0.007)
    sig = AssetSignal(asset="BTC", h1=d1, prev_h1=d1)
    st = _state("BTC", sig, _market("BTC", mid=50_000.0, funding_rate=0.00003), tick=0)
    assert build_strategy("v3_tail_gated_mm_hourly_vol").decide(st).intents == build_strategy("v1_tail_gated_mm").decide(st).intents
    assert build_strategy("v4_tail_gated_carry_hourly_vol").decide(st).intents == build_strategy("v2_tail_gated_carry").decide(st).intents


def test_realistic_maker_book_touch_queue_trade_through_and_markouts() -> None:
    """be_strong_23 maker-fill model:
    - post-only crossing quotes are rejected
    - bare touch (cum_vol <= queue_ahead) does NOT fill
    - queue cleared (cum_vol > queue_ahead) fills only the excess
    - trade-through fills remaining qty
    - pre-touch mid marking + +10s and +1m markouts have exact signs and values
    """
    book = RealisticMakerBook(build_strategy("v3_tail_gated_mm_hourly_vol"), RiskConfig())
    t0_ms = 1_798_700_000_000
    l2_0 = L2Book(asset="NVDAX", ts_ms=t0_ms, bids=((100.00, 10.0), (99.99, 20.0)), asks=((100.02, 15.0),))

    # 1. Post-only crossing quote is rejected
    ev_rej = book.replace_quotes("NVDAX", (LimitOrder(side="BUY", price=100.02, size=5.0),), l2_0, t0_ms, "test")
    assert len(ev_rej) == 1 and ev_rej[0].status == "rejected" and ev_rej[0].reason == "post_only_cross"

    # 2. Place BUY at 100.00 with queue_ahead = 10.0, pre_touch_mid = 100.01
    ev_ok = book.replace_quotes("NVDAX", (LimitOrder(side="BUY", price=100.00, size=5.0),), l2_0, t0_ms, "quote")
    assert len(ev_ok) == 1 and ev_ok[0].status == "placed" and ev_ok[0].queue_ahead == pytest.approx(10.0)
    assert ev_ok[0].pre_touch_mid == pytest.approx(100.01)

    # 3. Bare touch at 100.00 for size 8.0 (<= 10.0 queue_ahead) -> NO FILL
    mids = {"NVDAX": 100.01}
    fs, _ = book.on_trade("NVDAX", px=100.00, sz=8.0, trade_ts_ms=t0_ms + 1000, mids=mids, trade_tid=1)
    assert fs == []

    # 4. Another print at 100.00 for size 4.0 -> cum_vol=12.0 > 10.0 -> partial fill of 2.0 (queue_cleared)
    fs, qev = book.on_trade("NVDAX", px=100.00, sz=4.0, trade_ts_ms=t0_ms + 2000, mids=mids, trade_tid=2)
    assert len(fs) == 1
    f1 = fs[0]
    assert f1.trigger == "queue_cleared"
    assert f1.qty == pytest.approx(2.0)
    assert f1.pre_touch_mid == pytest.approx(100.01)
    # BUY at 100.00 vs pre_touch_mid 100.01 -> +0.9999 bps positive edge at fill
    assert f1.edge_at_fill_bps == pytest.approx((100.01 - 100.00) / 100.01 * 1e4, rel=1e-6)
    assert qev[0].status == "partial_fill"

    # 5. Trade-through at 99.98 -> fills remaining 3.0
    fs2, qev2 = book.on_trade("NVDAX", px=99.98, sz=1.0, trade_ts_ms=t0_ms + 3000, mids={"NVDAX": 99.99}, trade_tid=3)
    assert len(fs2) == 1
    assert fs2[0].trigger == "trade_through"
    assert fs2[0].qty == pytest.approx(3.0)
    assert qev2[0].status == "filled"

    # 6. L2 update at +10s (mid=99.98 -> -2.0 bps adverse markout for BUY at 100.00) and +60s (mid=99.97 -> -3.0 bps)
    upd10 = book.on_l2_update(L2Book(asset="NVDAX", ts_ms=t0_ms + 13_000, bids=((99.97, 10.0),), asks=((99.99, 10.0),)))
    assert len(upd10) == 2
    assert f1.mid_10s == pytest.approx(99.98)
    assert f1.markout_10s_bps == pytest.approx(-2.0, abs=1e-6)
    assert f1.mid_60s is None

    upd60 = book.on_l2_update(L2Book(asset="NVDAX", ts_ms=t0_ms + 63_000, bids=((99.96, 10.0),), asks=((99.98, 10.0),)))
    assert len(upd60) == 2
    assert f1.mid_60s == pytest.approx(99.97)
    assert f1.markout_60s_bps == pytest.approx(-3.0, abs=1e-6)


def test_diagnose_gate_check_and_versions_json_extra_db() -> None:
    s3 = build_strategy("v3_tail_gated_mm_hourly_vol")
    m_wide = _market("XAU", mid=2600.0, spread_bps=25.0)
    d = diagnose_gate_check(s3, "XAU", m_wide, None, 0, "")
    assert d["passed"] == 0 and d["reject_reason"] == "wide_spread"
    assert set(EQUITY_COMMODITY_ASSETS) == {"NVDAX", "AAPLX", "TSLAX", "GOOGLX", "SPCX", "SP500", "XAU", "WTIOIL"}

    # Verify strategy_versions_json merges extra shadow DB cleanly
    path = Path(__file__).resolve().parents[2] / "site" / "generators" / "strategy_versions_json.py"
    spec = importlib.util.spec_from_file_location("strategy_versions_json", path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    with tempfile.TemporaryDirectory() as tmp:
        edb = str(Path(tmp) / "equity_shadow.sqlite")
        conn = open_shadow_db(edb)
        conn.execute(
            "INSERT INTO strategy_meta VALUES (?,?,?,?,?,?,?,?)",
            ("v3_tail_gated_mm_hourly_vol", "v3 MM", "desc", "strategy/strategies/v3_tail_gated_mm_hourly_vol.py",
             "https://github.com/unarbos/synth/blob/main/strategy/strategies/v3_tail_gated_mm_hourly_vol.py",
             "2026-12-31T06:00:00Z", 1_798_696_800, 1_000_000.0),
        )
        conn.execute(
            "INSERT INTO marks VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (1_798_696_800, "v3_tail_gated_mm_hourly_vol", 1_000_000.0, 1_000_000.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0),
        )
        conn.commit()
        conn.close()
        payload = mod.build_payload(str(Path(tmp) / "missing.sqlite"), extra_dbs=[edb])
        assert [v["version"] for v in payload["versions"]] == ["v3_tail_gated_mm_hourly_vol"]
        assert payload["versions"][0]["source"] == "equity_shadow"
