"""Unit tests for v1/v2 strategies, historical backtester, real bars/tails, and export."""
from __future__ import annotations

import importlib.util
import json
import sqlite3
import struct
import tempfile
from pathlib import Path

import pytest

from strategy import build_strategy, list_versions
from strategy.backtest import (
    HistoricalTape,
    _distribution_stats_from_bx_counts,
    _make_distribution,
    load_tape_from_paper_db,
    run_backtest,
)
from strategy.types import Candle, RiskConfig


def _load_exporter():
    path = Path(__file__).resolve().parents[2] / "site" / "generators" / "strategy_versions_json.py"
    spec = importlib.util.spec_from_file_location("strategy_versions_json", path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _synthetic_tape() -> HistoricalTape:
    t0 = 1_766_397_600  # exact UTC hour boundary (1766397600 % 3600 == 0)
    assets = ("BTC", "ETH")
    timestamps = [t0 + i * 60 for i in range(180)]  # 3 hours of 1m ticks
    mids_by_ts: dict[int, dict[str, float]] = {}
    candles_by_asset: dict[str, dict[int, Candle]] = {"BTC": {}, "ETH": {}}
    prev = {"BTC": 50_000.0, "ETH": 3_000.0}
    for i, ts in enumerate(timestamps):
        # Oscillating mid so passive quotes get trade-through fills
        osc = 0.0020 * (1.0 if (i % 6) < 3 else -1.0)
        btc = 50_000.0 * (1.0 + osc)
        eth = 3_000.0 * (1.0 - osc)
        mids_by_ts[ts] = {"BTC": btc, "ETH": eth}
        bar_ts = ts - 60
        candles_by_asset["BTC"][bar_ts] = Candle(
            ts=bar_ts,
            open=prev["BTC"],
            high=max(prev["BTC"], btc),
            low=min(prev["BTC"], btc),
            close=btc,
            volume=50.0,
        )
        candles_by_asset["ETH"][bar_ts] = Candle(
            ts=bar_ts,
            open=prev["ETH"],
            high=max(prev["ETH"], eth),
            low=min(prev["ETH"], eth),
            close=eth,
            volume=500.0,
        )
        prev = {"BTC": btc, "ETH": eth}

    signals_by_asset = {
        "BTC": [
            (t0 + h * 3600, _make_distribution(t0 + h * 3600, 30, "credit", 0.0002, 0.008, 0.52, 0.008, 0.50))
            for h in range(3)
        ],
        "ETH": [
            (t0 + h * 3600, _make_distribution(t0 + h * 3600, 30, "credit", -0.0002, 0.008, 0.48, 0.008, 0.50))
            for h in range(3)
        ],
    }
    funding_by_asset = {
        "BTC": {t0 + h * 3600: 0.000020 for h in range(4)},
        "ETH": {t0 + h * 3600: -0.000020 for h in range(4)},
    }
    return HistoricalTape(
        timestamps=timestamps,
        assets=assets,
        mids_by_ts=mids_by_ts,
        signals_by_asset=signals_by_asset,
        funding_by_asset=funding_by_asset,
        half_spread_bps=1.0,
        candles_by_asset=candles_by_asset,
        candle_source="synthetic_with_volume",
        n_signals_total=6,
        n_signals_real_tails=0,
        n_signals_normal_fallback=6,
    )


def test_registry_contains_v0_v1_v2() -> None:
    versions = list_versions()
    assert versions == ("v0_baseline", "v1_tail_gated_mm", "v2_tail_gated_carry", "v3_tail_gated_mm_hourly_vol", "v4_tail_gated_carry_hourly_vol")
    for ver in versions:
        s = build_strategy(ver)
        assert s.version == ver


def test_backtest_runs_all_versions_with_positive_tier0_maker_fees() -> None:
    tape = _synthetic_tape()
    r0 = run_backtest("v0_baseline", tape, RiskConfig())
    r1 = run_backtest("v1_tail_gated_mm", tape, RiskConfig())
    r2 = run_backtest("v2_tail_gated_carry", tape, RiskConfig())

    assert r0["metrics"]["n_taker_fills"] > 0
    assert r0["metrics"]["fees"] > 0

    # v1 and v2 are strictly passive (zero taker fills, positive Tier-0 maker fees PAID)
    assert r1["metrics"]["n_taker_fills"] == 0
    assert r1["metrics"]["n_maker_fills"] > 0
    assert r1["metrics"]["fees"] > 0

    assert r2["metrics"]["n_taker_fills"] == 0
    assert r2["metrics"]["n_maker_fills"] > 0
    assert r2["metrics"]["fees"] > 0
    assert r2["metrics"]["funding"] > 0


def test_bx_binned_counts_compute_real_fat_tails() -> None:
    """Fix #9: Empirical tails computed from bx.sqlite 32-bin 60m histogram."""
    # Construct a 128-uint16 blob with heavy tail mass in bins 0 and 31 (|z| > 6)
    bins = [0] * 128
    # Horizon 3 (60m) is indices 96..127: put 850 in center bins 15/16 and 75 each in outer bins 0/31 (|z|=6.2)
    bins[96 + 0] = 75    # z = -6.2
    bins[96 + 15] = 425  # z = -0.2
    bins[96 + 16] = 425  # z = +0.2
    bins[96 + 31] = 75   # z = +6.2
    blob = struct.pack("<128H", *bins)

    stats = _distribution_stats_from_bx_counts([blob], sigma_1h=0.005)
    assert stats is not None
    quantiles, skew, lt, rt = stats
    assert lt == pytest.approx(0.075, rel=1e-6)
    assert rt == pytest.approx(0.075, rel=1e-6)
    assert lt + rt > 0.12  # fat tails exceed v1/v2 0.12 pause gate
    assert skew > 0.0  # expm1 convexity of symmetric log-returns
    assert quantiles["p05"] < quantiles["p50"] < quantiles["p95"]


def test_load_tape_from_paper_db_and_export_with_backtests() -> None:
    mod = _load_exporter()
    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "paper.sqlite"
        bx_path = Path(tmp) / "bx.sqlite"
        c = sqlite3.connect(db_path)
        c.executescript(
            """
            CREATE TABLE book_state(book TEXT PRIMARY KEY, n_trades INTEGER);
            CREATE TABLE marks(ts INTEGER, book TEXT, equity REAL, fees REAL, funding REAL, turnover REAL);
            CREATE TABLE asset_marks(ts INTEGER, book TEXT, asset TEXT, qty REAL, mid REAL, notional REAL, pnl REAL);
            CREATE TABLE signals(round_T INTEGER, book TEXT, asset TEXT, n_miners INTEGER, weight_mode TEXT, mu REAL, p_up REAL, vol REAL, house_vol REAL, house_p_up REAL);
            CREATE TABLE funding_events(ts INTEGER, book TEXT, asset TEXT, rate REAL, qty REAL, oracle REAL, payment REAL);
            INSERT INTO book_state VALUES ('ensemble', 5);
            """
        )
        t0 = 1_766_400_000
        for i in range(65):
            ts = t0 + i * 60
            mid = 50_000.0 * (1.0 + (0.002 if i % 4 < 2 else -0.002))
            c.execute("INSERT INTO marks VALUES (?, 'ensemble', ?, 10.0, 1.0, 1000.0)", (ts, 1_000_000.0 + i * 10.0))
            c.execute("INSERT INTO asset_marks VALUES (?, 'ensemble', 'BTC', 0.0, ?, 0.0, 0.0)", (ts, mid))
        c.execute("INSERT INTO signals VALUES (?, 'ensemble', 'BTC', 25, 'credit', 0.0001, 0.51, 0.008, 0.008, 0.50)", (t0,))
        c.execute("INSERT INTO funding_events VALUES (?, 'ensemble', 'BTC', 0.00002, 1.0, 50000.0, -1.0)", (t0,))
        c.commit()
        c.close()

        # Also create minimal bx.sqlite with real counts for t0
        cb = sqlite3.connect(bx_path)
        cb.executescript(
            """
            CREATE TABLE rmeta(comp TEXT, asset TEXT, T INTEGER, sigma REAL);
            CREATE TABLE ens(comp TEXT, asset TEXT, T INTEGER, uid INTEGER, counts BLOB);
            """
        )
        bins = [0] * 128
        bins[96 + 1] = 100
        bins[96 + 15] = 400
        bins[96 + 16] = 400
        bins[96 + 30] = 100
        cb.execute("INSERT INTO rmeta VALUES ('1h', 'BTC', ?, 0.008)", (t0,))
        cb.execute("INSERT INTO ens VALUES ('1h', 'BTC', ?, 1, ?)", (t0, struct.pack("<128H", *bins)))
        cb.commit()
        cb.close()

        tape = load_tape_from_paper_db(
            str(db_path),
            assets=("BTC",),
            fetch_hl_funding=False,
            fetch_hl_candles=False,
            bx_db_path=str(bx_path),
        )
        assert tape.n_signals_total == 1
        assert tape.n_signals_real_tails == 1
        dist = tape.signals_by_asset["BTC"][0][1]
        assert dist.left_tail_prob == pytest.approx(0.10, rel=1e-6)
        assert dist.right_tail_prob == pytest.approx(0.10, rel=1e-6)

        bt_versions = [run_backtest(v, tape) for v in list_versions()]
        bt_path = Path(tmp) / "backtests.json"
        bt_path.write_text(json.dumps({"versions": bt_versions}))

        payload = mod.build_payload(str(Path(tmp) / "missing.sqlite"), str(db_path), str(bt_path))
        vers = [v["version"] for v in payload["versions"]]
        assert vers == ["v0_baseline", "v1_tail_gated_mm", "v2_tail_gated_carry", "v3_tail_gated_mm_hourly_vol", "v4_tail_gated_carry_hourly_vol"]
        assert payload["versions"][0]["source"] == "legacy_paper_book"
        assert payload["versions"][1]["source"] == "backtest"
        assert "(Backtest)" in payload["versions"][1]["name"]
