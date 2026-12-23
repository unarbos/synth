"""Unit tests for v1/v2 strategies, historical backtester, and multi-version export."""
from __future__ import annotations

import importlib.util
import json
import sqlite3
import tempfile
from pathlib import Path

from strategy import build_strategy, list_versions
from strategy.backtest import HistoricalTape, _make_distribution, load_tape_from_paper_db, run_backtest
from strategy.types import RiskConfig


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
    for i, ts in enumerate(timestamps):
        # Oscillating mid so passive quotes get trade-through fills
        osc = 0.0020 * (1.0 if (i % 6) < 3 else -1.0)
        mids_by_ts[ts] = {
            "BTC": 50_000.0 * (1.0 + osc),
            "ETH": 3_000.0 * (1.0 - osc),
        }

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
        "BTC": {t0 + h * 3600: 0.000020 for h in range(3)},
        "ETH": {t0 + h * 3600: -0.000020 for h in range(3)},
    }
    return HistoricalTape(
        timestamps=timestamps,
        assets=assets,
        mids_by_ts=mids_by_ts,
        signals_by_asset=signals_by_asset,
        funding_by_asset=funding_by_asset,
        half_spread_bps=1.0,
    )


def test_registry_contains_v0_v1_v2() -> None:
    versions = list_versions()
    assert versions == ("v0_baseline", "v1_tail_gated_mm", "v2_tail_gated_carry")
    for ver in versions:
        s = build_strategy(ver)
        assert s.version == ver


def test_backtest_runs_all_versions_with_maker_rebates() -> None:
    tape = _synthetic_tape()
    r0 = run_backtest("v0_baseline", tape, RiskConfig())
    r1 = run_backtest("v1_tail_gated_mm", tape, RiskConfig())
    r2 = run_backtest("v2_tail_gated_carry", tape, RiskConfig())

    assert r0["metrics"]["n_taker_fills"] > 0
    assert r0["metrics"]["fees"] > 0

    # v1 and v2 are strictly passive (zero taker fills, negative net fees = earned rebates)
    assert r1["metrics"]["n_taker_fills"] == 0
    assert r1["metrics"]["n_maker_fills"] > 0
    assert r1["metrics"]["fees"] < 0

    assert r2["metrics"]["n_taker_fills"] == 0
    assert r2["metrics"]["n_maker_fills"] > 0
    assert r2["metrics"]["fees"] < 0
    assert r2["metrics"]["funding"] > 0


def test_load_tape_from_paper_db_and_export_with_backtests() -> None:
    mod = _load_exporter()
    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "paper.sqlite"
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

        tape = load_tape_from_paper_db(str(db_path), assets=("BTC",), fetch_hl_funding=False)
        bt_versions = [run_backtest(v, tape) for v in list_versions()]
        bt_path = Path(tmp) / "backtests.json"
        bt_path.write_text(json.dumps({"versions": bt_versions}))

        payload = mod.build_payload(str(Path(tmp) / "missing.sqlite"), str(db_path), str(bt_path))
        vers = [v["version"] for v in payload["versions"]]
        assert vers == ["v0_baseline", "v1_tail_gated_mm", "v2_tail_gated_carry"]
        assert payload["versions"][0]["source"] == "legacy_paper_book"
        assert payload["versions"][1]["source"] == "backtest"
        assert "(Backtest)" in payload["versions"][1]["name"]
