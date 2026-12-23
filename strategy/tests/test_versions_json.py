"""Unit tests for site/generators/strategy_versions_json.py."""
from __future__ import annotations

import importlib.util
import sqlite3
import tempfile
from pathlib import Path

from strategy import AssetSignal, EnsembleDistribution, HL_SYMBOLS, MarketState, RiskConfig
from strategy.runner import load_or_init_simulators, open_db, persist_tick


def _load_exporter():
    path = Path(__file__).resolve().parents[2] / "site" / "generators" / "strategy_versions_json.py"
    spec = importlib.util.spec_from_file_location("strategy_versions_json", path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_versions_json_export_from_strategy_db() -> None:
    mod = _load_exporter()
    with tempfile.TemporaryDirectory() as tmp:
        db_path = str(Path(tmp) / "strategy.sqlite")
        conn = open_db(db_path)
        t0 = 1_766_498_400
        sims = load_or_init_simulators(conn, RiskConfig(), t0)
        sim = sims["v0_baseline"]
        markets = {
            a: MarketState(
                asset=a,
                hl_symbol=HL_SYMBOLS[a][1],
                tradable=True,
                bid=49_995.0 if a == "BTC" else 99.9,
                ask=50_005.0 if a == "BTC" else 100.1,
                mid=50_000.0 if a == "BTC" else 100.0,
                oracle_px=50_000.0 if a == "BTC" else 100.0,
                spread_bps=2.0,
                funding_rate=0.0,
                next_funding_ts=t0 + 3600,
                open_interest=10_000.0,
            )
            for a in HL_SYMBOLS
        }
        dist = EnsembleDistribution(
            horizon="1h",
            round_ts=t0,
            n_miners=20,
            weight_mode="credit",
            mean_ret=0.0003,
            vol=0.01,
            p_up=0.55,
            skew=0.0,
            quantiles={"p05": -0.01, "p10": -0.008, "p25": -0.004, "p50": 0.0, "p75": 0.004, "p90": 0.008, "p95": 0.01},
            left_tail_prob=0.02,
            right_tail_prob=0.02,
        )
        for step_i in range(3):
            ts = t0 + step_i * 3600
            res = sim.step(ts, {"BTC": AssetSignal(asset="BTC", h1=dist)}, markets)
            persist_tick(conn, "v0_baseline", sim, res.mark, res.fills, res.funding_events)
        conn.close()

        payload = mod.build_payload(db_path, legacy_paper_db=None)
        assert payload["schema"] == "synth-strategy-versions-1"
        assert len(payload["versions"]) == 1
        v0 = payload["versions"][0]
        assert v0["version"] == "v0_baseline"
        assert v0["github_url"].endswith("/blob/main/strategy/strategies/v0_baseline.py")
        assert len(v0["series"]["t"]) == 3
        assert "net_pnl" in v0["metrics"]
        assert "fees" in v0["metrics"]
        assert "funding" in v0["metrics"]


def test_versions_json_fallback_to_legacy_paper_db() -> None:
    mod = _load_exporter()
    with tempfile.TemporaryDirectory() as tmp:
        legacy_path = str(Path(tmp) / "legacy.sqlite")
        c = sqlite3.connect(legacy_path)
        c.executescript(
            """
            CREATE TABLE book_state(book TEXT PRIMARY KEY, n_trades INTEGER);
            CREATE TABLE marks(ts INTEGER, book TEXT, equity REAL, fees REAL, funding REAL, turnover REAL);
            INSERT INTO book_state VALUES ('ensemble', 42);
            INSERT INTO marks VALUES (1766498400, 'ensemble', 1000000.0, 0.0, 0.0, 0.0);
            INSERT INTO marks VALUES (1766502000, 'ensemble', 1002500.0, 120.0, 15.0, 250000.0);
            """
        )
        c.commit()
        c.close()

        payload = mod.build_payload(str(Path(tmp) / "nonexistent.sqlite"), legacy_paper_db=legacy_path)
        assert len(payload["versions"]) == 1
        v0 = payload["versions"][0]
        assert v0["version"] == "v0_baseline"
        assert v0["source"] == "legacy_paper_book"
        assert v0["metrics"]["net_pnl"] == 2500.0
        assert v0["metrics"]["n_trades"] == 42
