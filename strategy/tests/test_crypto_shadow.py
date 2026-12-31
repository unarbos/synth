"""Tests for strategy/crypto_shadow.py (v2.35 crypto realistic-fill shadow)."""
from __future__ import annotations

import csv
import importlib.util
import sqlite3
import tempfile
from pathlib import Path

from strategy.crypto_shadow import (
    CRYPTO_ASSETS,
    SHADOW_BOOKS,
    CryptoMakerBook,
    SignalCtx,
    open_crypto_db,
    signal_ctx_1h,
)
from strategy.equity_shadow import L2Book, RealisticMakerBook, open_shadow_db
from strategy.registry import build_strategy
from strategy.types import AssetSignal, EnsembleDistribution, LimitOrder


def _dist(mean_ret: float, vol: float, lt: float, rt: float, horizon: str = "1h") -> EnsembleDistribution:
    return EnsembleDistribution(
        horizon=horizon, round_ts=1_798_700_000, n_miners=10, weight_mode="credit",
        mean_ret=mean_ret, vol=vol, p_up=0.5, skew=0.0, quantiles={},
        left_tail_prob=lt, right_tail_prob=rt,
    )


def _book(side_orders, l2, ctx=None):
    strat = build_strategy("v1_tail_gated_mm")
    b = CryptoMakerBook(strat, SHADOW_BOOKS[0][0])
    if ctx is not None:
        b.ctx_now["BTC"] = ctx
    ev = b.replace_quotes("BTC", side_orders, l2, 1_000_000, "test")
    return b, ev


def test_books_use_crypto_assets_and_distinct_versions() -> None:
    assert CRYPTO_ASSETS == ("BTC", "ETH", "SOL", "XRP", "HYPE")
    names = [b for b, _ in SHADOW_BOOKS]
    assert names == ["v1_tail_gated_mm_crypto_shadow", "v2_tail_gated_carry_crypto_shadow"]
    assert not set(names) & {"v1_tail_gated_mm", "v2_tail_gated_carry"}
    b = CryptoMakerBook(build_strategy("v2_tail_gated_carry"), names[1])
    assert set(b._ledger) == set(CRYPTO_ASSETS)
    assert b.logic_version == "v2_tail_gated_carry" and b.version == names[1]


def test_signal_ctx_1h_z_tail() -> None:
    strat = build_strategy("v1_tail_gated_mm")
    c = signal_ctx_1h(strat, AssetSignal(asset="BTC", h1=_dist(0.002, 0.01, 0.03, 0.04)))
    assert abs(c.z_1h - 0.2) < 1e-12
    assert abs(c.tail_mass - 0.07) < 1e-12
    assert c.tail_flag == 0
    c2 = signal_ctx_1h(strat, AssetSignal(asset="BTC", h1=_dist(-0.001, 0.01, 0.07, 0.06)))
    assert c2.tail_flag == 1 and c2.z_1h < 0
    assert signal_ctx_1h(strat, None) == SignalCtx(None, None, None, None)


def test_realistic_fill_touch_and_mid_stream_markouts() -> None:
    l2 = L2Book("BTC", 999_000, bids=((100.0, 1.0), (99.9, 5.0)), asks=((100.2, 1.0), (100.3, 5.0)))
    ctx = SignalCtx(0.3, 0.05, 0, 1_798_700_000)
    b, ev = _book((LimitOrder("BUY", 99.9, 1.0),), l2, ctx)
    assert [e.status for e in ev] == ["placed"]
    qid = ev[0].quote_id
    assert b.quote_ctx[qid] == ctx

    # L2 touch: best ask reaches our bid -> touch time recorded, pre-touch mid frozen
    touch = L2Book("BTC", 1_005_000, bids=((99.9, 2.0),), asks=((99.9, 1.0),))
    b.on_l2_update(touch)
    assert b.touch_ts[qid] == 1_005_000

    # trade at our price that does not clear the queue ahead (2.0) -> no fill
    fills, _ = b.on_trade("BTC", 99.9, 1.0, 1_006_000, {"BTC": 99.95})
    assert fills == []
    # trade through -> fill
    fills, _ = b.on_trade("BTC", 99.8, 0.5, 1_007_000, {"BTC": 99.85})
    assert len(fills) == 1
    f = fills[0]
    assert f.trigger == "trade_through"
    assert b.fill_touch[f.fill_id] == 1_005_000
    assert abs(f.pre_touch_mid - 100.1) < 1e-9

    # mid stream markouts: +10s, +60s from the shared model, +5m from the crypto extension
    b.on_l2_update(L2Book("BTC", f.ts_ms + 9_000, bids=((99.0, 1.0),), asks=((99.2, 1.0),)))
    assert f.mid_10s is None
    b.on_l2_update(L2Book("BTC", f.ts_ms + 10_500, bids=((99.4, 1.0),), asks=((99.6, 1.0),)))
    assert f.mid_10s == 99.5 and f.markout_10s_ts_ms == f.ts_ms + 10_500
    b.on_l2_update(L2Book("BTC", f.ts_ms + 61_000, bids=((99.6, 1.0),), asks=((99.8, 1.0),)))
    assert abs(f.mid_60s - 99.7) < 1e-9 and f.markout_60s_ts_ms == f.ts_ms + 61_000
    assert getattr(f, "mid_300s", None) is None
    b.on_l2_update(L2Book("BTC", f.ts_ms + 300_200, bids=((100.0, 1.0),), asks=((100.2, 1.0),)))
    assert abs(f.mid_300s - 100.1) < 1e-9 and f.markout_300s_ts_ms == f.ts_ms + 300_200
    assert b.done_5m == [f]


def test_post_only_cross_rejected() -> None:
    l2 = L2Book("BTC", 999_000, bids=((100.0, 1.0),), asks=((100.2, 1.0),))
    _, ev = _book((LimitOrder("BUY", 100.5, 1.0),), l2)
    assert ev[0].status == "rejected" and ev[0].reason == "post_only_cross"


def test_equity_shadow_untouched() -> None:
    b = RealisticMakerBook(build_strategy("v3_tail_gated_mm_hourly_vol"))
    assert not hasattr(b, "done_5m")
    with tempfile.TemporaryDirectory() as tmp:
        conn = open_shadow_db(str(Path(tmp) / "e.sqlite"))
        cols = {r[1] for r in conn.execute("PRAGMA table_info(shadow_fills)")}
        conn.close()
    assert "mid_300s" not in cols and "touch_ts_ms" not in cols


def _load_exporter():
    path = Path(__file__).resolve().parents[2] / "site" / "generators" / "strategy_versions_json.py"
    spec = importlib.util.spec_from_file_location("strategy_versions_json", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_public_fills_export_has_logging_fields() -> None:
    mod = _load_exporter()
    with tempfile.TemporaryDirectory() as tmp:
        db = str(Path(tmp) / "crypto-shadow" / "crypto_shadow.sqlite")
        conn = open_crypto_db(db)
        ver = SHADOW_BOOKS[0][0]
        conn.execute(
            "INSERT INTO strategy_meta VALUES (?,?,?,?,?,?,?,?)",
            (ver, "v1", "d", "strategy/strategies/v1_tail_gated_mm.py", "u", "2026-12-31T21:00:00Z", 1, 1_000_000.0),
        )
        conn.execute(
            "INSERT INTO marks VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (1_798_700_000, ver, 1_000_000.0, 1_000_000.0, 0, 0, 0, 0, 0, 0, 0),
        )
        conn.execute(
            """INSERT INTO shadow_fills (fill_id, quote_id, ts_ms, version, asset, side, price, qty, notional, fee,
               trigger, queue_ahead, cum_vol_at_px, pre_touch_mid, mid_at_fill, edge_at_fill_bps,
               mid_10s, markout_10s_ts_ms, mid_60s, markout_60s_ts_ms, mid_300s, markout_300s_ts_ms,
               touch_ts_ms, quote_z_1h, quote_tail_mass, quote_tail_flag, quote_ts_ms)
               VALUES ('f1','q1',1000,?,'BTC','BUY',99.9,1,99.9,0.01,'trade_through',0,0,100.1,99.95,2,
                       99.5,11000,99.7,61000,100.1,301000,900,0.3,0.05,0,500)""",
            (ver,),
        )
        conn.commit()
        conn.close()
        out = Path(tmp) / "fills"
        links = mod.export_shadow_fills(db, str(out))
        assert links == {ver: f"fills/{ver}.csv"}
        rows = list(csv.DictReader(open(out / f"{ver}.csv")))
        r = rows[0]
        assert r["touch_ts_ms"] == "900" and r["pre_touch_mid"] == "100.1"
        assert (r["mid_10s"], r["markout_10s_ts_ms"]) == ("99.5", "11000")
        assert (r["mid_60s"], r["markout_60s_ts_ms"]) == ("99.7", "61000")
        assert (r["mid_300s"], r["markout_300s_ts_ms"]) == ("100.1", "301000")
        assert (r["quote_z_1h"], r["quote_tail_mass"], r["quote_tail_flag"]) == ("0.3", "0.05", "0")
        payload = mod.build_payload(str(Path(tmp) / "missing.sqlite"), extra_dbs=[db])
        assert payload["versions"][0]["source"] == "crypto_shadow"

        # equity shadow DB (no crypto columns) is not handled by the rich export
        edb = str(Path(tmp) / "equity_shadow.sqlite")
        open_shadow_db(edb).close()
        assert mod.export_shadow_fills(edb, str(out)) == {}
