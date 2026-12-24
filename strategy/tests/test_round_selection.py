"""Tests for BX-eligible round selection, max-age expiry, pot weights and no-lookahead."""
from __future__ import annotations

import numpy as np
import pytest

from strategy.runner import SpoolSignalFeed, open_db
from strategy.signal_select import (
    MAX_AGE_S,
    PotWeightStore,
    WeightVintage,
    blend_weights,
    eligible_rounds_desc,
    is_eligible,
    pot_for,
    rounds_within_max_age,
)

HOUR = 1_766_505_600  # divisible by 3600
assert HOUR % 3600 == 0


def _feed(monkeypatch, present=None):
    feed = SpoolSignalFeed.__new__(SpoolSignalFeed)
    feed._subs_cache = {}
    feed._sigma_cache = {}
    feed._house_px = {}
    feed.spool_1h = "/nonexistent"
    feed.spool_24h = "/nonexistent"
    feed.bx_db = ""
    feed.weights = PotWeightStore()
    rng = np.random.default_rng(7)

    def subs(self, d, rt, a):
        if present is not None and rt not in present:
            return []
        return [(1, "hk1", rng.normal(0, 0.01, 300)), (2, "hk2", rng.normal(0.001, 0.012, 300))]

    monkeypatch.setattr(SpoolSignalFeed, "_round_subs", subs)
    return feed


# ------------------------------------------------------------------ eligibility
def test_24h_eligibility_matches_bx_stride_and_asset_grid() -> None:
    # AAPLX slot :00, SP500 :01, NVDAX :02, GOOGLX :03, TSLAX :04 (config ASSETS_24H order)
    assert is_eligible("24h", "AAPLX", HOUR)
    assert is_eligible("24h", "SP500", HOUR + 60)
    assert is_eligible("24h", "NVDAX", HOUR + 120)
    assert is_eligible("24h", "GOOGLX", HOUR + 180)
    assert is_eligible("24h", "TSLAX", HOUR + 240)
    for m in (5, 11, 15, 30, 45):
        assert not is_eligible("24h", "AAPLX", HOUR + m * 60)
    assert not is_eligible("24h", "SP500", HOUR)  # off its grid slot
    assert pot_for("24h", "AAPLX") == "24h_eq"
    assert pot_for("24h", "BTC") == "24h_crypto"
    assert pot_for("1h", "BTC") == "1h"


def test_1h_eligibility_is_quarter_hour_stride() -> None:
    for m in (0, 15, 30, 45):
        assert is_eligible("1h", "ETH", HOUR + m * 60)
    assert not is_eligible("1h", "ETH", HOUR + 60)
    assert not is_eligible("1h", "NVDAX", HOUR)
    assert MAX_AGE_S["1h"] == 1800
    assert MAX_AGE_S["24h"] == 4500


@pytest.mark.parametrize("minute", [0, 15, 30, 45])
def test_equity_decision_sees_latest_eligible_24h_round(monkeypatch, minute: int) -> None:
    feed = _feed(monkeypatch)
    decision = HOUR + minute * 60 + 45
    offsets = {"AAPLX": 0, "SP500": 60, "NVDAX": 120, "TSLAX": 240}
    for asset, off in offsets.items():
        # this hour's eligible round once it has started, else the previous hour's
        rt = HOUR + off if HOUR + off <= decision else HOUR - 3600 + off
        dist, _, meta = feed._select("24h", asset, decision, HOUR)
        assert dist is not None, (asset, minute)
        assert dist.round_ts == rt, (asset, minute)
        assert is_eligible("24h", asset, dist.round_ts)
        assert meta.round_age_s == decision - rt


def test_round_not_used_before_its_start(monkeypatch) -> None:
    feed = _feed(monkeypatch)
    # 30 s before the hour the :00 round is still open for submissions: use the previous hour's
    dist, _, _ = feed._select("24h", "AAPLX", HOUR - 30, HOUR - 3600)
    assert dist is not None and dist.round_ts == HOUR - 3600
    dist, _, _ = feed._select("1h", "BTC", HOUR + 15 * 60 - 10, HOUR)
    assert dist is not None and dist.round_ts == HOUR


def test_max_age_expiry_and_missing_round(monkeypatch) -> None:
    # current hour's AAPLX round missing: previous hour's round is used while <= 75 min old
    feed = _feed(monkeypatch, present={HOUR - 3600})
    dist, _, meta = feed._select("24h", "AAPLX", HOUR + 14 * 60, HOUR)
    assert dist is not None and dist.round_ts == HOUR - 3600
    dist, _, meta = feed._select("24h", "AAPLX", HOUR + 16 * 60, HOUR)
    assert dist is None and meta.fallback_mode == "no_signal_stale"
    sig = feed.fetch_signals(HOUR + 16 * 60)
    assert sig["AAPLX"].h24 is None

    # 1h: latest eligible missing -> previous quarter-hour round only while <= 30 min old
    feed = _feed(monkeypatch, present={HOUR})
    dist, _, _ = feed._select("1h", "BTC", HOUR + 29 * 60, HOUR)
    assert dist is not None and dist.round_ts == HOUR
    dist, _, meta = feed._select("1h", "BTC", HOUR + 31 * 60, HOUR)
    assert dist is None and meta.fallback_mode == "no_signal_stale"


def test_rounds_within_max_age_bounds() -> None:
    rs = rounds_within_max_age("24h", "AAPLX", HOUR + 50 * 60)
    assert rs == [HOUR]  # previous hour's round is 110 min old > 75 min
    assert eligible_rounds_desc("1h", "BTC", HOUR + 20 * 60, 2) == [HOUR + 900, HOUR]


# ------------------------------------------------------------------ weights
def _vintage(pot="24h_eq", avail=HOUR - 86400, block=HOUR - 3 * 86400):
    v = WeightVintage(pot, block, avail, avail, {"hk1": 0.6, "hk2": 0.1, "hk3": 0.1}, {1: 0.6, 2: 0.1, 3: 0.1}, 0.2)
    v._unique_uids = {1, 2, 3}
    return v


def test_pot_weights_renormalize_over_responders_plus_house() -> None:
    b = blend_weights([(1, "hk1"), (2, "hk2")], _vintage(), house_available=True)
    assert b.mode == "pot_mixture_house"
    assert sum(b.miner_weights) + b.house_weight == pytest.approx(1.0)
    assert b.miner_weights[0] == pytest.approx(0.6 / 0.9)
    assert b.house_weight == pytest.approx(0.2 / 0.9)
    assert b.coverage == pytest.approx(0.7 / 0.8)


def test_pot_weights_fallback_equal_when_responder_weight_zero() -> None:
    b = blend_weights([(9, "unknown_a"), (8, "unknown_b")], _vintage(), house_available=True)
    assert b.mode == "equal_fallback"
    assert b.miner_weights == [0.5, 0.5]
    b2 = blend_weights([(1, "hk1")], None, house_available=True)
    assert b2.mode == "equal_no_vintage"


def test_weight_vintage_only_if_available_at_decision() -> None:
    old = _vintage(avail=HOUR - 7200, block=HOUR - 3 * 86400)
    new = _vintage(avail=HOUR + 600, block=HOUR - 2 * 86400)
    store = PotWeightStore({"24h_eq": [old, new]})
    assert store.as_of("24h_eq", HOUR) is old
    assert store.as_of("24h_eq", HOUR + 600) is new
    assert store.as_of("24h_eq", HOUR - 8000) is None
    assert store.as_of("1h", HOUR) is None


def test_decision_signal_meta_table_exists(tmp_path) -> None:
    conn = open_db(str(tmp_path / "s.sqlite"))
    cols = [r[1] for r in conn.execute("PRAGMA table_info(decision_signal_meta)")]
    for c in ("ts", "asset", "horizon", "round_ts", "round_age_s", "weight_vintage", "responders",
              "responder_weight_coverage", "fallback_mode"):
        assert c in cols


def test_24h_bins_use_horizon_sigma_scale() -> None:
    # BX standardises by sigma_1h * sqrt(h/60): a 24h terminal histogram must decode ~sqrt(24) wider than 1h.
    from strategy.signal_select import bin_scale, binned_moments, bin_log_returns

    assert bin_scale("1h", 0.01) == pytest.approx(0.01)
    assert bin_scale("24h", 0.01) == pytest.approx(0.01 * np.sqrt(24.0))
    rng = np.random.default_rng(1)
    lr = rng.normal(0, 0.01 * np.sqrt(24.0), 20000)
    h24 = bin_log_returns(lr, 0.01, "24h")
    _, var24, _ = binned_moments(h24, 0.01, "24h")
    assert np.sqrt(var24) == pytest.approx(float(np.expm1(lr).std()), rel=0.1)
