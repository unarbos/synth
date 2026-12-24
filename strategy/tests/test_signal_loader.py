"""Tests for non-blocking background loading of spool rounds in the live signal feed."""
from __future__ import annotations

import json
import threading
import time

import numpy as np
import pytest

pytest.importorskip("zstandard")

from strategy.runner import SpoolSignalFeed, terminal_log_returns, terminal_prices_fast
from strategy.signal_select import PotWeightStore

HOUR = 1_766_505_600
assert HOUR % 3600 == 0


def _body(paths: list[list[float]]) -> bytes:
    return json.dumps(
        {
            "v": 1,
            "simulation_input": {"asset": "BTC"},
            "simulation_output": [HOUR, 300, *paths],
        }
    ).encode()


def _write_round(root, rt: int, asset: str, n: int = 3, seed: int = 0, points: int = 12) -> None:
    import zstandard

    d = root / str(rt) / asset
    d.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed + rt % 1000)
    cctx = zstandard.ZstdCompressor()
    for i in range(n):
        paths = [list(100.0 * np.exp(np.cumsum(rng.normal(0, 0.001, points)))) for _ in range(150)]
        stem = d / f"{i:03d}_hk{i}"
        (d / f"{i:03d}_hk{i}.meta.json").write_text(
            json.dumps({"source": "mainnet", "format_validation": "CORRECT", "uid": i, "hotkey": f"hk{i}"})
        )
        (d / f"{i:03d}_hk{i}.body.zst").write_bytes(cctx.compress(_body(paths)))


def _mk_feed(tmp_path):
    s1 = tmp_path / "1h"
    s24 = tmp_path / "24h"
    s1.mkdir()
    s24.mkdir()
    feed = SpoolSignalFeed(str(s1), str(s24), bx_latest="", em_weights_dir=str(tmp_path / "none"),
                           em_weights_csv=str(tmp_path / "none.csv"), bx_db="")
    feed.weights = PotWeightStore()
    return feed, s1, s24


def test_fast_terminal_parser_matches_json() -> None:
    rng = np.random.default_rng(0)
    paths = [list(np.round(100 * np.exp(np.cumsum(rng.normal(0, 0.01, 30))), 6)) for _ in range(120)]
    raw = _body(paths)
    arr = np.asarray(paths)
    ref = np.log(arr[:, -1] / arr[:, 0])
    assert terminal_prices_fast(raw) is not None
    assert np.array_equal(terminal_log_returns(raw), ref)
    # single-point paths and whitespace
    raw1 = b'{"simulation_output": [1, 60, [5.0], [ 6.0 ] ]}'
    assert terminal_prices_fast(raw1) == [(5.0, 5.0), (6.0, 6.0)]
    # ragged paths fall back to json (and fail exactly like the old loader)
    ragged = _body([[1.0, 2.0], [1.0, 2.0, 3.0]])
    assert terminal_prices_fast(ragged) is None
    with pytest.raises(ValueError):
        terminal_log_returns(ragged)


def test_tick_does_not_block_on_unloaded_round(tmp_path, monkeypatch) -> None:
    feed, s1, s24 = _mk_feed(tmp_path)
    # previous 24h rounds for AAPLX (slot :00) and the new HOUR round
    for rt in (HOUR - 7200, HOUR - 3600, HOUR):
        _write_round(s24, rt, "AAPLX", seed=1)
    feed._async_signals = True  # live mode, loader driven manually
    feed.loader_pass(HOUR - 1800)  # loads rounds up to HOUR-3600 (HOUR not started yet)
    assert ("24h", HOUR - 3600, "AAPLX") in feed._subs_cache
    assert ("24h", HOUR, "AAPLX") not in feed._subs_cache

    calls = []
    orig = SpoolSignalFeed._decode_submission

    def spy(self, mp):
        calls.append(mp)
        return orig(self, mp)

    monkeypatch.setattr(SpoolSignalFeed, "_decode_submission", spy)
    # decision after HOUR while the new round is not loaded: must not decode, uses previous round
    t0 = time.perf_counter()
    dist, prev, meta = feed._select("24h", "AAPLX", HOUR + 45, HOUR)
    assert time.perf_counter() - t0 < 1.0
    assert calls == []
    assert dist is not None and dist.round_ts == HOUR - 3600
    assert meta.fallback_mode.endswith("|warming_prev_round")

    # nothing loaded at all -> no signal, logged as warming
    cold = SpoolSignalFeed.__new__(SpoolSignalFeed)
    cold.__dict__.update(feed.__dict__)
    cold._subs_cache = {}
    cold._async_signals = True
    dist, _, meta = cold._select("24h", "AAPLX", HOUR + 45, HOUR)
    assert dist is None and meta.fallback_mode == "no_signal_warming"

    # once the loader publishes the new round, the decision matches the synchronous loader
    feed.loader_pass(HOUR + 10)
    dist, prev, meta = feed._select("24h", "AAPLX", HOUR + 45, HOUR)
    sync = SpoolSignalFeed.__new__(SpoolSignalFeed)
    sync.__dict__.update(feed.__dict__)
    sync._subs_cache = {}
    sync._sigma_cache = {}
    sync._async_signals = False
    s_dist, s_prev, s_meta = sync._select("24h", "AAPLX", HOUR + 45, HOUR)
    assert dist.round_ts == s_dist.round_ts == HOUR
    assert prev.round_ts == s_prev.round_ts == HOUR - 3600
    assert dist == s_dist and prev == s_prev
    assert meta == s_meta and "|" not in meta.fallback_mode


def test_each_round_file_decoded_once(tmp_path, monkeypatch) -> None:
    feed, s1, s24 = _mk_feed(tmp_path)
    for rt in (HOUR - 7200, HOUR - 3600, HOUR):
        _write_round(s24, rt, "AAPLX", n=3, seed=2)
    feed._async_signals = True
    calls = []
    orig = SpoolSignalFeed._decode_submission

    def spy(self, mp):
        calls.append(mp)
        return orig(self, mp)

    monkeypatch.setattr(SpoolSignalFeed, "_decode_submission", spy)
    for k in range(5):
        feed.loader_pass(HOUR + 60 * k)
        feed._select("24h", "AAPLX", HOUR + 60 * k + 45, HOUR)
    assert len(calls) == len(set(calls))
    assert len(calls) == 9


def test_cache_is_evicted(tmp_path) -> None:
    feed, s1, s24 = _mk_feed(tmp_path)
    hours = [HOUR + h * 3600 for h in range(6)]
    for rt in hours:
        _write_round(s24, rt, "AAPLX", n=2, seed=3)
    feed._async_signals = True
    sizes = []
    for rt in hours:
        feed.loader_pass(rt + 600)
        sizes.append(len([k for k in feed._subs_cache if k[0] == "24h" and k[2] == "AAPLX"]))
    assert max(sizes) <= 5, sizes
    kept = sorted(k[1] for k in feed._subs_cache if k[2] == "AAPLX")
    assert hours[-1] in kept and hours[0] not in kept
    # decoded files are kept only for cached rounds plus the next (future) round being pre-decoded
    assert all(k[1] in kept or k[1] > hours[-1] for k in feed._file_cache if k[2] == "AAPLX")
    assert len([k for k in feed._file_cache if k[2] == "AAPLX"]) <= 6


def test_upcoming_round_is_predecoded_but_not_published_before_its_start(tmp_path, monkeypatch) -> None:
    feed, s1, s24 = _mk_feed(tmp_path)
    for rt in (HOUR - 3600, HOUR):
        _write_round(s24, rt, "AAPLX", n=2, seed=4)
    feed._async_signals = True
    calls = []
    orig = SpoolSignalFeed._decode_submission

    def spy(self, mp):
        calls.append(mp)
        return orig(self, mp)

    monkeypatch.setattr(SpoolSignalFeed, "_decode_submission", spy)
    feed.loader_pass(HOUR - 120)  # files of the HOUR round are already on disk before HOUR
    assert any(f"/{HOUR}/AAPLX/" in mp for mp in calls)
    assert ("24h", HOUR, "AAPLX") not in feed._subs_cache  # not usable before it starts
    dist, _, _ = feed._select("24h", "AAPLX", HOUR - 60, HOUR - 3600)
    assert dist is not None and dist.round_ts == HOUR - 3600
    n_before = len(calls)
    feed.loader_pass(HOUR + 1)  # publish without decoding again
    assert len(calls) == n_before
    assert ("24h", HOUR, "AAPLX") in feed._subs_cache
    dist, _, meta = feed._select("24h", "AAPLX", HOUR + 45, HOUR)
    assert dist is not None and dist.round_ts == HOUR and "warming" not in meta.fallback_mode
