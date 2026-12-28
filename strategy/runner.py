#!/usr/bin/env python3
"""Live 1-minute forward paper runner for all registered SN50 strategy versions.

PAPER ONLY. No wallet keys, no signing, no order endpoints: uses only the public,
keyless Hyperliquid /info endpoint and read-only validator spool/BX files.
Writes exclusively to its own SQLite database (default /var/lib/sn50-strategy/strategy.sqlite),
completely separate from the legacy /var/lib/sn50-paper/paper.sqlite DB.

Usage:
  python3 -m strategy.runner [--db PATH] [--once]
"""
from __future__ import annotations

import argparse
import copy
import dataclasses
import glob
import json
import math
import os
import sqlite3
import threading
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np

from .registry import build_all_strategies, github_source_url
from .signal_select import (
    DEFAULT_EM_WEIGHTS_CSV,
    DEFAULT_EM_WEIGHTS_DIR,
    MAX_AGE_S,
    STRIDE_S,
    META_COLUMNS,
    PotWeightStore,
    SignalMeta,
    blend_weights,
    distribution_from_components,
    eligible_rounds_desc,
    pot_for,
    rounds_within_max_age,
)
from .simulator import Fill, FundingEvent, Mark, Simulator, decode_memo, encode_memo
from .types import (
    ASSET_UNIVERSE,
    ASSETS_1H,
    ASSETS_24H,
    HL_SYMBOLS,
    QUANTILE_KEYS,
    QUANTILE_PROBS,
    AssetSignal,
    Candle,
    EnsembleDistribution,
    MarketState,
    RiskConfig,
)

HL_INFO_URL = "https://api.hyperliquid.xyz/info"
DEFAULT_SPOOL_1H = os.environ.get("SN50_SPOOL_1H", "/srv/sn50/spool/1h")
DEFAULT_SPOOL_24H = os.environ.get("SN50_SPOOL_24H", "/srv/sn50/spool/24h")
DEFAULT_BX_LATEST = os.environ.get("SN50_BX_LATEST", "/srv/sn50/bx/data/latest.json")  # legacy, unused for weights
DEFAULT_BX_DB = os.environ.get("SN50_BX_DB", "/srv/sn50/bx/data/bx.sqlite")
DEFAULT_DB = os.environ.get("SN50_STRATEGY_DB", "/var/lib/sn50-strategy/strategy.sqlite")
RV_MIN = 360  # 6h of 1m log returns for house sigma
L2_MAX_LEVELS = 20
SIGNAL_LOADER_POLL_S = 2.0  # background spool loader poll interval

SCHEMA = """
CREATE TABLE IF NOT EXISTS strategy_meta (
    version TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    description TEXT NOT NULL,
    source_path TEXT NOT NULL,
    github_url TEXT NOT NULL,
    live_since_utc TEXT NOT NULL,
    started_ts INTEGER NOT NULL,
    start_equity REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS book_state (
    version TEXT PRIMARY KEY,
    cash REAL NOT NULL,
    fees REAL NOT NULL,
    funding REAL NOT NULL,
    turnover REAL NOT NULL,
    n_trades INTEGER NOT NULL,
    n_maker_fills INTEGER NOT NULL,
    n_taker_fills INTEGER NOT NULL,
    last_ts INTEGER,
    last_funding_hour INTEGER
);
CREATE TABLE IF NOT EXISTS holdings (
    version TEXT NOT NULL,
    asset TEXT NOT NULL,
    qty REAL NOT NULL,
    avg_entry REAL NOT NULL,
    realized_price_pnl REAL NOT NULL,
    fees REAL NOT NULL,
    funding REAL NOT NULL,
    PRIMARY KEY (version, asset)
);
CREATE TABLE IF NOT EXISTS open_orders (
    version TEXT NOT NULL,
    asset TEXT NOT NULL,
    side TEXT NOT NULL,
    price REAL NOT NULL,
    size REAL NOT NULL,
    placed_ts INTEGER NOT NULL,
    activated_ts INTEGER,   -- real unfloored activation time (added by migration)
    cancelled_ts INTEGER    -- real unfloored cancellation time (NULL while resting)
);
CREATE TABLE IF NOT EXISTS cancelled_orders (
    version TEXT NOT NULL,
    asset TEXT NOT NULL,
    side TEXT NOT NULL,
    price REAL NOT NULL,
    size REAL NOT NULL,
    placed_ts INTEGER NOT NULL,
    activated_ts INTEGER,
    cancelled_ts INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS bar_progress (
    version TEXT NOT NULL,
    asset TEXT NOT NULL,
    last_processed_bar_ts INTEGER NOT NULL,
    PRIMARY KEY (version, asset)
);
CREATE TABLE IF NOT EXISTS prev_funding_rates (
    version TEXT NOT NULL,
    asset TEXT NOT NULL,
    rate REAL NOT NULL,
    PRIMARY KEY (version, asset)
);
CREATE TABLE IF NOT EXISTS l2_snapshots (
    ts INTEGER NOT NULL,
    asset TEXT NOT NULL,
    bids_json TEXT NOT NULL,
    asks_json TEXT NOT NULL,
    PRIMARY KEY (ts, asset)
);
CREATE TABLE IF NOT EXISTS marks (
    ts INTEGER NOT NULL,
    version TEXT NOT NULL,
    equity REAL NOT NULL,
    cash REAL NOT NULL,
    gross_exposure REAL NOT NULL,
    net_exposure REAL NOT NULL,
    gross_pnl REAL NOT NULL,
    fees REAL NOT NULL,
    funding REAL NOT NULL,
    turnover REAL NOT NULL,
    n_trades INTEGER NOT NULL,
    PRIMARY KEY (ts, version)
);
CREATE TABLE IF NOT EXISTS fills (
    ts INTEGER NOT NULL,
    version TEXT NOT NULL,
    asset TEXT NOT NULL,
    side TEXT NOT NULL,
    liquidity TEXT NOT NULL,
    qty REAL NOT NULL,
    price REAL NOT NULL,
    mid REAL NOT NULL,
    notional REAL NOT NULL,
    fee REAL NOT NULL,
    slip_bps REAL NOT NULL,
    reason TEXT
);
CREATE TABLE IF NOT EXISTS funding_events (
    ts INTEGER NOT NULL,
    version TEXT NOT NULL,
    asset TEXT NOT NULL,
    rate REAL NOT NULL,
    qty REAL NOT NULL,
    oracle_px REAL NOT NULL,
    payment REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS decision_signal_meta (
    ts INTEGER NOT NULL,
    asset TEXT NOT NULL,
    horizon TEXT NOT NULL,
    pot TEXT,
    round_ts INTEGER,
    round_age_s INTEGER,
    prev_round_ts INTEGER,
    weight_vintage TEXT,
    responders INTEGER,
    responder_weight_coverage REAL,
    house_weight REAL,
    fallback_mode TEXT,
    PRIMARY KEY (ts, asset, horizon)
);
CREATE TABLE IF NOT EXISTS strategy_memo (
    version TEXT PRIMARY KEY,
    memo_json TEXT NOT NULL,
    updated_ts INTEGER
);
CREATE TABLE IF NOT EXISTS decision_errors (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts INTEGER NOT NULL,
    version TEXT NOT NULL,
    phase TEXT NOT NULL,
    error_type TEXT NOT NULL,
    error TEXT NOT NULL,
    traceback TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS decision_errors_version_ts ON decision_errors (version, ts);
CREATE TABLE IF NOT EXISTS decision_funding_quotes (
    ts INTEGER NOT NULL,
    asset TEXT NOT NULL,
    predicted_funding REAL NOT NULL,
    PRIMARY KEY (ts, asset)
);
"""


def log(*args: Any) -> None:
    print(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), *args, flush=True)


class HyperliquidPublicFeed:
    """Read-only public Hyperliquid /info client covering main and HIP-3 dexes."""

    def __init__(self, timeout: float = 10.0) -> None:
        import requests

        self._session = requests.Session()
        self._timeout = timeout
        # Carry forward last valid top-20 L2 book per asset on transient fetch gaps
        self._last_books: dict[
            str,
            tuple[tuple[tuple[float, float], ...], tuple[tuple[float, float], ...]],
        ] = {}

    def post_info(self, payload: dict[str, Any]) -> Any:
        for attempt in range(3):
            try:
                resp = self._session.post(HL_INFO_URL, json=payload, timeout=self._timeout)
                resp.raise_for_status()
                return resp.json()
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(0.5 * (attempt + 1))

    def fetch_meta_and_ctxs(self) -> dict[str, dict[str, Any]]:
        """Return coin -> assetCtx across all dexes referenced in HL_SYMBOLS."""
        dexes = sorted({dex for dex, _ in HL_SYMBOLS.values()})
        by_coin: dict[str, dict[str, Any]] = {}
        for dex in dexes:
            body: dict[str, Any] = {"type": "metaAndAssetCtxs"}
            if dex:
                body["dex"] = dex
            meta, ctxs = self.post_info(body)
            for u, c in zip(meta.get("universe", []), ctxs):
                by_coin[u["name"]] = c
        return by_coin

    def fetch_l2_book(
        self, coin: str, max_levels: int = L2_MAX_LEVELS
    ) -> tuple[tuple[tuple[float, float], ...], tuple[tuple[float, float], ...]] | None:
        """Fetch top-N L2 bids (desc) and asks (asc) from Hyperliquid /info l2Book."""
        book = self.post_info({"type": "l2Book", "coin": coin})
        levels = book.get("levels") if isinstance(book, dict) else None
        if not levels or not levels[0] or not levels[1]:
            return None
        bids = tuple(
            (float(lvl["px"]), float(lvl["sz"]))
            for lvl in levels[0][:max_levels]
            if float(lvl.get("px", 0.0)) > 0 and float(lvl.get("sz", 0.0)) > 0
        )
        asks = tuple(
            (float(lvl["px"]), float(lvl["sz"]))
            for lvl in levels[1][:max_levels]
            if float(lvl.get("px", 0.0)) > 0 and float(lvl.get("sz", 0.0)) > 0
        )
        if not bids or not asks:
            return None
        return bids, asks

    def fetch_recent_candles(self, coin: str, start_ts: int, end_ts: int) -> tuple[Candle, ...]:
        rows = self.post_info({
            "type": "candleSnapshot",
            "req": {
                "coin": coin,
                "interval": "1m",
                "startTime": int(start_ts * 1000),
                "endTime": int(end_ts * 1000),
            },
        })
        if not isinstance(rows, list):
            return ()
        candles: list[Candle] = []
        for r in rows:
            candles.append(
                Candle(
                    ts=int(r["t"]) // 1000,
                    open=float(r["o"]),
                    high=float(r["h"]),
                    low=float(r["l"]),
                    close=float(r["c"]),
                    volume=float(r.get("v", 0.0)),
                )
            )
        candles.sort(key=lambda c: c.ts)
        return tuple(candles)

    def fetch_markets(
        self, now_ts: int, lookback_minutes: int = 30
    ) -> tuple[dict[str, MarketState], dict[str, list[Candle]]]:
        """Fetch live MarketState (with top-20 L2 book) and latest completed 1m Candle."""
        ctxs = self.fetch_meta_and_ctxs()
        next_funding_ts = ((now_ts // 3600) + 1) * 3600
        markets: dict[str, MarketState] = {}
        finished_bars: dict[str, list[Candle]] = {}

        for asset in ASSET_UNIVERSE:
            _, coin = HL_SYMBOLS[asset]
            ctx = ctxs.get(coin)
            if ctx is None:
                markets[asset] = MarketState(
                    asset=asset,
                    hl_symbol=coin,
                    tradable=False,
                    bid=0.0,
                    ask=0.0,
                    mid=0.0,
                    oracle_px=0.0,
                    spread_bps=0.0,
                    funding_rate=0.0,
                    next_funding_ts=next_funding_ts,
                    open_interest=0.0,
                    recent_bars=(),
                    bids=(),
                    asks=(),
                )
                continue

            try:
                book = self.fetch_l2_book(coin)
                bars = self.fetch_recent_candles(coin, now_ts - lookback_minutes * 60, now_ts)
            except Exception as exc:
                log(f"WARN market fetch failed for {asset} ({coin}): {exc}")
                book = None
                bars = ()

            if book is not None:
                self._last_books[asset] = book
            else:
                book = self._last_books.get(asset)

            oracle_px = float(ctx.get("oraclePx") or ctx.get("markPx") or 0.0)
            funding_rate = float(ctx.get("funding") or 0.0)
            open_interest = float(ctx.get("openInterest") or 0.0)

            if book is not None:
                bids, asks = book
                bid = bids[0][0]
                ask = asks[0][0]
                mid = 0.5 * (bid + ask)
                spread_bps = ((ask - bid) / mid * 1e4) if mid > 0 else 0.0
                tradable = True
            else:
                bids = ()
                asks = ()
                bid = ask = mid = oracle_px
                spread_bps = 0.0
                tradable = False

            markets[asset] = MarketState(
                asset=asset,
                hl_symbol=coin,
                tradable=tradable,
                bid=bid,
                ask=ask,
                mid=mid,
                oracle_px=oracle_px,
                spread_bps=spread_bps,
                funding_rate=funding_rate,
                next_funding_ts=next_funding_ts,
                open_interest=open_interest,
                recent_bars=bars,
                bids=bids,
                asks=asks,
            )
            # Every completed 1m bar (strictly before current tick minute), chronological.
            # The caller feeds those newer than the last processed bar, in order.
            cur_min_ts = (now_ts // 60) * 60
            finished = sorted((b for b in bars if b.ts < cur_min_ts), key=lambda b: b.ts)
            if finished:
                finished_bars[asset] = finished

        return markets, finished_bars


def house_sigma(px: dict[int, float], t_min: int) -> float | None:
    """House 1h realized sigma, identical to the paper trader / backtest signals.house_vol.

    px: {minute_index: close}. Uses 1-minute log returns over the prior RV_MIN minutes.
    """
    ms = [m for m in range(t_min - RV_MIN, t_min + 1) if px.get(m)]
    r2, span = 0.0, 0
    for m0, m1 in zip(ms[:-1], ms[1:]):
        if m1 - m0 <= 15:
            r2 += math.log(px[m1] / px[m0]) ** 2
            span += m1 - m0
    if span < RV_MIN // 2 or r2 <= 0:
        return None
    return math.sqrt(r2 * 60 / span)


def _weighted_quantiles(values: np.ndarray, weights: np.ndarray, probs: tuple[float, ...]) -> dict[str, float]:
    order = np.argsort(values)
    v = values[order]
    w = weights[order]
    cdf = np.cumsum(w)
    if cdf[-1] <= 0:
        return {k: 0.0 for k in QUANTILE_KEYS}
    cdf = cdf / cdf[-1]
    qs = np.interp(probs, cdf, v)
    return {k: float(q) for k, q in zip(QUANTILE_KEYS, qs)}


def aggregate_ensemble(
    horizon: str,
    round_ts: int,
    subs: list[tuple[int, str, np.ndarray]],
    credit: dict[int, float],
    house_vol: float | None = None,
) -> EnsembleDistribution | None:
    """Build an aggregated EnsembleDistribution from miner log-return arrays.

    Strips all per-miner identities and raw paths; emits only mixture moments,
    quantiles, and tail probabilities.
    """
    if not subs:
        return None

    w = np.array([credit.get(uid, 0.0) for uid, _, _ in subs], dtype=np.float64)
    mode = "credit"
    if w.sum() <= 0:
        w = np.ones(len(subs), dtype=np.float64)
        mode = "equal"
    w = w / w.sum()

    mus = np.empty(len(subs), dtype=np.float64)
    pups = np.empty(len(subs), dtype=np.float64)
    vars_ = np.empty(len(subs), dtype=np.float64)
    all_sr: list[np.ndarray] = []
    all_w: list[np.ndarray] = []

    for i, (_, _, log_r) in enumerate(subs):
        sr = np.expm1(log_r)
        mus[i] = float(sr.mean())
        pups[i] = float((log_r > 0).mean())
        vars_[i] = float(sr.var())
        all_sr.append(sr)
        all_w.append(np.full(len(sr), w[i] / len(sr), dtype=np.float64))

    mu = float((w * mus).sum())
    var = float((w * (vars_ + mus ** 2)).sum() - mu ** 2)
    vol = math.sqrt(max(var, 1e-12))
    p_up = float((w * pups).sum())

    flat_sr = np.concatenate(all_sr)
    flat_w = np.concatenate(all_w)
    centered = flat_sr - mu
    m3 = float((flat_w * (centered ** 3)).sum())
    skew = float(m3 / (vol ** 3)) if vol > 1e-12 else 0.0
    # Tail mass around the mixture MEAN (centered), matching the documented definition
    left_tail = float(flat_w[centered < -2.0 * vol].sum())
    right_tail = float(flat_w[centered > 2.0 * vol].sum())
    quantiles = _weighted_quantiles(flat_sr, flat_w, QUANTILE_PROBS)
    house_p_up = (0.5 * math.erfc((house_vol / 2.0) / math.sqrt(2.0))) if (house_vol and house_vol > 0) else None

    return EnsembleDistribution(
        horizon=horizon,  # type: ignore[arg-type]
        round_ts=round_ts,
        n_miners=len(subs),
        weight_mode=mode,
        mean_ret=mu,
        vol=vol,
        p_up=p_up,
        skew=skew,
        quantiles=quantiles,
        left_tail_prob=left_tail,
        right_tail_prob=right_tail,
        dispersion=float(mus.std()),
        house_vol=house_vol,
        house_p_up=house_p_up,
    )


_WS = b" \t\r\n"
_SIM_OUT_KEY = b'"simulation_output"'
_NUM_CHARS = frozenset(b"-+0123456789.eE")


def terminal_prices_fast(raw: bytes) -> list[tuple[float, float]] | None:
    """(first, last) price of every path in simulation_output[2:], parsed from the raw JSON bytes.

    Only the terminal log return log(last / first) of each path is needed, so this skips
    building the full Python object tree (json.loads of a 24h body is ~3 MB of floats and
    dominates round loading). Returns None whenever the layout is not exactly
    [start, increment, [numbers...], ...] with equal-length paths, so the caller can fall
    back to json.loads and keep the original acceptance rules.
    """
    k = raw.find(_SIM_OUT_KEY)
    if k < 0 or raw.find(_SIM_OUT_KEY, k + 1) >= 0:
        return None
    i = k + len(_SIM_OUT_KEY)
    n = len(raw)
    while i < n and raw[i] in _WS:
        i += 1
    if i >= n or raw[i] != 0x3A:  # ':'
        return None
    i += 1
    while i < n and raw[i] in _WS:
        i += 1
    if i >= n or raw[i] != 0x5B:  # '['
        return None
    i += 1
    # skip the two scalar header elements (start timestamp, increment)
    for _ in range(2):
        c = raw.find(b",", i)
        if c < 0:
            return None
        if b"[" in raw[i:c] or b"]" in raw[i:c]:
            return None
        i = c + 1
    out: list[tuple[float, float]] = []
    n_points = -1
    pos = i
    try:
        while True:
            while pos < n and raw[pos] in b" \t\r\n,":
                pos += 1
            if pos >= n:
                return None
            ch = raw[pos]
            if ch == 0x5D:  # closing bracket of simulation_output
                rest = raw[pos + 1:].strip()
                return out if rest in (b"}", b"") or rest.startswith(b",") else None
            if ch != 0x5B:
                return None
            close = raw.find(b"]", pos)
            if close < 0:
                return None
            parts = raw[pos + 1:close].split(b",")
            if b"[" in raw[pos + 1:close]:
                return None
            cnt = len(parts)
            if n_points < 0:
                n_points = cnt
            elif cnt != n_points:
                return None
            first = parts[0].strip()
            last = parts[-1].strip()
            if not first or not last or not _NUM_CHARS.issuperset(first) or not _NUM_CHARS.issuperset(last):
                return None
            out.append((float(first), float(last)))
            pos = close + 1
    except ValueError:
        return None


def terminal_log_returns(raw: bytes) -> np.ndarray:
    """Per-path terminal log returns of a submission body (fast scan, json.loads fallback)."""
    fl = terminal_prices_fast(raw)
    if fl is not None:
        if not fl:
            return np.empty(0)
        arr = np.asarray(fl, dtype=np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.log(arr[:, 1] / arr[:, 0])
    body = json.loads(raw)
    paths = np.asarray(body["simulation_output"][2:], dtype=np.float64)
    if paths.ndim != 2 or paths.shape[0] < 1:
        return np.empty(0)
    return np.log(paths[:, -1] / paths[:, 0])


class SpoolSignalFeed:
    """Read-only loader for SN50 1h and 24h ensemble distributions from validator spool."""

    def __init__(
        self,
        spool_1h: str = DEFAULT_SPOOL_1H,
        spool_24h: str = DEFAULT_SPOOL_24H,
        bx_latest: str = DEFAULT_BX_LATEST,
        em_weights_dir: str = DEFAULT_EM_WEIGHTS_DIR,
        em_weights_csv: str = DEFAULT_EM_WEIGHTS_CSV,
        bx_db: str = DEFAULT_BX_DB,
    ) -> None:
        self.spool_1h = spool_1h
        self.spool_24h = spool_24h
        self.bx_latest = bx_latest
        import zstandard

        self._dctx = zstandard.ZstdDecompressor()
        # Track (current distinct round, previous distinct round) per asset/horizon so the
        # previous round is held until a NEWER distinct round arrives (vol_jump gate).
        self._cur_h1: dict[str, EnsembleDistribution] = {}
        self._cur_h24: dict[str, EnsembleDistribution] = {}
        self._prev_h1: dict[str, EnsembleDistribution] = {}
        self._prev_h24: dict[str, EnsembleDistribution] = {}
        # House realized-vol price history: asset -> {minute_index: close}
        self._house_px: dict[str, dict[int, float]] = {}
        self._house_px_minute: int | None = None
        # Per-round cache: (horizon, round_ts, asset, vintage label) -> (subs, sigma_round)
        self._subs_cache: dict[tuple[str, int, str], list[tuple[int, str, np.ndarray]]] = {}
        self.weights = PotWeightStore.from_sources(em_weights_dir, em_weights_csv)
        self.bx_db = bx_db
        self.last_meta: list[SignalMeta] = []
        self._sigma_cache: dict[tuple[str, int, str], float | None] = {}
        # Background loading (live runner only): the tick never decodes spool files.
        self._async_signals = False
        self._subs_lock = threading.Lock()
        self._loader_thread: threading.Thread | None = None
        self._file_cache: dict[tuple[str, int, str], dict[str, Any]] = {}
        self._published_files: dict[tuple[str, int, str], set[str]] = {}
        self._subs_used: dict[tuple[str, int, str], int] = {}
        self._unloaded_seen: set[tuple[str, int, str]] = set()
        self._last_decision_ts = 0

    def _decode_submission(self, mp: str) -> tuple[int, str, np.ndarray] | None:
        """One spool submission -> (uid, hotkey, finite terminal log returns), or None if invalid."""
        with open(mp) as f:
            meta = json.load(f)
        if (
            meta.get("source") != "mainnet"
            or meta.get("format_validation") != "CORRECT"
            or int(meta.get("uid", 999)) >= 256
        ):
            return None
        body_path = mp[:-10] + ".body.zst"
        with open(body_path, "rb") as bf:
            raw = self._dctx.decompress(bf.read(), max_output_size=64 << 20)
        log_r = terminal_log_returns(raw)
        if len(log_r) < 100:
            return None
        log_r = log_r[np.isfinite(log_r)]
        if len(log_r) >= 100:
            return (int(meta["uid"]), str(meta["hotkey"]), log_r)
        return None

    def _round_files(self, spool_dir: str, round_ts: int, asset: str) -> dict[str, tuple[int, int]]:
        """Submission meta files of (round, asset) -> (size, mtime_ns), to detect new/rewritten files."""
        out: dict[str, tuple[int, int]] = {}
        for mp in glob.glob(f"{spool_dir}/{round_ts}/{asset}/*.meta.json"):
            try:
                st = os.stat(mp)
            except OSError:
                continue
            out[mp] = (st.st_size, st.st_mtime_ns)
        return out

    def _assemble(self, files: dict[str, tuple[int, int]], decoded: dict[str, Any]) -> list[tuple[int, str, np.ndarray]]:
        # glob order and first-hotkey-wins dedupe, exactly as the original single-pass loader
        out = [decoded[mp][1] for mp in files if mp in decoded and decoded[mp][1] is not None]
        seen: set[str] = set()
        uniq: list[tuple[int, str, np.ndarray]] = []
        for row in out:
            if row[1] not in seen:
                seen.add(row[1])
                uniq.append(row)
        return uniq

    def _round_subs(self, spool_dir: str, round_ts: int, asset: str) -> list[tuple[int, str, np.ndarray]]:
        files = self._round_files(spool_dir, round_ts, asset)
        decoded: dict[str, Any] = {}
        for mp in files:
            try:
                decoded[mp] = (files[mp], self._decode_submission(mp))
            except Exception:
                continue
        return self._assemble(files, decoded)

    def _subs_cached(self, horizon: str, spool_dir: str, rt: int, asset: str) -> list[tuple[int, str, np.ndarray]]:
        key = (horizon, rt, asset)
        if getattr(self, "_async_signals", False):
            # Live decision path: never decode here. Only rounds fully loaded by the
            # background loader are visible; anything else counts as "not loaded yet".
            with self._subs_lock:
                if key in self._subs_cache:
                    self._subs_used[key] = self._last_decision_ts
                    return self._subs_cache[key]
            self._unloaded_seen.add(key)
            return []
        if key not in self._subs_cache:
            self._subs_cache[key] = self._round_subs(spool_dir, rt, asset)
            if len(self._subs_cache) > 4096:
                self._subs_cache.clear()
        return self._subs_cache[key]

    # ------------------------------------------------------------ background loading
    def start_background_loader(self) -> None:
        """Switch the decision path to non-blocking lookups and start the loader thread."""
        if self._loader_thread is not None:
            return
        self._async_signals = True
        self._loader_thread = threading.Thread(target=self._loader_loop, name="sn50-signal-loader", daemon=True)
        self._loader_thread.start()

    def _loader_loop(self) -> None:
        while True:
            try:
                t0 = time.perf_counter()
                n = self.loader_pass(time.time())
                if n:
                    log(f"signal loader: loaded {n} round/asset entries in {time.perf_counter() - t0:.1f}s")
            except Exception:
                log("WARN signal loader pass failed:\n" + traceback.format_exc())
            time.sleep(SIGNAL_LOADER_POLL_S)

    def _loader_targets(self, now: float) -> list[tuple[str, str, int, str]]:
        """(horizon, spool_dir, round_ts, asset) the next decisions can need, newest first.

        Includes eligible rounds already complete (<= now) within the max age, the previous
        distinct eligible rounds (vol_jump gate, any age), and the next eligible round of each
        asset, whose files are written before its start and can be decoded ahead of time.
        """
        now_i = int(now)
        out: list[tuple[str, str, int, str]] = []
        held_back: dict[str, list[tuple[str, str, int, str]]] = {}
        for horizon, spool_dir, assets in (
            ("1h", self.spool_1h, ASSETS_1H),
            ("24h", self.spool_24h, ASSETS_24H),
        ):
            for asset in assets:
                rts: list[int] = []
                for rt in rounds_within_max_age(horizon, asset, now_i):
                    rts.append(rt)
                anchor = rts[-1] if rts else now_i
                older = [rt for rt in eligible_rounds_desc(horizon, asset, anchor - 60, 3) if rt not in rts]
                if older:
                    # the immediately previous eligible round is the usual vol_jump reference
                    rts.append(older[0])
                    held_back.setdefault(horizon, []).extend((horizon, spool_dir, rt, asset) for rt in older[1:])
                future = [rt for rt in eligible_rounds_desc(horizon, asset, now_i + STRIDE_S[horizon] + 600, 8)
                          if rt > now_i]
                if future and min(future) not in rts:
                    rts.append(min(future))
                for rt in rts:
                    out.append((horizon, spool_dir, rt, asset))
            # older fallback rounds last: only needed when newer eligible rounds are missing
            out.extend(held_back.get(horizon, []))
        return out

    def loader_pass(self, now: float) -> int:
        """Decode new submission files of needed rounds; publish complete rounds to the tick cache.

        A round is published once it has started (now >= round_ts: submissions closed and all
        files written before round_ts), so the published set is exactly what a synchronous
        load at decision time would read. Files decoded before the round start are reused.
        Returns the number of newly published entries.
        """
        published = 0
        targets = self._loader_targets(now)
        keep = {(h, rt, a) for h, _, rt, a in targets}
        for horizon, spool_dir, rt, asset in targets:
            key = (horizon, rt, asset)
            files = self._round_files(spool_dir, rt, asset)
            state = self._file_cache.setdefault(key, {})
            changed = False
            for mp, sig in files.items():
                prev = state.get(mp)
                if prev is not None and prev[0] == sig:
                    continue
                try:
                    state[mp] = (sig, self._decode_submission(mp))
                except Exception:
                    state.pop(mp, None)  # unreadable right now: retry next pass
                    continue
                changed = True
            for mp in [m for m in state if m not in files]:
                del state[mp]
                changed = True
            if now >= rt:
                with self._subs_lock:
                    if key not in self._subs_cache or changed or self._published_files.get(key) != set(files):
                        self._subs_cache[key] = self._assemble(files, state)
                        self._published_files[key] = set(files)
                        if key not in self._subs_used:
                            published += 1
                        self._subs_used[key] = int(now)
        # Evict rounds no longer needed (bounded memory), keeping anything a recent decision used.
        with self._subs_lock:
            for key in [k for k in self._subs_cache if k not in keep]:
                del self._subs_cache[key]
                self._published_files.pop(key, None)
                self._subs_used.pop(key, None)
        for key in [k for k in self._file_cache if k not in keep]:
            del self._file_cache[key]
        return published

    def _round_sigma(self, horizon: str, asset: str, rt: int) -> float | None:
        """sigma_1h of the round: BX rmeta (the sigma the BX binned counts use) when readable,
        else the runner's own house_sigma at the round start."""
        key = (horizon, rt, asset)
        if key in self._sigma_cache:
            return self._sigma_cache[key]
        sig: float | None = None
        if self.bx_db and os.path.exists(self.bx_db):
            try:
                conn = sqlite3.connect(f"file:{self.bx_db}?mode=ro", uri=True, timeout=10)
                try:
                    row = conn.execute(
                        "SELECT sigma FROM rmeta WHERE comp=? AND asset=? AND T=?",
                        (horizon, asset, int(rt)),
                    ).fetchone()
                finally:
                    conn.close()
                if row and row[0] and float(row[0]) > 0:
                    sig = float(row[0])
            except Exception:
                sig = None
        if sig is None:
            sig = house_sigma(self._house_px.get(asset, {}), rt // 60)
        if sig is None:
            # Last resort: RMS of the responders' terminal log returns (1h horizon), or /sqrt(24)
            # for the 24h terminal horizon, so the BX binning still has a scale.
            subs = self._subs_cached(horizon, self.spool_1h if horizon == "1h" else self.spool_24h, rt, asset)
            if subs:
                allr = np.concatenate([lr for _, _, lr in subs])
                rms = float(np.sqrt(np.mean(allr ** 2))) if len(allr) else 0.0
                if rms > 0:
                    sig = rms if horizon == "1h" else rms / math.sqrt(24.0)
        if sig is not None:
            self._sigma_cache[key] = sig
            if len(self._sigma_cache) > 4096:
                self._sigma_cache.clear()
        return sig

    def _build_round(
        self,
        horizon: str,
        asset: str,
        rt: int,
        decision_ts: int,
        house_anchor_ts: int,
    ) -> tuple[EnsembleDistribution | None, SignalMeta]:
        spool_dir = self.spool_1h if horizon == "1h" else self.spool_24h
        subs = self._subs_cached(horizon, spool_dir, rt, asset)
        pot = pot_for(horizon, asset)
        vintage = self.weights.as_of(pot, decision_ts) if pot else None
        sigma = self._round_sigma(horizon, asset, rt)
        h_vol = house_sigma(self._house_px.get(asset, {}), house_anchor_ts // 60)
        blend = blend_weights([(u, h) for u, h, _ in subs], vintage, house_available=sigma is not None)
        comps = [(lr, w) for (_, _, lr), w in zip(subs, blend.miner_weights) if w > 0]
        if not comps:  # all responding miners got zero weight but sum > 0 cannot happen; guard
            comps = [(lr, 1.0 / len(subs)) for _, _, lr in subs]
        house = None
        if blend.house_weight > 0 and sigma is not None:
            from .signal_select import house_bin_probs_sigma

            house = (house_bin_probs_sigma(horizon, sigma), blend.house_weight)
        dist = distribution_from_components(
            horizon, rt, comps, house, sigma, h_vol, blend.mode, n_miners=len(subs)
        )
        meta = SignalMeta(
            ts=decision_ts,
            asset=asset,
            horizon=horizon,
            round_ts=rt,
            round_age_s=int(decision_ts - rt),
            weight_vintage=vintage.label if vintage else "none",
            responders=len(subs),
            responder_weight_coverage=blend.coverage,
            fallback_mode=blend.mode,
            pot=pot,
            house_weight=(vintage.house_weight if vintage else None),
        )
        return dist, meta

    def _select(
        self,
        horizon: str,
        asset: str,
        decision_ts: int,
        house_anchor_ts: int,
    ) -> tuple[EnsembleDistribution | None, EnsembleDistribution | None, SignalMeta]:
        """Latest complete BX-eligible round within max age (+ previous distinct eligible round)."""
        spool_dir = self.spool_1h if horizon == "1h" else self.spool_24h
        pot = pot_for(horizon, asset)
        cands = rounds_within_max_age(horizon, asset, decision_ts)
        chosen: int | None = None
        warming = False  # a newer candidate round exists but the background loader has not finished it
        for rt in cands:
            if getattr(self, "_async_signals", False) and (horizon, rt, asset) not in self._subs_cache:
                warming = True
                continue
            if self._subs_cached(horizon, spool_dir, rt, asset):
                chosen = rt
                break
        if chosen is None:
            vintage = self.weights.as_of(pot, decision_ts) if pot else None
            latest_any = eligible_rounds_desc(horizon, asset, decision_ts, 1)
            mode = "no_signal_stale" if latest_any else "no_signal"
            if warming:
                mode = "no_signal_warming"
            meta = SignalMeta(
                ts=decision_ts, asset=asset, horizon=horizon, round_ts=None,
                round_age_s=(int(decision_ts - latest_any[0]) if latest_any else None),
                weight_vintage=vintage.label if vintage else "none", responders=0,
                responder_weight_coverage=None, fallback_mode=mode, pot=pot,
                house_weight=(vintage.house_weight if vintage else None),
            )
            return None, None, meta
        dist, meta = self._build_round(horizon, asset, chosen, decision_ts, house_anchor_ts)
        if warming:
            # Serving the last fully loaded round until the newer one is loaded (parity gap is
            # recorded here; with the loader running ahead this does not happen in steady state).
            meta.fallback_mode = f"{meta.fallback_mode}|warming_prev_round"
        # previous distinct eligible round with submissions (for the vol_jump gate), any age
        prev: EnsembleDistribution | None = None
        for rt in eligible_rounds_desc(horizon, asset, chosen - 60, 3):
            if getattr(self, "_async_signals", False) and (horizon, rt, asset) not in self._subs_cache:
                continue
            if self._subs_cached(horizon, spool_dir, rt, asset):
                prev, _ = self._build_round(horizon, asset, rt, decision_ts, house_anchor_ts)
                meta.prev_round_ts = rt
                break
        if dist is None:
            meta.fallback_mode = "no_signal_build_failed"
        return dist, prev, meta

    def refresh_house_prices(self, market_feed: Any, now_ts: int) -> None:
        """Refresh 1m close history (about 6.5h) per asset once per minute for house_sigma."""
        cur_min = now_ts // 60
        if self._house_px_minute == cur_min:
            return
        for asset in ASSET_UNIVERSE:
            _, coin = HL_SYMBOLS[asset]
            try:
                bars = market_feed.fetch_recent_candles(
                    coin, now_ts - (RV_MIN + 30) * 60, now_ts + 60
                )
            except Exception as exc:
                log(f"WARN house price fetch failed for {asset} ({coin}): {exc}")
                continue
            px = self._house_px.setdefault(asset, {})
            for b in bars:
                # Only completed 1m bars (bar start strictly before the current minute)
                if b.close > 0 and b.ts < cur_min * 60:
                    px[b.ts // 60] = b.close
            cutoff = cur_min - (RV_MIN + 180)
            for m in [m for m in px if m < cutoff]:
                del px[m]
        self._house_px_minute = cur_min

    def fetch_signals(self, now_ts: int) -> dict[str, AssetSignal]:
        """Signals at decision time now_ts: latest complete BX-eligible round per horizon
        within the max age (24h 75 min, 1h 30 min), weighted by pot-specific mixture weights."""
        decision_ts = (int(now_ts) // 60) * 60
        self._last_decision_ts = decision_ts
        hour_ts = (decision_ts // 3600) * 3600
        signals: dict[str, AssetSignal] = {}
        meta_rows: list[SignalMeta] = []

        for asset in ASSET_UNIVERSE:
            h1 = prev_h1 = None
            h24 = prev_h24 = None
            if asset in ASSETS_1H:
                h1, prev_h1, m1 = self._select("1h", asset, decision_ts, hour_ts)
                meta_rows.append(m1)
            if asset in ASSETS_24H:
                h24, prev_h24, m24 = self._select("24h", asset, decision_ts, hour_ts)
                meta_rows.append(m24)
            signals[asset] = AssetSignal(
                asset=asset,
                h1=h1,
                h24=h24,
                prev_h1=prev_h1,
                prev_h24=prev_h24,
            )
        self.last_meta = meta_rows
        return signals


def migrate_fill_timing_schema(conn: sqlite3.Connection) -> list[str]:
    """Safe additive migration for the fill-timing fix on an existing strategy DB.

    - Adds open_orders.activated_ts / cancelled_ts if missing. Legacy resting orders
      get activated_ts = placed_ts + 59, i.e. treated as activated late in their
      placement minute, so they are first eligible on the following minute's bar
      (conservative: never a look-back fill).
    - Creates cancelled_orders and bar_progress if missing.
    Never drops or rewrites existing data.
    """
    applied: list[str] = []
    cols = {r[1] for r in conn.execute("PRAGMA table_info(open_orders)")}
    if "activated_ts" not in cols:
        conn.execute("ALTER TABLE open_orders ADD COLUMN activated_ts INTEGER")
        applied.append("open_orders.activated_ts")
    if "cancelled_ts" not in cols:
        conn.execute("ALTER TABLE open_orders ADD COLUMN cancelled_ts INTEGER")
        applied.append("open_orders.cancelled_ts")
    conn.execute(
        "UPDATE open_orders SET activated_ts = placed_ts + 59 WHERE activated_ts IS NULL"
    )
    existing = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    for tbl in ("cancelled_orders", "bar_progress"):
        if tbl not in existing:
            applied.append(tbl)
    conn.executescript(SCHEMA)
    conn.commit()
    return applied


def open_db(db_path: str) -> sqlite3.Connection:
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path, timeout=30)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.executescript(SCHEMA)
    migrate_fill_timing_schema(conn)
    return conn


def load_or_init_simulators(
    conn: sqlite3.Connection,
    risk: RiskConfig,
    now_ts: int,
) -> dict[str, Simulator]:
    strategies = build_all_strategies()
    sims: dict[str, Simulator] = {}
    for ver, strat in strategies.items():
        sim = Simulator(strategy=strat, risk=risk)
        conn.execute(
            """INSERT OR IGNORE INTO strategy_meta
               (version, name, description, source_path, github_url, live_since_utc, started_ts, start_equity)
               VALUES (?,?,?,?,?,?,?,?)""",
            (
                strat.version,
                strat.name,
                strat.description,
                strat.source_path,
                github_source_url(strat),
                strat.live_since_utc,
                now_ts,
                risk.start_equity,
            ),
        )
        row = conn.execute(
            """SELECT cash, fees, funding, turnover, n_trades, n_maker_fills, n_taker_fills,
                      last_ts, last_funding_hour
               FROM book_state WHERE version=?""",
            (ver,),
        ).fetchone()
        if row is not None:
            sim.has_book = True
            (
                sim.cash,
                sim.fees,
                sim.funding,
                sim.turnover,
                sim.n_trades,
                sim.n_maker_fills,
                sim.n_taker_fills,
                sim.last_ts,
                sim.last_funding_hour,
            ) = row
            for asset, qty, avg_entry, r_pnl, fees, funding in conn.execute(
                "SELECT asset, qty, avg_entry, realized_price_pnl, fees, funding FROM holdings WHERE version=?",
                (ver,),
            ):
                if asset in sim._ledger:
                    led = sim._ledger[asset]
                    led.qty = qty
                    led.avg_entry = avg_entry
                    led.realized_price_pnl = r_pnl
                    led.fees = fees
                    led.funding = funding
            from .types import OpenOrder

            for asset, side, price, size, placed_ts, activated_ts, cancelled_ts in conn.execute(
                "SELECT asset, side, price, size, placed_ts, activated_ts, cancelled_ts "
                "FROM open_orders WHERE version=?",
                (ver,),
            ):
                if asset in sim._open_orders:
                    sim._open_orders[asset].append(
                        OpenOrder(
                            asset=asset,
                            side=side,
                            price=price,
                            size=size,
                            placed_ts=placed_ts,
                            activated_ts=int(activated_ts) if activated_ts is not None else int(placed_ts) + 59,
                            cancelled_ts=int(cancelled_ts) if cancelled_ts is not None else None,
                        )
                    )
            for asset, last_bar in conn.execute(
                "SELECT asset, last_processed_bar_ts FROM bar_progress WHERE version=?",
                (ver,),
            ):
                sim.last_processed_bar_ts[asset] = int(last_bar)
            for asset, rate in conn.execute(
                "SELECT asset, rate FROM prev_funding_rates WHERE version=?",
                (ver,),
            ):
                sim._prev_funding_rate[asset] = float(rate)
        memo_row = conn.execute(
            "SELECT memo_json FROM strategy_memo WHERE version=?", (ver,)
        ).fetchone()
        if memo_row is not None:
            try:
                sim.memo = decode_memo(memo_row[0])
            except (ValueError, TypeError, RecursionError) as exc:
                # Never reconstruct or guess a lost memo. The strategy sees it as
                # missing and can pause; preserve the stored row until replaced.
                sim.memo = None
                sim.memo_error = f"unreadable strategy memo: {type(exc).__name__}: {exc}"
                log(f"ERROR {ver}: {sim.memo_error}")
                conn.execute(
                    """INSERT INTO decision_errors
                       (ts, version, phase, error_type, error, traceback)
                       VALUES (?,?,?,?,?,?)""",
                    (now_ts, ver, "load_memo", type(exc).__name__, sim.memo_error, ""),
                )
        sims[ver] = sim
    conn.commit()
    return sims


def persist_l2_snapshots(
    conn: sqlite3.Connection,
    ts: int,
    markets: dict[str, MarketState],
) -> None:
    """Persist each minute's top-20 L2 book snapshots for future realistic backtests."""
    for asset, m in markets.items():
        if m.bids and m.asks:
            conn.execute(
                """INSERT OR REPLACE INTO l2_snapshots (ts, asset, bids_json, asks_json)
                   VALUES (?,?,?,?)""",
                (ts, asset, json.dumps(m.bids, separators=(",", ":")), json.dumps(m.asks, separators=(",", ":"))),
            )
    conn.commit()


def persist_tick(
    conn: sqlite3.Connection,
    version: str,
    sim: Simulator,
    mark: Mark,
    fills: list[Fill],
    funding_events: list[FundingEvent],
) -> None:
    conn.execute(
        """INSERT OR REPLACE INTO book_state
           (version, cash, fees, funding, turnover, n_trades, n_maker_fills, n_taker_fills,
            last_ts, last_funding_hour)
           VALUES (?,?,?,?,?,?,?,?,?,?)""",
        (
            version,
            sim.cash,
            sim.fees,
            sim.funding,
            sim.turnover,
            sim.n_trades,
            sim.n_maker_fills,
            sim.n_taker_fills,
            sim.last_ts,
            sim.last_funding_hour,
        ),
    )
    for asset, led in sim._ledger.items():
        conn.execute(
            """INSERT OR REPLACE INTO holdings
               (version, asset, qty, avg_entry, realized_price_pnl, fees, funding)
               VALUES (?,?,?,?,?,?,?)""",
            (version, asset, led.qty, led.avg_entry, led.realized_price_pnl, led.fees, led.funding),
        )
    conn.execute("DELETE FROM open_orders WHERE version=?", (version,))
    for asset, orders in sim._open_orders.items():
        for o in orders:
            conn.execute(
                "INSERT INTO open_orders (version, asset, side, price, size, placed_ts, activated_ts, cancelled_ts) "
                "VALUES (?,?,?,?,?,?,?,?)",
                (version, asset, o.side, o.price, o.size, o.placed_ts, o.activated_ts, o.cancelled_ts),
            )
    for o in sim.cancelled_orders:
        if o.cancelled_ts is None:
            continue
        conn.execute(
            "INSERT INTO cancelled_orders (version, asset, side, price, size, placed_ts, activated_ts, cancelled_ts) "
            "VALUES (?,?,?,?,?,?,?,?)",
            (version, o.asset, o.side, o.price, o.size, o.placed_ts, o.activated_ts, o.cancelled_ts),
        )
    sim.cancelled_orders = []
    for asset, last_bar in sim.last_processed_bar_ts.items():
        conn.execute(
            "INSERT OR REPLACE INTO bar_progress (version, asset, last_processed_bar_ts) VALUES (?,?,?)",
            (version, asset, int(last_bar)),
        )
    for asset, rate in sim._prev_funding_rate.items():
        conn.execute(
            "INSERT OR REPLACE INTO prev_funding_rates (version, asset, rate) VALUES (?,?,?)",
            (version, asset, float(rate)),
        )
    conn.execute(
        """INSERT OR REPLACE INTO marks
           (ts, version, equity, cash, gross_exposure, net_exposure, gross_pnl, fees, funding, turnover, n_trades)
           VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
        (
            mark.ts,
            version,
            mark.equity,
            mark.cash,
            mark.gross_exposure,
            mark.net_exposure,
            mark.gross_pnl,
            mark.fees,
            mark.funding,
            mark.turnover,
            mark.n_trades,
        ),
    )
    for f in fills:
        conn.execute(
            """INSERT INTO fills
               (ts, version, asset, side, liquidity, qty, price, mid, notional, fee, slip_bps, reason)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                f.ts,
                version,
                f.asset,
                f.side,
                f.liquidity,
                f.qty,
                f.price,
                f.mid,
                f.notional,
                f.fee,
                f.slip_bps,
                f.reason,
            ),
        )
    for ev in funding_events:
        conn.execute(
            """INSERT INTO funding_events
               (ts, version, asset, rate, qty, oracle_px, payment)
               VALUES (?,?,?,?,?,?,?)""",
            (ev.ts, version, ev.asset, ev.rate, ev.qty, ev.oracle_px, ev.payment),
        )
    if sim.memo is not None:
        conn.execute(
            """INSERT OR REPLACE INTO strategy_memo (version, memo_json, updated_ts)
               VALUES (?,?,?)""",
            (version, encode_memo(sim.memo), sim.last_ts),
        )
    elif sim.memo_error is None:
        conn.execute("DELETE FROM strategy_memo WHERE version=?", (version,))
    # Book, positions, orders, fills, funding and memo commit together.
    conn.commit()


RESET_REQUEST_NAME = "reset_books.request.json"
_BOOK_TABLES = (
    "book_state",
    "holdings",
    "open_orders",
    "cancelled_orders",
    "bar_progress",
    "prev_funding_rates",
    "strategy_memo",
    "marks",
    "fills",
    "funding_events",
)


def apply_staged_book_reset(conn: sqlite3.Connection, db_path: str, now_ts: int) -> list[str]:
    """Apply a staged paper-book reset at runner startup (before books are loaded).

    Looks for <db_dir>/reset_books.request.json, e.g. {"versions": [...], "reason": "..."}.
    For each listed version: archive its rows into *_archive tables (tagged with
    archive_utc), delete them from the live tables, and reset strategy_meta
    started_ts/live_since_utc to now. With no book_state row, load_or_init_simulators
    starts the book fresh at start_equity, flat. The full DB is also copied with the
    SQLite backup API first. The request file is renamed to *.done-<utc> afterwards.
    Runs only at process start, so it is safe relative to a service restart.
    """
    req_path = Path(db_path).resolve().parent / RESET_REQUEST_NAME
    if not req_path.exists():
        return []
    req = json.loads(req_path.read_text())
    versions = [str(v) for v in req.get("versions", [])]
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime(now_ts))
    archive_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now_ts))

    backup_path = Path(db_path).resolve().parent / f"{Path(db_path).name}.pre-reset-{stamp}.bak"
    dst = sqlite3.connect(str(backup_path))
    try:
        conn.backup(dst)
    finally:
        dst.close()

    for ver in versions:
        for tbl in _BOOK_TABLES:
            cols = [r[1] for r in conn.execute(f"PRAGMA table_info({tbl})")]
            col_list = ", ".join(cols)
            conn.execute(
                f"CREATE TABLE IF NOT EXISTS {tbl}_archive AS SELECT *, '' AS archive_utc FROM {tbl} WHERE 0"
            )
            # An archive created by an earlier reset predates later additive
            # migrations (e.g. open_orders.activated_ts/cancelled_ts): add any
            # missing live columns so the archive INSERT below succeeds.
            arch_info = {r[1]: r[2] for r in conn.execute(f"PRAGMA table_info({tbl}_archive)")}
            live_info = {r[1]: r[2] for r in conn.execute(f"PRAGMA table_info({tbl})")}
            for col in cols:
                if col not in arch_info:
                    ctype = (live_info.get(col) or "").strip()
                    conn.execute(
                        f"ALTER TABLE {tbl}_archive ADD COLUMN {col}" + (f" {ctype}" if ctype else "")
                    )
            conn.execute(
                f"INSERT INTO {tbl}_archive ({col_list}, archive_utc) "
                f"SELECT {col_list}, ? FROM {tbl} WHERE version=?",
                (archive_utc, ver),
            )
            conn.execute(f"DELETE FROM {tbl} WHERE version=?", (ver,))
        meta_cols = [r[1] for r in conn.execute("PRAGMA table_info(strategy_meta)")]
        col_list = ", ".join(meta_cols)
        conn.execute(
            "CREATE TABLE IF NOT EXISTS strategy_meta_archive AS "
            "SELECT *, '' AS archive_utc FROM strategy_meta WHERE 0"
        )
        conn.execute(
            f"INSERT INTO strategy_meta_archive ({col_list}, archive_utc) "
            f"SELECT {col_list}, ? FROM strategy_meta WHERE version=?",
            (archive_utc, ver),
        )
        conn.execute(
            "UPDATE strategy_meta SET started_ts=?, live_since_utc=? WHERE version=?",
            (int(now_ts), archive_utc, ver),
        )
    conn.commit()
    req_path.rename(req_path.with_name(f"reset_books.request.done-{stamp}.json"))
    log(f"Applied staged book reset for versions={versions}; backup={backup_path.name}")
    return versions


def refresh_meta_descriptions(conn: sqlite3.Connection) -> None:
    """Keep strategy_meta name/description in sync with the registered code."""
    for ver, strat in build_all_strategies().items():
        conn.execute(
            "UPDATE strategy_meta SET name=?, description=? WHERE version=?",
            (strat.name, strat.description, ver),
        )
    conn.commit()


def persist_decision_funding_quotes(
    conn: sqlite3.Connection,
    ts: int,
    markets: dict[str, MarketState],
) -> None:
    "Persist the live decision-time predicted funding quote per minute for future replay."
    for asset, m in markets.items():
        conn.execute(
            "INSERT OR REPLACE INTO decision_funding_quotes (ts, asset, predicted_funding) VALUES (?,?,?)",
            (ts, asset, float(m.funding_rate)),
        )
    conn.commit()


def persist_decision_signal_meta(conn: sqlite3.Connection, rows: list[SignalMeta]) -> None:
    """Per-decision signal provenance (round, age, weight vintage, coverage, fallback)."""
    for m in rows:
        conn.execute(
            """INSERT OR REPLACE INTO decision_signal_meta
               (ts, asset, horizon, pot, round_ts, round_age_s, prev_round_ts, weight_vintage,
                responders, responder_weight_coverage, house_weight, fallback_mode)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                m.ts, m.asset, m.horizon, m.pot, m.round_ts, m.round_age_s, m.prev_round_ts,
                m.weight_vintage, m.responders, m.responder_weight_coverage, m.house_weight,
                m.fallback_mode,
            ),
        )
    conn.commit()


def select_new_bars(
    finished_bars: dict[str, list[Candle]],
    last_processed: dict[str, int],
    aligned_ts: int,
) -> dict[str, list[Candle]]:
    """Finished bars newer than the last processed bar per asset, chronological.

    If an asset has no recorded progress yet (first tick after the fill-timing
    upgrade or a fresh book), only the newest finished bar (aligned_ts - 60) is
    fed, matching the previous single-bar behaviour instead of replaying the
    30-minute lookback window.
    """
    out: dict[str, list[Candle]] = {}
    for asset, bars in finished_bars.items():
        last = last_processed.get(asset)
        if last is None:
            new = [b for b in bars if b.ts == aligned_ts - 60]
        else:
            new = [b for b in bars if b.ts > int(last)]
        if new:
            out[asset] = sorted(new, key=lambda b: b.ts)
    return out


def _snapshot_simulator(
    sim: Simulator,
) -> tuple[Simulator, dict[str, tuple[list[Any], int]]]:
    """Snapshot a book and its strategy before a tick.

    marks, fills and funding_events are append-only histories. Remember their
    lengths and truncate on rollback instead of deep-copying the entire history
    every minute. Everything else, including strategy state and memo, is deep-copied.
    """
    histories: dict[str, tuple[list[Any], int]] = {}
    copy_memo: dict[int, Any] = {}
    for name in ("marks", "fills", "funding_events"):
        history = getattr(sim, name)
        histories[name] = (history, len(history))
        copy_memo[id(history)] = []
    return copy.deepcopy(sim, copy_memo), histories


def run_once(
    conn: sqlite3.Connection,
    sims: dict[str, Simulator],
    market_feed: HyperliquidPublicFeed,
    signal_feed: SpoolSignalFeed,
    now_ts: int | None = None,
) -> None:
    ts = int(now_ts if now_ts is not None else time.time())
    aligned_ts = (ts // 60) * 60
    markets, finished_bars = market_feed.fetch_markets(aligned_ts)
    persist_l2_snapshots(conn, aligned_ts, markets)
    signal_feed.refresh_house_prices(market_feed, aligned_ts)
    signals = signal_feed.fetch_signals(aligned_ts)
    persist_decision_funding_quotes(conn, aligned_ts, markets)
    try:
        persist_decision_signal_meta(conn, signal_feed.last_meta)
    except Exception:
        log("WARN decision_signal_meta persist failed:\n" + traceback.format_exc())

    # A failed shared metadata write may have left a transaction open. Do not
    # attach those writes to the first version's transaction.
    if conn.in_transaction:
        conn.rollback()

    for ver, sim in list(sims.items()):
        phase = "snapshot"
        snapshot = None
        try:
            snapshot = _snapshot_simulator(sim)
            # Feed every finished bar newer than this book's last processed bar, in order
            # (each candle consumed at most once). Orders are activated at the real,
            # unfloored tick time ts (~:45 past the minute), not the floored aligned_ts.
            phase = "step"
            new_bars = select_new_bars(finished_bars, sim.last_processed_bar_ts, aligned_ts)
            res = sim.step(
                ts=aligned_ts,
                signals=signals,
                markets=markets,
                completed_bars=new_bars,
                activated_ts=ts,
            )
            phase = "persist"
            persist_tick(conn, ver, sim, res.mark, res.fills, res.funding_events)
        except Exception as exc:
            tb = traceback.format_exc()
            try:
                conn.rollback()
            except Exception:
                log(f"ERROR {ver}: rollback failed:\n" + traceback.format_exc())
            if snapshot is not None:
                restored, histories = snapshot
                for name, (history, length) in histories.items():
                    del history[length:]
                    setattr(restored, name, history)
                sims[ver] = restored
            log(f"ERROR decision {ver} phase={phase}:\n" + tb)
            try:
                conn.execute(
                    """INSERT INTO decision_errors
                       (ts, version, phase, error_type, error, traceback)
                       VALUES (?,?,?,?,?,?)""",
                    (aligned_ts, ver, phase, type(exc).__name__, str(exc), tb),
                )
                conn.commit()
            except Exception:
                log(f"ERROR {ver}: could not persist decision error:\n" + traceback.format_exc())
                try:
                    conn.rollback()
                except Exception:
                    log(f"ERROR {ver}: error-log rollback failed:\n" + traceback.format_exc())
            continue
        if res.fills:
            log(f"TICK {ver} eq=${res.mark.equity:,.2f} fills={len(res.fills)} gross={res.mark.gross_exposure:.2f}")


def main() -> None:
    ap = argparse.ArgumentParser(description="SN50 canonical 1m forward strategy paper runner")
    ap.add_argument("--db", default=DEFAULT_DB, help="SQLite DB path (separate from legacy paper.sqlite)")
    ap.add_argument("--spool-1h", default=DEFAULT_SPOOL_1H)
    ap.add_argument("--spool-24h", default=DEFAULT_SPOOL_24H)
    ap.add_argument("--bx-latest", default=DEFAULT_BX_LATEST)
    ap.add_argument("--once", action="store_true", help="Run one 1m tick and exit")
    args = ap.parse_args()

    risk = RiskConfig()
    conn = open_db(args.db)
    apply_staged_book_reset(conn, args.db, int(time.time()))
    sims = load_or_init_simulators(conn, risk, int(time.time()))
    refresh_meta_descriptions(conn)
    market_feed = HyperliquidPublicFeed()
    signal_feed = SpoolSignalFeed(args.spool_1h, args.spool_24h, args.bx_latest)
    if not args.once:
        # Decode spool rounds off the tick path so a round rollover never delays a minute.
        signal_feed.start_background_loader()

    log(f"SN50 strategy runner started: versions={list(sims)} db={args.db}")
    if args.once:
        run_once(conn, sims, market_feed, signal_feed)
        return

    while True:
        try:
            now = time.time()
            # Align to 45s past each minute so top-of-hour pushes have arrived
            next_tick = math.floor(now / 60.0) * 60.0 + 45.0
            if next_tick <= now:
                next_tick += 60.0
            time.sleep(max(0.5, next_tick - now))
            run_once(conn, sims, market_feed, signal_feed)
        except KeyboardInterrupt:
            log("Shutting down on KeyboardInterrupt")
            break
        except Exception:
            log("ERROR in tick loop:\n" + traceback.format_exc())
            time.sleep(5)


if __name__ == "__main__":
    main()
