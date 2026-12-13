#!/usr/bin/env python3
"""Publish the homepage live BTC chart (ensemble + spot).

Read-only on validator spool. Writes realized spot prices, aggregate
quantiles, anonymized counts, and a shuffled cap of ~100 re-anchored
sample paths with no miner ids, hotkeys, or per-miner grouping.

  /srv/sn50/venv/bin/python tools/hero_live.py          # daemon
  /srv/sn50/venv/bin/python tools/hero_live.py --once    # write files and exit

Ensemble: per-miner log-returns vs that miner's path[0], equal miner weight,
quantile the pooled return rows, then anchor on Coinbase price at T.
Paths: equal-miner subsample of those log-return trajectories, anchored as
P_T * exp(r), shuffled, capped at N_CLOUD. Realized: consistent 5s bars.
Layout: rolling window now-30m .. now+60m, newest closed-round path cloud.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import ssl
import sys
import threading
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import URLError, HTTPError
from urllib.request import Request, urlopen

import numpy as np
import websocket  # websocket-client
import zstandard

LEAKS = (
    "hotkey", "coldkey", '"uid"', "signature", "receipt_sig", "ip_hash",
    "127.0.0.1", "sn50" "v", "Cost" "a Rica", "America/Cost" "a_Rica", "computeinstance",
)

Q = (10, 25, 50, 75, 90)
Q_FINE = 101
ROUND_STRIDE_S = 900
HORIZON_S = 3600
STEP_S = 60
N_GRID = HORIZON_S // STEP_S + 1
WINDOW_BEFORE_S = 120
MIN_MINERS = 8
N_FANS = 4
N_CLOUD = 100
LOOKBACK_S = 1800
LOOKAHEAD_S = 3600
SPAN_S = LOOKBACK_S + LOOKAHEAD_S
BAR_S = 5
VIEW_W = 1000
VIEW_H = 240
CH_PX = 240
BLEED_Y_PX = 56
BLEED_VB = VIEW_H * BLEED_Y_PX / CH_PX
TICK_HZ = 8
LIVE_JSON_EVERY_S = 4
ENSEMBLE_RETRY_S = 15
COINBASE_WS = "wss://ws-feed.exchange.coinbase.com"
COINBASE_REST = "https://api.exchange.coinbase.com"
KRAKEN_WS = "wss://ws.kraken.com"
UA = "synth-arbos-life-hero-live/2"
SCHEMA = "synth-hero-live-2"


def bar_end(t: float, s: int = BAR_S) -> int:
    """Right-closed 5s bar end: a trade at t belongs to (end-s, end]."""
    return int(math.ceil(float(t) / s - 1e-12) * s)


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def iso(t: datetime | int | float) -> str:
    if isinstance(t, (int, float)):
        t = datetime.fromtimestamp(t, timezone.utc)
    return t.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def last_closed_round(now: float | None = None) -> int:
    now = int(now if now is not None else time.time())
    t = (now // ROUND_STRIDE_S) * ROUND_STRIDE_S
    if now < t:
        t -= ROUND_STRIDE_S
    return int(t)


def atomic_write(path: Path, data: str | bytes, mode: int = 0o644) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    if isinstance(data, str):
        tmp.write_text(data, encoding="utf-8")
    else:
        tmp.write_bytes(data)
    os.chmod(tmp, mode)
    tmp.replace(path)


def leak_check(blob: str) -> None:
    for bad in LEAKS:
        if bad in blob:
            raise RuntimeError(f"refusing to write: leak {bad!r}")


def rprice(x: float) -> float:
    ax = abs(x)
    if ax >= 1000:
        return round(float(x), 2)
    if ax >= 10:
        return round(float(x), 3)
    if ax >= 1:
        return round(float(x), 4)
    return round(float(x), 6)


def group_int(v: float) -> str:
    n = int(round(abs(v)))
    s = str(n)
    out = ""
    i = len(s)
    while i > 0:
        j = max(0, i - 3)
        out = ("," if j else "") + s[j:i] + out
        i = j
    return out


def fmt_price(p: float) -> str:
    ax, sign = abs(p), "\u2212" if p < 0 else ""
    if ax >= 1000:
        return sign + group_int(p)
    if ax >= 10:
        return sign + f"{ax:.1f}"
    if ax >= 1:
        return sign + f"{ax:.2f}"
    return sign + f"{ax:.4f}"


MON = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def dmon(ms: int) -> str:
    d = datetime.fromtimestamp(ms / 1000 if ms > 1e12 else ms, timezone.utc)
    return f"{d.day} {MON[d.month - 1]}"


def hm(ms: int) -> str:
    d = datetime.fromtimestamp(ms / 1000 if ms > 1e12 else ms, timezone.utc)
    return f"{d.hour:02d}:{d.minute:02d}"


def stamp(ms: int) -> str:
    return f"{dmon(ms)} {hm(ms)} UTC"


def http_raw(url: str, timeout: int = 20):
    req = Request(url, headers={"User-Agent": UA, "Accept": "application/json"})
    with urlopen(req, timeout=timeout) as r:
        body = json.loads(r.read().decode())
        headers = {k.lower(): r.headers[k] for k in r.headers}
        return body, headers


def http_json(url: str, timeout: int = 20):
    body, _ = http_raw(url, timeout)
    return body


# ---------------- prices: 5s bars ----------------

class PriceBook:
    """Consistent 5-second last-price bars, plus the latest tick."""

    def __init__(self, keep_s: int = 4 * 3600):
        self.bar_s = BAR_S
        self.keep_s = keep_s
        self.lock = threading.Lock()
        self.bars: dict[int, tuple[float, float]] = {}  # bar_start -> (trade_t, px)
        self.last_t = 0.0
        self.last_px = 0.0
        self.source = ""

    def ingest(self, t: float, px: float, src: str = "", touch_head: bool = True) -> None:
        if not t or not px or px <= 0:
            return
        t = float(t)
        px = float(px)
        te = bar_end(t, self.bar_s)
        with self.lock:
            prev = self.bars.get(te)
            if prev is None or t >= prev[0]:
                self.bars[te] = (t, px)
            if touch_head and t >= self.last_t:
                self.last_t = t
                self.last_px = px
                if src:
                    self.source = src

    def price_at(self, T: float) -> float:
        """Last trade at or before T (equals the 5s close stamped at T when T is on-grid)."""
        T = float(T)
        te = bar_end(T, self.bar_s)
        # If T is between bars, the bar ending at te may include a trade after T — skip those.
        with self.lock:
            for i in range(0, 7200, self.bar_s):
                rec = self.bars.get(te - i)
                if rec is None:
                    continue
                t, px = rec
                if t <= T and px > 0:
                    return float(px)
            if self.last_px and self.last_t and self.last_t <= T:
                return float(self.last_px)
        return 0.0

    def coverage_from(self) -> int:
        with self.lock:
            return min(self.bars) if self.bars else 0

    def snapshot(self, t0: float, t1: float) -> dict:
        """Carry-forward 5s closes on [t0, t1]."""
        t0b = bar_end(t0, self.bar_s)
        t1b = bar_end(t1, self.bar_s)
        with self.lock:
            last = None
            for i in range(0, 7200, self.bar_s):
                rec = self.bars.get(t0b - i)
                if rec:
                    last = rec[1]
                    break
            ts: list[int] = []
            pxs: list[float] = []
            t = t0b
            while t <= t1b:
                rec = self.bars.get(t)
                if rec:
                    last = rec[1]
                if last is not None:
                    ts.append(int(t))
                    pxs.append(rprice(last))
                t += self.bar_s
            last_t = self.last_t
            last_px = rprice(self.last_px) if self.last_px else (pxs[-1] if pxs else 0.0)
            src = self.source
        if last_t and last_px and (not ts or ts[-1] < int(last_t)):
            # do not append a non-5s point; the head is last_px at last_t
            pass
        return {
            "t0": ts[0] if ts else int(t0b),
            "t": ts,
            "px": pxs,
            "last_t": last_t or (ts[-1] if ts else 0),
            "last_px": last_px,
            "source": src,
            "bar_s": self.bar_s,
        }

    def prune(self, now: float) -> None:
        cut = int(now) - self.keep_s
        with self.lock:
            old = [k for k in self.bars if k < cut]
            for k in old:
                del self.bars[k]


def backfill_candles(book: PriceBook, t0: int, t1: int) -> int:
    """60s Coinbase candles, ingested as closes at the candle end (still 5s grid via carry-forward)."""
    if t1 <= t0:
        return 0
    n = 0
    # API cap ~300 candles; chunk by 4h
    start = int(t0) - 60
    end = int(t1) + 60
    cur = start
    while cur < end:
        nxt = min(end, cur + 4 * 3600)
        url = (
            f"{COINBASE_REST}/products/BTC-USD/candles?granularity=60"
            f"&start={iso(cur)}&end={iso(nxt)}"
        )
        try:
            rows = http_json(url)
        except (HTTPError, URLError, TimeoutError, json.JSONDecodeError, OSError) as e:
            sys.stderr.write(f"hero-live: candle backfill {e}\n")
            break
        if not isinstance(rows, list):
            break
        for row in rows:
            if not isinstance(row, (list, tuple)) or len(row) < 5:
                continue
            try:
                t, close = int(row[0]), float(row[4])
            except (TypeError, ValueError):
                continue
            if close > 0:
                end_t = t + 60
                if end_t <= time.time() + 0.5:
                    book.ingest(end_t, close, "coinbase", touch_head=False)
                    n += 1
        cur = nxt
        time.sleep(0.08)
    return n


def backfill_trades(book: PriceBook, t0: int, t1: int) -> int:
    """Page Coinbase trades newest→oldest until t0. Fills 5s last-price bars."""
    after = None
    n_pages = 0
    n_used = 0
    reached = False
    oldest_seen = None
    for _ in range(300):
        url = f"{COINBASE_REST}/products/BTC-USD/trades?limit=1000"
        if after is not None:
            url += f"&after={after}"
        try:
            rows, hdr = http_raw(url)
        except (HTTPError, URLError, TimeoutError, json.JSONDecodeError, OSError) as e:
            sys.stderr.write(f"hero-live: trade backfill {e}\n")
            break
        n_pages += 1
        if not isinstance(rows, list) or not rows:
            break
        oldest_id = None
        for tr in rows:
            try:
                tid = int(tr["trade_id"])
                ts = _parse_iso_ts(tr["time"])
                px = float(tr["price"])
            except Exception:
                continue
            oldest_id = tid
            oldest_seen = ts
            if px > 0 and (t0 - 5) <= ts <= (t1 + 5):
                book.ingest(ts, px, "coinbase")
                n_used += 1
            if ts < t0:
                reached = True
        after = oldest_id
        if reached or after is None:
            break
        time.sleep(0.05)
    sys.stderr.write(
        f"hero-live: trades pages={n_pages} used={n_used} reached={reached} "
        f"oldest={iso(oldest_seen) if oldest_seen else 'n/a'}\n"
    )
    return n_used


def backfill_into(book: PriceBook, t0: int, t1: int) -> None:
    # Candles first as a sparse seed, then trades overwrite with 5s resolution.
    n_c = backfill_candles(book, t0, t1)
    n_t = backfill_trades(book, t0, t1)
    sys.stderr.write(f"hero-live: backfill candles={n_c} trades={n_t} from={iso(t0)} to={iso(t1)}\n")


# ---------------- spool ensemble (aggregate only) ----------------

def _decode_body(raw: bytes) -> dict | None:
    try:
        if raw[:4] == b"(\xb5/\xfd" or raw[:4] == b"\x28\xb5\x2f\xfd":
            raw = zstandard.ZstdDecompressor().decompress(raw)
        elif raw[:2] == b"\x1f\x8b":
            import gzip
            raw = gzip.decompress(raw)
        return json.loads(raw)
    except Exception:
        return None


def _iter_miner_paths(spool: Path, T: int):
    """Yield each CORRECT miner's path array. Identities never leave this helper."""
    root = spool / "1h" / str(T) / "BTC"
    if not root.is_dir():
        return
    for meta_path in root.glob("*.meta.json"):
        try:
            meta = json.loads(meta_path.read_text())
        except Exception:
            continue
        if meta.get("format_validation") != "CORRECT":
            continue
        st = meta.get("start_time")
        if st not in (T, iso(T), datetime.fromtimestamp(T, timezone.utc).isoformat()):
            try:
                if int(st) != T:
                    continue
            except (TypeError, ValueError):
                continue
        body_path = meta_path.with_name(meta_path.name.replace(".meta.json", ".body.zst"))
        if not body_path.is_file():
            cands = list(root.glob(meta_path.name.replace(".meta.json", ".body.*")))
            if not cands:
                continue
            body_path = cands[0]
        blob = _decode_body(body_path.read_bytes())
        if not blob:
            continue
        so = blob.get("simulation_output")
        if not isinstance(so, list) or len(so) < 10:
            continue
        try:
            paths = np.asarray(so[2:], dtype=np.float64)
        except Exception:
            continue
        if paths.ndim != 2 or paths.shape[1] < 16:
            continue
        paths = paths[np.isfinite(paths).all(axis=1) & (paths > 0).all(axis=1)]
        if paths.shape[0] < 8:
            continue
        yield paths


def _miner_return_quantiles(paths: np.ndarray, n_fine: int = Q_FINE) -> np.ndarray | None:
    p0 = paths[:, 0:1]
    good = (p0[:, 0] > 0)
    paths = paths[good]
    p0 = p0[good]
    if paths.shape[0] < 8:
        return None
    r = np.log(paths / p0)
    qs = np.linspace(0.0, 1.0, n_fine)
    return np.quantile(r, qs, axis=0)


def ensemble_raw_prices(spool: Path, T: int) -> dict | None:
    """OLD algorithm (report only): quantile raw path prices, path-count weighted."""
    stacked = None
    n_miners = 0
    for paths in _iter_miner_paths(spool, T):
        stacked = paths if stacked is None else np.vstack([stacked, paths])
        n_miners += 1
    if stacked is None or n_miners < MIN_MINERS:
        return None
    ens = {f"p{q}": [rprice(float(v)) for v in np.quantile(stacked, q / 100.0, axis=0)] for q in Q}
    return {"n_miners": int(n_miners), "n_grid": int(stacked.shape[1]), "ensemble": ens}


def _trim_grid(paths: np.ndarray, n_grid: int | None) -> np.ndarray | None:
    if n_grid is None:
        return paths
    g = int(n_grid)
    if paths.shape[1] == g:
        return paths
    if paths.shape[1] > g:
        return paths[:, :g]
    return None


def _miner_returns(paths: np.ndarray, n_grid: int | None = None) -> np.ndarray | None:
    paths = _trim_grid(paths, n_grid)
    if paths is None:
        return None
    p0 = paths[:, 0:1]
    good = (p0[:, 0] > 0)
    paths = paths[good]
    if paths.shape[0] < 8:
        return None
    return np.log(paths / paths[:, 0:1])


def sample_cloud(
    ret_by_miner: list[np.ndarray],
    P_T: float,
    T: int,
    n_out: int = N_CLOUD,
) -> list[list[float]]:
    """Equal-miner subsample of log-return paths, re-anchored and shuffled.

    Identities never enter this function; the input is already anonymous
    return arrays. Output is a flat list of price paths, all starting at P_T.
    """
    if not ret_by_miner or not (P_T and P_T > 0) or n_out < 1:
        return []
    rng = np.random.default_rng((int(T) ^ 0x5F150A11) & 0xFFFFFFFF)
    n_m = len(ret_by_miner)
    order = rng.permutation(n_m)
    k, rem = divmod(int(n_out), n_m)
    picked: list[np.ndarray] = []
    leftover: list[tuple[int, np.ndarray]] = []
    for i, mi in enumerate(order):
        r = ret_by_miner[int(mi)]
        if r is None or len(r) < 1:
            continue
        take = min(len(r), k + (1 if i < rem else 0))
        if take <= 0:
            leftover.append((len(r), r))
            continue
        if take < len(r):
            idx = rng.choice(len(r), size=take, replace=False)
            picked.append(r[idx])
            rest = np.delete(r, idx, axis=0)
            if len(rest):
                leftover.append((len(rest), rest))
        else:
            picked.append(r)
    if picked:
        R = np.vstack(picked)
    else:
        R = None
    need = n_out - (0 if R is None else int(R.shape[0]))
    if need > 0 and leftover:
        extra: list[np.ndarray] = []
        rng.shuffle(leftover)
        for _, r in leftover:
            if need <= 0:
                break
            take = min(need, len(r))
            if take < len(r):
                idx = rng.choice(len(r), size=take, replace=False)
                extra.append(r[idx])
            else:
                extra.append(r)
            need -= take
        if extra:
            E = np.vstack(extra)
            R = E if R is None else np.vstack([R, E])
    if R is None or R.shape[0] < 1:
        return []
    rng.shuffle(R)
    if R.shape[0] > n_out:
        R = R[:n_out]
    px = P_T * np.exp(R)
    px[:, 0] = P_T
    np.clip(px, 1.0, None, out=px)
    return [[rprice(float(v)) for v in row] for row in px]


def ensemble_for(spool: Path, T: int) -> dict | None:
    """Log-return ensemble, equal miner weight, unanchored (returns).

    Also keeps per-miner return arrays in memory only (ret_miners) so the
    path cloud can be sampled. That key must never be serialized.
    """
    rows = []
    ret_miners: list[np.ndarray] = []
    n_grid = None
    for paths in _iter_miner_paths(spool, T):
        if n_grid is None:
            n_grid = int(paths.shape[1])
        r = _miner_returns(paths, n_grid)
        if r is None:
            continue
        ret_miners.append(r)
        qs = np.linspace(0.0, 1.0, Q_FINE)
        rows.append(np.quantile(r, qs, axis=0))
    if len(rows) < MIN_MINERS:
        return None
    stacked = np.vstack(rows)
    qs = np.linspace(0.0, 1.0, Q_FINE)
    ret = {q: np.quantile(stacked, q / 100.0, axis=0) for q in Q}
    return {
        "T": int(T),
        "n_miners": int(len(rows)),
        "n_grid": int(stacked.shape[1]),
        "step_s": STEP_S,
        "horizon_s": int((stacked.shape[1] - 1) * STEP_S),
        "ret": ret,
        "ret_cdf": np.quantile(stacked, qs, axis=0),
        "ret_miners": ret_miners,
    }


def anchor_round(rec: dict, P_T: float, with_paths: bool = True) -> dict | None:
    if not rec or not P_T or P_T <= 0:
        return None
    P_T = float(P_T)
    ens = {}
    for q, r in rec["ret"].items():
        px = P_T * np.exp(np.asarray(r, dtype=np.float64))
        px[0] = P_T  # exact: all log-returns are 0 at t0
        ens[f"p{q}"] = [rprice(float(v)) for v in px]
    out = {
        "round_start_utc": iso(rec["T"]),
        "T": int(rec["T"]),
        "anchor_px": rprice(P_T),
        "n_miners": int(rec["n_miners"]),
        "n_grid": int(rec["n_grid"]),
        "step_s": int(rec["step_s"]),
        "horizon_s": int(rec["horizon_s"]),
        "ensemble": ens,
    }
    if rec.get("ret_cdf") is not None:
        rc = np.asarray(rec["ret_cdf"], dtype=np.float64)
        px = P_T * np.exp(rc)
        if px.ndim == 2 and px.shape[1] > 0:
            px[:, 0] = P_T
        out["cdf"] = {
            "q": [int(round(100.0 * i / (Q_FINE - 1))) for i in range(Q_FINE)],
            "px": [[rprice(float(v)) for v in px[i]] for i in range(px.shape[0])],
        }
    if with_paths and rec.get("ret_miners"):
        cloud = sample_cloud(rec["ret_miners"], P_T, int(rec["T"]))
        if cloud:
            out["paths"] = cloud
            out["n_paths"] = len(cloud)
            arr = np.asarray(cloud, dtype=np.float64)
            ens["p5"] = [rprice(float(v)) for v in np.quantile(arr, 0.05, axis=0)]
            ens["p95"] = [rprice(float(v)) for v in np.quantile(arr, 0.95, axis=0)]
    return out


def strip_private(rec: dict) -> dict:
    """Drop in-memory-only keys before a record can be published or cached long."""
    if rec:
        rec = {k: v for k, v in rec.items() if k not in ("ret_miners", "ret_cdf", "ret")}
    return rec


def load_rounds(spool: Path, book: PriceBook, now: float, n: int = N_FANS) -> list[dict]:
    newest_t = last_closed_round(now)
    t = newest_t
    out: list[dict] = []
    for _ in range(n + 3):
        rec = ensemble_for(spool, t)
        if rec:
            P_T = book.price_at(t)
            anchored = anchor_round(rec, P_T, with_paths=(t == newest_t)) if P_T else None
            if anchored:
                out.append(strip_private(anchored))
        t -= ROUND_STRIDE_S
        if len(out) >= n:
            break
    out.sort(key=lambda r: r["T"])
    return out


def report_anchor(spool: Path, book: PriceBook, T: int) -> None:
    raw = ensemble_raw_prices(spool, T)
    rec = ensemble_for(spool, T)
    P_T = book.price_at(T)
    sys.stderr.write(f"hero-live: ANCHOR REPORT T={iso(T)} P_T={P_T}\n")
    if raw:
        e = raw["ensemble"]
        sys.stderr.write(
            f"  BEFORE raw-price pool (path-count weighted) n_miners={raw['n_miners']}\n"
            f"    t0  p10/p50/p90 = {e['p10'][0]} / {e['p50'][0]} / {e['p90'][0]}\n"
            f"    end p10/p50/p90 = {e['p10'][-1]} / {e['p50'][-1]} / {e['p90'][-1]}\n"
            f"    t0 band width = {e['p90'][0] - e['p10'][0]:.2f}  p50-P_T = {e['p50'][0] - P_T if P_T else 'n/a'}\n"
        )
    if rec and P_T:
        a = anchor_round(rec, P_T)
        e = a["ensemble"]
        drift = e["p50"][-1] - a["anchor_px"]
        drift_bps = 1e4 * math.log(e["p50"][-1] / a["anchor_px"]) if a["anchor_px"] else 0
        sys.stderr.write(
            f"  AFTER  log-return equal-miner + Coinbase T anchor n_miners={a['n_miners']}\n"
            f"    t0  p10/p50/p90 = {e['p10'][0]} / {e['p50'][0]} / {e['p90'][0]}\n"
            f"    end p10/p50/p90 = {e['p10'][-1]} / {e['p50'][-1]} / {e['p90'][-1]}\n"
            f"    t0 band width = {e['p90'][0] - e['p10'][0]:.4f}  (must be 0)\n"
            f"    median drift {drift:+.2f} ({drift_bps:+.2f} bps over 1h)\n"
        )
    elif rec and not P_T:
        sys.stderr.write("  AFTER skipped: no Coinbase price at T\n")


# ---------------- layout / first-paint SVG ----------------

def domain(now: float, T: float | None = None) -> tuple[float, float]:
    """x-domain [now-30m, T+60m]."""
    t0 = now - LOOKBACK_S
    t1 = (float(T) + HORIZON_S) if T else (now + LOOKAHEAD_S)
    if t1 <= t0 + 60:
        t1 = t0 + 60
    return t0, t1


def x_of(t: float, now: float, T: float | None = None) -> float:
    t0, t1 = domain(now, T)
    return VIEW_W * (t - t0) / (t1 - t0)


def y_of(px: float, lo: float, hi: float) -> float:
    if hi <= lo:
        hi = lo + 1.0
    return VIEW_H * (hi - px) / (hi - lo)


def visible_points(times, values, now: float, t_min: float | None = None, T: float | None = None) -> list[tuple[float, float]]:
    """Clip a polyline to the viewBox in x, and never to the left of t_min (a fan's T)."""
    pts: list[tuple[float, float]] = []
    n = len(times)
    x_left = 0.0
    if t_min is not None:
        x_left = max(0.0, x_of(t_min, now, T))
    prev = None  # (x, v) of last raw sample, even if off-screen
    for i in range(n):
        t = times[i]
        v = values[i]
        if t_min is not None and t < t_min - 1e-9:
            prev = (x_of(t, now, T), v)
            continue
        x = x_of(t, now, T)
        if prev is not None:
            x0, v0 = prev
            # Enter from the left clip (window edge or T, whichever is righter).
            if x0 < x_left <= x:
                u = (x_left - x0) / (x - x0) if x != x0 else 1.0
                pts.append((x_left, v0 + u * (v - v0)))
            if x0 <= VIEW_W < x:
                u = (VIEW_W - x0) / (x - x0) if x != x0 else 1.0
                pts.append((float(VIEW_W), v0 + u * (v - v0)))
                return pts
        if x_left <= x <= VIEW_W:
            pts.append((x, v))
        if x > VIEW_W:
            break
        prev = (x, v)
    return pts


def upsample(pts: list[tuple[float, float]], k: int = 3) -> list[tuple[float, float]]:
    if len(pts) < 2 or k <= 1:
        return pts
    out: list[tuple[float, float]] = []
    for i in range(len(pts) - 1):
        x0, v0 = pts[i]
        x1, v1 = pts[i + 1]
        out.append((x0, v0))
        for j in range(1, k):
            u = j / k
            s = (1 - math.cos(math.pi * u)) * 0.5
            out.append((x0 + (x1 - x0) * s, v0 + (v1 - v0) * s))
    out.append(pts[-1])
    return out


def svg_poly_xy(pts: list[tuple[float, float]], lo: float, hi: float) -> str:
    if not pts:
        return ""
    parts = []
    for i, (x, v) in enumerate(pts):
        parts.append(("M" if i == 0 else "L") + f"{x:.1f} {y_of(v, lo, hi):.1f}")
    return "".join(parts)


def svg_band_xy(lo_pts, hi_pts, lo: float, hi: float) -> str:
    if not lo_pts or not hi_pts:
        return ""
    parts = []
    for i, (x, v) in enumerate(lo_pts):
        parts.append(("M" if i == 0 else "L") + f"{x:.1f} {y_of(v, lo, hi):.1f}")
    for x, v in reversed(hi_pts):
        parts.append(f"L{x:.1f} {y_of(v, lo, hi):.1f}")
    return "".join(parts) + "Z"


def _cdf_band(round_: dict, q: int) -> list | None:
    """Price series for a published CDF quantile (0..100)."""
    cdf = round_.get("cdf") if round_ else None
    if not cdf:
        return None
    qs = cdf.get("q") or []
    px = cdf.get("px") or []
    if not qs or not px:
        return None
    idx = None
    for i, v in enumerate(qs):
        if int(v) == int(q):
            idx = i
            break
    if idx is None:
        idx = min(range(len(qs)), key=lambda i: abs(int(qs[i]) - int(q)))
        if abs(int(qs[idx]) - int(q)) > 1:
            return None
    row = px[idx] if idx < len(px) else None
    return row if row else None


def y_bounds(rounds: list[dict], ts: list, pxs: list, now: float, last_px: float) -> tuple[float, float]:
    """Realized window plus robust fan (2nd–98th pct at each time).

    Symmetric pad so that envelope fills ~90% of the plot height. Paths
    outside the band are allowed to fade/clip in the vertical bleed.
    """
    newest = rounds[-1] if rounds else None
    Twin = (newest.get("T") or 0) if newest else 0
    t0w, t1w = domain(now, Twin or None)
    vals: list[float] = []
    if newest:
        step = newest.get("step_s") or STEP_S
        ens = newest["ensemble"]
        lo_s = _cdf_band(newest, 2)
        hi_s = _cdf_band(newest, 98)
        if not lo_s or not hi_s:
            lo_s = ens.get("p2") or ens.get("p5") or ens["p10"]
            hi_s = ens.get("p98") or ens.get("p95") or ens["p90"]
        T = newest.get("T") or 0
        n = min(len(lo_s), len(hi_s))
        for i in range(n):
            t = T + i * step
            if t < T or t < t0w or t > t1w:
                continue
            if lo_s[i]:
                vals.append(lo_s[i])
            if hi_s[i]:
                vals.append(hi_s[i])
        if newest.get("anchor_px"):
            vals.append(newest["anchor_px"])
    for t, p in zip(ts, pxs):
        if t0w <= t <= now + 5:
            vals.append(p)
    if last_px:
        vals.append(last_px)
    if not vals:
        return 0.0, 1.0
    lo, hi = min(vals), max(vals)
    if hi <= lo:
        hi = lo + 1.0
    pad = max((hi - lo) * (1.0 / 0.90 - 1.0) / 2.0, abs(hi) * 0.0006, 8.0)
    return lo - pad, hi + pad


def place_ends(entries: list[dict], lo: float, hi: float, ch: float = 200.0) -> list[dict]:
    for e in entries:
        e["px"] = ch * (hi - e["v"]) / (hi - lo) if hi > lo else ch / 2
        e["at"] = e["px"]
    ord_ = sorted(entries, key=lambda e: e["px"])
    gap = 16.0
    for i in range(1, len(ord_)):
        if ord_[i]["at"] - ord_[i - 1]["at"] < gap:
            ord_[i]["at"] = ord_[i - 1]["at"] + gap
    if ord_ and ord_[-1]["at"] > ch - 7:
        over = ord_[-1]["at"] - (ch - 7)
        for e in ord_:
            e["at"] -= over
    if ord_ and ord_[0]["at"] < 7:
        shift = 7 - ord_[0]["at"]
        for e in ord_:
            e["at"] += shift
        for i in range(1, len(ord_)):
            if ord_[i]["at"] - ord_[i - 1]["at"] < gap:
                ord_[i]["at"] = ord_[i - 1]["at"] + gap
    return entries


def render_frame(doc: dict) -> tuple[str, str, str]:
    """Return (svg inner, labels html, label css). Path cloud from T, faded to +1h."""
    now = _parse_iso_ts(doc["generated_utc"]) if doc.get("generated_utc") else time.time()
    if doc.get("realized", {}).get("last_t"):
        lt = float(doc["realized"]["last_t"])
        if abs(lt - now) < 5:
            now = lt
    rounds = doc.get("rounds") or []
    real = doc.get("realized") or {}
    ts = real.get("t") or []
    pxs = real.get("px") or []
    last_px = real.get("last_px") or (pxs[-1] if pxs else 0)
    last_t = real.get("last_t") or (ts[-1] if ts else now)
    newest = rounds[-1] if rounds else None
    lo, hi = y_bounds(rounds, ts, pxs, now, last_px)
    parts: list[str] = []
    if newest:
        T = newest["T"]
        horizon = T + int(newest.get("horizon_s") or HORIZON_S)
        xT = max(0.0, min(float(VIEW_W), x_of(T, now, T)))
        xE = max(xT + 1.0, min(float(VIEW_W), x_of(horizon, now, T)))
        parts.append(
            "<defs>"
            f'<linearGradient id="ftFadeP" gradientUnits="userSpaceOnUse" x1="{xT:.1f}" y1="0" x2="{xE:.1f}" y2="0">'
            '<stop offset="0" stop-color="#b7c49a" stop-opacity="0.22"/>'
            '<stop offset="0.94" stop-color="#b7c49a" stop-opacity="0.20"/>'
            '<stop offset="1" stop-color="#b7c49a" stop-opacity="0.18"/>'
            "</linearGradient>"
            f'<linearGradient id="ftFadePhi" gradientUnits="userSpaceOnUse" x1="{xT:.1f}" y1="0" x2="{xE:.1f}" y2="0">'
            '<stop offset="0" stop-color="#c0d496" stop-opacity="0.42"/>'
            '<stop offset="0.94" stop-color="#c0d496" stop-opacity="0.38"/>'
            '<stop offset="1" stop-color="#c0d496" stop-opacity="0.34"/>'
            "</linearGradient>"
            f'<linearGradient id="ftFadeMed" gradientUnits="userSpaceOnUse" x1="{xT:.1f}" y1="0" x2="{xE:.1f}" y2="0">'
            '<stop offset="0" stop-color="#b1b1b1" stop-opacity="0.70"/>'
            '<stop offset="0.94" stop-color="#b1b1b1" stop-opacity="0.62"/>'
            '<stop offset="1" stop-color="#b1b1b1" stop-opacity="0.55"/>'
            "</linearGradient>"
            f'<linearGradient id="ftVert" gradientUnits="userSpaceOnUse" x1="0" y1="{-BLEED_VB:.1f}" x2="0" y2="{VIEW_H + BLEED_VB:.1f}">'
            '<stop offset="0" stop-color="#fff" stop-opacity="0"/>'
            f'<stop offset="{BLEED_VB / (VIEW_H + 2 * BLEED_VB):.4f}" stop-color="#fff" stop-opacity="1"/>'
            f'<stop offset="{(BLEED_VB + VIEW_H) / (VIEW_H + 2 * BLEED_VB):.4f}" stop-color="#fff" stop-opacity="1"/>'
            '<stop offset="1" stop-color="#fff" stop-opacity="0"/>'
            "</linearGradient>"
            f'<mask id="ftBleed" maskUnits="userSpaceOnUse" x="-20" y="{-BLEED_VB:.1f}" width="{VIEW_W + 40}" height="{VIEW_H + 2 * BLEED_VB:.1f}">'
            f'<rect x="-20" y="{-BLEED_VB:.1f}" width="{VIEW_W + 40}" height="{VIEW_H + 2 * BLEED_VB:.1f}" fill="url(#ftVert)"/>'
            "</mask>"
            "</defs>"
        )
        if 0.0 < xT < float(VIEW_W):
            parts.append(
                f'<line x1="{xT:.1f}" y1="0" x2="{xT:.1f}" y2="{VIEW_H}" class="ftAnchor"/>'
            )
        step = newest.get("step_s") or STEP_S
        ens = newest["ensemble"]
        n = len(ens["p50"])
        times = [T + k * step for k in range(n)]
        cloud = newest.get("paths") or doc.get("paths") or []
        inner: list[str] = []
        for i, path in enumerate(cloud):
            pts = visible_points(times[: len(path)], path, now, t_min=T, T=T)
            d = svg_poly_xy(pts, lo, hi)
            if not d:
                continue
            cls = "ftP hi" if (i % 8 == 0) else "ftP"
            inner.append(f'<path d="{d}" class="{cls}"/>')
        p50 = visible_points(times, ens["p50"], now, t_min=T, T=T)
        d50 = svg_poly_xy(p50, lo, hi)
        if d50:
            inner.append(f'<path d="{d50}" class="hsLine b ftMed"/>')
        parts.append(f'<g class="ftFan" mask="url(#ftBleed)">{"".join(inner)}</g>')
    if pxs and ts:
        r_times = list(ts)
        r_vals = list(pxs)
        if last_t and last_px:
            if r_times[-1] < last_t:
                r_times.append(last_t)
                r_vals.append(last_px)
            else:
                r_vals[-1] = last_px
                r_times[-1] = last_t
        if last_px and now > r_times[-1] and (now - r_times[-1]) < 8:
            r_times.append(now)
            r_vals.append(last_px)
        rpts = visible_points(r_times, r_vals, now, T=(newest["T"] if newest else None))
        d = svg_poly_xy(rpts, lo, hi)
        if d:
            parts.append(f'<path d="{d}" class="hsLine"/>')
    entries = []
    if newest:
        ens = newest["ensemble"]
        entries.append({"v": ens["p90"][-1], "cls": "hsB", "ft": "p90", "text": fmt_price(ens["p90"][-1])})
        entries.append({"v": ens["p50"][-1], "cls": "hsB", "ft": "median", "text": fmt_price(ens["p50"][-1])})
        entries.append({"v": ens["p10"][-1], "cls": "hsB", "ft": "p10", "text": fmt_price(ens["p10"][-1])})
    if last_px:
        entries.append({"v": last_px, "cls": "hsA", "ft": "live", "text": fmt_price(last_px)})
    placed = place_ends(entries, lo, hi, CH_PX)
    Tw = newest["T"] if newest else None
    t0w, t1w = domain(now, Tw)
    head_t = last_t if last_t and (now - last_t) >= 8 else now
    x_now = max(0.0, min(1.0, (head_t - t0w) / (t1w - t0w)))
    dot_top = f"{(100 * (hi - last_px) / (hi - lo)) if last_px and hi > lo else 50:.2f}%"
    labels = [
        '<i class="hsDot" aria-hidden="true"></i>',
        '<i class="ftHeadDot" aria-hidden="true"></i>',
    ] + [
        f'<span class="hsVal{" " + e["cls"] if e["cls"] else ""}" data-ft="{e["ft"]}">{e["text"]}</span>'
        for e in placed
    ]
    css = [
        f"#forecasts .hsDot{{top:{dot_top}}}",
        f"#forecasts .ftHeadDot{{left:calc((100% - var(--ft-gutter, 56px)) * {x_now:.4f});top:{dot_top}}}",
    ] + [
        f'#forecasts .hsVal[data-ft="{e["ft"]}"]{{top:{(100 * e["at"] / CH_PX):.2f}%}}'
        for e in placed
    ]
    return "".join(parts), "".join(labels), "".join(css)


def html_fragment(doc: dict, svg: str, labels: str, t0: str, t1: str, aria: str) -> str:
    seed = json.dumps(doc, separators=(",", ":")).replace("<", "\\u003c")
    return (
        f'<div class="ftKicker"><span data-ft="asset">BTC</span><span data-ft="comp">1h</span></div>\n'
        f'<div class="hsChart ftChart" role="img" aria-label="{aria}">\n'
        f'<svg class="ftStatic" viewBox="0 0 1000 240" preserveAspectRatio="none" aria-hidden="true" focusable="false">{svg}</svg>\n'
        f'<canvas class="ftLive" width="1000" height="240" aria-hidden="true"></canvas>\n'
        f'<canvas class="ftHover" width="1000" height="240" aria-hidden="true"></canvas>\n'
        f'<div class="ftTip" hidden role="status"></div>\n'
        f"{labels}\n"
        f"</div>\n"
        f'<div class="hsAxis"><span data-ft="t0">{t0}</span><span data-ft="t1">{t1}</span></div>\n'
        f'<script type="application/json" id="hero-seed">{seed}</script>\n'
    )


def patch_index(index: Path, fragment: str) -> bool:
    if not index.is_file():
        return False
    text = index.read_text(encoding="utf-8")
    start, end = "<!--HERO_LIVE_START-->", "<!--HERO_LIVE_END-->"
    i, j = text.find(start), text.find(end)
    if i < 0 or j < 0 or j <= i:
        return False
    new = text[: i + len(start)] + "\n" + fragment + text[j:]
    if new == text:
        return True
    leak_check(fragment)
    encoded = new.encode("utf-8")
    with open(index, "r+b") as f:
        f.write(encoded)
        f.truncate()
        f.flush()
        os.fsync(f.fileno())
    return True


# ---------------- websocket loops ----------------

def _parse_iso_ts(s: str) -> float:
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()
    except Exception:
        return time.time()


def run_coinbase(book: PriceBook, stop: threading.Event) -> None:
    def on_message(ws, message: str):
        try:
            m = json.loads(message)
        except Exception:
            return
        if m.get("type") != "ticker" or m.get("product_id") != "BTC-USD":
            return
        try:
            px = float(m["price"])
        except (KeyError, TypeError, ValueError):
            return
        t = _parse_iso_ts(m["time"]) if m.get("time") else time.time()
        book.ingest(t, px, "coinbase")

    def on_open(ws):
        ws.send(json.dumps({
            "type": "subscribe",
            "product_ids": ["BTC-USD"],
            "channels": ["ticker"],
        }))

    def on_error(ws, err):
        sys.stderr.write(f"coinbase ws: {err}\n")

    while not stop.is_set():
        try:
            ws = websocket.WebSocketApp(
                COINBASE_WS,
                on_message=on_message,
                on_open=on_open,
                on_error=on_error,
            )
            ws.run_forever(sslopt={"cert_reqs": ssl.CERT_REQUIRED}, ping_interval=20, ping_timeout=10)
        except Exception as e:
            sys.stderr.write(f"coinbase ws loop: {e}\n")
        if stop.is_set():
            break
        time.sleep(2)


def run_kraken(book: PriceBook, stop: threading.Event) -> None:
    def on_message(ws, message: str):
        try:
            m = json.loads(message)
        except Exception:
            return
        if not isinstance(m, list) or len(m) < 4:
            return
        if m[-2] != "ticker" or m[-1] not in ("XBT/USD", "BTC/USD"):
            return
        try:
            px = float(m[1]["c"][0])
        except Exception:
            return
        book.ingest(time.time(), px, "kraken")

    def on_open(ws):
        ws.send(json.dumps({
            "event": "subscribe",
            "pair": ["XBT/USD"],
            "subscription": {"name": "ticker"},
        }))

    while not stop.is_set():
        try:
            ws = websocket.WebSocketApp(KRAKEN_WS, on_message=on_message, on_open=on_open)
            ws.run_forever(sslopt={"cert_reqs": ssl.CERT_REQUIRED}, ping_interval=20, ping_timeout=10)
        except Exception as e:
            sys.stderr.write(f"kraken ws loop: {e}\n")
        if stop.is_set():
            break
        time.sleep(3)


# ---------------- publish ----------------

def needed_backfill_start(now: float) -> int:
    newest = last_closed_round(now)
    oldest = newest - (N_FANS - 1) * ROUND_STRIDE_S
    return int(oldest - 60)


def build_doc(rounds: list[dict], book: PriceBook, now: float) -> dict:
    t0 = now - LOOKBACK_S
    snap = book.snapshot(t0, now)
    newest = rounds[-1] if rounds else None
    doc = {
        "schema": SCHEMA,
        "kind": "live_ensemble",
        "generated_utc": iso(now),
        "asset": "BTC",
        "competition": "1h",
        "quote": "USD",
        "price_source": snap["source"] or "coinbase",
        "bar_s": BAR_S,
        "lookback_s": LOOKBACK_S,
        "lookahead_s": LOOKAHEAD_S,
        "rounds": rounds,
        "realized": {
            "bar_s": BAR_S,
            "t0": snap["t0"],
            "t": snap["t"],
            "px": snap["px"],
            "last_t": snap["last_t"],
            "last_px": snap["last_px"],
        },
    }
    if newest:
        doc["n_miners"] = newest["n_miners"]
        doc["round_start_utc"] = newest["round_start_utc"]
        if newest.get("paths"):
            doc["paths"] = newest["paths"]
            doc["n_paths"] = int(newest.get("n_paths") or len(newest["paths"]))
        if newest.get("cdf"):
            doc["cdf"] = newest["cdf"]
        # Older rounds keep quantiles only — drop any leftover path arrays.
        slim = []
        for i, r in enumerate(rounds):
            if i == len(rounds) - 1:
                slim.append(r)
            else:
                slim.append({k: v for k, v in r.items() if k not in ("paths", "n_paths", "ret_miners", "ret_cdf", "ret", "cdf")})
        doc["rounds"] = slim
    return doc


def publish(hero_dir: Path, index: Path | None, doc: dict) -> None:
    blob = json.dumps(doc, separators=(",", ":"))
    leak_check(blob)
    atomic_write(hero_dir / "live.json", blob + "\n")
    svg, labels, css = render_frame(doc)
    now = _parse_iso_ts(doc["generated_utc"])
    newest = (doc.get("rounds") or [None])[-1] if doc.get("rounds") else None
    Tw = newest["T"] if newest else None
    t0w, t1w = domain(now, Tw)
    t0s = dmon(t0w) + " " + hm(t0w)
    t1s = stamp(t1w)
    last = (doc.get("realized") or {}).get("last_px")
    aria = f"BTC 1h live ensemble and spot, {fmt_price(last) if last else ''}"
    frag = html_fragment(doc, svg, labels, t0s, t1s, aria)
    leak_check(frag)
    leak_check(css)
    atomic_write(hero_dir / "live-labels.css", css + "\n")
    atomic_write(
        hero_dir / "live.svg",
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 240" preserveAspectRatio="none">{svg}</svg>\n',
    )
    if index:
        try:
            patch_index(index, frag)
        except OSError as e:
            sys.stderr.write(f"index patch skipped: {e}\n")


def write_tick(hero_dir: Path, book: PriceBook) -> None:
    with book.lock:
        t, px, src = book.last_t, book.last_px, book.source
        if (not px or not t) and book.bars:
            te = max(book.bars)
            bt, bpx = book.bars[te]
            if bpx and (not t or bt >= t):
                t, px = bt, bpx
                src = src or "bar"
    if not px:
        return
    blob = json.dumps({"t": t, "px": rprice(px), "src": src or "coinbase"}, separators=(",", ":"))
    leak_check(blob)
    atomic_write(hero_dir / "btc-tick.json", blob + "\n")


def log(msg: str) -> None:
    sys.stderr.write(f"hero-live: {msg}\n")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--spool", default="/srv/sn50/spool", type=Path)
    ap.add_argument("--www-hero", default="/var/www/sn50/hero", type=Path)
    ap.add_argument("--site-index", default="/var/www/sn50-site/index.html", type=Path)
    ap.add_argument("--no-index", action="store_true")
    ap.add_argument("--report-T", type=int, default=0, help="also report anchor before/after for this T")
    args = ap.parse_args()
    hero_dir: Path = args.www_hero
    index = None if args.no_index else args.site_index
    book = PriceBook()
    now = time.time()
    t0_bf = needed_backfill_start(now)
    backfill_into(book, t0_bf, int(now) + 5)
    rounds = load_rounds(args.spool, book, now)
    # reports
    want = last_closed_round(now)
    if rounds:
        report_anchor(args.spool, book, rounds[-1]["T"])
    report_ts = {want}
    if args.report_T:
        report_ts.add(int(args.report_T))
    # Always also try 16:45Z on 2026-12-04 if present (the observed bug sample).
    sample = int(datetime(2026, 12, 4, 16, 45, tzinfo=timezone.utc).timestamp())
    if (args.spool / "1h" / str(sample) / "BTC").is_dir() and sample not in {r["T"] for r in rounds}:
        report_ts.add(sample)
    for t in sorted(report_ts):
        if not rounds or t != rounds[-1]["T"]:
            # already reported newest
            if (args.spool / "1h" / str(t) / "BTC").is_dir():
                report_anchor(args.spool, book, t)
    if rounds:
        doc = build_doc(rounds, book, now)
        publish(hero_dir, index, doc)
        last = (doc["realized"]["last_px"] if doc.get("realized") else None)
        log(
            f"rounds={','.join(iso(r['T']) for r in rounds)} "
            f"miners={[r['n_miners'] for r in rounds]} last={last} src={book.source or 'backfill'} bars={len(book.bars)}"
        )
    else:
        log(f"no ensemble yet for T={iso(want)}")
        if args.once:
            return 1
    if args.once:
        return 0 if rounds else 1

    stop = threading.Event()
    cb = threading.Thread(target=run_coinbase, args=(book, stop), name="cb-ws", daemon=True)
    cb.start()
    kraken_started = False
    last_json = 0.0
    last_newest = rounds[-1]["T"] if rounds else 0
    last_ens_try = time.time()
    cached = {r["T"]: r for r in rounds}

    try:
        while True:
            time.sleep(1.0 / TICK_HZ)
            now = time.time()
            write_tick(hero_dir, book)
            book.prune(now)
            if not kraken_started and book.last_t and (now - book.last_t) > 20:
                threading.Thread(target=run_kraken, args=(book, stop), name="kr-ws", daemon=True).start()
                kraken_started = True
            elif not kraken_started and not book.last_t and (now - last_ens_try) > 20:
                threading.Thread(target=run_kraken, args=(book, stop), name="kr-ws", daemon=True).start()
                kraken_started = True
            want = last_closed_round(now)
            if (want not in cached) and (now - last_ens_try) >= 2:
                last_ens_try = now
                got = ensemble_for(args.spool, want)
                if not got:
                    if now - want >= 8:
                        # fall back: refresh whatever we can
                        fresh = load_rounds(args.spool, book, now)
                        if fresh:
                            cached = {r["T"]: r for r in fresh}
                            last_newest = fresh[-1]["T"]
                            last_json = 0
                            log(f"refreshed rounds {[iso(r['T']) for r in fresh]}")
                else:
                    P_T = book.price_at(want)
                    if not P_T:
                        # just closed; last trade should be in the book
                        P_T = book.last_px
                    anchored = anchor_round(got, P_T) if P_T else None
                    if anchored:
                        cached[want] = strip_private(anchored)
                        # drop older than N_FANS; only the newest keeps sample paths
                        keep = sorted(cached)[-N_FANS:]
                        cached = {t: cached[t] for t in keep}
                        for t in list(cached):
                            if t != want and "paths" in cached[t]:
                                cached[t] = {k: v for k, v in cached[t].items() if k not in ("paths", "n_paths", "ret_miners")}
                        last_newest = want
                        last_json = 0
                        log(f"new round T={iso(want)} miners={got['n_miners']} anchor={anchored['anchor_px']}")
            elif (now - last_ens_try) >= ENSEMBLE_RETRY_S and len(cached) < N_FANS:
                last_ens_try = now
                fresh = load_rounds(args.spool, book, now)
                if fresh:
                    cached = {r["T"]: r for r in fresh}
                    last_newest = fresh[-1]["T"]
            if cached and (now - last_json) >= LIVE_JSON_EVERY_S:
                try:
                    rounds = [cached[t] for t in sorted(cached)]
                    doc = build_doc(rounds, book, now)
                    publish(hero_dir, index, doc)
                    last_json = now
                except Exception:
                    traceback.print_exc()
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
    return 0


if __name__ == "__main__":
    sys.exit(main())
