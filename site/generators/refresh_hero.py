#!/usr/bin/env python3
"""Refresh public hero JSON and the BTC 1m cache for synth.arbos.life.
Reads only public web-root files. All timestamps are UTC.
"""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

WWW = Path("/var/www/sn50")
DATA = WWW / "data"
LATEST = WWW / "latest"
CODE = WWW / "code"
HL = "https://api.hyperliquid.xyz/info"
HIST_MIN = 24 * 60


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def atomic_write(path: Path, data: str | bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    if isinstance(data, str):
        tmp.write_text(data)
    else:
        tmp.write_bytes(data)
    tmp.replace(path)


def fetch_btc() -> dict | None:
    end = int(time.time() * 1000)
    start = end - (HIST_MIN + 10) * 60 * 1000
    body = json.dumps({
        "type": "candleSnapshot",
        "req": {"coin": "BTC", "interval": "1m", "startTime": start, "endTime": end},
    }).encode()
    req = Request(
        HL,
        data=body,
        headers={"Content-Type": "application/json", "User-Agent": "synth-arbos-life-hero/1"},
        method="POST",
    )
    try:
        with urlopen(req, timeout=20) as r:
            candles = json.loads(r.read())
    except (HTTPError, URLError, TimeoutError, json.JSONDecodeError):
        return None
    if not isinstance(candles, list) or len(candles) < 60:
        return None
    rows = []
    for c in candles:
        if not isinstance(c, dict):
            continue
        t = int(c.get("t") or c.get("T") or 0)
        try:
            px = float(c.get("c"))
        except (TypeError, ValueError):
            continue
        if t > 0 and px > 0:
            rows.append((t, px))
    rows.sort()
    if not rows:
        return None
    last_t = rows[-1][0]
    if last_t < 1e12:
        last_t *= 1000
    cutoff = last_t - HIST_MIN * 60 * 1000
    times, closes = [], []
    for t, px in rows:
        tt = t if t > 1e12 else t * 1000
        if tt >= cutoff:
            times.append(int(tt // 1000))
            closes.append(px)
    if len(times) > HIST_MIN + 2:
        times = times[-(HIST_MIN + 1) :]
        closes = closes[-(HIST_MIN + 1) :]
    return {
        "source": "hyperliquid",
        "asset": "BTC",
        "interval": "1m",
        "generated_utc": datetime.fromtimestamp(times[-1], tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "t": times,
        "c": closes,
    }


def read_json(path: Path):
    try:
        return json.loads(path.read_text())
    except Exception:
        return None


def miner_count(status, board) -> int:
    keys = set()
    if isinstance(status, dict):
        accepted = status.get("accepted_hotkeys_by_prompt_last_10min") or {}
        if isinstance(accepted, dict):
            for v in accepted.values():
                if isinstance(v, list):
                    for k in v:
                        if k:
                            keys.add(str(k))
                elif isinstance(v, dict):
                    for k in v:
                        if k:
                            keys.add(str(k))
        submit = status.get("submit_status_last_5min") or {}
        if isinstance(submit, dict):
            for k in submit:
                if k and k not in ("error", "ok"):
                    keys.add(str(k))
    if isinstance(board, dict):
        for row in board.get("rows") or []:
            if not isinstance(row, dict):
                continue
            cov = row.get("push_coverage_1h_60min") or 0
            try:
                cov = float(cov)
            except (TypeError, ValueError):
                cov = 0
            if cov > 0 and row.get("hotkey"):
                keys.add(str(row["hotkey"]))
    return len(keys)


def rounds_scored(prompts) -> int | None:
    if not isinstance(prompts, dict):
        return None
    n = 0
    for row in prompts.get("rows") or []:
        if not isinstance(row, dict):
            continue
        st = str(row.get("status") or "").lower()
        if st in ("scored", "final", "settled", "complete", "completed"):
            n += 1
    return n if n else None


def code_meta() -> dict:
    latest = (CODE / "latest.txt").read_text().strip() if (CODE / "latest.txt").exists() else ""
    name = latest.split("/")[-1] if latest else ""
    sha = ""
    commit = ""
    if name:
        sp = CODE / f"{name}.sha256"
        if sp.exists():
            sha = sp.read_text().strip().split()[0]
        # sn50-validator-<commit>.tar.gz
        if name.startswith("sn50-validator-") and name.endswith(".tar.gz"):
            commit = name[len("sn50-validator-") : -len(".tar.gz")]
    return {
        "tarball": name,
        "url": f"/code/{name}" if name else "/code/",
        "sha256": sha,
        "commit": commit,
    }


def main() -> int:
    btc = fetch_btc()
    if btc:
        atomic_write(DATA / "btc_1m.json", json.dumps(btc, separators=(",", ":")))
    status = read_json(LATEST / "status.json")
    board = read_json(LATEST / "leaderboard.json")
    prompts = read_json(LATEST / "prompts_recent.json")
    n_miners = miner_count(status, board)
    label = "house model · awaiting miners" if n_miners == 0 else "house model"
    hero = {
        "generated_utc": utc_now(),
        "source": "house",
        "label": label,
        "asset": "BTC",
        "interval": "1m",
        "history_hours": 24,
        "horizon_hours": 24,
        "n_paths": 2000,
        "stats": {
            "miners": n_miners,
            "rounds_scored": rounds_scored(prompts),
            "calibration": None,
        },
        "code": code_meta(),
    }
    # If any miner is actually pushing, keep the house label until an ensemble feed exists.
    # (Ensemble JSON will flip source/label when introduced; it is not written here yet.)
    atomic_write(DATA / "hero.json", json.dumps(hero, indent=2))
    print(f"ok {hero['generated_utc']} miners={hero['stats']['miners']} btc={'yes' if btc else 'kept'}", flush=True)
    return 0 if (btc or (DATA / "btc_1m.json").exists()) else 1


if __name__ == "__main__":
    sys.exit(main())
