"""Submission ingest: POST /v1/submit (Epistula v2), GET /v1/health.

Runs behind nginx (TLS, per-IP rate limit, 2 MB body cap). Holds no validator key.
Rejection order follows spec §6.5 (cheap first):
  headers -> registered hotkey -> signed_for + timestamp skew -> prompt window
  -> pre-signature (hotkey, IP) bucket -> UUID replay -> body caps/gunzip/sha256
  -> sr25519 signature -> post-signature quotas -> body/header match + Synth format
  validation -> fsync to spool -> signed receipt.
"""
import gzip
import hashlib
import os
import shutil
import time
import zlib
from datetime import datetime, timezone

import orjson
import redis.asyncio as aioredis
import zstandard
from bittensor_wallet import Keypair
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from synth.simulation_input import SimulationInput
from synth.validator.response_validation_v2 import validate_responses_with_paths, CORRECT

from sn50 import config as C
from sn50.epistula import verify
from sn50.submission_rules import skew_ok

R = aioredis.Redis(unix_socket_path=os.environ.get("SN50_REDIS_SOCK", "/run/redis/redis-server.sock"))
ZSTD = zstandard.ZstdCompressor(level=1)
VALIDATOR_SS58 = C.VALIDATOR_SS58_FILE.read_text().strip()
RECEIPT_KP = Keypair.create_from_mnemonic((C.KEYS_DIR / "receipt.mnemonic").read_text().strip())

_reg = {"mtime": 0.0, "checked": 0.0, "map": {}}
_disk = {"checked": 0.0, "ok": True}


def registered() -> dict:
    now = time.monotonic()
    if now - _reg["checked"] > 2:
        _reg["checked"] = now
        m = {}
        try:
            mt = max(C.REGISTERED_FILE.stat().st_mtime,
                     C.TEST_ALLOWLIST_FILE.stat().st_mtime if C.TEST_ALLOWLIST_FILE.exists() else 0)
            if mt != _reg["mtime"]:
                m.update(C.load_json(C.REGISTERED_FILE, {}).get("hotkeys", {}))
                if C.TEST_MODE:
                    for hk, v in C.load_json(C.TEST_ALLOWLIST_FILE, {}).items():
                        m.setdefault(hk, v)
                _reg["map"], _reg["mtime"] = m, mt
        except FileNotFoundError:
            pass
    return _reg["map"]


def spool_ok() -> bool:
    now = time.monotonic()
    if now - _disk["checked"] > 5:
        _disk["checked"] = now
        u = shutil.disk_usage(C.SPOOL)
        _disk["ok"] = u.used / u.total < 0.95
    return _disk["ok"]


def err(status: int, code: str, detail: str = "", headers: dict | None = None) -> JSONResponse:
    return JSONResponse({"code": code, "detail": detail}, status_code=status, headers=headers)


def synth_headers(asset: str | None = None) -> dict[str, str]:
    """Expose asset to nginx access logs via $upstream_http_x_synth_asset."""
    return {"X-Synth-Asset": asset} if asset else {}


async def health(request: Request):
    return JSONResponse({"ok": True, "validator": VALIDATOR_SS58, "test_mode": C.TEST_MODE,
                         "server_time_ms": int(time.time() * 1000), "spool_ok": spool_ok()})


async def submit(request: Request):
    h = request.headers
    # arrival = when nginx finished receiving the body (trusted: only nginx reaches us)
    arr_ms = h.get("x-arrival-ms")
    arrival_ns = int(round(float(arr_ms) * 1000)) * 1_000_000 if arr_ms else time.time_ns()  # nginx $msec = seconds.millis
    ip = h.get("x-real-ip", request.client.host if request.client else "?")

    # 1. headers
    try:
        comp_name = h["x-synth-competition"]
        comp = C.COMPS[comp_name]
        if h["epistula-version"] != "2":
            return err(400, "bad_headers", "Epistula-Version must be 2")
        ts_ms = int(h["epistula-timestamp"])
        req_uuid = h["epistula-uuid"]
        hotkey = h["epistula-signed-by"]
        signed_for = h["epistula-signed-for"]
        sig = h["epistula-request-signature"]
        t_iso = h["x-synth-start-time"]
        T_dt = datetime.fromisoformat(t_iso)
        if T_dt.tzinfo is None:
            return err(400, "bad_headers", "X-Synth-Start-Time needs +00:00")
        T = int(T_dt.timestamp())
        clen = int(h.get("content-length", "0"))
    except (KeyError, ValueError):
        return err(400, "bad_headers", "missing or malformed Epistula/X-Synth headers")
    enc = h.get("content-encoding", "identity").lower()
    if enc not in ("gzip", "identity"):
        return err(400, "bad_headers", "Content-Encoding must be gzip or identity")
    if comp.gzip_required and enc != "gzip":
        return err(400, "bad_headers", "gzip required for 24h")
    cap = comp.max_body_gzip if enc == "gzip" else comp.max_body_plain
    if clen <= 0 or clen > cap:
        return err(413, "too_large", f"Content-Length cap {cap}")

    # 2. registered hotkey
    ident = registered().get(hotkey)
    if ident is None:
        return err(403, "unregistered", "hotkey not registered on netuid 50")

    # 3. signed_for + timestamp skew
    if signed_for != VALIDATOR_SS58:
        return err(400, "wrong_validator", "Epistula-Signed-For must be this validator")
    if not skew_ok(arrival_ns // 1_000_000, ts_ms, h.get("x-upload-s"), C.EPISTULA_MAX_SKEW_MS):
        return err(400, "stale", "Epistula-Timestamp more than 10 s from server clock")

    # 4. prompt window
    if T % 60 or not (T - comp.window_before_s <= arrival_ns / 1e9 < T):
        return err(409, "outside_window", f"accept window is [T-{comp.window_before_s}s, T)")

    # 5. pre-signature bucket per (hotkey, IP), 6. UUID replay
    minute = int(time.time()) // 60
    k5 = f"pre:{hotkey}:{ip}:{minute}"
    async with R.pipeline(transaction=False) as p:
        p.incr(k5)
        p.expire(k5, 120)
        p.set(f"uuid:{req_uuid}", 1, nx=True, ex=600)
        n_pre, _, fresh = await p.execute()
    if n_pre > C.PRE_SIG_PER_HOTKEY_IP_MIN:
        return err(429, "rate_limited", "per (hotkey, IP) limit")
    if not fresh:
        return err(409, "replay", "Epistula-Uuid already used")

    # 7. body with caps, gunzip with decompressed cap, sha256
    raw = await request.body()
    if len(raw) > cap:
        return err(413, "too_large", "body over cap")
    if enc == "gzip":
        try:
            d = zlib.decompressobj(16 + zlib.MAX_WBITS)
            body = d.decompress(raw, comp.max_decoded + 1)
            if len(body) > comp.max_decoded or d.unconsumed_tail:
                return err(413, "too_large", "decoded body over cap")
        except zlib.error:
            return err(400, "bad_gzip", "invalid gzip")
    else:
        body = raw
    sha = hashlib.sha256(body).hexdigest()

    # 8. signature
    if not verify(hotkey, sha, req_uuid, ts_ms, signed_for, sig):
        return err(401, "bad_signature", "sr25519 signature does not verify")

    # 10a. parse + body/header match (needed for the per-asset quota)
    try:
        doc = orjson.loads(body)
        si = doc["simulation_input"]
        asset = si["asset"]
        if (doc.get("v") != 1 or doc.get("netuid") != C.NETUID
                or int(datetime.fromisoformat(si["start_time"]).timestamp()) != T
                or si["time_increment"] != comp.time_increment
                or si["time_length"] != comp.time_length
                or si["num_simulations"] != C.NUM_SIMULATIONS
                or doc.get("miner_timestamp_ms") != ts_ms):
            return err(400, "body_header_mismatch", "body does not match headers/prompt", headers=synth_headers(asset))
    except Exception:
        return err(400, "bad_json", "body is not the expected JSON object")
    if not C.on_grid(comp_name, asset, T):
        return err(409, "outside_window", f"{asset} is not due at {t_iso} for {comp_name}", headers=synth_headers(asset))

    # 9. post-signature quotas
    kq = f"q:{hotkey}:{comp_name}:{asset}:{T}"
    km = f"m:{hotkey}:{minute}"
    async with R.pipeline(transaction=False) as p:
        p.incr(kq)
        p.expire(kq, 600)
        p.incr(km)
        p.expire(km, 120)
        nq, _, nm, _ = await p.execute()
    if nq > C.MAX_PER_PROMPT:
        return err(409, "duplicate", "one submission per hotkey per round: the first accepted one counts", headers=synth_headers(asset))
    if nm > C.MAX_PER_HOTKEY_MIN:
        await R.decr(kq)   # not accepted: does not use the round's slot
        return err(429, "quota", "max 40 per minute per hotkey", headers=synth_headers(asset))

    # 10b. Synth format validation (unchanged reference code)
    try:
        fmt, _ = validate_responses_with_paths(
            doc.get("simulation_output"),
            SimulationInput(asset=asset, start_time=T_dt.isoformat(), time_increment=comp.time_increment,
                            time_length=comp.time_length, num_simulations=C.NUM_SIMULATIONS),
            "0")
    except Exception as e:  # malformed beyond what the validator handles
        fmt = f"validation error: {type(e).__name__}"

    # 11. spool (fsync) then receipt
    if not spool_ok():
        await R.decr(kq)   # not accepted: the miner may retry this round
        return err(503, "unavailable", "spool unhealthy", headers=synth_headers(asset))
    receipt_msg = f"{sha}.{arrival_ns}.{hotkey}.{comp_name}.{asset}.{T}"
    receipt_sig = "0x" + RECEIPT_KP.sign(receipt_msg.encode()).hex()
    d = C.SPOOL / comp_name / str(T) / asset
    d.mkdir(parents=True, exist_ok=True)
    stem = f"{arrival_ns}_{hotkey}_{req_uuid[:8]}"
    meta = {
        "hotkey": hotkey, "uid": ident.get("uid"), "coldkey": ident.get("coldkey"),
        "source": ident.get("source"), "competition": comp_name, "asset": asset, "start_time": T,
        "epistula_timestamp_ms": ts_ms, "epistula_uuid": req_uuid, "signed_for": signed_for,
        "signature": sig, "arrival_ts_ns": arrival_ns, "body_sha256": sha,
        "content_encoding": enc, "format_validation": fmt, "receipt_sig": receipt_sig, "ip_hash":
        hashlib.sha256(ip.encode()).hexdigest()[:12],
    }
    C.atomic_write(d / f"{stem}.body.zst", ZSTD.compress(body))
    C.atomic_write(d / f"{stem}.meta.json", orjson.dumps(meta))
    return JSONResponse({"receipt": {
        "arrival_ts_ns": arrival_ns, "body_sha256": sha,
        "prompt": {"competition": comp_name, "asset": asset, "start_time": t_iso},
        "format_validation": fmt if fmt == CORRECT else f"INVALID: {fmt}",
        "receipt_msg": receipt_msg, "receipt_sig": receipt_sig,
        "receipt_pubkey": RECEIPT_KP.ss58_address}}, status_code=202, headers=synth_headers(asset))


app = Starlette(routes=[Route("/v1/submit", submit, methods=["POST"]),
                        Route("/v1/health", health, methods=["GET"])])
