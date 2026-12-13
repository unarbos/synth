"""Epistula v2 signing / verification (sr25519 hotkeys)."""
import hashlib
import time
import uuid

from bittensor_wallet import Keypair


def message(body: bytes, uid: str, ts_ms: int, signed_for: str) -> str:
    return f"{hashlib.sha256(body).hexdigest()}.{uid}.{ts_ms}.{signed_for}"


def sign_headers(kp: Keypair, body: bytes, signed_for: str, ts_ms: int | None = None,
                 req_uuid: str | None = None) -> dict:
    ts_ms = int(time.time() * 1000) if ts_ms is None else ts_ms
    req_uuid = req_uuid or str(uuid.uuid4())
    sig = kp.sign(message(body, req_uuid, ts_ms, signed_for).encode())
    return {
        "Epistula-Version": "2",
        "Epistula-Timestamp": str(ts_ms),
        "Epistula-Uuid": req_uuid,
        "Epistula-Signed-By": kp.ss58_address,
        "Epistula-Signed-For": signed_for,
        "Epistula-Request-Signature": "0x" + sig.hex(),
    }


def verify(ss58: str, body_sha256_hex: str, uid: str, ts_ms: int, signed_for: str, sig_hex: str) -> bool:
    try:
        sig = bytes.fromhex(sig_hex[2:] if sig_hex.startswith("0x") else sig_hex)
        msg = f"{body_sha256_hex}.{uid}.{ts_ms}.{signed_for}".encode()
        return bool(Keypair(ss58_address=ss58).verify(msg, sig))
    except Exception:
        return False
