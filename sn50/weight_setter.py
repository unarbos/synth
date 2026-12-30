"""SN50 BX weight setter.

Default mode is dry-run: it logs the would-be u16 vector and a diff against the on-chain
row for our UID, and never loads a wallet or submits an extrinsic.

Live submit requires BOTH SETTER_MODE=live and the ARMED file. If the chain enables
commit-reveal, the setter refuses to submit (plain set_weights would be wrong) and alerts.

Cadence: SETTER_CADENCE=epoch (default) follows the chain epoch window (offset ~300).
SETTER_CADENCE=race submits at the first legal block after weights_rate_limit, ignoring
the epoch offset, so a competing setter on the same hotkey is more likely to hit
SettingWeightsTooFast. Race still obeys the rate-limit, commit-reveal, live/ARMED, and
version_key gates; it never double-submits in the same block or after a confirmed
inclusion in the same last_update window (retries are allowed on a later block if the
previous attempt was not included). Submits are serial with wait_for_inclusion so the
next call reads a fresh nonce.

All timestamps are UTC. This module never logs a key, mnemonic, seed, or wallet path's
contents.
"""
from __future__ import annotations

import json
import os
import time
import traceback
from datetime import datetime, timezone, timedelta
from pathlib import Path

from sn50 import config as C

NETUID = int(os.environ.get("SETTER_NETUID", C.NETUID))
OUR_UID_DEFAULT = int(os.environ.get("SETTER_OUR_UID", "1"))
# Public SS58 of the UID we expect to sign as (the registered validator hotkey). Not a secret.
EXPECTED_SS58 = os.environ.get(
    "SETTER_EXPECTED_SS58", "5Gy7xTzDwXYw4JV1TUUUt28PwUTQ95HBCYFJMwkaDmnbQUJ5"
)
BURN_UID = int(os.environ.get("SETTER_BURN_UID", "0"))
MODE_DEFAULT = os.environ.get("SETTER_MODE", "dryrun").strip().lower()
SETTER_DIR = Path(os.environ.get("SETTER_DIR", "/srv/sn50/setter"))
ARMED_FILE = Path(os.environ.get("SETTER_ARMED", str(SETTER_DIR / "ARMED")))
BX_LATEST = Path(os.environ.get("SETTER_BX_LATEST", "/srv/sn50/bx/data/latest.json"))
WALLET_NAME = os.environ.get("SETTER_WALLET_NAME", "sn50")
WALLET_HOTKEY = os.environ.get("SETTER_WALLET_HOTKEY", "default")
# Generic default: the process user's bittensor wallet directory.
WALLET_PATH = os.environ.get("SETTER_WALLET_PATH", "")
SUBMIT_OFFSET = int(os.environ.get("SETTER_OFFSET", str(getattr(C, "WEIGHT_BLOCK_OFFSET", 300))))
STALE_TEMPOS = float(os.environ.get("SETTER_STALE_TEMPOS", "2"))
# Saved weights expire this many tempos after the ORIGINAL source vector was computed.
FALLBACK_MAX_TEMPOS = float(os.environ.get("SETTER_FALLBACK_MAX_TEMPOS", "4"))
CLOCK_SKEW_S = 300
BLOCK_TIME_S = float(os.environ.get("SETTER_BLOCK_TIME_S", "12"))
POLL_S = float(os.environ.get("SETTER_POLL_S", "15"))
# epoch (default): submit in the offset window once per tempo.
# race: submit on the first block with blocks_since_last_update >= rate_limit.
CADENCE_DEFAULT = os.environ.get("SETTER_CADENCE", "epoch").strip().lower()
ROW_OURS_L1 = float(os.environ.get("SETTER_ROW_OURS_L1", "0.05"))
# L1 distance vs last-good that triggers a jump alert (never blocks the set).
JUMP_L1 = float(os.environ.get("SETTER_JUMP_L1", "0.5"))
CHAIN_NETWORK = os.environ.get("SN50_CHAIN", C.FINNEY)
CHAIN_FALLBACK = os.environ.get("SN50_CHAIN_FALLBACK", C.FALLBACK_CHAIN)
MAX_UID_EXCLUSIVE = 256


def utc(ts=None):
    t = time.time() if ts is None else ts
    return datetime.fromtimestamp(t, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def log(msg, *, alert=False):
    prefix = "ALERT " if alert else ""
    print(f"{utc()} {prefix}{msg}", flush=True)


def parse_iso(s):
    if not s:
        return None
    s = str(s).strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(s)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def parse_latest(doc):
    """Return (at_utc datetime or None, weights {int: float}, hotkeys {int: str}, chain_block or None).

    Accepts weights_by_uid as a dict of uid -> weight, and optional hotkeys_by_uid.
    Entries may also be a list of {uid, weight, hotkey?}.
    """
    if not isinstance(doc, dict):
        raise ValueError("latest.json root must be an object")
    at = parse_iso(doc.get("at_utc") or doc.get("at") or doc.get("generated_utc"))
    chain_block = doc.get("chain_block")
    try:
        chain_block = int(chain_block) if chain_block is not None else None
    except (TypeError, ValueError):
        chain_block = None
    weights, hotkeys = {}, {}
    raw = doc.get("weights_by_uid") or doc.get("weights") or {}
    if isinstance(raw, dict):
        for k, v in raw.items():
            if isinstance(v, dict):
                uid = int(v.get("uid", k))
                w = v.get("weight", v.get("w"))
                hk = v.get("hotkey")
            else:
                uid = int(k)
                w = v
                hk = None
            if w is None:
                continue
            weights[uid] = float(w)
            if hk:
                hotkeys[uid] = str(hk)
    elif isinstance(raw, list):
        for item in raw:
            if not isinstance(item, dict):
                continue
            uid = int(item["uid"])
            weights[uid] = float(item.get("weight", item.get("w", 0)))
            if item.get("hotkey"):
                hotkeys[uid] = str(item["hotkey"])
    extra = doc.get("hotkeys_by_uid") or {}
    if isinstance(extra, dict):
        for k, v in extra.items():
            uid = int(k)
            if v:
                if uid in hotkeys and hotkeys[uid] != str(v):
                    hotkeys.pop(uid)
                else:
                    hotkeys[uid] = str(v)
            else:
                hotkeys.pop(uid, None)
    return at, weights, hotkeys, chain_block


# Chain catch-up after a halt (2.30). Finney stopped at block 9833943 on 2026-12-30 for ~17 h, then produced
# ~2,250 blocks in ~7 minutes. Counted as ordinary blocks, that burst made a wall-clock-fresh scorer vector look
# 6+ tempos old, and the setter burned for over an hour. The setter now records head jumps that are far faster than
# real time while it watches the chain, and leaves those surplus blocks out of the block-age checks. A source whose
# own clock is fresh but whose block is old with no observed burst (a stuck head file) is still stale.
CATCHUP_RATE = float(os.environ.get("SETTER_CATCHUP_RATE", "1.5"))
CATCHUP_SLACK_BLOCKS = int(os.environ.get("SETTER_CATCHUP_SLACK_BLOCKS", "25"))
CATCHUP_KEEP_BLOCKS = int(os.environ.get("SETTER_CATCHUP_KEEP_BLOCKS", "7200"))
_CATCHUP = []   # [{"from": block, "to": block, "excess": blocks, "at_utc": str}], loaded from and saved to state.json


def note_head(stt, head, now, block_time_s=BLOCK_TIME_S):
    """Record a head jump that is faster than real time. Mutates stt; returns the excess blocks just recorded."""
    global _CATCHUP
    if head is None:
        return 0
    head = int(head)
    events = [e for e in (stt.get("catchup") or []) if isinstance(e, dict)
              and int(e.get("to", 0)) >= head - CATCHUP_KEEP_BLOCKS]
    excess = 0
    prev = stt.get("head_obs") or {}
    prev_at = parse_iso(prev.get("at_utc"))
    try:
        prev_block = int(prev.get("block"))
    except (TypeError, ValueError):
        prev_block = None
    if prev_block is not None and prev_at is not None and head > prev_block:
        elapsed = max(0.0, (now - prev_at).total_seconds())
        allowed = int(elapsed / block_time_s * CATCHUP_RATE) + CATCHUP_SLACK_BLOCKS
        excess = (head - prev_block) - allowed
        if excess > 0:
            events.append({"from": prev_block, "to": head, "excess": int(excess), "at_utc": utc(now.timestamp())})
            log(f"chain head jumped {head - prev_block} blocks in {elapsed:.0f}s; treating {excess} as "
                f"catch-up blocks in age checks", alert=True)
        else:
            excess = 0
    stt["head_obs"] = {"block": head, "at_utc": utc(now.timestamp())}
    stt["catchup"] = events
    _CATCHUP = list(events)
    return excess


def catchup_excess(chain_block, head, events=None):
    """Surplus catch-up blocks recorded strictly after chain_block and up to head."""
    total = 0
    for e in (_CATCHUP if events is None else events):
        try:
            lo, hi, ex = int(e["from"]), int(e["to"]), int(e["excess"])
        except (KeyError, TypeError, ValueError):
            continue
        lo = max(lo, int(chain_block))
        hi = min(hi, int(head))
        if hi > lo:
            total += min(ex, hi - lo)
    return total


def is_stale(at, now, tempo_blocks, block_time_s=BLOCK_TIME_S, n_tempos=STALE_TEMPOS, chain_block=None, head=None):
    """True if latest.json is older than n_tempos, by timestamp and/or chain_block."""
    limit_s = n_tempos * tempo_blocks * block_time_s
    stale_time = False
    if at is not None:
        stale_time = (now - at).total_seconds() > limit_s
    stale_block = False
    if chain_block is not None and head is not None:
        gap = (head - chain_block) - catchup_excess(chain_block, head)
        stale_block = gap > n_tempos * tempo_blocks
    if at is None and chain_block is None:
        return True
    return stale_time or stale_block


# BX shadow latest.json always sets dry_run=True and never_sets_weights=True
# because the scorer process itself does not set weights. That is not a dry-run
# *vector*. The legacy CRPS file /srv/sn50/state/weights_latest.json is.
_BX_MARKERS = ("ledger_start_utc", "never_sets_weights", "P_tao_per_nat_by_pot")
_LEGACY_DRY_RUN_KEYS = ("logical_weights", "uint_uids", "owner_burn")


def is_bx_shadow_doc(doc):
    """True for the file bx-shadow writes to latest.json (live payout path)."""
    if not isinstance(doc, dict):
        return False
    if any(k in doc for k in _BX_MARKERS):
        return True
    mode = str(doc.get("mode") or "").strip().lower()
    return mode in ("preview", "launch") and ("pots" in doc or "pot_status" in doc)


def is_legacy_dry_run_doc(doc):
    """True for the CRPS/shapley dry-run scorer files; those must never be paid out."""
    if not isinstance(doc, dict):
        return False
    if is_bx_shadow_doc(doc):
        return False
    if any(k in doc for k in _LEGACY_DRY_RUN_KEYS):
        return True
    if doc.get("dry_run") is True or doc.get("dryrun") is True:
        return True
    return False


def doc_mode(doc):
    if not isinstance(doc, dict):
        return None
    return str(doc.get("mode") or "").strip().lower() or None


def classify_latest(doc):
    """Classify a candidate weights file: legacy_dry_run | preview | ok | empty_doc."""
    if not isinstance(doc, dict) or not doc:
        return "empty_doc"
    if is_legacy_dry_run_doc(doc):
        return "legacy_dry_run"
    if doc_mode(doc) == "preview":
        return "preview"
    return "ok"


def epoch_id_from_doc(doc):
    """Stable-enough id for logs: mode:chain_block:eN (fields omitted when missing)."""
    if not isinstance(doc, dict):
        return None
    parts = [doc_mode(doc) or "unknown"]
    try:
        if doc.get("chain_block") is not None:
            parts.append(str(int(doc["chain_block"])))
        elif doc.get("at_utc") or doc.get("at"):
            parts.append(str(doc.get("at_utc") or doc.get("at")))
    except (TypeError, ValueError):
        pass
    try:
        if doc.get("epochs_since_mode") is not None:
            parts.append("e" + str(int(doc["epochs_since_mode"])))
    except (TypeError, ValueError):
        pass
    return ":".join(parts)


def last_good_is_live(last_good):
    """True if last_good was a accepted (non-burn, non-preview) payout vector."""
    if not last_good or not last_good.get("weights"):
        return False
    src = str(last_good.get("source") or "")
    if src.startswith("burn_fallback") or src in ("preview", "legacy_dry_run"):
        return False
    return True


def jump_l1(prev_weights, new_vec):
    if not prev_weights or not new_vec:
        return None
    try:
        prev = {int(k): float(v) for k, v in prev_weights.items() if float(v) > 0}
    except (TypeError, ValueError):
        return None
    if not prev:
        return None
    diff = row_diff(new_vec, prev)
    return diff.get("l1")


def filter_vector(weights, recorded_hotkeys, meta_hotkeys):
    """Drop UIDs that are unregistered, >= 256, outside the metagraph, or whose recorded hotkey mismatches."""
    kept, dropped = {}, []
    for uid, w in weights.items():
        uid = int(uid)
        try:
            w = float(w)
        except (TypeError, ValueError):
            dropped.append((uid, "bad_weight"))
            continue
        if w <= 0 or w != w:  # noqa: PLR0124  (also drops NaN)
            continue
        if uid < 0 or uid >= MAX_UID_EXCLUSIVE or uid not in meta_hotkeys:
            dropped.append((uid, "out_of_metagraph"))
            continue
        rec = recorded_hotkeys.get(uid)
        if rec and rec != meta_hotkeys[uid]:
            dropped.append((uid, "hotkey_mismatch"))
            continue
        kept[uid] = kept.get(uid, 0.0) + w
    return kept, dropped


def verified_filter(weights, recorded_hotkeys, meta_hotkeys, strict):
    """Filter a vector; strict vectors must name the intended hotkey of every paid UID."""
    kept, dropped = filter_vector(weights, recorded_hotkeys, meta_hotkeys)
    if strict:
        for uid in list(kept):
            if not recorded_hotkeys.get(uid):
                del kept[uid]
                dropped.append((uid, "missing_hotkey"))
    return kept, dropped


def source_expired(at, chain_block, now, tempo, head, n_tempos, block_time_s=BLOCK_TIME_S, strict=True):
    if strict and at is None:
        return True
    if at is not None and (at - now).total_seconds() > CLOCK_SKEW_S:
        return True
    if chain_block is not None and head is not None and chain_block > head:
        # A small difference can occur because the setter reads the file after reading the chain head.
        if chain_block - head > 5:
            return True
    return is_stale(at, now, tempo, block_time_s, n_tempos, chain_block, head)


def apply_empty_fallback(kept, burn_uid=BURN_UID):
    """If nothing remains, put 100% on the burn UID (default 0)."""
    if any(w > 0 for w in kept.values()):
        return dict(kept), False
    return {int(burn_uid): 1.0}, True


def l1_normalize(vec):
    s = sum(v for v in vec.values() if v > 0)
    if s <= 0:
        return {}
    return {u: v / s for u, v in vec.items() if v > 0}


def in_submit_window(pos, offset, tempo):
    if pos is None or tempo is None:
        return False
    return pos >= offset


def rate_limited(blocks_since_update, limit):
    """True while the pallet would reject: current - last_update < limit.

    Pallet check_rate_limit allows current_block - last_update >= weights_rate_limit
    (legal at exactly last_update + limit). The SDK's set_weights pre-check is
    stricter (see sdk_precheck_allows_submit).
    """
    if blocks_since_update is None or limit is None:
        return False
    return blocks_since_update < limit


def sdk_precheck_allows_submit(blocks_since_update, limit):
    """SDK set_weights only submits when blocks_since_last_update > rate_limit.

    At exactly last_update + limit it returns ExtrinsicResponse(False) in well
    under a second, with no extrinsic and no pallet error. That is why race
    attempts at head == last_update + 100 were 'unsuccessful' in ~0.6s.
    """
    if blocks_since_update is None or limit is None:
        return False
    return blocks_since_update > limit


def next_window_block(head, pos, offset, tempo):
    """First block at or after `head` that is in the submit window of an epoch."""
    if None in (head, pos, offset, tempo):
        return None
    last_step = head - pos
    if pos < offset:
        return last_step + offset
    return last_step + tempo + offset


def next_window_utc(head, pos, offset, tempo, now=None, block_time_s=BLOCK_TIME_S):
    target = next_window_block(head, pos, offset, tempo)
    if target is None:
        return None, None
    now = now or datetime.now(timezone.utc)
    eta = now + timedelta(seconds=max(0, target - head) * block_time_s)
    return target, eta.strftime("%Y-%m-%dT%H:%M:%SZ")


def next_race_block(last_update, limit):
    """First block at which a submit is legal after `last_update`."""
    if last_update is None or limit is None:
        return None
    return int(last_update) + int(limit)


def in_race_window(since, limit):
    return not rate_limited(since, limit)


def row_is_ours(diff, l1_eps=None):
    """True if the on-chain row matches our prepared vector closely enough."""
    if not diff:
        return False
    eps = ROW_OURS_L1 if l1_eps is None else l1_eps
    return diff.get("l1") is not None and float(diff["l1"]) <= eps


def may_attempt(cadence, since, rate, pos, offset, tempo, head,
                last_attempt_head=None, last_attempt_lu=None, current_lu=None,
                last_attempt_ok=False):
    """Whether to fire a set_weights now. Pure; used by epoch and race.

    Guards: never submit inside the rate limit; never twice in the same block;
    never again in the same last_update window after a confirmed inclusion, but
    only while head < last_update + rate (the next legal opening must fire).
    A failed attempt may retry on a later block (nonce is re-read after wait).
    """
    if rate_limited(since, rate):
        return False, "rate_limited"
    if last_attempt_head is not None and head is not None and head <= last_attempt_head:
        return False, "already_attempted_this_block"
    if (last_attempt_ok and last_attempt_lu is not None and current_lu is not None
            and last_attempt_lu == current_lu
            and head is not None and rate is not None
            and head < int(current_lu) + int(rate)):
        return False, "already_included_this_window"
    cad = (cadence or "epoch").strip().lower()
    if cad == "race":
        return True, "race_legal"
    if not in_submit_window(pos, offset, tempo):
        return False, "before_epoch_offset"
    return True, "epoch_window"


def live_gates(mode, armed_exists):
    """Return (may_submit, reason). Live submit requires mode=live AND the ARMED file."""
    mode = (mode or "dryrun").strip().lower()
    if mode == "live" and armed_exists:
        return True, "live+armed"
    if mode == "live" and not armed_exists:
        return False, "live_without_armed"
    return False, "dryrun"


def row_diff(ours, chain):
    """ours and chain are {uid: float} L1-normalised (or raw positive). Returns a JSON-safe summary."""
    ours_n, chain_n = l1_normalize(ours), l1_normalize(chain)
    keys = set(ours_n) | set(chain_n)
    l1 = sum(abs(ours_n.get(u, 0.0) - chain_n.get(u, 0.0)) for u in keys)
    def top(d, n=15):
        return [[int(u), round(float(w), 6)] for u, w in sorted(d.items(), key=lambda kv: -kv[1])[:n]]
    top_o, top_c = top(ours_n), top(chain_n)
    o20 = {u for u, _ in top(ours_n, 20)}
    c20 = {u for u, _ in top(chain_n, 20)}
    return {
        "l1": round(l1, 6),
        "n_ours": len(ours_n),
        "n_chain": len(chain_n),
        "w_248_ours": round(ours_n.get(248, 0.0), 6),
        "w_248_chain": round(chain_n.get(248, 0.0), 6),
        "top15_ours": top_o,
        "top15_chain": top_c,
        "top20_overlap": len(o20 & c20),
    }


def load_json(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except Exception:
        return default


def atomic_write(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    C.atomic_write(path, json.dumps(obj, indent=2, sort_keys=True).encode())


def saved_has_recipient_bindings(last_good):
    # True once the 2.26 setter has saved a vector from a producer that publishes hotkeys.
    return bool(isinstance(last_good, dict) and "hotkeys_by_uid" in last_good
                and not last_good.get("legacy_transition"))


def _fallback_last_good_or_burn(last_good, burn_uid, reason, *, meta_hotkeys=None, now=None,
                                tempo=None, head=None, block_time_s=BLOCK_TIME_S, strict=False,
                                legacy_transition=False):
    info = {"dropped": [], "hotkeys": {}, "source_at": None, "source_block": None}
    if last_good_is_live(last_good):
        vec = {int(k): float(v) for k, v in last_good["weights"].items() if float(v) > 0}
        raw_h = last_good.get("hotkeys_by_uid") or {}
        saved_h = {int(k): str(v) for k, v in raw_h.items() if v} if isinstance(raw_h, dict) else {}
        strict = strict or last_good.get("source") == "bx_latest" or "hotkeys_by_uid" in last_good
        if legacy_transition:
            strict = False
        saved_at = parse_iso(last_good.get("source_at_utc"))
        if legacy_transition and saved_at is None:
            # Pre-2.26 saved vectors recorded only when the setter saved them.
            saved_at = parse_iso(last_good.get("at_utc"))
        saved_block = last_good.get("source_chain_block")
        try:
            saved_block = int(saved_block) if saved_block is not None else None
        except (TypeError, ValueError):
            saved_block = None
            if strict:
                saved_at = None
        info["source_at"] = saved_at
        info["source_block"] = saved_block
        expired = False
        if strict or legacy_transition or saved_at is not None or saved_block is not None:
            expired = source_expired(saved_at, saved_block, now, tempo, head, FALLBACK_MAX_TEMPOS,
                                     block_time_s, strict=strict or legacy_transition)
        if expired:
            log("saved weight vector has expired or has no original timestamp; not reusing it", alert=True)
            return {int(burn_uid): 1.0}, "burn_fallback_expired", False, True, reason, info
        kept, dropped = verified_filter(vec, saved_h, meta_hotkeys or {}, strict)
        info["dropped"] = dropped
        info["hotkeys"] = {u: saved_h[u] for u in kept if u in saved_h}
        if kept:
            return kept, "last_good", True, False, reason, info
        if strict:
            log("no saved weight has a verified current recipient; not reusing saved vector", alert=True)
        return {int(burn_uid): 1.0}, f"burn_fallback_{reason}", False, True, reason, info
    return {int(burn_uid): 1.0}, f"burn_fallback_{reason}", False, True, reason, info


def build_payload(latest_doc, meta_hotkeys, now, tempo, head, last_good, burn_uid=BURN_UID,
                  stale_tempos=STALE_TEMPOS, block_time_s=BLOCK_TIME_S, jump_l1_limit=None,
                  require_hotkeys=False):
    """Build the logical weight dict to emit, plus a detail record (no chain writes).

    Accepts only a final (non-preview) BX live vector from latest.json, or a
    plain weights_by_uid document used in tests. Preview and legacy dry-run
    scorer files are refused. Stale files fall back to the last good live
    vector, or burn if none exists.
    """
    doc = latest_doc or {}
    at, weights, hotkeys, chain_block = parse_latest(doc if isinstance(doc, dict) else {})
    stale = is_stale(at, now, tempo, block_time_s, stale_tempos, chain_block, head)
    kind = classify_latest(doc)
    source = "bx_latest" if is_bx_shadow_doc(doc) else "latest"
    used_last_good = False
    used_burn = False
    dropped = []
    refuse_reason = None
    jump = None
    jump_limit = JUMP_L1 if jump_l1_limit is None else jump_l1_limit
    strict = require_hotkeys or is_bx_shadow_doc(doc) or (
        isinstance(doc, dict) and "hotkeys_by_uid" in doc and kind == "ok")
    # Rollout compatibility: accept a pre-2.26 file only until the setter has saved a bound vector.
    # A present but empty or partial mapping is not a legacy file.
    legacy_transition = bool(
        strict and kind == "ok" and isinstance(doc, dict)
        and "hotkeys_by_uid" not in doc and not hotkeys
        and not saved_has_recipient_bindings(last_good))
    if legacy_transition:
        strict = False
    if (strict or legacy_transition) and not stale:
        stale = source_expired(at, chain_block, now, tempo, head, stale_tempos, block_time_s, strict=True)
    recipients = {}
    source_at, source_block = at, chain_block

    def fallback(reason):
        nonlocal dropped, recipients, source_at, source_block
        v, src, used, burn, why, info = _fallback_last_good_or_burn(
            last_good, burn_uid, reason, meta_hotkeys=meta_hotkeys, now=now, tempo=tempo,
            head=head, block_time_s=block_time_s, strict=strict, legacy_transition=legacy_transition)
        dropped = dropped + info["dropped"]
        recipients = info["hotkeys"]
        source_at, source_block = info["source_at"], info["source_block"]
        return v, src, used, burn, why

    if kind == "legacy_dry_run":
        refuse_reason = "legacy_dry_run"
        strict = require_hotkeys or (bool(last_good) and (
            last_good.get("source") == "bx_latest" or "hotkeys_by_uid" in last_good))
        vec, source, used_last_good, used_burn, _ = fallback("dry_run")
        log("refusing a dry-run scorer file (not the BX live vector); "
            + ("re-emitting last good vector" if used_last_good
               else f"emitting 100% to burn UID {burn_uid}"),
            alert=True)
    elif kind == "preview":
        refuse_reason = "preview"
        # Preview credit is not payable. Always burn; do not treat preview
        # weights as last-good, even if a previous last_good exists.
        vec = {int(burn_uid): 1.0}
        source = "burn_fallback_preview"
        used_burn = True
        log(f"BX latest.json is preview (mode=preview, ledger not live); "
            f"emitting 100% to burn UID {burn_uid}", alert=True)
    elif stale:
        vec, source, used_last_good, used_burn, _ = fallback("stale")
        if used_last_good:
            log(f"latest.json is stale (at={at and at.strftime('%Y-%m-%dT%H:%M:%SZ')}, "
                f"chain_block={chain_block}, head={head}); re-emitting last good vector "
                f"({len(vec)} uids) from {last_good.get('at_utc')}", alert=True)
        else:
            log("latest.json is stale and no last-good vector exists or it is unusable; emitting 100% to burn "
                f"UID {burn_uid}", alert=True)
    elif strict and weights and not hotkeys:
        refuse_reason = "missing_hotkeys"
        vec, source, used_last_good, used_burn, _ = fallback("missing_hotkeys")
        log("latest.json has no intended recipient hotkeys; refusing that vector", alert=True)
    else:
        kept, dropped = verified_filter(weights, hotkeys, meta_hotkeys, strict)
        recipients = {u: hotkeys[u] for u in kept if u in hotkeys}
        vec, used_burn = apply_empty_fallback(kept, burn_uid)
        if used_burn:
            source = "burn_fallback_empty"
            log(f"filtered vector is empty (dropped={dropped}); emitting 100% to burn UID {burn_uid}",
                alert=True)
        elif is_bx_shadow_doc(doc):
            source = "bx_latest"
        else:
            source = "latest"

    vec = l1_normalize(vec)
    if (not used_burn and not used_last_good and last_good_is_live(last_good)):
        jump = jump_l1(last_good.get("weights"), vec)
        if jump is not None and jump_limit is not None and jump > jump_limit:
            log(f"weight vector jumped l1={jump} vs last-good (limit={jump_limit}); "
                f"alerting only, not blocking", alert=True)

    detail = {
        "at_utc": utc(now.timestamp()),
        "latest_at_utc": at.strftime("%Y-%m-%dT%H:%M:%SZ") if at else None,
        "latest_chain_block": chain_block,
        "head": head,
        "stale": stale,
        "source": source,
        "bx_mode": doc_mode(doc),
        "epoch_id": epoch_id_from_doc(doc),
        "refuse_reason": refuse_reason,
        "used_last_good": used_last_good,
        "used_burn_fallback": used_burn,
        "burn_uid": int(burn_uid) if used_burn else None,
        "dropped": [{"uid": u, "reason": r} for u, r in dropped],
        "n_input": len(weights),
        "n_kept": len(vec),
        "jump_l1": jump,
        "weights": {str(u): v for u, v in sorted(vec.items())},
        "source_at_utc": utc(source_at.timestamp()) if source_at else None,
        "source_chain_block": source_block,
        "hotkeys_by_uid": {} if used_burn else {str(u): h for u, h in sorted(recipients.items())},
    }
    if legacy_transition:
        detail["legacy_transition"] = True
    return vec, detail


def simple_u16(vec):
    """Fallback converter (tests / if bittensor utils are unavailable): L1 -> u16, max-upscaled."""
    vec = l1_normalize(vec)
    if not vec:
        return [], []
    mx = max(vec.values())
    uids, weights = [], []
    for u, w in sorted(vec.items()):
        q = int(round(w / mx * 65535)) if mx > 0 else 0
        if q > 0:
            uids.append(int(u))
            weights.append(q)
    return uids, weights


# ---- chain I/O (lazy bittensor import; never used by unit tests) ----

def connect():
    import bittensor as bt
    kwargs = {"network": CHAIN_NETWORK, "fallback_endpoints": [CHAIN_FALLBACK], "log_verbose": False}
    try:
        return bt.Subtensor(**kwargs)
    except TypeError:
        try:
            return bt.Subtensor(network=CHAIN_NETWORK, log_verbose=False)
        except TypeError:
            return bt.Subtensor(network=CHAIN_NETWORK)


def is_sdk_success_status(err):
    """True when a bittensor/substrate receipt puts 'Success' in error/message."""
    if err is None:
        return True
    s = str(err).strip().lower()
    return s in {"", "success", "ok", "none", "true"} or s.endswith("success")


def metagraph_hotkeys(st, attempts=3, delay_s=1.0):
    """Fetch the lite metagraph. TypeError from a null RPC result is retried quietly."""
    last = None
    for i in range(max(1, int(attempts))):
        try:
            mg = st.metagraph(netuid=NETUID, lite=True)
            return {int(j): str(mg.hotkeys[j]) for j in range(int(mg.n))}, mg
        except TypeError as e:
            last = e
            if i + 1 < int(attempts):
                time.sleep(delay_s)
                continue
            raise
    raise last


def chain_epoch(st):
    head = int(st.get_current_block())
    tempo = int(st.tempo(NETUID))
    pos = st.blocks_since_last_step(NETUID)
    pos = int(pos) if pos is not None else None
    rate = st.weights_rate_limit(NETUID)
    rate = int(rate) if rate is not None else 100
    return head, tempo, pos, rate


def chain_version_key(st):
    for name in ("WeightsVersionKey", "WeightsVersion"):
        try:
            v = st.get_hyperparameter(name, NETUID)
        except Exception:
            v = None
        if v is not None:
            return int(v)
    return 100


def chain_commit_reveal(st):
    try:
        return bool(st.commit_reveal_enabled(NETUID))
    except Exception as e:
        log(f"commit_reveal_enabled query failed: {type(e).__name__}: {e}", alert=True)
        return None  # treat unknown as "do not submit"


def chain_row(st, uid):
    """On-chain weight row for `uid` as {dest: u16-or-float}."""
    try:
        rows = st.weights(NETUID)
    except Exception:
        rows = None
    if rows:
        for src, dests in rows:
            if int(src) == int(uid):
                return {int(d): float(w) for d, w in dests}
    # fallback: full metagraph (heavier)
    mg = st.metagraph(netuid=NETUID, lite=False)
    if int(uid) >= int(mg.n):
        return {}
    row = mg.W[int(uid)]
    return {int(j): float(row[j]) for j in range(int(mg.n)) if float(row[j]) > 0}


def uid_of_hotkey(meta_hotkeys, ss58):
    for u, h in meta_hotkeys.items():
        if h == ss58:
            return u
    return None


def blocks_since_update(st, uid):
    v = st.blocks_since_last_update(NETUID, int(uid))
    return int(v) if v is not None else None


def process_for_chain(st, mg, vec):
    import numpy as np
    from bittensor.utils.weight_utils import convert_weights_and_uids_for_emit, process_weights_for_netuid
    n = int(mg.n)
    scores = np.zeros(n, dtype=np.float32)
    for u, w in vec.items():
        if 0 <= int(u) < n:
            scores[int(u)] = float(w)
    norm = float(np.linalg.norm(scores, ord=1))
    raw = scores / norm if norm > 0 else scores
    puids, pw = process_weights_for_netuid(uids=mg.uids, weights=raw, netuid=NETUID, subtensor=st, metagraph=mg)
    uu, uw = convert_weights_and_uids_for_emit(uids=puids, weights=pw)
    return list(map(int, uu)), list(map(int, uw))


def load_wallet():
    """Load the hotkey-only wallet. Never logs the key material."""
    import bittensor as bt
    kwargs = {"name": WALLET_NAME, "hotkey": WALLET_HOTKEY}
    if WALLET_PATH:
        kwargs["path"] = WALLET_PATH
    wallet = bt.Wallet(**kwargs)
    hk = wallet.hotkey
    ss58 = hk.ss58_address
    if ss58 != EXPECTED_SS58:
        raise RuntimeError("wallet hotkey ss58 does not match the expected validator address")
    return wallet, ss58


def submit_weights(st, wallet, uids, weights, version_key):
    """Live set_weights, calling the extrinsic directly.

    Do not use st.set_weights(): its pre-check requires blocks_since > rate_limit,
    so at the first legal pallet block (since == rate) it returns False without
    submitting. The pallet allows since >= rate. Submitting at head == last+rate
    lets the tx land in that block or the next (last+rate or last+rate+1).
    """
    from bittensor.core.extrinsics.weights import set_weights_extrinsic
    from bittensor.core.settings import DEFAULT_MEV_PROTECTION, DEFAULT_PERIOD
    return set_weights_extrinsic(
        subtensor=st,
        wallet=wallet,
        netuid=NETUID,
        mechid=0,
        uids=uids,
        weights=weights,
        version_key=int(version_key),
        mev_protection=DEFAULT_MEV_PROTECTION,
        period=DEFAULT_PERIOD,
        raise_error=False,
        wait_for_inclusion=True,
        wait_for_finalization=False,
    )


def confirm_inclusion(st, uid, last_update_before, timeout_s=180):
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            mg = st.metagraph(netuid=NETUID, lite=True)
            lu = int(mg.last_update[int(uid)])
            if last_update_before is None or lu > int(last_update_before):
                return True, lu
        except Exception:
            traceback.print_exc()
        time.sleep(6)
    return False, None


def state_path():
    return SETTER_DIR / "state.json"


def latest_out_path():
    return SETTER_DIR / "setter_latest.json"


def last_good_path():
    return SETTER_DIR / "last_good.json"


def read_state():
    return load_json(state_path(), {}) or {}


def write_state(stt):
    atomic_write(state_path(), stt)


def maybe_alert_overdue(stt, now, tempo, armed):
    if not armed:
        return
    last = parse_iso(stt.get("last_success_utc"))
    limit_s = STALE_TEMPOS * tempo * BLOCK_TIME_S
    if last is None:
        # Armed but never succeeded. Alert once the armed_at is itself older than 2 tempos.
        armed_at = parse_iso(stt.get("armed_since_utc"))
        ref = armed_at or (now - timedelta(seconds=limit_s + 1))
        if (now - ref).total_seconds() > limit_s:
            log(f"no successful set_weights in over {STALE_TEMPOS} tempos while armed "
                f"(last_success={stt.get('last_success_utc')})", alert=True)
        return
    if (now - last).total_seconds() > limit_s:
        log(f"no successful set_weights in over {STALE_TEMPOS} tempos while armed "
            f"(last_success={stt.get('last_success_utc')})", alert=True)


def save_last_good(detail, at_utc):
    """Persist only an accepted fresh vector, together with its original recipients and age."""
    if (not detail["stale"] and detail["weights"] and not detail.get("used_burn_fallback")
            and detail.get("source") in ("bx_latest", "latest")
            and not detail.get("refuse_reason")):
        record = {"at_utc": at_utc, "weights": detail["weights"],
                  "source": detail["source"],
                  "epoch_id": detail.get("epoch_id"),
                  "bx_mode": detail.get("bx_mode"),
                  "source_at_utc": detail["source_at_utc"],
                  "source_chain_block": detail["source_chain_block"],
                  "hotkeys_by_uid": detail["hotkeys_by_uid"]}
        if detail.get("legacy_transition"):
            record["legacy_transition"] = True
        atomic_write(last_good_path(), record)


def cycle(st, mode, force_prepare=False, cadence=None):
    """One loop iteration. Submits only when live gates, cadence window, rate limit, and CR-off all pass."""
    now = datetime.now(timezone.utc)
    cadence = (cadence or CADENCE_DEFAULT or "epoch").strip().lower()
    armed = ARMED_FILE.is_file()
    may_submit, gate_reason = live_gates(mode, armed)
    head, tempo, pos, rate = chain_epoch(st)
    try:
        hstt = read_state()
        note_head(hstt, head, now)
        write_state(hstt)
    except Exception:
        traceback.print_exc()
    version_key = chain_version_key(st)
    cr = chain_commit_reveal(st)
    meta_hk, mg = metagraph_hotkeys(st)
    our_uid = uid_of_hotkey(meta_hk, EXPECTED_SS58)
    if our_uid is None:
        our_uid = OUR_UID_DEFAULT
        log(f"expected hotkey is not in the current metagraph; falling back to UID {our_uid}", alert=True)
    since = blocks_since_update(st, our_uid)
    try:
        lu = int(mg.last_update[our_uid]) if our_uid < int(mg.n) else None
    except Exception:
        lu = None

    latest_doc = load_json(BX_LATEST, None)
    if latest_doc is None:
        log(f"could not read BX latest.json at the configured path", alert=True)
        latest_doc = {}
    last_good = load_json(last_good_path(), None)
    vec, detail = build_payload(latest_doc, meta_hk, now, tempo, head, last_good, BURN_UID,
                                require_hotkeys=True)
    try:
        uids, weights = process_for_chain(st, mg, vec)
    except Exception:
        traceback.print_exc()
        uids, weights = simple_u16(vec)
        log("process_weights_for_netuid failed; using simple u16 upscale", alert=True)

    try:
        chain = chain_row(st, our_uid)
    except Exception:
        traceback.print_exc()
        chain = {}
    ours_frac = {u: w for u, w in zip(uids, weights)}
    diff = row_diff(ours_frac, chain)
    ours_flag = row_is_ours(diff)

    limited = rate_limited(since, rate)
    if cadence == "race":
        target_block = next_race_block(lu, rate)
        if target_block is not None:
            eta = now + timedelta(seconds=max(0, target_block - head) * BLOCK_TIME_S)
            target_utc = eta.strftime("%Y-%m-%dT%H:%M:%SZ")
        else:
            target_utc = None
        in_window = in_race_window(since, rate)
    else:
        target_block, target_utc = next_window_utc(head, pos, SUBMIT_OFFSET, tempo, now)
        in_window = in_submit_window(pos, SUBMIT_OFFSET, tempo)
    cr_blocks = cr is not False
    stt = read_state()
    last_attempt_head = stt.get("last_attempt_head")
    last_attempt_lu = stt.get("last_attempt_lu")
    last_attempt_ok = bool(stt.get("last_attempt_ok"))
    attempt_ok, attempt_reason = may_attempt(
        cadence, since, rate, pos, SUBMIT_OFFSET, tempo, head,
        last_attempt_head=last_attempt_head, last_attempt_lu=last_attempt_lu,
        current_lu=lu, last_attempt_ok=last_attempt_ok,
    )

    out = {
        "at_utc": utc(now.timestamp()),
        "mode": mode,
        "gate_reason": gate_reason,
        "may_submit": may_submit,
        "armed": armed,
        "submitted": False,
        "included": False,
        "commit_reveal_enabled": cr,
        "version_key": version_key,
        "our_uid": our_uid,
        "head": head,
        "tempo": tempo,
        "epoch_pos": pos,
        "weights_rate_limit": rate,
        "blocks_since_last_update": since,
        "last_update": lu,
        "cadence": cadence,
        "in_submit_window": in_window,
        "rate_limited": limited,
        "attempt_ok": attempt_ok,
        "attempt_reason": attempt_reason,
        "next_window_block": target_block,
        "next_window_utc": target_utc,
        "row_is_ours": ours_flag,
        "uint_uids": uids,
        "uint_weights": weights,
        "n_nonzero": sum(1 for w in weights if w > 0),
        "diff": diff,
        "detail": detail,
    }
    atomic_write(latest_out_path(), out)

    # Persist last-good only from a fresh, accepted live (non-preview, non-burn) vector.
    save_last_good(detail, out["at_utc"])

    who = "ours" if ours_flag else "other_or_unknown"
    log(
        f"prepare mode={mode} cadence={cadence} gate={gate_reason} head={head} pos={pos}/{tempo} "
        f"window={in_window} rate_limited={limited} attempt={attempt_reason} since={since} "
        f"cr={cr} vk={version_key} source={detail['source']} epoch_id={detail.get('epoch_id')} "
        f"bx_mode={detail.get('bx_mode')} n={out['n_nonzero']} "
        f"l1_vs_chain={diff['l1']} w248_chain={diff['w_248_chain']} row={who} "
        f"top15={diff['top15_ours']} next_legal={target_utc} ({target_block})"
    )
    if not ours_flag and lu is not None:
        log(f"on-chain row is NOT ours last_update={lu} l1={diff['l1']} w248_chain={diff['w_248_chain']} "
            f"(other setter likely won this last_update window)", alert=False)
    if cadence == "race" and attempt_ok and not may_submit:
        log(f"would-submit cadence=race head={head} legal_from={target_block} since={since} "
            f"rate={rate} (dry-run, not sending)")
    if cadence == "race" and not attempt_ok and attempt_reason == "rate_limited":
        remain = None if (lu is None or rate is None or head is None) else max(0, (lu + rate) - head)
        log(f"race wait since={since} legal_at={target_block} remain={remain} blocks")

    if armed and not stt.get("armed_since_utc"):
        stt["armed_since_utc"] = utc(now.timestamp())
        write_state(stt)
    if not armed and stt.get("armed_since_utc"):
        stt.pop("armed_since_utc", None)
        write_state(stt)
    maybe_alert_overdue(stt, now, tempo, armed)

    # force_prepare is dry-run only: never use it to actually submit.
    want_submit = may_submit and attempt_ok and not cr_blocks and not force_prepare
    if may_submit and cr_blocks:
        log("commit-reveal is enabled (or its flag could not be read); refusing to plain-set weights",
            alert=True)
        return out
    if not may_submit:
        return out
    if not attempt_ok:
        log(f"not submitting ({attempt_reason}) since={since} last_update={lu}")
        return out
    if not want_submit:
        return out

    # Live submit path. Load the wallet only here.
    try:
        wallet, ss58 = load_wallet()
    except Exception as e:
        log(f"wallet load failed: {type(e).__name__}", alert=True)
        return out
    if our_uid is None or meta_hk.get(our_uid) != ss58:
        # Re-check after load: the address must still be the expected one and registered.
        log("wallet address is not the metagraph hotkey for our UID; refusing to submit", alert=True)
        return out
    # Refresh registrations after loading the wallet, immediately before sending.
    try:
        current_last_good = load_json(last_good_path(), None)
        current_hk, current_mg = metagraph_hotkeys(st)
        current_head = int(st.get_current_block())
        if current_hk.get(our_uid) != ss58:
            log("validator UID changed before submission; refusing to submit", alert=True)
            return out
        submit_now = datetime.now(timezone.utc)
        checked_vec, checked = build_payload(
            latest_doc, current_hk, submit_now, tempo, current_head,
            current_last_good, BURN_UID, require_hotkeys=True)
        if (checked_vec != vec or checked["hotkeys_by_uid"] != detail["hotkeys_by_uid"]
                or checked["source"] != detail["source"]):
            vec, detail = checked_vec, checked
            try:
                uids, weights = process_for_chain(st, current_mg, vec)
            except Exception:
                traceback.print_exc()
                uids, weights = simple_u16(vec)
                log("process_weights_for_netuid failed; using simple u16 upscale", alert=True)
            # Processing may itself take time. Verify once more against a fresh registration view.
            final_hk, _ = metagraph_hotkeys(st)
            final_head = int(st.get_current_block())
            final_vec, final_detail = build_payload(
                latest_doc, final_hk, datetime.now(timezone.utc), tempo, final_head,
                current_last_good, BURN_UID, require_hotkeys=True)
            if (final_hk.get(our_uid) != ss58 or final_vec != vec
                    or final_detail["hotkeys_by_uid"] != detail["hotkeys_by_uid"]
                    or final_detail["source"] != detail["source"]):
                log("weights or registrations changed again before submission; retrying next cycle", alert=True)
                return out
    except Exception as e:
        log(f"could not verify weight recipients before submission: {type(e).__name__}; refusing to submit",
            alert=True)
        return out

    detail = checked
    unexpected = [
        int(u) for u, w in zip(uids, weights)
        if w > 0 and (int(u) not in vec or (
            not detail["used_burn_fallback"] and not detail.get("legacy_transition")
            and str(int(u)) not in detail["hotkeys_by_uid"]))
    ]
    if unexpected or not uids or len(uids) != len(weights):
        log(f"refusing to submit unverified or empty weight vector; unexpected uids={unexpected}", alert=True)
        return out

    save_last_good(detail, utc())
    diff = row_diff({u: w for u, w in zip(uids, weights)}, chain)
    out.update(detail=detail, uint_uids=uids, uint_weights=weights,
               n_nonzero=sum(1 for w in weights if w > 0), diff=diff,
               row_is_ours=row_is_ours(diff))
    ours_frac = {u: w for u, w in zip(uids, weights)}
    recipients = [
        {"uid": int(u), "hotkey": detail["hotkeys_by_uid"].get(str(int(u))),
         "current_hotkey": current_hk.get(int(u)), "weight": int(w)}
        for u, w in zip(uids, weights) if w > 0
    ]
    log(f"verified submission recipients source={detail['source']} source_at={detail['source_at_utc']} "
        f"source_block={detail['source_chain_block']} head={current_head} "
        f"dropped={json.dumps(detail['dropped'])} recipients={json.dumps(recipients)}")
    atomic_write(latest_out_path(), out)

    log(f"submitting set_weights cadence={cadence} uid={our_uid} n={len(uids)} "
        f"version_key={version_key} head={head} since={since} "
        f"source={detail.get('source')} epoch_id={detail.get('epoch_id')} "
        f"bx_mode={detail.get('bx_mode')} top15={diff.get('top15_ours')} "
        f"l1_vs_chain={diff.get('l1')}")
    stt = read_state()
    stt["last_attempt_head"] = head
    stt["last_attempt_lu"] = lu
    stt["last_attempt_ok"] = False
    stt["last_attempt_utc"] = utc()
    write_state(stt)
    try:
        resp = submit_weights(st, wallet, uids, weights, version_key)
    except Exception as e:
        log(f"set_weights raised {type(e).__name__} (will retry on a later block if still legal)", alert=True)
        traceback.print_exc()
        out["submitted"] = True
        out["extrinsic_ok"] = False
        out["error_type"] = type(e).__name__
        atomic_write(latest_out_path(), out)
        return out
    err = getattr(resp, "error", None)
    if err is None:
        err = getattr(resp, "message", None)
    # Some SDK receipts put a Success object in .error; that is not a failure.
    if err is not None and is_sdk_success_status(err):
        ok = True
        err = None
    else:
        ok = bool(getattr(resp, "success", True))
    out["submitted"] = True
    out["extrinsic_ok"] = ok
    if hasattr(resp, "extrinsic_function"):
        out["extrinsic_function"] = str(resp.extrinsic_function)
    # Surface pallet errors such as SettingWeightsTooFast without dumping keys.
    if err:
        out["error"] = str(err)[:300]
        log(f"set_weights error: {str(err)[:300]}", alert=True)
    atomic_write(latest_out_path(), out)
    if not ok:
        log("set_weights returned unsuccessful (will retry on a later block if still legal)", alert=True)
        return out
    included, lu2 = confirm_inclusion(st, our_uid, lu)
    out["included"] = included
    out["last_update_after"] = lu2
    # Re-read the row to see who actually landed.
    try:
        chain2 = chain_row(st, our_uid)
        diff2 = row_diff(ours_frac, chain2)
        out["row_is_ours_after"] = row_is_ours(diff2)
        out["diff_after"] = diff2
    except Exception:
        traceback.print_exc()
        out["row_is_ours_after"] = None
        diff2 = None
    atomic_write(latest_out_path(), out)
    stt = read_state()
    if included and out.get("row_is_ours_after"):
        stt["last_success_utc"] = utc()
        stt["last_success_block"] = lu2
        stt["last_attempt_ok"] = True
        stt["last_attempt_lu"] = lu2 if lu2 is not None else lu
        write_state(stt)
        log(f"set_weights included last_update={lu2} row=ours")
    elif included and out.get("row_is_ours_after") is False:
        stt["last_attempt_ok"] = True  # last_update moved; do not retry this window
        stt["last_attempt_lu"] = lu2 if lu2 is not None else lu
        write_state(stt)
        log(f"set_weights included last_update={lu2} but on-chain row is NOT ours "
            f"(other setter won this block) l1={diff2['l1'] if diff2 else '?'}", alert=True)
    else:
        write_state(stt)
        log("set_weights sent but inclusion was not confirmed via last_update; will retry later", alert=True)
    return out


def main():
    SETTER_DIR.mkdir(parents=True, exist_ok=True)
    mode = MODE_DEFAULT
    cadence = CADENCE_DEFAULT
    poll = POLL_S
    # Race needs to see the first legal block; poll ~half a block unless the operator set POLL_S.
    if cadence == "race" and os.environ.get("SETTER_POLL_S") is None:
        poll = 6.0
    log(f"weight setter starting mode={mode} cadence={cadence} netuid={NETUID} "
        f"burn_uid={BURN_UID} armed={ARMED_FILE.is_file()} poll_s={poll}")
    if mode == "live" and not ARMED_FILE.is_file():
        log("SETTER_MODE=live but ARMED file is absent; will not submit until it exists", alert=True)
    st = None
    did_startup_prepare = False
    while True:
        try:
            st = st or connect()
            force = (not did_startup_prepare) and live_gates(mode, ARMED_FILE.is_file())[0] is False
            cycle(st, mode, force_prepare=force, cadence=cadence)
            did_startup_prepare = True
        except TypeError as e:
            log(f"chain rpc TypeError; will retry next poll ({type(e).__name__})")
            st = None
        except Exception:
            traceback.print_exc()
            st = None
        time.sleep(poll)


if __name__ == "__main__":
    main()
