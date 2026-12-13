"""One submission per hotkey per round (launch rule, 2026-11-25): the FIRST accepted submission counts; the
endpoint rejects any later one with 409. Both stamps are stored with every accepted submission: the miner's
Epistula timestamp (epistula_timestamp_ms) and our arrival stamp (arrival_ts_ns); arrival decides the cutoff."""


def pick_counted(cand):
    """cand: accepted submissions of one hotkey for one prompt (meta dicts with arrival_ts_ns).
    Returns the first accepted one (by our arrival stamp), valid or not, or None. A format-invalid first
    submission is that hotkey's counted submission for the round (scored as a miss); later ones never count."""
    if not cand:
        return None
    return min(cand, key=lambda m: (m["arrival_ts_ns"], m.get("_stem", "")))


MAX_UPLOAD_MS = 60_000   # longest body upload credited back to the Epistula skew check (red-team 2026-11-29)


def skew_ok(arrival_ms: int, ts_ms: int, upload_s: str | None, max_skew_ms: int, max_upload_ms: int = MAX_UPLOAD_MS) -> bool:
    """Epistula-Timestamp skew, measured at the START of the upload (red-team 2026-11-29). arrival_ms is when nginx had
    the whole body; upload_s is nginx $request_time at that point (seconds.millis, header X-Upload-S), i.e. how long the
    body took to arrive. A 1-2 MB 24h body that takes over 10 s on a congested path was rejected as `stale` although it
    was signed on time; the round deadline still uses arrival (arrival < T), so a slow upload gains nothing. The credited
    upload time is capped (max_upload_ms) and a missing or malformed header credits nothing (the old rule)."""
    try:
        up = int(round(float(upload_s) * 1000)) if upload_s else 0
    except ValueError:
        up = 0
    up = min(max(up, 0), max_upload_ms)
    start_ms = arrival_ms - up
    return ts_ms - arrival_ms <= max_skew_ms and start_ms - ts_ms <= max_skew_ms
