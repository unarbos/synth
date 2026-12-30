"""Unit tests for the BX weight setter. No chain, no wallet, no keys."""
from datetime import datetime, timezone, timedelta
from pathlib import Path

import pytest

from sn50 import weight_setter as S


def utc(s):
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


META = {i: f"HK{i}" for i in range(10)}
META[248] = "HK248"
# a couple of realistic-looking addresses, not secrets
META[1] = "5Gy7xTzDwXYw4JV1TUUUt28PwUTQ95HBCYFJMwkaDmnbQUJ5"
NOW = utc("2026-11-26T18:00:00Z")
TEMPO = 360


def test_parse_weights_by_uid_string_keys_and_optional_hotkeys():
    at, w, h, block = S.parse_latest({
        "at_utc": "2026-11-26T17:44:28Z",
        "chain_block": 9592579,
        "weights_by_uid": {"38": 0.5, "215": 0.25, "306": 0.25},
        "hotkeys_by_uid": {"38": "HK38"},
    })
    assert at == utc("2026-11-26T17:44:28Z") and block == 9592579
    assert w[38] == 0.5 and w[306] == 0.25
    assert h[38] == "HK38" and 215 not in h


def test_parse_list_entries_with_hotkey():
    _, w, h, _ = S.parse_latest({"weights": [{"uid": 3, "weight": 1.0, "hotkey": "HK3"}]})
    assert w == {3: 1.0} and h == {3: "HK3"}


def test_filter_drops_deregistered_mismatch_and_uid_ge_256():
    weights = {3: 0.4, 9: 0.3, 256: 0.2, 300: 0.1, 99: 0.5, 4: 0.1}
    recorded = {3: "HK3", 4: "WRONG", 9: "HK9"}
    kept, dropped = S.filter_vector(weights, recorded, META)
    reasons = dict(dropped)
    assert 3 in kept and 9 in kept
    assert 256 in reasons and reasons[256] == "out_of_metagraph"
    assert 300 in reasons and 99 in reasons
    assert reasons[4] == "hotkey_mismatch" and 4 not in kept
    # no recorded hotkey: UID is kept if it is in the metagraph
    kept2, _ = S.filter_vector({5: 1.0}, {}, META)
    assert kept2 == {5: 1.0}


def test_empty_after_filter_goes_to_burn_uid_zero():
    kept, dropped = S.filter_vector({306: 1.0, 7: 0.0}, {}, META)
    assert kept == {} and dropped
    vec, used = S.apply_empty_fallback(kept, burn_uid=0)
    assert used and vec == {0: 1.0}
    # configurable burn uid
    vec2, used2 = S.apply_empty_fallback({}, burn_uid=42)
    assert used2 and vec2 == {42: 1.0}


def test_fresh_latest_is_used_and_saved_shape():
    doc = {"at_utc": "2026-11-26T17:50:00Z", "chain_block": 1000,
           "weights_by_uid": {"3": 2.0, "5": 2.0, "256": 9.0}}
    vec, det = S.build_payload(doc, META, NOW, TEMPO, head=1005, last_good=None)
    assert det["stale"] is False and det["source"] == "latest" and not det["used_burn_fallback"]
    assert vec[3] == pytest.approx(0.5) and vec[5] == pytest.approx(0.5)
    assert "256" not in det["weights"]
    assert any(d["uid"] == 256 for d in det["dropped"])


def test_stale_latest_reemits_last_good():
    doc = {"at_utc": "2026-11-26T12:00:00Z", "chain_block": 1, "weights_by_uid": {"3": 1.0}}
    last = {"at_utc": "2026-11-26T16:00:00Z", "weights": {"8": 1.0}}
    vec, det = S.build_payload(doc, META, NOW, TEMPO, head=10_000, last_good=last)
    assert det["stale"] and det["used_last_good"] and det["source"] == "last_good"
    assert vec == {8: 1.0}


def test_stale_without_last_good_burns_uid_0_and_is_loud(capsys):
    doc = {"at_utc": "2026-11-26T12:00:00Z", "weights_by_uid": {"3": 1.0}}
    vec, det = S.build_payload(doc, META, NOW, TEMPO, head=10_000, last_good=None)
    assert det["used_burn_fallback"] and vec == {0: 1.0}
    err = capsys.readouterr().out
    assert "ALERT" in err and "no last-good" in err and "burn UID 0" in err


def test_stale_by_chain_block_even_if_clock_looks_fresh():
    doc = {"at_utc": "2026-11-26T17:59:00Z", "chain_block": 100, "weights_by_uid": {"3": 1.0}}
    last = {"weights": {"2": 1.0}}
    vec, det = S.build_payload(doc, META, NOW, TEMPO, head=100 + 2 * TEMPO + 1, last_good=last)
    assert det["stale"] and vec == {2: 1.0}


def test_live_requires_armed_file():
    assert S.live_gates("dryrun", True) == (False, "dryrun")
    assert S.live_gates("dryrun", False) == (False, "dryrun")
    assert S.live_gates("live", False) == (False, "live_without_armed")
    assert S.live_gates("live", True) == (True, "live+armed")
    assert S.live_gates("LIVE", True)[0] is True


def test_cadence_offset_300_and_rate_limit():
    assert S.in_submit_window(299, 300, 360) is False
    assert S.in_submit_window(300, 300, 360) is True
    assert S.in_submit_window(359, 300, 360) is True
    assert S.rate_limited(99, 100) is True
    assert S.rate_limited(100, 100) is False
    # next window: mid-epoch before offset
    assert S.next_window_block(head=1000, pos=200, offset=300, tempo=360) == 1000 - 200 + 300
    # already past offset: next epoch
    assert S.next_window_block(head=1000, pos=310, offset=300, tempo=360) == 1000 - 310 + 360 + 300


def test_l1_and_diff_against_owner_burn_row():
    ours = {38: 0.5, 215: 0.5}
    chain = {248: 0.22, 38: 0.12, 215: 0.10, 21: 0.08, 13: 0.48}
    d = S.row_diff(ours, chain)
    assert d["w_248_ours"] == 0.0 and d["w_248_chain"] == pytest.approx(0.22)
    assert d["l1"] > 0.2 and d["n_ours"] == 2
    assert [u for u, _ in d["top15_chain"] if u == 248]


def test_simple_u16_and_normalize():
    uids, ws = S.simple_u16({1: 1.0, 2: 1.0})
    assert uids == [1, 2] and ws[0] == 65535 and ws[1] == 65535
    assert S.simple_u16({}) == ([], [])
    assert S.l1_normalize({1: 2, 2: 2}) == {1: 0.5, 2: 0.5}


def test_logs_never_contain_mnemonic_or_seed(capsys):
    S.log("prepared vector n=2")
    S.log("wallet load failed: RuntimeError", alert=True)
    out = capsys.readouterr().out.lower()
    assert "mnemonic" not in out and "secretphrase" not in out and "seed" not in out
    assert "alert" in out


def test_overdue_alert_only_when_armed(capsys, tmp_path, monkeypatch):
    monkeypatch.setattr(S, "SETTER_DIR", tmp_path)
    now = NOW
    # not armed: no alert even with no success
    S.maybe_alert_overdue({}, now, TEMPO, armed=False)
    assert "ALERT" not in capsys.readouterr().out
    # armed, last success 3 tempos ago
    old = (now - timedelta(seconds=3 * TEMPO * 12)).strftime("%Y-%m-%dT%H:%M:%SZ")
    S.maybe_alert_overdue({"last_success_utc": old}, now, TEMPO, armed=True)
    assert "ALERT" in capsys.readouterr().out
    # armed, recent success: quiet
    S.maybe_alert_overdue({"last_success_utc": now.strftime("%Y-%m-%dT%H:%M:%SZ")}, now, TEMPO, armed=True)
    assert "ALERT" not in capsys.readouterr().out


def test_next_window_utc_is_zulu():
    _, s = S.next_window_utc(head=1000, pos=200, offset=300, tempo=360, now=NOW, block_time_s=12)
    assert s.endswith("Z") and "2026-11-26T" in s


def test_race_legal_at_rate_limit():
    assert S.in_race_window(99, 100) is False
    assert S.in_race_window(100, 100) is True
    assert S.next_race_block(1000, 100) == 1100
    assert S.next_race_block(None, 100) is None


def test_may_attempt_race_ignores_epoch_offset():
    # Epoch mode still waits for offset 300.
    ok, reason = S.may_attempt("epoch", since=200, rate=100, pos=50, offset=300, tempo=360, head=2000)
    assert ok is False and reason == "before_epoch_offset"
    ok, reason = S.may_attempt("epoch", since=200, rate=100, pos=300, offset=300, tempo=360, head=2000)
    assert ok is True and reason == "epoch_window"
    # Race mode is legal as soon as the rate limit clears, even at pos 50.
    ok, reason = S.may_attempt("race", since=100, rate=100, pos=50, offset=300, tempo=360, head=2000)
    assert ok is True and reason == "race_legal"
    ok, reason = S.may_attempt("race", since=99, rate=100, pos=50, offset=300, tempo=360, head=2000)
    assert ok is False and reason == "rate_limited"


def test_may_attempt_blocks_double_submit_same_block_and_window():
    # Already tried this head: no second submit (nonce / same-block collision guard).
    ok, reason = S.may_attempt("race", since=120, rate=100, pos=0, offset=300, tempo=360,
                               head=2000, last_attempt_head=2000, last_attempt_lu=1880,
                               current_lu=1880, last_attempt_ok=False)
    assert ok is False and reason == "already_attempted_this_block"
    # Failed earlier in this window, later block: retry is allowed.
    ok, reason = S.may_attempt("race", since=121, rate=100, pos=0, offset=300, tempo=360,
                               head=2001, last_attempt_head=2000, last_attempt_lu=1880,
                               current_lu=1880, last_attempt_ok=False)
    assert ok is True and reason == "race_legal"
    # Confirmed inclusion: still in the cooldown (since < rate) is rate-limited first.
    ok, reason = S.may_attempt("race", since=1, rate=100, pos=0, offset=300, tempo=360,
                               head=2002, last_attempt_head=2001, last_attempt_lu=2001,
                               current_lu=2001, last_attempt_ok=True)
    assert ok is False and reason == "rate_limited"
    # Inconsistent since (>= rate) but head still inside lu+rate: already_included holds.
    ok, reason = S.may_attempt("race", since=100, rate=100, pos=0, offset=300, tempo=360,
                               head=2099, last_attempt_head=2001, last_attempt_lu=2001,
                               current_lu=2001, last_attempt_ok=True)
    assert ok is False and reason == "already_included_this_window"
    # New last_update (someone else or us in a new window): allowed when legal.
    ok, reason = S.may_attempt("race", since=100, rate=100, pos=0, offset=300, tempo=360,
                               head=2200, last_attempt_head=2100, last_attempt_lu=2001,
                               current_lu=2100, last_attempt_ok=True)
    assert ok is True and reason == "race_legal"


def test_row_is_ours_vs_james_owner_burn():
    ours = S.row_diff({0: 1.0}, {0: 1.0})
    assert S.row_is_ours(ours)
    james = S.row_diff({0: 1.0}, {248: 0.22, 38: 0.12, 215: 0.10, 21: 0.56})
    assert not S.row_is_ours(james)
    assert james["l1"] > 1.0



def test_may_attempt_post_win_next_window():
    # After a confirmed win at lu=2001, the next legal opening is lu+rate.
    # This is the case the original already_included guard wrongly blocked.
    ok, reason = S.may_attempt("race", since=100, rate=100, pos=0, offset=300, tempo=360,
                               head=2101, last_attempt_head=2001, last_attempt_lu=2001,
                               current_lu=2001, last_attempt_ok=True)
    assert ok is True and reason == "race_legal"
    ok, reason = S.may_attempt("race", since=102, rate=100, pos=0, offset=300, tempo=360,
                               head=2103, last_attempt_head=2001, last_attempt_lu=2001,
                               current_lu=2001, last_attempt_ok=True)
    assert ok is True and reason == "race_legal"
    # One block before the opening is still inside the window if since is stale.
    ok, reason = S.may_attempt("race", since=100, rate=100, pos=0, offset=300, tempo=360,
                               head=2100, last_attempt_head=2001, last_attempt_lu=2001,
                               current_lu=2001, last_attempt_ok=True)
    assert ok is False and reason == "already_included_this_window"


def test_sdk_success_status_not_an_error():
    assert S.is_sdk_success_status("Success")
    assert S.is_sdk_success_status("success")
    assert S.is_sdk_success_status(None)
    assert not S.is_sdk_success_status("SettingWeightsTooFast")
    assert not S.is_sdk_success_status("RateLimitExceeded")



def _bx_launch_doc(weights, at="2026-11-26T17:50:00Z", chain_block=1000, **extra):
    doc = {
        "at_utc": at,
        "mode": "launch",
        "dry_run": True,
        "never_sets_weights": True,
        "chain_block": chain_block,
        "ledger_start_utc": "2026-11-27T00:00:00Z",
        "P_tao_per_nat_by_pot": {"1h": 1.0},
        "weights_by_uid": weights,
        "hotkeys_by_uid": {u: META[int(u)] for u in weights if int(u) in META},
        "epochs_since_mode": 2,
    }
    doc.update(extra)
    return doc


def test_preview_vector_burns_even_if_weights_present(capsys):
    doc = _bx_launch_doc({"3": 0.7, "5": 0.3}, at="2026-11-26T17:50:00Z", chain_block=1000)
    doc["mode"] = "preview"
    vec, det = S.build_payload(doc, META, NOW, TEMPO, head=1005, last_good=None)
    assert vec == {0: 1.0}
    assert det["source"] == "burn_fallback_preview"
    assert det["used_burn_fallback"] and det["refuse_reason"] == "preview"
    assert det["bx_mode"] == "preview"
    assert det["epoch_id"] and det["epoch_id"].startswith("preview:")
    assert "ALERT" in capsys.readouterr().out
    # A prior last-good must not be paid out during preview either.
    last = {"at_utc": "2026-11-26T16:00:00Z", "source_at_utc": "2026-11-26T16:00:00Z",
                "source": "bx_latest", "weights": {"8": 1.0}, "hotkeys_by_uid": {"8": META[8]}}
    vec2, det2 = S.build_payload(doc, META, NOW, TEMPO, head=1005, last_good=last)
    assert vec2 == {0: 1.0} and det2["source"] == "burn_fallback_preview"


def test_legacy_dry_run_file_is_ignored(capsys):
    # Shape of /srv/sn50/state/weights_latest.json (CRPS dry-run scorer).
    doc = {
        "at": "2026-11-26T17:50:00Z",
        "block": 1000,
        "epoch": 26575,
        "dry_run": True,
        "owner_burn": True,
        "logical_weights": {str(i): 1.0 / 5 for i in range(1, 6)},
        "uint_uids": [1, 2, 3, 4, 5],
        "uint_weights": [13107, 13107, 13107, 13107, 13107],
        "note": "dry-run only",
        "weights_by_uid": {"3": 1.0},
    }
    vec, det = S.build_payload(doc, META, NOW, TEMPO, head=1005, last_good=None)
    assert vec == {0: 1.0}
    assert det["source"] == "burn_fallback_dry_run"
    assert det["refuse_reason"] == "legacy_dry_run"
    assert "3" not in det["weights"] or det["weights"] == {"0": 1.0}
    err = capsys.readouterr().out
    assert "ALERT" in err and "dry-run" in err
    # If we already have a live last-good, use that instead of the dry-run file.
    last = {"at_utc": "2026-11-26T16:00:00Z", "source_at_utc": "2026-11-26T16:00:00Z",
                "source": "bx_latest", "weights": {"8": 1.0}, "hotkeys_by_uid": {"8": META[8]}}
    vec2, det2 = S.build_payload(doc, META, NOW, TEMPO, head=1005, last_good=last)
    assert vec2 == {8: 1.0} and det2["source"] == "last_good" and det2["used_last_good"]


def test_synthetic_final_bx_vector_normalizes_and_is_accepted():
    # Shadow annotation dry_run/never_sets_weights must not cause a refusal.
    doc = _bx_launch_doc({"3": 2.0, "5": 2.0, "256": 9.0, "1": 0.0})
    vec, det = S.build_payload(doc, META, NOW, TEMPO, head=1005, last_good=None)
    assert det["stale"] is False
    assert det["source"] == "bx_latest"
    assert det["bx_mode"] == "launch"
    assert det["refuse_reason"] is None
    assert not det["used_burn_fallback"]
    assert vec[3] == pytest.approx(0.5) and vec[5] == pytest.approx(0.5)
    assert set(vec) == {3, 5}
    uids, weights = S.simple_u16(vec)
    assert uids == [3, 5] and weights == [65535, 65535]
    assert det["epoch_id"] == "launch:1000:e2"


def test_stale_launch_vector_falls_back_to_last_good_or_burn(capsys):
    doc = _bx_launch_doc({"3": 1.0}, at="2026-11-26T12:00:00Z", chain_block=1)
    last = {"at_utc": "2026-11-26T16:00:00Z", "source_at_utc": "2026-11-26T16:00:00Z",
                "source": "bx_latest", "weights": {"8": 1.0}, "hotkeys_by_uid": {"8": META[8]}}
    vec, det = S.build_payload(doc, META, NOW, TEMPO, head=10_000, last_good=last)
    assert det["stale"] and det["used_last_good"] and det["source"] == "last_good"
    assert vec == {8: 1.0}
    vec2, det2 = S.build_payload(doc, META, NOW, TEMPO, head=10_000, last_good=None)
    assert det2["used_burn_fallback"] and vec2 == {0: 1.0} and det2["source"] == "burn_fallback_stale"
    assert "ALERT" in capsys.readouterr().out


def test_bx_shadow_markers_are_not_legacy_dry_run():
    doc = _bx_launch_doc({"3": 1.0})
    assert S.is_bx_shadow_doc(doc)
    assert not S.is_legacy_dry_run_doc(doc)
    assert S.classify_latest(doc) == "ok"
    preview = dict(doc, mode="preview")
    assert S.classify_latest(preview) == "preview"
    legacy = {"dry_run": True, "logical_weights": {"1": 1.0}, "uint_uids": [1]}
    assert S.is_legacy_dry_run_doc(legacy) and S.classify_latest(legacy) == "legacy_dry_run"


def test_jump_vs_last_good_alerts_but_does_not_block(capsys):
    doc = _bx_launch_doc({"3": 1.0})
    last = {"at_utc": "2026-11-26T16:00:00Z", "source": "bx_latest", "weights": {"5": 1.0}}
    vec, det = S.build_payload(doc, META, NOW, TEMPO, head=1005, last_good=last, jump_l1_limit=0.5)
    assert vec == {3: 1.0} and det["source"] == "bx_latest"
    assert det["jump_l1"] == pytest.approx(2.0)
    err = capsys.readouterr().out
    assert "ALERT" in err and "jumped" in err


def test_sdk_precheck_is_stricter_than_chain_at_exact_rate():
    """Pallet / our race is legal at since==rate; the SDK pre-check is not."""
    assert S.rate_limited(99, 100) is True
    assert S.rate_limited(100, 100) is False
    assert S.in_race_window(100, 100) is True
    assert S.sdk_precheck_allows_submit(99, 100) is False
    assert S.sdk_precheck_allows_submit(100, 100) is False
    assert S.sdk_precheck_allows_submit(101, 100) is True


def test_submit_weights_bypasses_sdk_precheck(monkeypatch):
    """submit_weights must call set_weights_extrinsic, not st.set_weights (the
    latter refuses to send at since==rate)."""
    calls = {}

    class Resp:
        success = True
        error = None

    def fake_extrinsic(**kwargs):
        calls.update(kwargs)
        return Resp()

    def boom(*a, **k):
        raise AssertionError("st.set_weights must not be used")

    import bittensor.core.extrinsics.weights as w
    monkeypatch.setattr(w, "set_weights_extrinsic", fake_extrinsic)
    st = type("ST", (), {"set_weights": staticmethod(boom)})()
    resp = S.submit_weights(st, wallet=object(), uids=[1, 2], weights=[0.6, 0.4], version_key=100)
    assert resp.success is True
    assert calls["subtensor"] is st
    assert calls["netuid"] == 50
    assert calls["mechid"] == 0
    assert calls["uids"] == [1, 2]
    assert calls["version_key"] == 100
    assert calls["wait_for_inclusion"] is True
    assert calls["wait_for_finalization"] is False
    assert calls["raise_error"] is False


# 2.30: chain halt followed by a fast catch-up burst (Finney, 2026-12-30)
@pytest.fixture
def no_catchup():
    S._CATCHUP = []
    yield
    S._CATCHUP = []


def test_note_head_records_only_faster_than_real_time_jumps(no_catchup):
    stt = {}
    t0 = utc("2026-12-30T17:32:00Z")
    assert S.note_head(stt, 9833978, t0) == 0
    # normal progress: 5 blocks in 60 s
    assert S.note_head(stt, 9833983, t0 + timedelta(seconds=60)) == 0
    # catch-up: 1,228 blocks in 4 minutes
    ex = S.note_head(stt, 9835211, t0 + timedelta(seconds=300))
    assert ex > 1000 and stt["catchup"][-1]["from"] == 9833983 and stt["catchup"][-1]["to"] == 9835211
    assert stt["head_obs"]["block"] == 9835211
    # a long halt (head unchanged) records nothing
    assert S.note_head(stt, 9835211, t0 + timedelta(hours=3)) == 0


def test_fresh_vector_from_halt_block_survives_catch_up(no_catchup):
    stt = {}
    t0 = utc("2026-12-30T17:30:00Z")
    S.note_head(stt, 9833943, t0)
    S.note_head(stt, 9836195, t0 + timedelta(minutes=9))          # 2,252 blocks in 9 minutes
    now = t0 + timedelta(minutes=70)
    head = 9836195 + 300
    doc = {"at_utc": "2026-12-30T17:13:45Z", "chain_block": 9833943, "weights_by_uid": {"3": 1.0}}
    vec, det = S.build_payload(doc, META, now, TEMPO, head=head, last_good={"weights": {"2": 1.0}})
    assert not det["stale"] and vec == {3: 1.0}
    # without the recorded burst the same file is stale by block
    S._CATCHUP = []
    vec2, det2 = S.build_payload(doc, META, now, TEMPO, head=head, last_good={"weights": {"2": 1.0}})
    assert det2["stale"] and vec2 == {2: 1.0}


def test_catch_up_does_not_rescue_a_genuinely_old_block(no_catchup):
    stt = {}
    t0 = utc("2026-12-30T17:30:00Z")
    S.note_head(stt, 9833943, t0)
    S.note_head(stt, 9836195, t0 + timedelta(minutes=9))
    now = t0 + timedelta(minutes=70)
    # source block written before the burst but more than 2 tempos of real-time blocks earlier
    doc = {"at_utc": "2026-12-30T18:39:00Z", "chain_block": 9833943 - 2 * TEMPO - 50, "weights_by_uid": {"3": 1.0}}
    vec, det = S.build_payload(doc, META, now, TEMPO, head=9836195 + 300, last_good={"weights": {"2": 1.0}})
    assert det["stale"]


def test_catchup_excess_counts_only_blocks_after_source():
    ev = [{"from": 100, "to": 2100, "excess": 1900}]
    assert S.catchup_excess(50, 3000, ev) == 1900
    assert S.catchup_excess(2100, 3000, ev) == 0
    assert S.catchup_excess(1600, 3000, ev) == 500

