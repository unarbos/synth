"""Recipient ownership and fallback expiry tests. All chain and wallet access is mocked."""
import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from sn50 import weight_setter as S

NOW = datetime(2026, 12, 29, 12, 0, tzinfo=timezone.utc)
TEMPO = 360
HEAD = 10_000


def stamp(t):
    return t.strftime("%Y-%m-%dT%H:%M:%SZ")


def doc(age_s=600, block=HEAD - 50):
    return {
        "at_utc": stamp(NOW - timedelta(seconds=age_s)),
        "mode": "launch",
        "chain_block": block,
        "ledger_start_utc": "2026-11-27T00:00:00Z",
        "weights_by_uid": {"3": 0.6, "5": 0.4},
        "hotkeys_by_uid": {"3": "old-3", "5": "hk-5"},
    }


def saved(age_s=3 * 3600, block=HEAD - 900):
    return {
        "at_utc": stamp(NOW),  # saving again must not renew the source vector
        "source_at_utc": stamp(NOW - timedelta(seconds=age_s)),
        "source_chain_block": block,
        "source": "bx_latest",
        "weights": {"3": 0.6, "5": 0.4},
        "hotkeys_by_uid": {"3": "old-3", "5": "hk-5"},
    }


META = {0: "burn", 1: S.EXPECTED_SS58, 3: "old-3", 5: "hk-5"}
REPLACED = {**META, 3: "new-3"}


def build(d, meta=META, last=None, now=NOW, head=HEAD):
    return S.build_payload(d, meta, now, TEMPO, head, last, burn_uid=0, require_hotkeys=True)


def test_unchanged_recipients_are_paid():
    vec, detail = build(doc())
    assert vec == {3: pytest.approx(.6), 5: pytest.approx(.4)}
    assert detail["hotkeys_by_uid"] == {"3": "old-3", "5": "hk-5"}


@pytest.mark.parametrize("fallback", ["fresh", "stale", "missing", "dry_run", "unbound"])
def test_replaced_uid_does_not_receive_previous_owners_weight(fallback):
    d = doc()
    if fallback == "stale":
        d = doc(age_s=3 * 3600)
    elif fallback == "missing":
        d = None
    elif fallback == "dry_run":
        d = {"dry_run": True, "weights_by_uid": {"3": 1}}
    elif fallback == "unbound":
        d.pop("hotkeys_by_uid")
    vec, detail = build(d, REPLACED, saved())
    assert vec == {5: 1.0}
    assert detail["hotkeys_by_uid"] == {"5": "hk-5"}
    assert {"uid": 3, "reason": "hotkey_mismatch"} in detail["dropped"]
    assert detail["used_last_good"] == (fallback != "fresh")


def test_partial_missing_and_conflicting_hotkeys_are_dropped():
    d = doc()
    del d["hotkeys_by_uid"]["5"]
    vec, detail = build(d)
    assert vec == {3: 1.0}
    assert {"uid": 5, "reason": "missing_hotkey"} in detail["dropped"]

    d = doc()
    d["weights_by_uid"] = [{"uid": 3, "weight": .6, "hotkey": "different"},
                           {"uid": 5, "weight": .4}]
    vec, detail = build(d)
    assert vec == {5: 1.0}
    assert {"uid": 3, "reason": "missing_hotkey"} in detail["dropped"]


def legacy_doc(**kwargs):
    d = doc(**kwargs)
    del d["hotkeys_by_uid"]
    return d


def test_legacy_file_is_accepted_until_bound_vector_is_saved():
    legacy = {"at_utc": stamp(NOW), "source": "bx_latest", "weights": {"3": 1.0}}
    for last in (None, legacy):
        vec, detail = build(legacy_doc(), META, last)
        assert vec == {3: pytest.approx(.6), 5: pytest.approx(.4)}
        assert detail["legacy_transition"] and not detail["used_burn_fallback"]

    # Once a bound vector has been saved, an unbound file cannot restore legacy behavior.
    vec, detail = build(legacy_doc(), REPLACED, saved())
    assert vec == {5: 1.0} and detail["used_last_good"]
    vec, detail = build(None, REPLACED, legacy)
    assert vec == {0: 1.0} and detail["used_burn_fallback"]


@pytest.mark.parametrize("mapping", [{}, None, [], {"3": "", "5": ""}])
def test_present_but_unbound_mapping_is_rejected(mapping):
    d = doc()
    d["hotkeys_by_uid"] = mapping
    vec, detail = build(d)
    assert vec == {0: 1.0} and detail["used_burn_fallback"]


def test_legacy_transition_still_expires_and_filters_registrations():
    legacy = {"at_utc": stamp(NOW - timedelta(hours=3)), "source": "bx_latest",
              "weights": {"3": 0.5, "8": 0.5}}
    vec, detail = build(legacy_doc(age_s=3 * 3600), META, legacy)
    assert vec == {3: 1.0} and detail["source"] == "last_good"

    legacy["at_utc"] = stamp(NOW - timedelta(hours=5))
    vec, detail = build(legacy_doc(age_s=3 * 3600), META, legacy)
    assert vec == {0: 1.0} and detail["source"] == "burn_fallback_expired"

    vec, detail = build(legacy_doc(age_s=-3600))
    assert vec == {0: 1.0} and detail["used_burn_fallback"]

    preview = legacy_doc()
    preview["mode"] = "preview"
    vec, detail = build(preview)
    assert vec == {0: 1.0} and detail["source"] == "burn_fallback_preview"


def test_fallback_expiry_uses_original_time_and_block():
    limit = int(S.FALLBACK_MAX_TEMPOS * TEMPO * 12)
    stale = doc(age_s=limit + 60)
    vec, detail = build(stale, last=saved(age_s=limit))
    assert detail["source"] == "last_good" and set(vec) == {3, 5}

    for last in [
        saved(age_s=limit + 1),
        saved(block=HEAD - int(S.FALLBACK_MAX_TEMPOS * TEMPO) - 1),
        saved(age_s=-3600),
        {k: v for k, v in saved().items() if k != "source_at_utc"},
    ]:
        vec, detail = build(stale, last=last)
        assert vec == {0: 1.0}
        assert detail["source"] == "burn_fallback_expired"


def test_all_replaced_recipients_burn():
    meta = {**REPLACED, 5: "new-5"}
    for d in [doc(), None]:
        vec, detail = build(d, meta, saved())
        assert vec == {0: 1.0} and detail["used_burn_fallback"]


@pytest.fixture
def runtime(tmp_path, monkeypatch):
    state = {
        "now": NOW, "head": HEAD, "meta": dict(META), "reads": 0,
        "submitted": [], "on_read": None, "fail_read": False,
    }
    latest = tmp_path / "latest.json"
    armed = tmp_path / "ARMED"
    armed.touch()
    latest.write_text(json.dumps(doc()))

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return state["now"]

    def metagraph(st):
        state["reads"] += 1
        if state["on_read"]:
            state["on_read"](state)
        if state["fail_read"] and state["reads"] > 1:
            raise RuntimeError("unavailable")
        meta = dict(state["meta"])
        return meta, SimpleNamespace(n=10, last_update=[HEAD - 100] * 10)

    monkeypatch.setattr(S, "datetime", Clock)
    monkeypatch.setattr(S, "SETTER_DIR", tmp_path)
    monkeypatch.setattr(S, "BX_LATEST", latest)
    monkeypatch.setattr(S, "ARMED_FILE", armed)
    monkeypatch.setattr(S, "BURN_UID", 0)
    monkeypatch.setattr(S, "chain_epoch", lambda st: (state["head"], TEMPO, 300, 100))
    monkeypatch.setattr(S, "chain_version_key", lambda st: 100)
    monkeypatch.setattr(S, "chain_commit_reveal", lambda st: False)
    monkeypatch.setattr(S, "metagraph_hotkeys", metagraph)
    monkeypatch.setattr(S, "blocks_since_update", lambda st, uid: 100)
    monkeypatch.setattr(S, "process_for_chain", lambda st, mg, vec: S.simple_u16(vec))
    monkeypatch.setattr(S, "chain_row", lambda st, uid: {})
    monkeypatch.setattr(S, "load_wallet", lambda: (object(), S.EXPECTED_SS58))

    def submit(st, wallet, uids, weights, version):
        state["submitted"].append(dict(zip(uids, weights)))
        return SimpleNamespace(success=True, error=None, message="Success")

    monkeypatch.setattr(S, "submit_weights", submit)
    monkeypatch.setattr(S, "confirm_inclusion", lambda *args: (True, state["head"]))
    st = SimpleNamespace(get_current_block=lambda: state["head"])
    state["run"] = lambda mode="live": S.cycle(st, mode, cadence="race")
    state["latest"] = latest
    return state


def test_cycle_persists_original_identity_and_age(runtime):
    out = runtime["run"]("dryrun")
    assert not out["submitted"]
    first = S.load_json(S.last_good_path())
    assert first["hotkeys_by_uid"] == doc()["hotkeys_by_uid"]
    assert first["source_at_utc"] == doc()["at_utc"]
    assert first["source_chain_block"] == doc()["chain_block"]

    runtime["now"] = NOW + timedelta(hours=3)
    runtime["head"] = HEAD + 900
    runtime["meta"] = dict(REPLACED)
    out = runtime["run"]()
    assert out["detail"]["source"] == "last_good"
    assert runtime["submitted"] == [{5: 65535}]
    assert S.load_json(S.last_good_path()) == first

    runtime["now"] = NOW + timedelta(hours=5)
    runtime["head"] = HEAD + 1500
    out = runtime["run"]("dryrun")
    assert out["detail"]["source"] == "burn_fallback_expired"


def test_replacement_between_preparation_and_submission_is_filtered(runtime, capsys):
    def change(state):
        if state["reads"] == 2:
            state["meta"] = dict(REPLACED)
    runtime["on_read"] = change
    out = runtime["run"]()
    assert runtime["submitted"] == [{5: 65535}]
    assert out["detail"]["weights"] == {"5": 1.0}
    assert S.load_json(S.last_good_path())["hotkeys_by_uid"] == {"5": "hk-5"}
    assert "verified submission recipients source=bx_latest" in capsys.readouterr().out


def test_fresh_vector_expiring_before_submission_uses_fallback_or_burns(runtime):
    S.atomic_write(S.last_good_path(), saved())

    def advance(state):
        if state["reads"] == 2:
            state["now"] = NOW + timedelta(hours=5)
            state["head"] = HEAD + 1500
    runtime["on_read"] = advance
    out = runtime["run"]()
    assert out["detail"]["source"] == "burn_fallback_expired"
    assert runtime["submitted"] == [{0: 65535}]


def test_refresh_failure_prevents_submission(runtime):
    runtime["fail_read"] = True
    out = runtime["run"]()
    assert runtime["submitted"] == []
    assert not out["submitted"]


def test_second_change_prevents_submission(runtime):
    def change(state):
        if state["reads"] == 2:
            state["meta"] = dict(REPLACED)
        elif state["reads"] == 3:
            state["meta"] = {**REPLACED, 5: "new-5"}
    runtime["on_read"] = change
    runtime["run"]()
    assert runtime["submitted"] == []


def test_sdk_cannot_add_unverified_recipients(runtime, monkeypatch):
    monkeypatch.setattr(S, "process_for_chain", lambda st, mg, vec: ([3, 5, 7], [10, 10, 1]))
    runtime["run"]()
    assert runtime["submitted"] == []


def test_producer_records_hotkeys_of_paid_registrations(tmp_path, monkeypatch):
    from sn50 import bx, bx_shadow as B
    monkeypatch.setattr(B, "BX_DIR", tmp_path)
    con = B.db()
    B.meta(con, "launch_init", "{}")
    B.meta(con, "launch_ramp_v2", "{}")
    con.commit()
    now = B._utc_s("2026-12-01T17:32:00Z")
    for u in (2, 3, 4):
        k = (u, 1000 + u)
        con.execute(
            "INSERT INTO regs VALUES(?,?,?,?,?,?,?,?)",
            (json.dumps(list(k)), u, now - 86400, json.dumps({p: 0.0 for p in bx.POTS}),
             json.dumps([f"original-{u}"]), "ck", k[1], now - 9 * 86400),
        )
    con.commit()
    monkeypatch.setattr(B, "score_blocks", lambda *args, **kwargs: {p: {} for p in bx.POTS})
    original = bx.pooled_weights

    def payouts(regs, *args, **kwargs):
        _, details, prices, info = original(regs, *args, **kwargs)
        return {(2, 1002): .6, (3, 1003): .4, (4, 1004): 0.0}, details, prices, info

    monkeypatch.setattr(bx, "pooled_weights", payouts)
    out = B.epoch(con, B.Ledger(con), now, .8, seeds=None, shadow=False)
    con.close()
    assert out["weights_by_uid"]
    assert out["hotkeys_by_uid"] == {u: f"original-{u}" for u in out["weights_by_uid"]}
    written = json.loads((tmp_path / "latest.json").read_text())
    assert written["hotkeys_by_uid"] == out["hotkeys_by_uid"]


def test_cycle_transitions_from_legacy_file_to_verified_recipients(runtime):
    runtime["latest"].write_text(json.dumps(legacy_doc()))
    S.atomic_write(S.last_good_path(), {"at_utc": stamp(NOW), "source": "bx_latest",
                                      "weights": {"3": 1.0}})
    out = runtime["run"]()
    assert out["detail"]["legacy_transition"]
    assert len(runtime["submitted"]) == 1 and set(runtime["submitted"][0]) == {3, 5}
    saved_legacy = S.load_json(S.last_good_path())
    assert saved_legacy["legacy_transition"]
    runtime["run"]("dryrun")
    assert S.load_json(S.last_good_path())["legacy_transition"]

    runtime["latest"].write_text(json.dumps(doc()))
    out = runtime["run"]("dryrun")
    assert not out["detail"].get("legacy_transition")
    bound = S.load_json(S.last_good_path())
    assert bound["hotkeys_by_uid"] == doc()["hotkeys_by_uid"]
    assert "legacy_transition" not in bound

    runtime["latest"].write_text(json.dumps(legacy_doc()))
    runtime["meta"] = dict(REPLACED)
    out = runtime["run"]("dryrun")
    assert out["detail"]["source"] == "last_good"
    assert out["detail"]["weights"] == {"5": 1.0}
