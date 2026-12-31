"""BX per-pot credit export: sums, no forecasts/secrets, public schema."""
import json
import sqlite3
from pathlib import Path

import pytest

from sn50.bx_pot_credit_publish import (
    parquet_bytes,
    FORBIDDEN_KEYS, assert_public_safe, block_status, build, check_sums,
    contribution_sums, epoch_rows, parse_reg_key, public_latest_doc,
)


def test_parse_and_status():
    assert parse_reg_key("[67, 123]") == (67, 123)
    assert parse_reg_key([120, 9303444]) == (120, 9303444)
    # first-seen key written while the registration map was stale (live 2026-11-28 08:36Z, uid 241)
    assert parse_reg_key('[241, "seen1795854983"]') == (241, "seen1795854983")
    assert block_status(1, 1) == "FINAL"
    assert block_status(0, 1) == "provisional"
    assert block_status(0, 0) == "provisional"


def test_contributions_sum_to_final_weight():
    detail = {
        "pots": {
            "1h": {"paid": True, "share": 1 / 3, "effective_share": 0.5, "redistributed_in": 1 / 6, "redistributed_out": 0.0},
            "24h_crypto": {"paid": True, "share": 1 / 3, "effective_share": 0.5, "redistributed_in": 1 / 6, "redistributed_out": 0.0},
            "24h_eq": {"paid": False, "share": 1 / 3, "effective_share": 0.0, "redistributed_in": 0.0, "redistributed_out": 1 / 3},
        },
        "regs": {
            "1h": {"[7, 1]": {"trail": 2.0, "D": 0.0, "v": 2.0, "ramp": 1.0, "w": 0.4},
                   "[67, 2]": {"trail": -1.0, "D": 0.0, "v": -1.0, "ramp": 1.0, "w": 0.0}},
            "24h_crypto": {"[7, 1]": {"trail": 1.0, "D": 0.0, "v": 1.0, "ramp": 1.0, "w": 1.0},
                           "[67, 2]": {"trail": 0.1, "D": 0.0, "v": 0.1, "ramp": 0.5, "w": 0.0}},
            "24h_eq": {"[7, 1]": {"trail": 0.0, "D": 0.0, "v": 0.0, "ramp": 1.0, "w": 0.0},
                       "[67, 2]": {"trail": 0.5, "D": -0.2, "v": 0.3, "ramp": 0.5, "w": 1.0}},
        },
    }
    # 7: 0.5*0.4 + 0.5*1.0 + 0.0*0.0 = 0.7; 67: all zero because eq effective_share is 0
    weights = {"7": 0.7, "67": 0.0}
    rows = epoch_rows(detail, weights, "2026-11-27T22:00:00Z", 1, "redistribute", "2026-11-26T23:35:00Z", {})
    assert check_sums(rows, weights) == []
    assert contribution_sums(rows) == {7: 0.7, 67: 0.0}
    seven = [r for r in rows if r["uid"] == 7]
    assert abs(sum(r["contribution"] for r in seven) - 0.7) < 1e-15
    eq67 = next(r for r in rows if r["uid"] == 67 and r["pot"] == "24h_eq")
    assert eq67["credit_trailing"] == 0.5 and eq67["debt"] == -0.2 and eq67["contribution"] == 0.0


def _memdb():
    con = sqlite3.connect(":memory:")
    con.row_factory = sqlite3.Row
    con.executescript(
        """
        CREATE TABLE regs(key TEXT PRIMARY KEY, uid INTEGER, born REAL, d0 REAL, hotkeys TEXT, coldkey TEXT, reg_block INTEGER, ramp_start REAL);
        CREATE TABLE pblocks(pot TEXT, start INTEGER, final INTEGER, computed_at TEXT, credits TEXT, info TEXT, seed TEXT, matured INTEGER, PRIMARY KEY(pot, start));
        CREATE TABLE epochs(at TEXT PRIMARY KEY, mode TEXT, chain_block INTEGER, weights TEXT, detail TEXT, P REAL, T_reg REAL);
        """
    )
    # coldkey must exist in the source db but must never be exported
    con.execute(
        "INSERT INTO regs VALUES(?,?,?,?,?,?,?,?)",
        ("[67, 10]", 67, 0, 0, '["5Hotkey67"]', "5COLDKEY_MUST_NOT_LEAK", 10, None),
    )
    con.execute(
        "INSERT INTO regs VALUES(?,?,?,?,?,?,?,?)",
        ("[7, 11]", 7, 0, 0, '["5Hotkey7"]', "5ANOTHER_COLD", 11, None),
    )
    detail = {
        "pots": {
            "1h": {"paid": True, "share": 1 / 3, "effective_share": 1 / 3, "redistributed_in": 0, "redistributed_out": 0},
            "24h_crypto": {"paid": True, "share": 1 / 3, "effective_share": 1 / 3, "redistributed_in": 0, "redistributed_out": 0},
            "24h_eq": {"paid": True, "share": 1 / 3, "effective_share": 1 / 3, "redistributed_in": 0, "redistributed_out": 0},
        },
        "regs": {
            "1h": {"[7, 11]": {"trail": 3.0, "D": 0.0, "v": 3.0, "ramp": 1.0, "w": 1.0},
                   "[67, 10]": {"trail": -2.0, "D": 0.0, "v": -2.0, "ramp": 1.0, "w": 0.0}},
            "24h_crypto": {"[7, 11]": {"trail": 0.0, "D": 0.0, "v": 0.0, "ramp": 1.0, "w": 0.0},
                           "[67, 10]": {"trail": 0.0, "D": 0.0, "v": 0.0, "ramp": 1.0, "w": 0.0}},
            "24h_eq": {"[7, 11]": {"trail": 0.0, "D": 0.0, "v": 0.0, "ramp": 1.0, "w": 0.0},
                       "[67, 10]": {"trail": 1.5, "D": 0.0, "v": 1.5, "ramp": 1.0, "w": 1.0}},
        },
        "sink": 0.0,
    }
    weights = {"7": 1 / 3, "67": 1 / 3}
    con.execute(
        "INSERT INTO epochs VALUES(?,?,?,?,?,?,?)",
        ("2026-11-27T22:00:00Z", "launch", 9600000, json.dumps(weights), json.dumps(detail), 0, 0),
    )
    info = {"players": 2, "cold": 0, "v_all": 1.0, "rows_fit": 600, "rows_eval": 100, "nco": 512, "skipped": False, "seed_kind": "post_end"}
    con.execute(
        "INSERT INTO pblocks VALUES(?,?,?,?,?,?,?,?)",
        ("1h", 1795737600, 0, "2026-11-27T14:00:00Z", json.dumps({"[7, 11]": 3.0, "[67, 10]": -2.0}), json.dumps(info), "post_end", 1),
    )
    con.execute(
        "INSERT INTO pblocks VALUES(?,?,?,?,?,?,?,?)",
        ("24h_eq", 1795737600, 0, "2026-11-27T22:00:00Z", json.dumps({"[67, 10]": 1.5}), json.dumps(info), "fallback", 0),
    )
    return con, weights


def test_build_sums_and_omits_secrets_and_forecasts():
    con, weights = _memdb()
    latest = {"weights_by_uid": weights, "ledger_start_utc": "2026-11-26T23:35:00Z",
              "unpaid_mode": "redistribute", "unallocated_share": 0.0}
    bundle = build(con, latest)
    assert check_sums(bundle["current"], weights) == []
    doc = public_latest_doc(bundle)
    assert_public_safe(doc)
    blob = json.dumps(doc)
    assert "5COLDKEY_MUST_NOT_LEAK" not in blob
    assert "5ANOTHER_COLD" not in blob
    assert "coldkey" not in blob
    assert "simulation_output" not in blob
    # forbidden names must not appear as object keys (the prose may say "forecasts")
    def keys(o, acc=None):
        acc = acc if acc is not None else set()
        if isinstance(o, dict):
            acc.update(map(str, o))
            for v in o.values():
                keys(v, acc)
        elif isinstance(o, list):
            for v in o:
                keys(v, acc)
        return acc
    assert not (keys(doc) & FORBIDDEN_KEYS)
    # hotkeys are public and included
    assert any(r["hotkey"] == "5Hotkey67" for r in doc["rows"])
    # block flags
    statuses = {b["status"] for b in doc["blocks"]}
    assert statuses == {"provisional"}
    matured = {b["pot"]: b["matured"] for b in doc["blocks"]}
    assert matured["1h"] == 1 and matured["24h_eq"] == 0
    # uid 67 is paid only from eq_24h
    rows67 = [r for r in doc["rows"] if r["uid"] == 67]
    assert abs(sum(r["contribution"] for r in rows67) - 1 / 3) < 1e-12
    eq = next(r for r in rows67 if r["pot"] == "24h_eq")
    assert eq["pot_weight"] == 1.0 and eq["credit_trailing"] == 1.5


def test_assert_public_safe_rejects_forecasts():
    with pytest.raises(ValueError):
        assert_public_safe({"uid": 1, "counts": [1, 2, 3]})
    with pytest.raises(ValueError):
        assert_public_safe({"coldkey": "5x"})


def test_epoch_rows_with_first_seen_key():
    """Red-team 2026-11-28T12:05Z: the publisher crashed from 08:38Z on a (uid, "seen<ts>") registration key."""
    detail = {"pots": {"1h": {"paid": True, "share": 1.0, "effective_share": 1.0}},
              "regs": {"1h": {'[241, "seen1795854983"]': {"trail": 0.0, "D": 0.0, "v": 0.0, "ramp": 0.1, "w": 0.0},
                              "[7, 1]": {"trail": 1.0, "D": 0.0, "v": 1.0, "ramp": 1.0, "w": 1.0}}}}
    rows = epoch_rows(detail, {"7": 1.0}, "2026-11-28T12:00:00Z", 1, "redistribute", "2026-11-26T23:35:00Z",
                      {(241, "seen1795854983"): "hk241"})
    r = [x for x in rows if x["uid"] == 241][0]
    assert r["reg_block"] == "seen1795854983" and r["hotkey"] == "hk241"
    assert_public_safe(rows)


def test_parquet_bytes_accepts_first_seen_reg_block():
    """A mixed int / 'seen<ts>' reg_block column must still encode (live failure after 2a85f25)."""
    import io
    import pyarrow.parquet as pq
    rows = [
        {"uid": 7, "reg_block": 1, "credit_trailing": 1.0, "pot": "1h"},
        {"uid": 241, "reg_block": "seen1795854983", "credit_trailing": 0.0, "pot": "1h"},
        {"uid": 9, "reg_block": None, "credit_trailing": 0.0, "pot": "1h"},
    ]
    import pandas as pd
    blob = parquet_bytes(rows)
    df = pq.read_table(io.BytesIO(blob)).to_pandas()
    assert list(df["uid"]) == [7, 241, 9]
    s = df["reg_block"].astype("string")
    assert list(s) == ["1", "seen1795854983", pd.NA]



def test_blocks_meta_publishes_block_aggregates():
    """blocks_meta carries v(all), v(H) - v(H0), the credit sum and the rule flags; old blocks without them give None."""
    con, weights = _memdb()
    info = {"players": 2, "cold": 0, "v_all": -12.5, "v_house_pub": 3.25, "pub_cols": 4, "pub_cols_fit": 9,
            "min_fit_share": 1 / 24, "pub_min_fit_share": 0.5, "rows_fit": 600, "rows_eval": 100, "skipped": False}
    con.execute("INSERT INTO pblocks VALUES(?,?,?,?,?,?,?,?)",
                ("24h_crypto", 1795737600, 1, "2026-11-28T22:00:00Z", json.dumps({"[7, 11]": 2.0, "[67, 10]": -0.5}),
                 json.dumps(info), "final", 1))
    latest = {"weights_by_uid": weights, "ledger_start_utc": "2026-11-26T23:35:00Z",
              "unpaid_mode": "redistribute", "unallocated_share": 0.0}
    bundle = build(con, latest)
    meta = {b["pot"]: b for b in bundle["blocks_meta"]}
    b = meta["24h_crypto"]
    assert b["v_all"] == -12.5 and b["v_house_pub"] == 3.25 and b["sum_credit"] == 1.5
    assert b["pub_cols"] == 4 and b["pub_cols_fit"] == 9 and b["pub_min_fit_share"] == 0.5
    old = meta["1h"]                                  # written before the new info keys existed
    assert old["v_all"] == 1.0 and old["v_house_pub"] is None and old["sum_credit"] == 1.0
    doc = public_latest_doc(bundle)
    assert_public_safe(doc)
    parquet_bytes(bundle["blocks_meta"])              # mixed None / float columns serialise


def test_makeup_rows_restore_the_sum_and_are_checked():
    from sn50.bx_pot_credit_publish import apply_makeup, check_makeup, MAKEUP_POT
    detail = {"pots": {p: {"paid": True, "share": 1 / 3, "effective_share": 1 / 3} for p in ("1h", "24h_crypto", "24h_eq")},
              "regs": {p: {"[7, 1]": {"w": 0.5}, "[9, 3]": {"w": 0.5}, "[12, 4]": {"w": 0.0}} for p in ("1h", "24h_crypto", "24h_eq")}}
    # make-up share 0.25 to uid 12 (owed); 7 and 9 scaled by 0.75
    weights = {"7": 0.375, "9": 0.375, "12": 0.25}
    rows = epoch_rows(detail, weights, "2026-12-05T17:57:46Z", 1, "redistribute", "2026-11-26T23:35:00Z", {})
    assert check_sums(rows, weights) != []                        # the 2.7 failure
    rows = apply_makeup(rows, weights, {12})
    assert check_sums(rows, weights) == [] and check_makeup(rows, {12}) == []
    mk = [r for r in rows if r["pot"] == MAKEUP_POT]
    assert len(mk) == 1 and mk[0]["uid"] == 12 and abs(mk[0]["contribution"] - 0.25) < 1e-15
    assert all(abs(r["makeup_scale"] - 0.75) < 1e-15 for r in rows)
    assert set(mk[0]) == set(rows[0])                             # same columns (parquet schema)
    assert check_makeup(rows, {9}) != []                          # a make-up row for a uid not in the ledger is refused


def test_no_makeup_leaves_rows_unchanged():
    from sn50.bx_pot_credit_publish import apply_makeup
    detail = {"pots": {"1h": {"paid": True, "share": 1.0, "effective_share": 1.0}}, "regs": {"1h": {"[7, 1]": {"w": 1.0}}}}
    rows = epoch_rows(detail, {"7": 1.0}, "t", 1, "redistribute", "", {})
    before = [dict(r) for r in rows]
    assert apply_makeup(rows, {"7": 1.0}, {7}) == before and apply_makeup(rows, {"7": 1.0}, set()) == before



def test_carried_registration_is_exported_under_its_new_uid(tmp_path):
    con, _ = _memdb()
    con.execute("CREATE TABLE meta(k TEXT PRIMARY KEY, v TEXT)")
    con.execute("UPDATE regs SET uid=251 WHERE key='[67, 10]'")
    con.execute("INSERT INTO meta VALUES(?,?)", ("prune_carryover:5Hotkey67", json.dumps(
        {"old_key": [67, 10], "uid": 251, "reg_block": 9600100, "fresh_key": None, "pruned_block": 9600050})))
    detail = {"pots": {"1h": {"paid": True, "share": 1.0, "effective_share": 1.0}},
              "regs": {"1h": {"[67, 10]": {"trail": 2.0, "D": -0.5, "v": 1.5, "ramp": 1.0, "w": 0.6},
                              "[7, 11]": {"trail": 1.0, "D": 0.0, "v": 1.0, "ramp": 1.0, "w": 0.4}}}}
    weights = {"251": 0.6, "7": 0.4, "67": 0.0}
    con.execute("INSERT INTO epochs VALUES(?,?,?,?,?,?,?)",
                ("2026-12-31T10:41:14Z", "launch", 9600200, json.dumps(weights), json.dumps(detail), 0, 0))
    b = build(con, {"weights_by_uid": weights}, dvol_dir=tmp_path)
    assert check_sums(b["current"], weights) == []
    now = [r for r in b["current"] if r["hotkey"] == "5Hotkey67"]
    assert len(now) == 1 and now[0]["uid"] == 251 and now[0]["reg_block"] == 10
    old = [r for r in b["epochs"] if r["at_utc"] == "2026-11-27T22:00:00Z" and r["hotkey"] == "5Hotkey67"]
    assert old and {r["uid"] for r in old} == {67}
    later = [r for r in b["epochs"] if r["at_utc"] == "2026-12-31T10:41:14Z" and r["hotkey"] == "5Hotkey67"]
    assert len(later) == 1 and later[0]["uid"] == 251
