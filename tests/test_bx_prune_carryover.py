"""2.31: explicit prune carryover for the two hotkeys pruned in the 2026-12-30 burn window."""
import json, sqlite3
import pytest
from sn50 import bx_shadow as S

HK245 = "5HKmPvt8fG22za5pxW7hFoL3pUfJREmtKk7qpcsAoWNTGXvw"
CK245 = "5HmkZEsw6Aj2CBF3Cxx7Be6Dic6eCox8fUsaLXxjQaBWpCDP"
HK91 = "5HHF1poAVXReAE6bF79uVkRYrYshaqhTHLzKw5KLKDEv2w2w"
CK91 = "5G6ihvAGTYxHXD9hwWWqrB1VrcqLNYxouBHMxVRbABTtGSg8"
P = {"1h": 5.0, "24h_crypto": 5.0, "24h_eq": 5.0}
T0 = 1795637113.0


@pytest.fixture
def con(tmp_path, monkeypatch):
    monkeypatch.setattr(S, "BX_DIR", tmp_path / "bx")
    monkeypatch.delenv("BX_PRUNE_CARRYOVER", raising=False)
    c = S.db()
    yield c
    c.close()


def seed_old(con):
    rows = [
        ("[245, 9295199]", 245, T0, {"1h": 0.0, "24h_crypto": 0.0, "24h_eq": 0.0}, [HK245], CK245, 9295199, 1795741200.0),
        ("[91, 9331185]", 91, 1794949860.0, {"1h": 0.0, "24h_crypto": 0.0, "24h_eq": 0.0}, [HK91], CK91, 9331185, None),
        ("[245, 9836402]", 245, 1798654940.5, {"1h": 1.0, "24h_crypto": 1.0, "24h_eq": 1.0}, ["5E2hLWnSsbk9FdFcRumsihEE8xaMTcGRcZPeCqVg7rWeC5VT"], "5FLbhrTCNXNo6idQSZdnFKW4gwYberxdmu7jnBt1VvxdyNqk", 9836402, None),
        ("[91, 9836516]", 91, 1798659076.9, {"1h": 1.0, "24h_crypto": 1.0, "24h_eq": 1.0}, ["5HTsoK6pfnmeRJHbL29p1kbcecURBzkrQQ1PzE8kZSrJc8wv"], "5D7c2UWFiZ3ss8wNfhGEZjGRn86N7fftuPH9DiWKU6mmrhEV", 9836516, None),
    ]
    for k, uid, born, d0, hks, ck, rb, rs in rows:
        con.execute("INSERT OR REPLACE INTO regs(key, uid, born, d0, hotkeys, coldkey, reg_block, ramp_start) VALUES(?,?,?,?,?,?,?,?)",
                    (k, uid, born, json.dumps(d0), json.dumps(hks), ck, rb, rs))
    con.commit()


def current(led, uid):
    return led.t.by_uid[uid][0]


def test_list_is_exactly_the_two_verified_hotkeys():
    doc = json.loads((S.pathlib.Path(S.__file__).with_name("prune_carryover.json")).read_text())
    got = {(e["hotkey"], e["coldkey"], tuple(e["old_key"]), e["pruned_block"]) for e in doc["entries"]}
    assert got == {(HK245, CK245, (245, 9295199), 9836402), (HK91, CK91, (91, 9331185), 9836516)}
    assert all(e.get("reason") for e in doc["entries"])


def test_same_hotkey_on_new_uid_continues_old_registration(con):
    seed_old(con)
    led = S.Ledger(con)
    led.observe(120, HK245, CK245, 9840100, 1798700000.0, P, 0.5)
    reg = current(led, 120)
    assert reg.key == (245, 9295199)
    assert reg.born == T0 and reg.ramp_start == 1795741200.0
    assert reg.d0 == {"1h": 0.0, "24h_crypto": 0.0, "24h_eq": 0.0}
    assert reg.uid == 120
    assert led.hk2key[(120, HK245)] == (245, 9295199)
    assert led.hk2key[(245, HK245)] == (245, 9295199)      # forecasts sent before the prune
    assert (120, 9840100) not in led.t.regs                  # no fresh registration with a new entry debt
    # next syncs keep it, also across a reload
    led.observe(120, HK245, CK245, 9840100, 1798700060.0, P, 0.5)
    assert current(led, 120).key == (245, 9295199)
    con.commit()
    led2 = S.Ledger(con)
    assert current(led2, 120).key == (245, 9295199) and led2.hk2key[(120, HK245)] == (245, 9295199)
    led2.observe(120, HK245, CK245, 9840100, 1798700120.0, P, 0.5)
    assert current(led2, 120).key == (245, 9295199)
    assert current(led2, 120).ramp_start == 1795741200.0


def test_other_hotkeys_and_other_coldkey_get_a_fresh_registration(con):
    seed_old(con)
    led = S.Ledger(con)
    led.observe(130, "5Fxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx", "5Gyyyy", 9840200, 1798700000.0, P, 0.5)
    assert current(led, 130).key != (245, 9295199) and current(led, 130).d0 == {"1h": 1.0, "24h_crypto": 1.0, "24h_eq": 1.0}
    # listed hotkey under a different coldkey is not the same owner: fresh registration
    led.observe(131, HK91, "5GDifferentColdkeyxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx", 9840201, 1798700000.0, P, 0.5)
    assert current(led, 131).key == (131, 9840201)
    assert current(led, 131).d0 == {"1h": 1.0, "24h_crypto": 1.0, "24h_eq": 1.0}


def test_registration_block_not_after_prune_does_not_carry(con):
    seed_old(con)
    led = S.Ledger(con)
    led.observe(140, HK91, CK91, 9836516, 1798700000.0, P, 0.5)
    assert current(led, 140).key != (91, 9331185)


def test_carryover_applies_once(con):
    seed_old(con)
    led = S.Ledger(con)
    led.observe(120, HK91, CK91, 9840100, 1798700000.0, P, 0.5)
    assert current(led, 120).key == (91, 9331185)
    # the restored registration is pruned again and the hotkey registers a third time: normal fresh registration
    led.observe(120, "5HSomeoneElsexxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx", "5GSomeoneElse", 9840500, 1798710000.0, P, 0.5)
    led.observe(150, HK91, CK91, 9840600, 1798711000.0, P, 0.5)
    assert current(led, 150).key == (150, 9840600)
    assert current(led, 150).d0 == {"1h": 1.0, "24h_crypto": 1.0, "24h_eq": 1.0}


def test_fresh_registration_recorded_before_rule_is_linked_on_load(con):
    seed_old(con)
    con.execute("INSERT OR REPLACE INTO regs(key, uid, born, d0, hotkeys, coldkey, reg_block, ramp_start) VALUES(?,?,?,?,?,?,?,?)",
                ("[77, 9840300]", 77, 1798700000.0, json.dumps({"1h": 1.0, "24h_crypto": 1.0, "24h_eq": 1.0}), json.dumps([HK245]), CK245, 9840300, None))
    con.commit()
    led = S.Ledger(con)
    reg = current(led, 77)
    assert reg.key == (245, 9295199) and reg.born == T0 and reg.ramp_start == 1795741200.0
    assert led.hk2key[(77, HK245)] == (245, 9295199)
    led.observe(77, HK245, CK245, 9840300, 1798700060.0, P, 0.5)
    assert current(led, 77).key == (245, 9295199)
    led2 = S.Ledger(con)
    assert current(led2, 77).key == (245, 9295199)


def test_missing_list_changes_nothing(con, tmp_path, monkeypatch):
    seed_old(con)
    monkeypatch.setenv("BX_PRUNE_CARRYOVER", str(tmp_path / "missing.json"))
    led = S.Ledger(con)
    led.observe(120, HK245, CK245, 9840100, 1798700000.0, P, 0.5)
    assert current(led, 120).key == (120, 9840100)
