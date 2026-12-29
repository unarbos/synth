"""2.27: pay uses each pot's last six matured 12 h blocks."""
import copy
import json

import pytest

from sn50 import bx, bx_shadow as S, bx_straddle

B = bx.BLOCK_S
T = S._utc_s
NOW = T("2026-12-20T02:00:00Z")
A, C = (1, 1001), (2, 1002)


def regs(d0=0.0):
    return {k: bx.Registration(k, k[0], NOW - 30 * 86400, d0=d0) for k in (A, C)}


def latest(pot, now=NOW):
    return ((now - B - bx.PAY_LAG_S[pot]) // B) * B


def history(pot, now=NOW):
    end = latest(pot, now)
    return {b: {A: 1.0, C: 0.5} for b in range(end - 11 * B, (now // B) * B + B, B)}


def test_maturity_constants_match_runner():
    for pot, comp in S.POT_COMP.items():
        assert bx.PAY_LAG_S[pot] == S.MATURE_S[comp]


@pytest.mark.parametrize("pot,old_count", [("1h", 5), ("24h_crypto", 3), ("24h_eq", 3)])
def test_six_matured_blocks_and_clock_boundaries(pot, old_count):
    for hour in (0, 1, 2, 11, 12, 13, 14, 23):
        now = T("2026-12-20T00:00:00Z") + hour * 3600
        cr = {b: {A: 1.0, C: 0.5} for b in range(T("2026-12-10T00:00:00Z"), now + 1, B)}
        pay, active = S.pay_credits({p: dict(cr) for p in bx.POTS}, now)
        assert active
        _, new, _ = bx.bx_weights(regs(), pay[pot], now, pot=pot, matured_window=True)
        assert new[A]["trail"] == pytest.approx(6.0)
        start = bx.pay_window_start(pay[pot], now, pot, True)
        assert start == max(pay[pot]) - 5 * B
        assert all(b + B + bx.PAY_LAG_S[pot] <= now for b in pay[pot])
    pay, _ = S.pay_credits({p: history(p) for p in bx.POTS}, NOW)
    _, old, _ = bx.bx_weights(regs(), pay[pot], NOW, pot=pot)
    assert old[A]["trail"] == pytest.approx(old_count)

    boundary = latest(pot) + B + bx.PAY_LAG_S[pot]
    assert bx.pay_window_start({}, boundary - 1, pot, True) == latest(pot) - 6 * B
    assert bx.pay_window_start({}, boundary, pot, True) == latest(pot) - 5 * B


@pytest.mark.parametrize("pot", list(bx.POTS))
def test_debt_moves_with_window_and_unmatured_blocks_do_not_pay(pot):
    end = latest(pot)
    start = end - 5 * B
    cr = history(pot)
    cr[start - B] = {A: -100.0, C: 0.0}
    cr[start - 7 * B] = {A: -1000.0, C: 0.0}
    cr[start] = {A: -2.0, C: 0.5}
    for b in cr:
        if b > end:
            cr[b] = {A: 10000.0, C: 10000.0}
    pay, _ = S.pay_credits({p: copy.deepcopy(cr) for p in bx.POTS}, NOW)
    original = copy.deepcopy(pay[pot])
    r = regs(d0=1.0)
    _, det, _ = bx.bx_weights(r, pay[pot], NOW, pot=pot, matured_window=True)
    assert det[A]["trail"] == pytest.approx(3.0)
    assert det[A]["D"] == pytest.approx(bx.debt_at(r[A], pay[pot], start, pot))
    assert det[A]["v"] == pytest.approx(3.0 + det[A]["D"])
    assert det[C]["D"] == pytest.approx(0.0)
    assert pay[pot] == original
    # Restoring an older block makes it trailing credit again; it is not also counted in debt.
    debt_reg = bx.Registration(A, 1, NOW - 30 * 86400, d0=0.5)
    simple = {start - B: {A: -3.0}, start: {A: 2.0}, end: {A: 1.0}}
    _, d, _ = bx.bx_weights({A: debt_reg}, simple, NOW, pot=pot, matured_window=True)
    assert d[A]["D"] == pytest.approx(-3.5)
    assert d[A]["v"] == pytest.approx(-0.5)


def test_debt_cutoff_entry_debt_and_keepalive():
    pot = "24h_crypto"
    end = latest(pot)
    start = end - 5 * B
    cr = {start: {A: 2.0, C: 0.0}, end: {A: 1.0}}
    r = regs(d0=1.0)
    r[C].d0 = 0.25
    _, det, _ = bx.bx_weights(r, cr, NOW, pot=pot, presence={A: 0.0, C: 1.0}, matured_window=True)
    assert det[A]["D"] == -1.0 and det[A]["v"] == 2.0
    assert det[C]["played"] and det[C]["keepalive"] == "answered"
    pre = start - B
    cr[pre] = {A: -50.0}
    _, excluded, _ = bx.bx_weights(r, cr, NOW, pot=pot, debt_from=start, matured_window=True)
    assert excluded[A]["D"] == -1.0


def test_straddle_claims_use_matured_window(monkeypatch):
    pot = "24h_crypto"
    end = latest(pot)
    cr = {end - 5 * B: {A: 3.0, C: 1.0}, end: {A: -0.5, C: 1.0}}
    r = regs()
    monkeypatch.setattr(bx_straddle, "pot_clusters", lambda *args, **kwargs: [[A, C]])
    out, report = bx_straddle.apply_pay_time(None, {pot: cr}, r, NOW, {}, S.POT_COMP, S.POT_ASSETS,
                                             matured_window=True)
    assert not report["errors"]
    assert report["shares"][pot] == [[pytest.approx(2.5 / 4.5), pytest.approx(2.0 / 4.5)]]
    _, det, _ = bx.bx_weights(r, out[pot], NOW, pot=pot, matured_window=True)
    assert det[A]["v"] + det[C]["v"] == pytest.approx(4.5)
    old = bx_straddle.member_claims(r, cr, [A, C], NOW, pot=pot)
    assert old == {A: 0.0, C: 1.0}


def test_empty_and_carry_behavior():
    r = regs()
    w, det, p = bx.bx_weights(r, {}, NOW, pot="1h", matured_window=True)
    assert sum(w.values()) == 0 and p is None
    carry = {pot: bx.PotCarry(mode="spread", W=6, tranches=[[0.5, 0.1, 5]]) for pot in bx.POTS}
    cr = S.pay_credits({pot: history(pot) for pot in bx.POTS}, NOW)[0]
    other = copy.deepcopy(carry)
    a = bx.pooled_weights(r, cr, NOW, 28.4, carry=carry, dt_blocks=0.1, mode="spread")
    b = bx.pooled_weights(r, cr, NOW, 28.4, carry=other, dt_blocks=0.1, mode="spread", matured_window=True)
    assert a[3]["pots"] == b[3]["pots"]
    assert {p: c.to_json() for p, c in carry.items()} == {p: c.to_json() for p, c in other.items()}


@pytest.mark.parametrize("matured", [True, False])
def test_epoch_enables_only_matured_pay_and_keeps_carry(tmp_path, monkeypatch, matured):
    monkeypatch.setattr(S, "BX_DIR", tmp_path)
    con = S.db()
    for k, v in (("launch_init", "{}"), ("launch_ramp_v2", "{}"), ("d0_reprice_v24", "{}")):
        S.meta(con, k, v)
    for k in (A, C):
        born = NOW - 30 * 86400
        con.execute("INSERT INTO regs VALUES(?,?,?,?,?,?,?,?)",
                    (json.dumps(list(k)), k[0], born, json.dumps({p: 0.0 for p in bx.POTS}),
                     json.dumps([f"hk{k[0]}"]), "ck", k[1], born))
    now = NOW
    if matured:
        cr = {p: history(p) for p in bx.POTS}
    else:
        # No matured 24h credit: the epoch keeps the legacy fallback.
        start = (now // B) * B
        cr = {p: {start: {A: 1.0}} for p in bx.POTS}
        cr["1h"][start - 6 * B] = {C: 3.0}
    saved = {"mode": "launch", "unpaid": bx.UNPAID_MODE, "last": now - 72 * 60,
             "epochs": 7, "all_empty": 1,
             "pots": {p: bx.PotCarry(burned=0.1).to_json() for p in bx.POTS}}
    S.meta(con, "pot_carry", json.dumps(saved))
    con.commit()
    monkeypatch.setattr(S, "score_blocks", lambda *args, **kwargs: copy.deepcopy(cr))
    seen = {}
    original = bx_straddle.apply_pay_time

    def wrapped(*args, **kwargs):
        seen["matured_window"] = kwargs.get("matured_window", False)
        return original(*args, **kwargs)

    monkeypatch.setattr(bx_straddle, "apply_pay_time", wrapped)
    monkeypatch.setattr(bx_straddle, "pot_clusters", lambda *args, **kwargs: [])
    out = S.epoch(con, S.Ledger(con), now, 0.8, seeds=None, shadow=False)
    det = json.loads(con.execute("SELECT detail FROM epochs").fetchone()[0])["regs"]
    st = json.loads(S.meta(con, "pot_carry"))
    assert seen["matured_window"] is matured
    assert out["pay_matured_only"]["active"] is matured
    for p in bx.POTS:
        assert det[p][json.dumps(list(A))]["trail"] == pytest.approx(6.0 if matured else 1.0)
        if not matured:
            assert det[p][json.dumps(list(C))]["trail"] == 0.0
        assert st["pots"][p]["burned"] == pytest.approx(0.1)
    assert st["epochs"] == 8 and st["all_empty"] == 1
    con.close()
