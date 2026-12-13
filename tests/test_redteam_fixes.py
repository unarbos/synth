"""Red-team fix package (approved 2026-11-26): pay-layer fallbacks, spread schedule, robust settlement, freshest
publication rowset, 1h stride, Banzhaf seed, launch grandfathering; shadow-only gate and widened house. UTC."""
import math
import os

import numpy as np
import pytest

from sn50 import bx, bx_data, bx_density as D, bx_gate, bx_synth as Y, config as C

DAY = 86400.0
T0 = 1_800_000_000.0 - (1_800_000_000.0 % bx.BLOCK_S)


# ------------------------------------------------------------------ 1. pay-layer fallbacks
def test_no_uniform_or_trail_pay_with_nulls():
    now = 30 * DAY
    regs = {("old", i): bx.Registration(("old", i), i, 0.0, d0=1.0) for i in range(5)}
    regs[("fresh", 0)] = bx.Registration(("fresh", 0), 9, now - 60, d0=1.0)
    regs[("absent", 0)] = bx.Registration(("absent", 0), 10, now - 60, d0=1.0)
    b0 = (now // bx.BLOCK_S) * bx.BLOCK_S - bx.BLOCK_S
    cred = {b0 - 4 * DAY: {("old", i): -5.0 for i in range(5)}, b0: {("old", i): -0.1 for i in range(5)}}
    cred[b0][("fresh", 0)] = 0.01          # old trail branch: fresh took 100% of the pot
    w, det, _ = bx.bx_weights(regs, cred, now)
    assert all(x == 0.0 for x in w.values())
    cred[b0][("fresh", 0)] = -0.01         # old uniform branch: 1/7 to everyone, the non-submitter included
    w, det, _ = bx.bx_weights(regs, cred, now)
    assert all(x == 0.0 for x in w.values())
    W, _, _, info = bx.pooled_weights(regs, {p: cred for p in bx.POTS}, now, pot_3d=28.4)
    assert sum(W.values()) == 0.0 and info["sink"] == pytest.approx(1.0)


def test_non_submitter_never_paid_and_no_launch_uniform_window():
    now = T0 + 20 * DAY
    regs = {("a", 1): bx.Registration(("a", 1), 1, T0), ("idle", 2): bx.Registration(("idle", 2), 2, T0)}
    # no credit at all (e.g. the first epoch after the ledger start): nobody is paid, nothing is uniform
    W, _, _, info = bx.pooled_weights(regs, {}, now, pot_3d=28.4)
    assert W[("idle", 2)] == 0.0 and W[("a", 1)] == 0.0 and info["sink"] == pytest.approx(1.0)
    cr = {now - bx.BLOCK_S: {("a", 1): 0.5}}
    W, _, _, info = bx.pooled_weights(regs, {"1h": cr}, now, pot_3d=28.4, mode="spread")
    assert W[("idle", 2)] == 0.0 and W[("a", 1)] == pytest.approx(1 / 3)
    W, _, _, info = bx.pooled_weights(regs, {"1h": cr}, now, pot_3d=28.4, mode="redistribute")
    assert W[("idle", 2)] == 0.0 and W[("a", 1)] == pytest.approx(1.0) and info["sink"] == pytest.approx(0.0)


# ------------------------------------------------------------------ redistribute (default)
def test_redistribute_is_default():
    assert bx.UNPAID_MODE == "redistribute" or os.environ.get("BX_UNPAID_MODE")
    assert bx.PotCarry().mode == bx.UNPAID_MODE


def _three(now):
    regs = {k: bx.Registration(k, i, T0) for i, k in enumerate([("a", 1), ("c", 3), ("b", 2), ("idle", 4), ("neg", 5)])}
    regs[("z", 6)] = bx.Registration(("z", 6), 6, T0, ramp_start=float("inf"))     # positive credit, ramp 0
    b = now - bx.BLOCK_S
    cr = {"1h": {b: {("a", 1): 1.0, ("c", 3): 3.0, ("neg", 5): -1.0, ("z", 6): 2.0}},
          "24h_crypto": {b: {("b", 2): 1.0, ("z", 6): 2.0}},
          "24h_eq": {b: {("neg", 5): -0.5, ("z", 6): 5.0}}}               # eq: nobody with ramp * v > 0
    return regs, cr


def test_redistribute_equal_split_and_receiving_pot_rule():
    now = T0 + 20 * DAY
    regs, cr = _three(now)
    W, _, _, info = bx.pooled_weights(regs, cr, now, pot_3d=28.4, mode="redistribute")
    assert info["sink"] == pytest.approx(0.0) and sum(W.values()) == pytest.approx(1.0) and not info["all_pots_empty"]
    w1, _, _ = bx.bx_weights(regs, cr["1h"], now)
    for k in regs:                                   # 1h pot: half of the emission, by the 1h pot's own weights
        if k != ("b", 2):
            assert W[k] == pytest.approx(0.5 * w1[k])
    assert W[("b", 2)] == pytest.approx(0.5)
    assert info["pots"]["24h_eq"]["redistributed_out"] == pytest.approx(1 / 3)
    assert info["pots"]["1h"]["effective_share"] == pytest.approx(0.5) == info["pots"]["24h_crypto"]["effective_share"]


def test_redistribute_never_pays_zero_ramp_nonpositive_or_absent():
    now = T0 + 20 * DAY
    regs, cr = _three(now)
    W, _, _, _ = bx.pooled_weights(regs, cr, now, pot_3d=28.4, mode="redistribute")
    assert W[("idle", 4)] == 0.0 and W[("neg", 5)] == 0.0 and W[("z", 6)] == 0.0


def test_redistribute_pro_rata_to_pot_budgets(monkeypatch):
    monkeypatch.setattr(bx, "POTS", {"1h": 0.5, "24h_crypto": 0.3, "24h_eq": 0.2})
    now = T0 + 20 * DAY
    regs, cr = _three(now)
    W, _, _, info = bx.pooled_weights(regs, cr, now, pot_3d=28.4, mode="redistribute")
    assert W[("b", 2)] == pytest.approx(0.3 / 0.8) and info["pots"]["1h"]["effective_share"] == pytest.approx(0.5 / 0.8)


def test_redistribute_all_pots_empty_carries_then_burns_never_over_one():
    now = T0 + 20 * DAY
    regs, cr = _three(now)
    empty = {p: {now - bx.BLOCK_S: {("neg", 5): -1.0}} for p in bx.POTS}
    carry = {p: bx.PotCarry(mode="redistribute", W=6) for p in bx.POTS}
    W, _, _, info = bx.pooled_weights(regs, empty, now, 28.4, carry, 1.0)
    assert info["all_pots_empty"] and sum(W.values()) == 0.0 and info["sink"] == pytest.approx(1.0)
    assert all(len(c.tranches) == 1 for c in carry.values())
    tot = []
    for i in range(8):                       # earners return: the carry can never be paid (no unallocated emission)
        W, _, _, info = bx.pooled_weights(regs, cr, now, 28.4, carry, 1.0)
        tot.append(sum(W.values()))
    assert tot == pytest.approx([1.0] * 8)
    assert all(not c.tranches for c in carry.values())
    assert sum(c.burned for c in carry.values()) == pytest.approx(3.0)     # 3 pots x 1 block burned at expiry
    assert sum(c.released for c in carry.values()) == pytest.approx(0.0)


def test_redistribute_absorbed_budget_is_not_carried():
    now = T0 + 20 * DAY
    regs, cr = _three(now)
    carry = {p: bx.PotCarry(mode="redistribute", W=6) for p in bx.POTS}
    for _ in range(5):
        bx.pooled_weights(regs, cr, now, 28.4, carry, 1.0)
    assert all(not c.tranches and c.burned == 0.0 for c in carry.values())


def test_keepalive_needs_ramp():
    now = T0 + 20 * DAY
    regs = {("a", 1): bx.Registration(("a", 1), 1, T0),
            ("z", 2): bx.Registration(("z", 2), 2, T0, d0=5.0, ramp_start=float("inf"))}
    cr = {now - bx.BLOCK_S: {("a", 1): 1.0, ("z", 2): 0.5}}
    w, _, _ = bx.bx_weights(regs, cr, now)
    assert w[("z", 2)] == 0.0 and w[("a", 1)] == pytest.approx(1.0)


# ------------------------------------------------------------------ spread schedule
def test_spread_releases_one_over_w_per_block_never_a_lump():
    c = bx.PotCarry(mode="spread", W=6)
    m, burn = c.step(False, 1.0)                 # one unpaid block: budget 1 carried
    assert m == 0.0 and burn == 0.0
    mults = [c.step(True, 1.0)[0] for _ in range(8)]
    assert mults[:6] == pytest.approx([1 + 1 / 6] * 6) and mults[6:] == pytest.approx([1.0, 1.0])
    assert c.released == pytest.approx(1.0) and c.burned == pytest.approx(0.0)


def test_spread_at_epoch_granularity_and_bounded_multiplier():
    dt = 72 * 60 / bx.BLOCK_S
    c = bx.PotCarry(mode="spread", W=6)
    for _ in range(200):                        # a long unpaid stretch
        c.step(False, dt)
    mults = [c.step(True, dt)[0] for _ in range(80)]
    assert max(mults) <= 2.0 + 1e-9             # never more than 2x the pot's own budget in any epoch
    assert sum(m - 1 for m in mults) * dt <= 6.0 + 1e-6     # at most W blocks of budget are ever released
    assert mults[-1] == pytest.approx(1.0)      # carry fully released or expired after W blocks


def test_unpaid_forever_burns_within_w_and_burn_mode():
    c = bx.PotCarry(mode="spread", W=6)
    for _ in range(20):
        c.step(False, 1.0)
    assert c.released == 0.0 and c.burned == pytest.approx(20 - sum(t[0] for t in c.tranches))
    assert all(t[2] <= 6 for t in c.tranches) and len(c.tranches) <= 6
    b = bx.PotCarry(mode="burn", W=6)
    assert b.step(False, 1.0) == (0.0, 1.0) and b.step(True, 1.0)[0] == 1.0


def test_pooled_carry_never_takes_from_other_pots():
    now = T0 + 20 * DAY; dt = 0.1
    regs = {("a", 1): bx.Registration(("a", 1), 1, T0), ("b", 2): bx.Registration(("b", 2), 2, T0)}
    carry = {p: bx.PotCarry(mode="spread", W=6) for p in bx.POTS}
    ca = {now - bx.BLOCK_S: {("a", 1): 1.0}}; cb = {now - bx.BLOCK_S: {("b", 2): 1.0}}
    for _ in range(20):                          # 1h pot empty, the others pay
        W, _, _, info = bx.pooled_weights(regs, {"24h_crypto": cb, "24h_eq": cb}, now, 28.4, carry, dt)
        assert W[("b", 2)] == pytest.approx(2 / 3) and info["sink"] == pytest.approx(1 / 3)
    for _ in range(5):                           # 1h pot pays again; others still pay: no unallocated emission to release from
        W, _, _, info = bx.pooled_weights(regs, {"1h": ca, "24h_crypto": cb, "24h_eq": cb}, now, 28.4, carry, dt)
        assert W[("b", 2)] == pytest.approx(2 / 3) and W[("a", 1)] == pytest.approx(1 / 3)
    carry = {p: bx.PotCarry(mode="spread", W=6) for p in bx.POTS}
    for _ in range(20):
        bx.pooled_weights(regs, {"24h_crypto": cb, "24h_eq": cb}, now, 28.4, carry, dt)
    W, _, _, info = bx.pooled_weights(regs, {"1h": ca, "24h_crypto": cb}, now, 28.4, carry, dt)   # eq pot unpaid now
    assert W[("b", 2)] == pytest.approx(1 / 3) and 1 / 3 < W[("a", 1)] <= 2 / 3 + 1e-9
    assert sum(W.values()) + info["sink"] == pytest.approx(1.0)


def test_to_uid_vector_is_not_renormalised():
    regs = {("a", 1): bx.Registration(("a", 1), 1, 0.0)}
    v = bx.to_uid_vector({("a", 1): 0.4}, regs, sink=0.6)
    assert v.sum() == pytest.approx(0.4)
    v = bx.to_uid_vector({("a", 1): 0.4}, regs, sink=0.6, sink_uid=0)
    assert v[0] == pytest.approx(0.6) and v.sum() == pytest.approx(1.0)


# ------------------------------------------------------------------ 2. robust settlement
def _panel(asset, px, sigma=0.01, comp="24h"):
    T = 1_800_000_000 - 1_800_000_000 % 3600
    meta = {(asset, T): (sigma, np.zeros(D.N_X))}
    return bx_data.DensityPanel(comp, {}, meta, {asset: px}), T


def test_missing_candle_does_not_drop_row_on_thin_venue():
    T = 1_800_000_000 - 1_800_000_000 % 3600; tm = T // 60
    px = {m: 100.0 for m in range(tm - 400, tm + 1500)}
    for h in D.HORIZONS["24h"]:
        px.pop(tm + h)                                             # every T + h candle missing
        px[tm + h + 1] = 101.0; px[tm + h - 1] = 101.0; px[tm + h + 2] = 101.0
    pan, T = _panel("NVDAX", px)
    assert all(pan.kstar("NVDAX", T, hi) is not None for hi in range(4))
    rs = pan.rowset([("NVDAX", T)], float("inf"))
    assert rs is not None and len(rs) == 4                        # the row set is fixed at T
    pb, T = _panel("BTC", px)                                     # Binance keeps the exact close (unchanged)
    assert pb.kstar("BTC", T, 0) is None


def test_single_print_does_not_move_thin_settlement():
    T = 1_800_000_000 - 1_800_000_000 % 3600; tm = T // 60
    px = {m: 100.0 for m in range(tm - 400, tm + 1500)}
    px[tm + 5] = 160.0                                            # one wild print at T + 5 min
    pan, T = _panel("HYPE", px)
    assert pan.kstar("HYPE", T, 0) == int(D.zbin(0.0))
    assert bx_data.settle_price(px, tm + 5, True) == 100.0
    assert bx_data.settle_price(px, tm + 5, False) == 160.0
    gap = {m: 100.0 for m in range(tm - 100, tm - 30)}            # no trades for 30 min: last close carries forward
    assert bx_data.settle_price(gap, tm, True) == 100.0 and bx_data.settle_price({}, tm, True) is None


def test_thin_sigma_from_robust_series():
    tm = 30_000_000
    r = np.random.default_rng(0); px = {}
    p = 100.0
    for m in range(tm - 420, tm + 1):
        p *= math.exp(0.001 * r.standard_normal()); px[m] = p
    s_clean = bx_data.sigma_at("HYPE", px, tm * 60)
    spiky = dict(px)
    for m in range(tm - 360, tm, 30):
        spiky[m] = px[m] * 1.05                                  # isolated prints every 30 min
    assert bx_data.sigma_at("HYPE", spiky, tm * 60) == pytest.approx(s_clean, rel=0.35)
    assert bx_data.sigma_at("BTC", spiky, tm * 60) > 3 * s_clean


# ------------------------------------------------------------------ 3. rowset: freshest publication + pooled column
def test_rowset_uses_freshest_publication_and_pooled_column():
    H = 4; T = 1_800_000_000 - 1_800_000_000 % 900; tm = T // 60
    c = lambda v: np.full((H, D.B), 0, np.uint16) + np.eye(D.B, dtype=np.uint16)[v] * 100
    A, Bk, Ck = ("A", 1), ("B", 2), ("C", 3)
    subs = {("BTC", T): {A: c(1), Bk: c(2), Ck: c(3)},
            ("BTC", T - 48 * 3600): {A: c(4)},                      # A absent at T - 24 h: freshest is 48 h old
            ("BTC", T - 24 * 3600): {Bk: c(5)},
            ("BTC", T - 30 * 3600): {Bk: c(6)},
            ("BTC", T - 23 * 3600): {Ck: c(7)},                     # too young: not public, not in H
            ("BTC", T - 8 * 86400): {Ck: c(8)}}                     # older than 7 d: ignored
    px = {m: 100.0 for m in range(tm - 400, tm + 100)}
    meta = {("BTC", T): (0.01, np.zeros(D.N_X))}
    pan = bx_data.DensityPanel("1h", subs, meta, {"BTC": px}, keys=[A, Bk, Ck])
    rs = pan.rowset([("BTC", T)], float("inf"))
    assert rs.Cp.shape == (4, 4, D.B)                              # 3 player columns + pooled
    assert rs.Cp[0, 0].argmax() == 4 and rs.Cp[0, 1].argmax() == 5 and rs.Cp[0, 2].sum() == 0
    pool = rs.Cp[0, 3].astype(float)                               # pooled = mean of lag 1 d and 2 d publications (B@24h, A@48h)
    assert pool.argmax() in (4, 5) and pool[4] == pytest.approx(pool[5], abs=1)
    assert bx.PUB_LAG_S == C.PUB_LAG_S and C.SUB_PUBLISH_DELAY_S == 25 * 3600 + 300


# ------------------------------------------------------------------ 4a. stride
def test_stride_one_round_per_15_minutes():
    day0 = 1_800_000_000 - 1_800_000_000 % 86400
    one_h = [T for T in range(day0, day0 + 86400, 60) if bx_data.on_stride("1h", T)]
    assert len(one_h) == 96 and all(np.diff(one_h) == 900)
    for a in C.ASSETS_24H:
        r = [T for T in range(day0, day0 + 86400, 60) if C.on_grid("24h", a, T) and bx_data.on_stride("24h", T)]
        assert len(r) == 24 and all(np.diff(r) == 3600), a


# ------------------------------------------------------------------ 4b. Banzhaf seed
def test_seed_not_computable_before_block_end():
    b = int(T0); end = b + bx.BLOCK_S
    before = bx.FixedClockSeedSource(now=end - 1)
    s0, k0 = bx.block_seed("1h", b, before)
    assert k0 == "fallback"
    s1, k1 = bx.block_seed("1h", b, bx.FixedClockSeedSource(now=end + 30))
    assert k1 == "post_end" and s1 != s0
    late = bx.FixedClockSeedSource(now=bx.seed_target_time(b) + 30)
    s2, k2 = bx.block_seed("1h", b, late)
    assert k2 == "final" and s2 not in (s0, s1)
    assert bx.block_seed("1h", b, bx.FixedClockSeedSource(now=bx.seed_target_time(b) + 9999))[0] == s2   # stable
    assert bx.block_seed("24h_eq", b, late)[0] != s2                                           # per pot
    assert bx.seed_target_time(b) == end + C.SUB_PUBLISH_DELAY_S
    assert before.block_hash_after(end) is None


def test_nco_floor():
    rs, names = Y.world(1, R=800)
    f, e = Y.split(rs, 0.75)
    _, info = D.block_credit(f, e, np.random.default_rng(0), nco=64)
    assert info["nco"] >= 512 and D.NCO >= 512


# ------------------------------------------------------------------ 4c. launch grandfathering
def test_launch_grandfathering():
    L = 1_800_000_000.0
    regs = {k: bx.Registration(k, i, L - 3 * DAY) for i, k in enumerate([("pre", 1), ("idle", 2), ("late", 3)])}
    how = bx.launch_grandfather(regs, {("pre", 1)}, {("late", 3): L + 2 * DAY}, L)
    assert how == {("pre", 1): "full", ("idle", 2): "from_first_sub", ("late", 3): "from_first_sub"}
    assert bx.ramp_of(regs[("pre", 1)], L) == 1.0
    assert bx.ramp_of(regs[("idle", 2)], L + 30 * DAY) == 0.0          # never submitted: no ramp
    assert bx.ramp_of(regs[("late", 3)], L + 2 * DAY) == 0.0
    assert bx.ramp_of(regs[("late", 3)], L + 2 * DAY + bx.RAMP_S / 2) == pytest.approx(0.5)


# ------------------------------------------------------------------ shadow: significance gate
def test_gate_pays_skill_not_iid_nulls_and_respects_n_min():
    r = np.random.default_rng(0); nb = 200
    nulls = r.standard_normal((nb, 40)) * 1.5 - 0.16
    skilled = 1.2 + 1.5 * r.standard_normal((nb, 2))
    C_ = np.hstack([skilled, nulls]); born = np.full(42, -1e9); d0 = np.zeros(42)
    P, tr = bx_gate.gate_pay(C_, born, d0, track=True)
    assert P[:, 2:].sum() == 0.0                                        # iid nulls never paid
    assert tr["passed"][-20:, :2].all() and P[-20:, :2].sum() > 20      # skill passes (late: the known cost, LOG B5)
    assert (tr["bh"].sum(1) <= 1 + 1e-9).all() and (P.sum(1) <= 2 + 1e-9).all()   # capped escrow: release <= BH pay
    assert P[:7].sum() == 0.0                                           # n_min 8 blocks: nothing before
    assert bx_gate.bandwidth(100) == 12 and bx_gate.bandwidth(300) == 20 and bx_gate.bandwidth(1000) == 24
    assert bx_gate.bh_count([1e-6] + [0.5] * 10) == 1 and bx_gate.bh_count([0.01]) == 0     # N = 256 fixed


def test_gate_zero_mean_hac_charges_persistence():
    x = np.full(50, 0.3)                                                # persistent constant credit
    assert bx_gate.lrv0(x, 12) > 10 * (x ** 2).sum()


def test_gate_weights_from_registrations():
    now = T0 + 120 * DAY; r = np.random.default_rng(1)
    regs = {("s", 1): bx.Registration(("s", 1), 1, T0 - DAY), ("n", 2): bx.Registration(("n", 2), 2, T0 - DAY)}
    cr = {T0 + i * bx.BLOCK_S: {("s", 1): 2.5 + r.standard_normal(), ("n", 2): r.standard_normal()} for i in range(200)}
    w, info = bx_gate.gate_weights(regs, cr, T0 + 200 * bx.BLOCK_S)
    assert w[("s", 1)] > 0.5 and w[("n", 2)] == 0.0 and sum(w.values()) <= 1 + 1e-9


# ------------------------------------------------------------------ shadow: widened house
def test_wide_house_floor_copy_null_and_live_unchanged():
    rs, names = Y.world(1, R=2400)
    f, e = Y.split(rs, 0.75)
    g0 = D.DensityGame(f, e); gl = D.DensityGame(f, e, spec=D.LIVE)
    assert np.array_equal(g0.b, gl.b) and np.array_equal(g0.lpe, gl.lpe)       # LIVE spec = the live house exactly
    gw = D.DensityGame(f, e, spec=D.WIDE)
    assert gw.lpe.min() >= math.log(D.WIDE.eps / D.B) - 1e-6                  # floored house density
    assert names.index("stale") not in gw.players                             # copy of a published forecast: still null
    S = D.exact_banzhaf(gw); c = dict(zip(names, S))
    assert c["loc"] > 2.0                                                      # fast skill still paid


def test_uniform_mixture_of_house_is_null_under_u7():
    rs, names = Y.world(4, R=2400)
    f, e = Y.split(rs, 0.75)
    th = D.fit_house_base(D.basis_spec(f.x, f.hidx, f.n_h, D.WIDE), f.kstar, ridge=D.WIDE.ridge)
    def col(R_):
        p = np.exp(D.floor_lp(D._logsoftmax(D.basis_spec(R_.x, R_.hidx, R_.n_h, D.WIDE) @ th), D.WIDE.eps))
        q = 0.65 * p + 0.35 / D.B
        return np.round(q * 2000).astype(np.uint16)
    add = lambda R_: D.RowSet(R_.kstar, R_.hidx, R_.x, np.concatenate([R_.C, col(R_)[:, None]], 1),
                              np.concatenate([R_.Cp, np.zeros_like(col(R_))[:, None]], 1), R_.n_h)
    gw = D.DensityGame(add(f), add(e), spec=D.WIDE)
    j = len(names)
    S = D.banzhaf(gw, np.random.default_rng(0), 512)[0]
    assert abs(S[j]) < 0.5


# ------------------------------------------------------------------ zero players (go-live: no miner has pushed yet)
def test_empty_pot_gets_zero_credit_without_crashing():
    T0 = 1_800_000_000 - 1_800_000_000 % 3600; r = np.random.default_rng(0)
    px = {m: 100.0 * float(np.exp(0.0005 * r.standard_normal())) for m in range(T0 // 60 - 400, T0 // 60 + 8 * 1440)}
    meta = {("BTC", T): (0.003, np.zeros(D.N_X)) for T in range(T0, T0 + 4 * 86400, 900)}
    pan = bx_data.DensityPanel("1h", {}, meta, {"BTC": px})
    credit, info = pan.block(T0 + 3 * 86400, np.random.default_rng(1), min_fit_rows=10)
    assert credit == {} and info["players"] == 0 and not info["skipped"]


def test_epoch_weights_with_zero_players_overall():
    now = 1_800_000_000.0
    regs = {("a", 1): bx.Registration(("a", 1), 1, now - 20 * 86400)}
    for R in (regs, {}):
        W, _, _, info = bx.pooled_weights(R, {p: {} for p in bx.POTS}, now, 28.4, mode="redistribute")
        assert sum(W.values()) == 0.0 and info["sink"] == pytest.approx(1.0) and info["all_pots_empty"]
        v = bx.to_uid_vector(W, R, sink=info["sink"])
        assert np.all(np.isfinite(v)) and v.sum() == 0.0


def test_gate_weights_empty_pots_includes_escrow_release():
    """Launch epochs with no scored blocks (empty credits) must still return escrow_release so shadow_outputs does not KeyError."""
    from sn50 import bx_gate
    tr = bx.RegistrationTracker()
    r = tr.observe(uid=1, hotkey="h", coldkey="c", reg_block=5, now=0.0,
                   P={"1h": 9.0, "24h_crypto": 0.01, "24h_eq": 0.2}, T_reg=0.5)
    regs = {r.key: r}
    w, info = bx_gate.gate_weights(regs, {}, now=1e12, pot="1h")
    assert "escrow_release" in info and info["escrow_release"] == {}
    assert info["unpaid"] == 1.0 and info["blocks"] == 0 and info["passed"] == []
    # what shadow_outputs does
    _ = round(sum((info.get("escrow_release") or {}).values()), 6)
    w2, info2 = bx_gate.gate_weights({}, {}, now=1e12, pot="1h")
    assert "escrow_release" in info2 and w2 == {}


# ------------------------------------------------------------------ 4d. ledger reload keeps the newest registration of a uid
def test_ledger_reload_picks_newest_registration_even_if_grandfathered_born_is_older():
    import json, sqlite3
    from sn50.bx_shadow import Ledger
    L = 1_800_000_000.0
    con = sqlite3.connect(":memory:")
    con.execute("CREATE TABLE regs(key TEXT PRIMARY KEY, uid INTEGER, born REAL, d0 REAL, hotkeys TEXT, coldkey TEXT, reg_block INTEGER, ramp_start REAL)")
    con.execute("CREATE TABLE swaps(at REAL, uid INTEGER, old TEXT, new TEXT)")
    # uid 7: old registration (block 100), then a newer one (block 200) whose born the launch grandfather lowered below the old one's
    con.execute("INSERT INTO regs VALUES(?,?,?,?,?,?,?,?)", (json.dumps([7, 100]), 7, L - 5 * DAY, 0.0, json.dumps(["hk_old"]), "ck_old", 100, None))
    con.execute("INSERT INTO regs VALUES(?,?,?,?,?,?,?,?)", (json.dumps([7, 200]), 7, L - bx.RAMP_S, 0.0, json.dumps(["hk_new"]), "ck_new", 200, None))
    led = Ledger(con)
    assert led.t.by_uid[7][0].key == (7, 200)
    assert led.hk2key[(7, "hk_new")] == (7, 200) and led.hk2key[(7, "hk_old")] == (7, 100)
    n = len(con.execute("SELECT * FROM regs").fetchall())
    led.observe(7, "hk_new", "ck_new", 200, L + 100, None, 1.0)      # re-observing the current registration is not a new one
    assert len(con.execute("SELECT * FROM regs").fetchall()) == n
    assert bx.ramp_of(led.t.by_uid[7][0], L + 100) == 1.0


# ------------------------------------------------------------------ 5. red-team 2026-11-28 (llm.txt 1.9)
def test_stale_map_stranger_survives_restart_then_fresh_read():
    """Regblock fix + ledger reload (1.8): a stranger keyed as first seen during a chain-read outage (no block) is the
    current registration after a restart, and keeps it when the fresh read brings its real block."""
    import json, sqlite3
    from sn50.bx_shadow import Ledger
    L = 1_800_000_000.0
    con = sqlite3.connect(":memory:")
    con.execute("CREATE TABLE regs(key TEXT PRIMARY KEY, uid INTEGER, born REAL, d0 REAL, hotkeys TEXT, coldkey TEXT, reg_block INTEGER, ramp_start REAL)")
    con.execute("CREATE TABLE swaps(at REAL, uid INTEGER, old TEXT, new TEXT)")
    led = Ledger(con)
    led.observe(7, "hk_old", "ck_old", 100, L, None, 1.0)
    led.observe(7, "hk_new", "ck_new", None, L + 60, None, 1.0)           # outage: no map
    r = led.t.by_uid[7][0]
    assert r.key != (7, 100) and not con.execute("SELECT * FROM swaps").fetchall()
    led2 = Ledger(con)                                                    # restart before the next fresh read
    assert led2.t.by_uid[7][0].key == r.key
    led2.observe(7, "hk_new", "ck_new", 900, L + 600, None, 1.0)         # fresh read: its real block
    r2 = led2.t.by_uid[7][0]
    assert r2.key == r.key and led2.t.by_uid[7][2] == 900
    assert Ledger(con).t.by_uid[7][0].key == r.key


def test_pay_matured_only_activation_gate():
    os.environ.setdefault("BX_DIR", "/tmp/bx_test_dir")
    from sn50 import bx_shadow as S
    A = S.PAY_MATURED_ONLY_FROM
    b24 = A - bx.BLOCK_S - S.MATURE_S["24h"]          # matures exactly at A
    b_open = A - bx.BLOCK_S                            # open at A
    cr = {"1h": {b_open: {("a", 1): 1.0}, b24: {("a", 1): 2.0}},
          "24h_crypto": {b24: {("b", 2): 1.0}, b_open: {("c", 3): 1.0}}, "24h_eq": {b_open: {("c", 3): 1.0}}}
    out, on = S.pay_credits(cr, A - 1)                 # before the activation time: unchanged
    assert not on and out is cr
    out, on = S.pay_credits(cr, A)
    assert on and out == {"1h": {b24: {("a", 1): 2.0}}, "24h_crypto": {b24: {("b", 2): 1.0}}, "24h_eq": {}}
    # no matured 24h block WITH credit (an empty matured block does not count): stays on the old rule
    cr2 = {"1h": cr["1h"], "24h_crypto": {b24: {}, b_open: {("c", 3): 1.0}}, "24h_eq": {b_open: {("c", 3): 1.0}}}
    out, on = S.pay_credits(cr2, A + 3600)
    assert not on and out is cr2


def test_pay_matured_only_unpaid_24h_eq_share_is_redistributed_not_burned():
    os.environ.setdefault("BX_DIR", "/tmp/bx_test_dir")
    from sn50 import bx_shadow as S
    A = S.PAY_MATURED_ONLY_FROM
    b24 = A - bx.BLOCK_S - S.MATURE_S["24h"]
    regs = {("a", 1): bx.Registration(("a", 1), 1, A - 30 * DAY, d0=0.0), ("b", 2): bx.Registration(("b", 2), 2, A - 30 * DAY, d0=0.0)}
    cr = {"1h": {b24: {("a", 1): 2.0}}, "24h_crypto": {b24: {("b", 2): 1.0}}, "24h_eq": {A - bx.BLOCK_S: {("b", 2): 1.0}}}
    pay, on = S.pay_credits(cr, A)
    assert on and pay["24h_eq"] == {}
    W, _, _, info = bx.pooled_weights(regs, pay, A, pot_3d=28.4, mode="redistribute")
    assert sum(W.values()) == pytest.approx(1.0) and info["sink"] == pytest.approx(0.0)


def _thin_copy(f, e, names, src, keep_fit_rows):
    """Add a key that copies `src` on every eval row but on only the last `keep_fit_rows` fit rows (a late arrival)."""
    j = names.index(src)
    Cf = np.concatenate([f.C, np.zeros_like(f.C[:, :1])], 1); Ce = np.concatenate([e.C, e.C[:, j:j + 1]], 1)
    Cf[len(f) - keep_fit_rows:, -1] = f.C[len(f) - keep_fit_rows:, j]
    pad = lambda Cp: np.concatenate([Cp, np.zeros_like(Cp[:, :1])], 1)
    return (D.RowSet(f.kstar, f.hidx, f.x, Cf, pad(f.Cp), f.n_h), D.RowSet(e.kstar, e.hidx, e.x, Ce, pad(e.Cp), e.n_h))


def test_min_fit_presence_thin_key_is_cold_and_does_not_move_warm_credit():
    """With the rule on, a key with a handful of fit rows is cold (credit 0) and leaves every warm player's credit
    exactly as without it. With the rule off (before MIN_FIT_FROM) it plays and moves the skilled player's credit."""
    rs, names = Y.world(1, R=3000)
    f, e = Y.split(rs, 0.75)
    base = D.exact_banzhaf(D.DensityGame(f, e))
    f2, e2 = _thin_copy(f, e, names, "loc", keep_fit_rows=12)        # 12 of 2250 fit rows < 2250 / 24
    g = D.DensityGame(f2, e2, min_fit_share=D.MIN_FIT_SHARE); S = D.exact_banzhaf(g); thin = len(names)
    assert thin in set(g.cold) and thin not in set(g.players) and S[thin] == 0.0
    assert np.allclose(S[:thin], base, atol=1e-6)
    g0 = D.DensityGame(f2, e2); S0 = D.exact_banzhaf(g0)              # rule off (default)
    assert thin in set(g0.players)
    assert abs(S0[names.index("loc")] - base[names.index("loc")]) > 1.0


def test_min_fit_presence_enough_presence_plays_and_gate_time():
    os.environ.setdefault("BX_DIR", "/tmp/bx_test_dir")
    from sn50 import bx_shadow as S
    rs, names = Y.world(1, R=3000)
    f, e = Y.split(rs, 0.75)
    f2, e2 = _thin_copy(f, e, names, "vol", keep_fit_rows=int(len(f) / 24) + 50)
    assert len(names) in set(D.DensityGame(f2, e2, min_fit_share=D.MIN_FIT_SHARE).players)
    assert S.min_fit_share(S.MIN_FIT_FROM - 1) == 0.0 and S.min_fit_share(S.MIN_FIT_FROM) == D.MIN_FIT_SHARE
    assert S.MIN_FIT_FROM == S._utc_s("2026-11-26T23:35:00Z") + 3 * 86400


# ------------------------------------------------------------------ 6. no launch debt (llm.txt 1.11)
def test_no_launch_debt_filter_on_debt_at():
    """Blocks starting before debt_from never enter debt; later blocks do; None keeps the old rule."""
    cut = 100 * bx.BLOCK_S
    reg = bx.Registration(("a", 1), 1, cut - 50 * bx.BLOCK_S, d0=0.0)
    cr = {cut - bx.BLOCK_S: {("a", 1): -50.0}, cut - 2 * bx.BLOCK_S: {("a", 1): -7.0}, cut: {("a", 1): -3.0}}
    tau = cut + 10 * bx.BLOCK_S          # the three blocks share one 3-day window ending at tau - 6 blocks
    assert bx.debt_at(reg, cr, tau) == pytest.approx(-60.0)
    assert bx.debt_at(reg, cr, tau, None, None) == pytest.approx(-60.0)
    assert bx.debt_at(reg, cr, tau, None, cut) == pytest.approx(-3.0)
    # only pre-cutoff credit: no debt at all
    assert bx.debt_at(reg, {b: c for b, c in cr.items() if b < cut}, tau, None, cut) == 0.0
    # a later gain in the same window still offsets later debt, and exempt blocks add nothing either way
    cr2 = dict(cr); cr2[cut + 2 * bx.BLOCK_S] = {("a", 1): 1.0}
    assert bx.debt_at(reg, cr2, tau, None, cut) == pytest.approx(-2.0)
    assert bx.debt_at(reg, cr2, tau) == pytest.approx(-59.0)


def test_no_launch_debt_trailing_window_unchanged_and_pay_effect():
    """bx_weights: an exempt block still counts in the trailing window; once it has aged out its loss is not debt."""
    cut = 100 * bx.BLOCK_S
    regs = {("a", 1): bx.Registration(("a", 1), 1, cut - 60 * DAY, d0=0.0), ("b", 2): bx.Registration(("b", 2), 2, cut - 60 * DAY, d0=0.0)}
    old = cut - bx.BLOCK_S                                       # exempt (starts before cut)
    later = cut + 8 * bx.BLOCK_S
    # in the trailing window (tau_block = block(now) - 5 blocks <= old): identical with and without the filter
    now = 102 * bx.BLOCK_S + 60.0
    cr = {old: {("a", 1): -40.0, ("b", 2): 5.0}}
    w0, d0_, _ = bx.bx_weights(regs, cr, now, pot_3d=1.0)
    w1, d1_, _ = bx.bx_weights(regs, cr, now, pot_3d=1.0, debt_from=cut)
    assert d0_ == d1_ and w0 == w1 and d1_[("a", 1)]["trail"] == pytest.approx(-40.0) and d1_[("a", 1)]["D"] == 0.0
    # aged out of the trailing window: debt without the rule, none with it; the trail is the same either way
    now = 110 * bx.BLOCK_S + 60.0
    cr = {old: {("a", 1): -40.0, ("b", 2): 5.0}, later: {("a", 1): 2.0, ("b", 2): 2.0}}
    w0, d0_, _ = bx.bx_weights(regs, cr, now, pot_3d=1.0)
    w1, d1_, _ = bx.bx_weights(regs, cr, now, pot_3d=1.0, debt_from=cut)
    assert d0_[("a", 1)]["D"] == pytest.approx(-40.0) and d1_[("a", 1)]["D"] == 0.0
    assert d1_[("a", 1)]["trail"] == d0_[("a", 1)]["trail"] == pytest.approx(2.0)
    assert d1_[("b", 2)]["D"] == 0.0 and w1[("a", 1)] > w0[("a", 1)]
    # pooled_weights passes it through and stays 100% distributed; the default keeps the old rule
    cr = {"1h": cr, "24h_crypto": {}, "24h_eq": {}}
    Wd, _, _, info_d = bx.pooled_weights(regs, cr, now, pot_3d=28.4, mode="redistribute")
    Wf, _, _, info_f = bx.pooled_weights(regs, cr, now, pot_3d=28.4, mode="redistribute", debt_from=cut)
    assert Wf[("a", 1)] > Wd[("a", 1)]
    assert sum(Wd.values()) == pytest.approx(1.0) and sum(Wf.values()) == pytest.approx(1.0) and info_f["sink"] == pytest.approx(0.0)


def test_no_launch_debt_live_constant_and_epoch_wiring():
    os.environ.setdefault("BX_DIR", "/tmp/bx_test_dir")
    import inspect
    from sn50 import bx_shadow as S
    # 2.1 (red-team 2026-12-01): the cut moved to the first 1h block valued by the 2.0 mixture (deployed 2026-12-01T02:35Z);
    # every block that went FINAL under the 1.x log-linear blend is exempt, in every pot
    assert S.NO_DEBT_BEFORE == S._utc_s("2026-11-30T00:00:00Z")
    deploy_v200 = S._utc_s("2026-12-01T02:35:08Z")
    for pot, comp in (("1h", "1h"), ("24h_crypto", "24h"), ("24h_eq", "24h")):
        for b in range(S._utc_s("2026-11-26T12:00:00Z"), S._utc_s("2026-12-03T00:00:00Z"), bx.BLOCK_S):
            final_at = max(b + bx.BLOCK_S + S.MATURE_S[comp], bx.seed_target_time(b))
            if final_at <= deploy_v200:
                assert b < S.NO_DEBT_BEFORE, (pot, b)
            if comp == "1h":
                assert (b < S.NO_DEBT_BEFORE) == (final_at <= deploy_v200), (pot, b)
    assert "debt_from=NO_DEBT_BEFORE" in inspect.getsource(S.epoch)
    # 2.3: entry debt priced before the same cut (1.x P) is waived; the epoch passes it to the pay layer
    assert S.NO_ENTRY_DEBT_BEFORE == S.NO_DEBT_BEFORE
    assert "d0_from=NO_ENTRY_DEBT_BEFORE" in inspect.getsource(S.epoch)
    # 2.4: only 2.0 blocks are paid; PAY_FROM is each pot's first block valued by the 2.0 mixture
    assert S.PAY_FROM == {"1h": S._utc_s("2026-11-30T00:00:00Z"), "24h_crypto": S._utc_s("2026-11-29T12:00:00Z"),
                          "24h_eq": S._utc_s("2026-11-29T12:00:00Z")}
    assert S.REPRICE_D0_FROM == S.NO_ENTRY_DEBT_BEFORE
    assert "pay_from_filter(credits)" in inspect.getsource(S.epoch)


def _v24_db(tmp_path, monkeypatch):
    """Minimal ledger for a 2.4 pay-only epoch: stored pblocks, regs, no rescoring."""
    import sqlite3
    monkeypatch.setenv("BX_DIR", str(tmp_path))
    from sn50 import bx_shadow as S
    monkeypatch.setattr(S, "BX_DIR", tmp_path)
    con = S.db()
    S.meta(con, "launch_init", "{}"); S.meta(con, "launch_ramp_v2", "{}"); con.commit()   # launch already initialised
    return S, con


def test_v24_epoch_pays_only_2_0_blocks_and_reprices_once(tmp_path, monkeypatch):
    import json
    S, con = _v24_db(tmp_path, monkeypatch)
    B = bx.BLOCK_S; now = S._utc_s("2026-12-01T17:32:00Z")
    old = S._utc_s("2026-11-29T00:00:00Z"); mix = {"1h": S._utc_s("2026-11-30T00:00:00Z"), "24h": S._utc_s("2026-11-29T12:00:00Z")}
    keys = {u: (u, 1000 + u) for u in (1, 2, 3)}
    born = {1: S._utc_s("2026-11-20T00:00:00Z"), 2: S._utc_s("2026-11-20T00:00:00Z"), 3: S._utc_s("2026-12-01T03:00:00Z")}
    d0_old = {1: {"1h": 0.0, "24h_crypto": 0.0, "24h_eq": 0.0}, 2: {"1h": 0.0, "24h_crypto": 0.0, "24h_eq": 0.0},
              3: {"1h": 0.0, "24h_crypto": 1.0, "24h_eq": 1.0}}       # uid 3: first seen 12-01, 1h d0 priced at the 1.x P = 0
    for u, k in keys.items():
        con.execute("INSERT INTO regs VALUES(?,?,?,?,?,?,?,?)", (json.dumps(list(k)), u, born[u], json.dumps(d0_old[u]),
                                                                 json.dumps([f"hk{u}"]), "ck", k[1], born[u] - 9.2 * 86400))
    con.commit()
    led = S.Ledger(con)
    # 1.x block: uid 1 +20 nats; 2.0 blocks: uid 2 +0.3, uid 1 +0.1, uid 3 +0.2 per block (all matured)
    cr = {}
    for p in bx.POTS:
        c = {old: {keys[1]: 20.0, keys[2]: -15.0}}
        f = mix["1h" if p == "1h" else "24h"]
        for b in range(f, now - B - S.MATURE_S["1h" if p == "1h" else "24h"] + 1, B):    # matured 2.0 blocks
            c[b] = {keys[1]: 0.1, keys[2]: 0.3, keys[3]: 0.2}
        cr[p] = c
    monkeypatch.setattr(S, "score_blocks", lambda con_, led_, now_, seeds=None: cr)
    L = S.epoch(con, led, now, 0.8, seeds=None, shadow=False)
    det = json.loads(con.execute("SELECT detail FROM epochs").fetchone()[0])["regs"]
    k1, k3 = json.dumps(list(keys[1])), json.dumps(list(keys[3]))
    for p in bx.POTS:      # the 1.x block is not in the trailing credit (uid 1 would lead every pot with it)
        assert det[p][k1]["trail"] < 1.0
    assert L["weights_by_uid"]["2"] > L["weights_by_uid"]["1"]
    assert abs(sum(L["weights_by_uid"].values()) + L["unallocated_share"] - 1.0) < 1e-9
    # uid 3 (first seen 2026-12-01T03:00Z) was repriced with this epoch's 2.0 P; uids 1, 2 (before 11-30) were not
    rep = json.loads(S.meta(con, "d0_reprice_v24"))
    assert rep["n"] == 1 and rep["at_utc"] == S.utc(now) and list(rep["regs"]) == [k3]
    want = bx.entry_debt_by_pot(rep["P_by_pot"], 0.8)
    assert json.loads(con.execute("SELECT d0 FROM regs WHERE uid=3").fetchone()[0]) == want
    n1 = len([b for b in cr["1h"] if b >= mix["1h"]])
    assert n1 == 3 and rep["P_by_pot"]["1h"] == pytest.approx(S.POT_3D / 3 / (0.6 * n1))   # P on 2.0 credit only
    assert want["1h"] == pytest.approx(min(1.0, np.log(2 * 3 * rep["P_by_pot"]["1h"] / 0.8))) and want["1h"] > 0.9
    assert det["1h"][k3]["D"] == pytest.approx(-want["1h"])          # this epoch's pay already uses the repriced d0
    assert L["d0_reprice"]["n"] == 1 and L["pay_from_utc"]["24h_eq"] == "2026-11-29T12:00:00Z"
    # second epoch: no second reprice (idempotent), d0 stays
    led2 = S.Ledger(con)
    L2 = S.epoch(con, led2, now + 72 * 60, 0.8, seeds=None, shadow=False)
    assert json.loads(S.meta(con, "d0_reprice_v24"))["at_utc"] == S.utc(now)
    assert json.loads(con.execute("SELECT d0 FROM regs WHERE uid=3").fetchone()[0]) == want


def test_v24_pot_without_2_0_positive_credit_redistributes(tmp_path, monkeypatch):
    """A pot whose 2.0 blocks have no positive v is unpaid: its share goes to the other pots (100% distributed, nothing
    to UID 0); only when no pot earns does the share stay unallocated (burn)."""
    import json
    S, con = _v24_db(tmp_path, monkeypatch)
    now = S._utc_s("2026-12-01T17:32:00Z"); old = S._utc_s("2026-11-29T00:00:00Z")
    k = (1, 1001)
    con.execute("INSERT INTO regs VALUES(?,?,?,?,?,?,?,?)", (json.dumps(list(k)), 1, S._utc_s("2026-11-20T00:00:00Z"),
                json.dumps({p: 0.0 for p in bx.POTS}), json.dumps(["hk"]), "ck", 1001, S._utc_s("2026-11-10T00:00:00Z")))
    con.commit()
    b20 = S._utc_s("2026-11-30T00:00:00Z")        # matured in every pot at `now`
    cr = {"1h": {old: {k: 5.0}, b20: {k: -0.1}}, "24h_crypto": {old: {k: 5.0}, b20: {k: 0.2}}, "24h_eq": {old: {k: 5.0}}}
    monkeypatch.setattr(S, "score_blocks", lambda con_, led_, now_, seeds=None: cr)
    L = S.epoch(con, S.Ledger(con), now, 0.8, seeds=None, shadow=False)
    assert L["pot_status"]["1h"]["paid"] is False and L["pot_status"]["24h_eq"]["paid"] is False
    assert L["pot_status"]["24h_crypto"]["effective_share"] == pytest.approx(1.0)
    assert L["unallocated_share"] == pytest.approx(0.0, abs=1e-12) and L["weights_by_uid"] == {"1": pytest.approx(1.0)}
    cr["24h_crypto"][b20] = {k: -0.2}
    L = S.epoch(con, S.Ledger(con), now + 72 * 60, 0.8, seeds=None, shadow=False)
    assert L["all_pots_empty"] and L["weights_by_uid"] == {} and L["unallocated_share"] == pytest.approx(1.0)


# ---- red-team 2026-11-29: Epistula skew measured at upload start (slow 24h uploads were rejected as stale)
def test_skew_at_upload_start():
    from sn50.submission_rules import skew_ok, MAX_UPLOAD_MS
    S = 10_000; arr = 1_795_900_000_000
    # old rule unchanged without the header
    assert skew_ok(arr, arr - 9_000, None, S) and not skew_ok(arr, arr - 11_000, None, S)
    assert skew_ok(arr, arr + 9_000, None, S) and not skew_ok(arr, arr + 11_000, None, S)
    # signed 1 s before a 30 s upload began: accepted (rejected as stale before the fix)
    assert skew_ok(arr, arr - 31_000, "30.000", S)
    # signed 20 s before the upload began: still stale
    assert not skew_ok(arr, arr - 50_000, "30.000", S)
    # credited upload time is capped; junk or negative headers credit nothing
    assert not skew_ok(arr, arr - MAX_UPLOAD_MS - 11_000, "999", S)
    assert skew_ok(arr, arr - MAX_UPLOAD_MS - 9_000, "999", S)
    assert not skew_ok(arr, arr - 11_000, "abc", S) and not skew_ok(arr, arr - 11_000, "-5", S)
    # a future-dated signature is never helped by upload time
    assert not skew_ok(arr, arr + 11_000, "30.000", S)


def test_ingest_uses_upload_start_skew():
    src = open(os.path.join(os.path.dirname(__file__), "..", "sn50", "ingest.py")).read()
    assert 'skew_ok(arrival_ns // 1_000_000, ts_ms, h.get("x-upload-s"), C.EPISTULA_MAX_SKEW_MS)' in src
    conf = open(os.path.join(os.path.dirname(__file__), "..", "deploy", "nginx-sn50-server.conf")).read()
    assert "proxy_set_header X-Upload-S $request_time;" in conf


# ------------------------------------------------------------------ 7. published-column fit presence (red-team 2026-11-29)
def _thin_pub(f, keep_fit_rows):
    """Published columns present only on the last `keep_fit_rows` fit rows (a column that entered the house late)."""
    Cp = f.Cp.copy(); Cp[:len(f) - keep_fit_rows] = 0
    return D.RowSet(f.kstar, f.hidx, f.x, f.C, Cp, f.n_h)


def test_pub_min_fit_share_drops_thin_published_columns_exactly():
    """Rule on: a published column with fit presence < 1/2 is out of the house (pool and span), so the game equals the
    game without that column; v_house_pub is then 0. Rule off (default): the thin column is used."""
    rs, names = Y.world(3, R=3000)
    f, e = Y.split(rs, 0.75)
    f_thin = _thin_pub(f, keep_fit_rows=20)
    f_none = _thin_pub(f, keep_fit_rows=0)
    g_on = D.DensityGame(f_thin, e, pub_min_fit_share=D.PUB_MIN_FIT_SHARE)
    g_ref = D.DensityGame(f_none, e)
    assert g_on.pub_cols == 0 and g_on.pub_cols_fit == 1 and g_on.v_house_pub == 0.0
    assert np.allclose(D.exact_banzhaf(g_on, g_on.players[:6]), D.exact_banzhaf(g_ref, g_ref.players[:6]), atol=1e-9)
    assert g_on.value(g_on.players) == pytest.approx(g_ref.value(g_ref.players), abs=1e-9)
    g_off = D.DensityGame(f_thin, e)
    assert g_off.pub_cols == 1 and g_off.v_house_pub != 0.0


def test_pub_min_fit_share_keeps_covered_columns_and_gate_time():
    os.environ.setdefault("BX_DIR", "/tmp/bx_test_dir")
    from sn50 import bx_shadow as S
    rs, names = Y.world(3, R=3000)
    f, e = Y.split(rs, 0.75)
    f_half = _thin_pub(f, keep_fit_rows=len(f) // 2 + 1)
    g_on = D.DensityGame(f_half, e, pub_min_fit_share=D.PUB_MIN_FIT_SHARE); g_off = D.DensityGame(f_half, e)
    assert g_on.pub_cols == 1
    assert g_on.value(g_on.players) == pytest.approx(g_off.value(g_off.players), abs=1e-9)
    assert S.pub_min_fit_share(S.PUB_MIN_FIT_FROM - 1) == 0.0
    assert S.pub_min_fit_share(S.PUB_MIN_FIT_FROM) == D.PUB_MIN_FIT_SHARE


def test_block_credit_info_reports_house_and_all_player_values():
    rs, names = Y.world(1, R=2000)
    f, e = Y.split(rs, 0.75)
    S_, info = D.block_credit(f, e, np.random.default_rng(0), nco=D.NCO_MIN, value_fn="loglinear")
    g = D.DensityGame(f, e)
    assert info["v_all"] == pytest.approx(g.value(g.players)) and info["value_fn"] == "loglinear"
    S_m, info_m = D.block_credit(f, e, np.random.default_rng(0), nco=D.NCO_MIN)    # default (mixture) reports its own game
    gm = D.MixtureGame(f, e)
    assert info_m["value_fn"] == "mixture" and info_m["v_all"] == pytest.approx(gm.value(gm.players))
    assert info_m["v_house_pub"] == pytest.approx(gm.v_house_pub) and info_m["pub_cols"] == gm.pub_cols == 1
    assert info["v_house_pub"] == pytest.approx(g.v_house_pub) and info["pub_cols"] == g.pub_cols == 1
    assert info["pub_min_fit_share"] == 0.0
