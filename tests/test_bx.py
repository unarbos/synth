"""BX launch rule (full-distribution credit): no-work nulls get ~0, split neutrality, capped entry debt, hotkey swaps
keep debt and age. Synthetic data, UTC."""
import numpy as np
import pytest

from sn50 import bx, bx_density as D, bx_synth as Y


def game(seed, R=3000, **kw):
    rs, names = Y.world(seed, R=R, **kw)
    f, e = Y.split(rs, 0.75)
    return D.DensityGame(f, e), names, (f, e)


def test_copy_of_published_forecast_is_exact_null_and_skill_is_paid():
    g, names, _ = game(1)
    S = D.exact_banzhaf(g); c = dict(zip(names, S))
    assert names.index("stale") not in g.players and c["stale"] == 0.0         # not even a player
    assert c["loc"] > 5.0 and c["vol"] > 2.0                                      # median AND scale skill paid


def test_copy_with_skipped_rounds_is_exact_null():
    """A copier that copies a published forecast but skips a random 20% of rounds is still exactly null."""
    rs, names = Y.world(3, R=2500)
    j = names.index("stale"); r = np.random.default_rng(0)
    C = rs.C.copy(); C[r.random(len(rs)) < 0.2, j] = 0
    rs = D.RowSet(rs.kstar, rs.hidx, rs.x, C, rs.Cp, rs.n_h)
    f, e = Y.split(rs, 0.75); g = D.DensityGame(f, e)
    assert j not in g.players and D.exact_banzhaf(g)[j] == 0.0


def test_density_in_house_span_is_exact_null():
    """A miner whose log density ratio to the house base is a house-span tilt (location/scale by public regressors)."""
    rs, names = Y.world(2, R=2000)
    f, e = Y.split(rs, 0.75)
    g0 = D.DensityGame(f, e)
    # Construct such a miner exactly: counts proportional to the house base density p_H0 tilted by z*x0 (in span).
    from sn50.bx_density import basis, fit_house_base, _logsoftmax
    def counts_for(rs_):
        G = basis(rs_.x, rs_.hidx, rs_.n_h); th = fit_house_base(basis(f.x, f.hidx, f.n_h), f.kstar)
        lp = _logsoftmax(G @ th + 0.3 * D.MID[None, :] * rs_.x[:, :1])
        # KT inverse: c = p (N + B/2) - 1/2 with N chosen so all counts are integers is impossible in general, so test
        # the residualiser directly on the log-ratio features instead.
        return lp
    lpf = counts_for(f); G = basis(f.x, f.hidx, f.n_h); th = fit_house_base(G, f.kstar); lp0 = _logsoftmax(G @ th)
    feat = (lpf - lp0)[:, :, None].astype(np.float32)
    p0 = np.exp(lp0); Sc = D._centre(G.astype(np.float32), p0); Fc = D._centre(feat, p0)
    M = D._gram(Sc, Sc, p0).astype(np.float64)
    coef = np.linalg.solve(M + 1e-9 * np.trace(M) / len(M) * np.eye(len(M)), D._gram(Sc, Fc, p0))
    res = feat - G.astype(np.float32) @ coef.astype(np.float32)
    raw = np.einsum("rk,rkn->n", p0, Fc.astype(np.float64) ** 2); rr = np.einsum("rk,rkn->n", p0, D._centre(res, p0).astype(np.float64) ** 2)
    assert rr[0] <= 1e-8 * raw[0]                                                 # zeroed -> not a player


def test_no_skill_miners_are_null_on_average():
    nh, ga, sig = [], [], []
    for s in range(12):
        g, names, _ = game(100 + s, R=2000)
        S, _ = D.banzhaf(g, np.random.default_rng(s), nco=128); c = dict(zip(names, S))
        nh.append(c["null_house"]); ga.append(c["gamble"]); sig.append(c["vol"])
    for x in (np.array(nh), np.array(ga)):
        assert x.mean() < 2 * x.std() / np.sqrt(len(x))                            # E credit <= 0
        assert abs(x.mean()) < 0.25 * np.mean(sig)


def test_no_work_hotkeys_do_not_change_others_credit():
    """Exact no-work copies change nobody's credit (they are not players). Monte-Carlo no-skill miners are players
    with ~0 expected credit; their effect on others is bounded and small."""
    rs, names = Y.world(7, R=3000, N=1000)
    f, e = Y.split(rs, 0.75)
    full = D.exact_banzhaf(D.DensityGame(f, e))
    sub = lambda r, keep: D.RowSet(r.kstar, r.hidx, r.x, r.C[:, keep], r.Cp[:, keep], r.n_h)
    keep = [i for i, k in enumerate(names) if k != "stale"]
    part = D.exact_banzhaf(D.DensityGame(sub(f, keep), sub(e, keep)))
    assert np.allclose(full[keep], part, rtol=1e-6, atol=1e-6)
    keep = [names.index(k) for k in ("loc", "vol")]
    part = D.exact_banzhaf(D.DensityGame(sub(f, keep), sub(e, keep)))
    scale = max(abs(part))
    for i, k in enumerate(keep):
        assert abs(full[k] - part[i]) < 0.1 * scale, (names[k], full[k], part[i])


@pytest.mark.parametrize("kind", ["replica", "resample"])
def test_two_way_split_is_neutral(kind):
    """Banzhaf 2-efficiency (Prop. 2): a skilled miner split over two hotkeys (identical ensemble, or a second
    independent path sample of the same model) gets about its solo credit in total. N = 1000 paths (the required
    ensemble size). Replicas are covered by Prop. 2 (exact up to the finite-sample ridge). A resample split is a
    genuinely more precise density (2000 paths), so it gains the Monte-Carlo-noise reduction: ~1.06x pooled over 10
    seeds at N = 1000 (per seed 0.96-1.20); with N = 200 it is ~1.3x."""
    def extra(r, cols, pub, w):
        if kind == "replica":
            return {"loc2": cols["loc"].copy()}
        return {"loc2": w["counts"](r, w["base_loc"] + 0.35 * w["a"], w["base_scale"] * np.sqrt(np.exp(0.08)), w["N"])}
    tot, alone = [], []
    for s in range(3 if kind == "replica" else 10):
        g, names, _ = game(500 + s, R=2000, N=1000, kinds=("loc", "vol", "gamble"), extra=extra)
        S = D.exact_banzhaf(g); tot.append(S[names.index("loc")] + S[names.index("loc2")])
        g0, n0, _ = game(500 + s, R=2000, N=1000, kinds=("loc", "vol", "gamble"))
        alone.append(D.exact_banzhaf(g0)[n0.index("loc")])
    ratio = np.sum(tot) / np.sum(alone); print(kind, ratio)
    assert 0.8 < ratio < (1.05 if kind == "replica" else 1.12), ratio


def test_sampled_banzhaf_matches_exact():
    g, names, _ = game(11)
    ex = D.exact_banzhaf(g); est = D.banzhaf(g, np.random.default_rng(5), nco=512)[0]
    for k in ("loc", "vol", "gamble"):
        i = names.index(k)
        assert abs(est[i] - ex[i]) < 0.02 * abs(ex[names.index("loc")])


def test_entry_debt_cap_and_pots():
    assert bx.entry_debt(40.6, 0.8, cap=float("inf")) == pytest.approx(np.log(2 * 40.6 / 0.8))
    assert bx.entry_debt(40.6, 0.8, cap=1.0) == 1.0
    assert bx.entry_debt(0.1, 0.8, cap=1.0) == 0.0
    assert bx.entry_debt(1.0, 0.5, cap=float("inf"), K=3) == pytest.approx(np.log(12.0))
    tr = bx.RegistrationTracker()
    r = tr.observe(uid=1, hotkey="h", coldkey="c", reg_block=5, now=0.0, P={"1h": 9.0, "24h_crypto": 0.01, "24h_eq": 0.2}, T_reg=0.5)
    assert r.d0 == {"1h": 1.0, "24h_crypto": 0.0, "24h_eq": pytest.approx(min(1.0, np.log(2 * 3 * 0.2 / 0.5)))}


def test_no_entry_debt_before_d0_from():
    """2.3: a registration born before d0_from starts from D = 0 (no entry debt) in every pot; later ones keep -d0;
    block credit and D1 are otherwise unchanged."""
    t0 = 1_800_000_000.0 - (1_800_000_000.0 % bx.BLOCK_S); day = 86400.0; cut = t0 + 2 * day
    old = bx.Registration(("o", 1), 1, t0, d0={"1h": 0.0, "24h_crypto": 1.0, "24h_eq": 0.0})
    new = bx.Registration(("n", 2), 2, cut + 1, d0={"1h": 0.0, "24h_crypto": 0.3, "24h_eq": 0.0})
    cr = {t0 + i * bx.BLOCK_S: {old.key: -0.1, new.key: -0.1} for i in range(20)}
    tau = t0 + 9 * day
    assert bx.debt_at(old, {}, tau, "24h_crypto") == -1.0
    assert bx.debt_at(old, {}, tau, "24h_crypto", d0_from=cut) == 0.0
    assert bx.debt_at(new, {}, tau, "24h_crypto", d0_from=cut) == -0.3
    assert bx.debt_at(old, cr, tau, "24h_crypto", d0_from=cut) == pytest.approx(bx.debt_at(old, cr, tau, "24h_crypto") + 1.0)
    regs = {old.key: old, new.key: new}
    now = t0 + 10 * day
    crp = {"24h_crypto": {now - bx.BLOCK_S: {old.key: 0.5, new.key: 0.5}}}
    w0, d0, _, _ = bx.pooled_weights(regs, crp, now, pot_3d=30.0, mode="redistribute")
    w1, d1, _, _ = bx.pooled_weights(regs, crp, now, pot_3d=30.0, mode="redistribute", d0_from=cut)
    assert d0["24h_crypto"][old.key]["D"] == -1.0 and d1["24h_crypto"][old.key]["D"] == 0.0
    assert d1["24h_crypto"][new.key]["D"] == d0["24h_crypto"][new.key]["D"] == -0.3
    assert w1[old.key] > w0[old.key] and sum(w1.values()) == pytest.approx(1.0)


def test_entry_debt_without_P_is_cap():
    """2.4: a pot with no P (nobody positive) prices d0 at the cap, not 0; unknown T_reg still gives 0."""
    tr = bx.RegistrationTracker()
    r = tr.observe(uid=1, hotkey="h", coldkey="c", reg_block=5, now=0.0, P={"1h": 0.01, "24h_eq": 9.0}, T_reg=0.8)
    assert r.d0 == {"1h": 0.0, "24h_crypto": bx.D0_CAP, "24h_eq": bx.D0_CAP}
    assert bx.entry_debt_by_pot({"1h": None}, 0.8) == {p: bx.D0_CAP for p in bx.POTS}
    assert bx.entry_debt_by_pot({"1h": 9.0}, None) == {p: 0.0 for p in bx.POTS}


def test_reprice_entry_debt_window_only():
    """2.4: registrations first seen in [from, before) get d0 at the given P (cap where P is missing); others unchanged."""
    a = bx.Registration(("a", 1), 1, 100.0, d0={"1h": 0.0, "24h_crypto": 1.0, "24h_eq": 0.0})    # before the window (2.3 waiver)
    b = bx.Registration(("b", 2), 2, 200.0, d0={"1h": 0.0, "24h_crypto": 1.0, "24h_eq": 1.0})    # in the window
    c = bx.Registration(("c", 3), 3, 300.0, d0={"1h": 0.0, "24h_crypto": 0.0, "24h_eq": 0.0})    # at/after the cut: new rule applies
    regs = {r.key: r for r in (a, b, c)}
    P = {"1h": 0.3, "24h_crypto": 2.0}
    rep = bx.reprice_entry_debt(regs, P, 0.8, 150.0, 300.0)
    assert set(rep) == {b.key}
    assert b.d0 == {"1h": pytest.approx(np.log(2 * 3 * 0.3 / 0.8)), "24h_crypto": 1.0, "24h_eq": bx.D0_CAP}
    assert a.d0["1h"] == 0.0 and c.d0["24h_eq"] == 0.0
    assert rep[b.key][0] == {"1h": 0.0, "24h_crypto": 1.0, "24h_eq": 1.0}
    assert bx.reprice_entry_debt(regs, P, None, 150.0, 300.0) == {}      # no registration price: nothing changes


def test_pooled_weights_spread_mode_never_moves_share_over_pots():
    """mode spread / burn: a pot with no earner keeps its share unpaid (sink); nothing moves to other pots."""
    t0 = 1_800_000_000.0 - (1_800_000_000.0 % bx.BLOCK_S); now = t0 + 20 * 86400
    regs = {("a", 1): bx.Registration(("a", 1), 1, t0), ("b", 2): bx.Registration(("b", 2), 2, t0)}
    cr = {"1h": {now - bx.BLOCK_S: {("a", 1): 1.0}}, "24h_crypto": {now - bx.BLOCK_S: {("b", 2): 1.0}}}
    w, det, P, info = bx.pooled_weights(regs, cr, now, pot_3d=30.0, mode="spread")
    assert w[("a", 1)] == pytest.approx(1 / 3) and w[("b", 2)] == pytest.approx(1 / 3)
    assert info["sink"] == pytest.approx(1 / 3) and sum(w.values()) + info["sink"] == pytest.approx(1.0)


def test_hotkey_swap_keeps_debt_and_age():
    day = 86400.0; t0 = 1_800_000_000.0 - (1_800_000_000.0 % bx.BLOCK_S)
    tr = bx.RegistrationTracker()
    r1 = tr.observe(uid=5, hotkey="hkA", coldkey="ck1", reg_block=1000, now=t0, P=1.0, T_reg=0.5)
    assert r1.d0 == pytest.approx(min(bx.D0_CAP, np.log(4.0)))
    credits = {t0 + i * bx.BLOCK_S: {r1.key: -0.5} for i in range(12)}      # 6 days of losses
    now = t0 + 9 * day
    D_before = bx.debt_at(r1, credits, now - 3 * day)
    r2 = tr.observe(uid=5, hotkey="hkB", coldkey="ck1", reg_block=1000, now=now)      # hotkey swap
    assert r2 is r1 and r2.key == r1.key and r2.born == t0 and tr.swaps[-1]["new"] == "hkB"
    assert bx.debt_at(r2, credits, now - 3 * day) == D_before < -6.0
    r3 = tr.observe(uid=5, hotkey="hkC", coldkey="ck1", reg_block=None, now=now + 1)   # chain block unknown
    assert r3 is r1
    r4 = tr.observe(uid=5, hotkey="hkD", coldkey="ck9", reg_block=2000, now=now + 2, P=1.0, T_reg=0.5)  # new registration
    assert r4.key != r1.key and r4.born == now + 2
    assert bx.debt_at(r4, credits, now - 3 * day) == pytest.approx(-min(bx.D0_CAP, np.log(4.0)))


def test_weights_full_distribution_ramp_and_dust():
    t0 = 1_800_000_000.0 - (1_800_000_000.0 % bx.BLOCK_S); now = t0 + 20 * 86400
    regs = {("old", 1): bx.Registration(("old", 1), 1, t0), ("new", 2): bx.Registration(("new", 2), 2, now - 4.55 * 86400),
            ("neg", 3): bx.Registration(("neg", 3), 3, t0), ("dust", 4): bx.Registration(("dust", 4), 4, t0, d0=5.0)}
    credits = {now - bx.BLOCK_S: {("old", 1): 2.0, ("new", 2): 2.0, ("neg", 3): -1.0, ("dust", 4): 0.5}}
    w, det, P = bx.bx_weights(regs, credits, now, pot_3d=28.4)
    assert sum(w.values()) == pytest.approx(1.0)
    ka = bx.KEEPALIVE_MAX
    assert w[("new", 2)] - ka == pytest.approx(0.5 * (w[("old", 1)] - ka), rel=1e-6)   # half-way up the 9.1 d ramp
    assert w[("neg", 3)] == 0.0 and w[("dust", 4)] == pytest.approx(bx.KEEPALIVE_MAX)  # in debt, positive window -> keep-alive only (2.5 cap)
    assert P == pytest.approx(28.4 / 4.0)


def test_one_submission_first_accepted_counts():
    from sn50 import config as C
    from sn50.submission_rules import pick_counted
    assert C.MAX_PER_PROMPT == 1
    subs = [{"arrival_ts_ns": 30, "format_validation": "CORRECT", "_stem": "b"},
            {"arrival_ts_ns": 10, "format_validation": "bad shape", "_stem": "a"}]
    assert pick_counted(subs)["_stem"] == "a"
    assert pick_counted([]) is None


def _cold(f, names, *cold):
    Cf = f.C.copy()
    for nm in cold:
        Cf[:, names.index(nm)] = 0
    return D.RowSet(f.kstar, f.hidx, f.x, Cf, f.Cp, f.n_h)


def test_cold_miner_is_not_a_player_until_it_has_fit_rows():
    """A key with eval rows but no fit-window rows (its first block) gets 0 credit, never an in-sample gain or debt.
    It plays from its first block with fit rows."""
    rs, names = Y.world(1, R=3000)
    f, e = Y.split(rs, 0.75)
    cold = ("loc", "gamble", "null_house")
    g = D.DensityGame(_cold(f, names, *cold), e)
    S = D.exact_banzhaf(g)
    for nm in cold:
        j = names.index(nm)
        assert j in set(g.cold) and j not in set(g.players) and S[j] == 0.0
    assert S[names.index("vol")] > 1.0                      # warm skill still paid
    g2 = D.DensityGame(f, e)                                # same key with fit rows plays and is paid
    assert names.index("loc") in set(g2.players) and D.exact_banzhaf(g2)[names.index("loc")] > 1.0


def test_cold_miner_does_not_move_warm_credit():
    """Warm players' credit is the same whether or not a cold key submitted in the block."""
    rs, names = Y.world(2, R=3000)
    f, e = Y.split(rs, 0.75)
    j = names.index("gamble")
    with_cold = D.exact_banzhaf(D.DensityGame(_cold(f, names, "gamble"), e))
    Ce = e.C.copy(); Ce[:, j] = 0
    without = D.exact_banzhaf(D.DensityGame(_cold(f, names, "gamble"), D.RowSet(e.kstar, e.hidx, e.x, Ce, e.Cp, e.n_h)))
    assert np.allclose(with_cold, without, atol=1e-6)


def test_launch_block_included_overlaps_ledger_start():
    """The 2026-11-26T12:00Z 12h block overlaps ledger start 23:35Z and must be paid."""
    start = 1795694400  # 2026-11-26T12:00:00Z
    ledger = 1795736100  # 2026-11-26T23:35:00Z
    assert bx.launch_block_included(start, ledger)
    assert not bx.launch_block_included(start - bx.BLOCK_S, ledger)  # 00:00-12:00 ends at 12:00, no overlap
    assert bx.launch_block_included(start + bx.BLOCK_S, ledger)      # 00:00Z 27 Nov starts after ledger
    assert not bx.launch_block_included(start, start + bx.BLOCK_S)   # ends exactly at start: not > 


def test_stale_reg_block_never_hands_a_registration_to_another_coldkey():
    """Red-team 2026-11-28: with a stale registration-block map the old block still matches after the uid was pruned and
    re-registered. A new hotkey under a different coldkey must start a new registration (no inherited age / ramp /
    debt / credit). A coldkey swap (same hotkey, same block, new coldkey) still keeps the registration."""
    t0 = 1_800_000_000.0
    tr = bx.RegistrationTracker()
    r1 = tr.observe(uid=7, hotkey="hkA", coldkey="ck1", reg_block=1000, now=t0, P=1.0, T_reg=0.5)
    r2 = tr.observe(uid=7, hotkey="hkX", coldkey="ckSTRANGER", reg_block=1000, now=t0 + 60, P=1.0, T_reg=0.5)  # stale block
    assert r2.key != r1.key and r2.born == t0 + 60 and not tr.swaps
    tr2 = bx.RegistrationTracker()
    q1 = tr2.observe(uid=8, hotkey="hkA", coldkey="ck1", reg_block=1000, now=t0)
    q2 = tr2.observe(uid=8, hotkey="hkA", coldkey="ck2", reg_block=1000, now=t0 + 60)      # coldkey swap
    assert q2 is q1
    q3 = tr2.observe(uid=8, hotkey="hkB", coldkey="ck2", reg_block=1000, now=t0 + 120)     # then a hotkey swap
    assert q3 is q1 and tr2.swaps[-1]["new"] == "hkB"


def test_stranger_registration_survives_the_fresh_block_read():
    """After the stale-map new registration, the first fresh read (its real block) keeps that registration."""
    t0 = 1_800_000_000.0
    tr = bx.RegistrationTracker()
    r1 = tr.observe(uid=7, hotkey="hkA", coldkey="ck1", reg_block=1000, now=t0)
    r2 = tr.observe(uid=7, hotkey="hkX", coldkey="ckS", reg_block=1000, now=t0 + 60)     # stale map
    r3 = tr.observe(uid=7, hotkey="hkX", coldkey="ckS", reg_block=5000, now=t0 + 600)    # fresh map: its real block
    assert r3 is r2 and r2.key != r1.key and tr.regs[r1.key] is r1


def test_keepalive_capped_per_registration():
    """2.5 (red-team 2026-12-02): a lone registration in debt with positive trailing credit gets KEEPALIVE_MAX of the pot,
    not the whole DUST (live 2026-12-01T23:51Z: uid 178, v -0.80, took 1% of crypto_1h); the rest is main pay pro rata;
    with >= DUST / KEEPALIVE_MAX such registrations it is DUST / n each, as before; no qualifier -> pure main pay."""
    t0 = 1_800_000_000.0 - (1_800_000_000.0 % bx.BLOCK_S); now = t0 + 20 * 86400; b = now - bx.BLOCK_S
    regs = {("a", 1): bx.Registration(("a", 1), 1, t0), ("b", 2): bx.Registration(("b", 2), 2, t0),
            ("debt", 3): bx.Registration(("debt", 3), 3, now - 2 * 86400, d0=0.88)}
    credits = {b: {("a", 1): 3.0, ("b", 2): 1.0, ("debt", 3): 0.079}}
    w, det, _ = bx.bx_weights(regs, credits, now, pot_3d=28.4)
    assert det[("debt", 3)]["v"] < 0
    assert w[("debt", 3)] == pytest.approx(bx.KEEPALIVE_MAX)
    ka = bx.KEEPALIVE_MAX
    assert w[("a", 1)] - ka == pytest.approx(3 * (w[("b", 2)] - ka)) and sum(w.values()) == pytest.approx(1.0)
    assert w[("debt", 3)] < w[("b", 2)]
    # many qualifiers: DUST / n each (n * KEEPALIVE_MAX > DUST), total DUST
    n = 150
    for i in range(n):
        regs[("q", 100 + i)] = bx.Registration(("q", 100 + i), 100 + i, now - 2 * 86400, d0=1.0)
        credits[b][("q", 100 + i)] = 0.01
    w, det, _ = bx.bx_weights(regs, credits, now, pot_3d=28.4)
    qs = [w[k] for k in regs if k[0] in ("q", "debt")]
    assert all(x == pytest.approx(bx.DUST / (n + 3)) for x in qs)
    assert sum(qs) == pytest.approx((n + 1) * bx.DUST / (n + 3))
    assert n * bx.DUST / (n + 3) < bx.DUST
    assert sum(w.values()) == pytest.approx(1.0)
    # two positive earners also receive keep-alive (2.25)
    w, _, _ = bx.bx_weights({k: regs[k] for k in [("a", 1), ("b", 2)]}, {b: {("a", 1): 3.0, ("b", 2): 1.0}}, now, pot_3d=28.4)
    ka = bx.KEEPALIVE_MAX
    assert w[("a", 1)] == pytest.approx((1 - 2 * ka) * 0.75 + ka)
    assert w[("b", 2)] == pytest.approx((1 - 2 * ka) * 0.25 + ka)


def test_keepalive_covers_full_answerers_29():
    """2.9 (miner report knight + charliers, #50 2026-12-07): a ramped registration with no main pay and NO positive
    trailing credit gets the capped keep-alive if it answered >= KEEPALIVE_PRESENCE of the pot's rounds and played in a
    scored block of the window; paid keys also receive it (2.25); partial answerers, keys that never played and unramped
    keys with no positive trailing credit do not; total
    keep-alive stays <= DUST; presence=None is the 2.5 rule exactly."""
    t0 = 1_800_000_000.0 - (1_800_000_000.0 % bx.BLOCK_S); now = t0 + 20 * 86400; b = now - bx.BLOCK_S
    R = lambda k, born=t0, d0=0.0: bx.Registration(k, k[1], born, d0)
    regs = {k: R(k) for k in [("a", 1), ("b", 2), ("full", 3), ("part", 4), ("noplay", 5), ("pos", 6)]}
    regs[("new", 7)] = bx.Registration(("new", 7), 7, now, 0.0)                              # ramp 0
    credits = {b: {("a", 1): 3.0, ("b", 2): 1.0, ("full", 3): -0.2, ("part", 4): -0.2, ("pos", 6): 0.05, ("new", 7): -0.1}}
    regs[("pos", 6)].d0 = 1.0                                                                  # in debt, trail > 0 (2.5 rule)
    pres = {("a", 1): 1.0, ("b", 2): 1.0, ("full", 3): 0.95, ("part", 4): 0.5, ("noplay", 5): 1.0, ("pos", 6): 0.2, ("new", 7): 1.0}
    w, det, _ = bx.bx_weights(regs, credits, now, pot_3d=28.4, presence=pres)
    assert w[("full", 3)] == pytest.approx(bx.KEEPALIVE_MAX) and det[("full", 3)]["keepalive"] == "answered"
    assert w[("pos", 6)] == pytest.approx(bx.KEEPALIVE_MAX) and det[("pos", 6)]["keepalive"] == "trail"
    assert w[("part", 4)] == 0.0 and w[("noplay", 5)] == 0.0 and w[("new", 7)] == 0.0
    ka = bx.KEEPALIVE_MAX
    assert det[("a", 1)]["keepalive"] == "trail" and det[("b", 2)]["keepalive"] == "trail"
    assert w[("a", 1)] - ka == pytest.approx(3 * (w[("b", 2)] - ka))
    assert sum(w.values()) == pytest.approx(1.0)
    # presence=None: identical to the 2.5 rule
    w25, _, _ = bx.bx_weights(regs, credits, now, pot_3d=28.4)
    assert w25[("full", 3)] == 0.0 and w25[("pos", 6)] == pytest.approx(bx.KEEPALIVE_MAX)
    # many answerers: DUST / n each, never more than DUST in total
    n = 300
    for i in range(n):
        k = ("q", 100 + i); regs[k] = R(k); credits[b][k] = -0.01; pres[k] = 1.0
    w, det, _ = bx.bx_weights(regs, credits, now, pot_3d=28.4, presence=pres)
    tagged = [k for k in regs if det[k]["keepalive"]]
    floor = bx.DUST / (n + 4)
    assert len(tagged) == n + 4
    assert all(w[k] >= floor - 1e-15 for k in tagged)
    assert sum(w[k] for k in tagged if regs[k].key not in [("a", 1), ("b", 2)]) == pytest.approx((n + 2) * floor)
    assert sum(w.values()) == pytest.approx(1.0)
    # nobody earns: the pot stays unpaid (no keep-alive without main pay, unchanged)
    w, det, _ = bx.bx_weights({("full", 3): regs[("full", 3)]}, {b: {("full", 3): -0.2}}, now, pot_3d=28.4, presence=pres)
    assert sum(w.values()) == 0.0 and det[("full", 3)]["keepalive"] is None


def test_answer_presence_29(tmp_path, monkeypatch):
    import sqlite3
    monkeypatch.setenv("BX_DIR", str(tmp_path))
    from sn50 import bx_shadow as S
    con = sqlite3.connect(tmp_path / "t.sqlite")
    con.execute("CREATE TABLE rmeta(comp TEXT, asset TEXT, T INTEGER, sigma REAL, status TEXT)")
    con.execute("CREATE TABLE ens(comp TEXT, asset TEXT, T INTEGER, uid INTEGER, hotkey TEXT, n INTEGER, counts BLOB, src TEXT)")
    now = 1_800_000_000
    Ts = [now - 3600 * h for h in range(1, 11)]                                   # 10 1h-pot BTC rounds in the window
    for T in Ts + [now - 4 * 86400]:                                              # one round outside the window
        con.execute("INSERT INTO rmeta VALUES('1h','BTC',?,0.01,'ok:1')", (T,))
    for T in Ts[:9]:
        con.execute("INSERT INTO ens VALUES('1h','BTC',?,1,'hk1',1,x'',  'spool')", (T,))
    con.execute("INSERT INTO ens VALUES('1h','BTC',?,1,'hk1',1,x'','spool')", (now - 4 * 86400,))
    for T in Ts[:2]:                                                              # young key: born 5 h ago, 2 of its 4 rounds
        con.execute("INSERT INTO ens VALUES('1h','BTC',?,2,'hk2',1,x'','spool')", (T,))
    class L: hk2key = {(1, "hk1"): ("k", 1), (2, "hk2"): ("k", 2)}
    regs = {("k", 1): bx.Registration(("k", 1), 1, now - 30 * 86400), ("k", 2): bx.Registration(("k", 2), 2, now - 5 * 3600 + 1)}
    p = S.answer_presence(con, L(), regs, now)
    assert p["1h"][("k", 1)] == pytest.approx(0.9) and p["1h"][("k", 2)] == pytest.approx(0.5)
    assert p["24h_crypto"] == {} and p["24h_eq"] == {}
