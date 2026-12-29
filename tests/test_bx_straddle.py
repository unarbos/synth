"""Shifted-copy straddle pooling: 2.24 hotfix, hardened in 2.25."""
import numpy as np

from sn50 import bx, bx_straddle as S

NOW = 1_798_300_000.0
B = bx.BLOCK_S


def _reg(key, born=NOW - 30 * 86400):
    return bx.Registration(key, key[0], born, 0.0, ["hk%d" % key[0]])


def _hist(n=12):
    return [int(NOW - (n - i) * B) for i in range(n)]


def _pay(regs, credits):
    w, det, _ = bx.bx_weights(regs, credits, NOW)
    return w, det


def _claims(regs, credits, members):
    return S.member_claims(regs, credits, members, NOW)


def _shape(rng, rows, loc=0.0, scale=1.0):
    out = []
    for _ in range(rows):
        z = rng.normal(loc, scale, 1000)
        out.append(np.histogram(np.clip(z, -6.39, 6.39), bins=S.EDGES)[0].astype(float))
    return np.array(out)


def _straddle(blocks, a, b, early, late):
    credits = {blk: {a: 0.0, b: 0.0} for blk in blocks}
    for blk in blocks[:6]:
        credits[blk][a], credits[blk][b] = early
    for blk in blocks[6:]:
        credits[blk][a], credits[blk][b] = late
    return credits


def _pool(regs, credits, groups):
    claims = {}
    for g in groups:
        claims.update(_claims(regs, credits, g))
    return S.pool_cluster_credits(credits, groups, claims)


def test_same_coldkey_straddle_is_neutralized():
    blocks = _hist()
    up, down = (16, 1), (208, 1)
    credits = _straddle(blocks, up, down, (3.0, -0.05), (-4.0, 2.0))
    regs = {up: _reg(up), down: _reg(down)}
    w0, _ = _pay(regs, credits)
    assert w0[down] > 0.9                       # unpooled, the sister collects
    w1, _ = _pay(regs, _pool(regs, credits, [[up, down]]))
    assert w1[up] == 0.0 and w1[down] == 0.0    # cluster net is negative: nobody in it is paid
    assert credits[blocks[0]][up] == 3.0        # stored credits untouched


def test_cross_coldkey_straddle_is_neutralized():
    blocks = _hist()
    a, b = (11, 1), (246, 1)
    credits = _straddle(blocks, a, b, (-0.2, 2.5), (2.0, -3.0))
    regs = {a: _reg(a), b: _reg(b)}
    w0, _ = _pay(regs, credits)
    assert w0[a] > 0.9
    w1, _ = _pay(regs, _pool(regs, credits, [[a, b]]))
    assert w1[a] == 0.0 and w1[b] == 0.0


def test_positive_net_cluster_is_paid_once_on_its_net():
    blocks = _hist()
    a, b = (11, 1), (246, 1)
    credits = _straddle(blocks, a, b, (-0.2, 2.5), (2.0, -1.0))
    regs = {a: _reg(a), b: _reg(b)}
    _, d0 = _pay(regs, credits)
    _, d1 = _pay(regs, _pool(regs, credits, [[a, b]]))
    before = sum(max(0.0, d0[k]["v"]) for k in (a, b))
    after = sum(max(0.0, d1[k]["v"]) for k in (a, b))
    assert 0.0 < after < before


def test_zero_claim_copier_gets_nothing_and_cannot_take_the_pay():
    # 2.25: a linked key with no positive claim of its own (here a fresh, fully ramped copier with a small loss) gets
    # none of the group's pay, whatever its ramp or its key's text order.
    blocks = _hist()
    good, copier = (5, 1), (250, 9)
    credits = {blk: {good: 1.0, copier: -0.01} for blk in blocks}
    regs = {good: _reg(good), copier: _reg(copier)}
    pooled = _pool(regs, credits, [[good, copier]])
    w, det = _pay(regs, pooled)
    assert w[copier] == 0.0 and det[copier]["v"] <= 0.0
    assert w[good] > 0.99
    assert abs(sum(pooled[b][good] for b in blocks) - sum(1.0 - 0.01 for _ in blocks)) < 1e-9


def test_pool_shares_by_positive_claims():
    blocks = _hist(4)
    a, b, c = (1, 1), (2, 1), (3, 1)
    credits = {blk: {a: 3.0, b: 1.0, c: -0.5} for blk in blocks}
    pooled = S.pool_cluster_credits(credits, [[a, b, c]], {a: 3.0, b: 1.0, c: 0.0})
    for blk in blocks:
        assert abs(pooled[blk][a] - 3.5 * 0.75) < 1e-12
        assert abs(pooled[blk][b] - 3.5 * 0.25) < 1e-12
        assert pooled[blk][c] == 0.0
    assert credits[blocks[0]][c] == -0.5


def test_group_without_positive_claim_is_left_unpooled():
    blocks = _hist(4)
    a, b = (1, 1), (2, 1)
    credits = {blk: {a: -1.0, b: -0.2} for blk in blocks}
    assert S.pool_cluster_credits(credits, [[a, b]], {a: 0.0, b: 0.0}) == credits


def test_honest_single_key_unchanged():
    blocks = _hist()
    k, other = (5, 1), (7, 1)
    credits = {b: {k: 1.0, other: 0.5} for b in blocks}
    regs = {k: _reg(k), other: _reg(other)}
    w0, _ = _pay(regs, credits)
    pooled = S.pool_cluster_credits(credits, [], {})
    assert pooled == credits
    w1, _ = _pay(regs, pooled)
    assert w0 == w1


def test_link_rule_needs_quarter_overlap_shape_and_mean_shift():
    a, b, c, d = (1, 1), (2, 1), (3, 1), (4, 1)
    ov = S.MIN_OVERLAP_BY_POT["1h"]
    pairs = [(a, b, 0.01, ov, 0.00),        # identical copies: not a straddle
             (b, c, 0.05, ov, 0.30),        # shifted copy: linked
             (c, d, 0.05, ov - 1, 0.30)]    # too few common rows
    clusters = S.clusters_from_pairs([a, b, c, d], pairs, min_overlap=ov)
    assert [sorted(g) for g in clusters] == [[b, c]]
    assert S.MIN_OVERLAP_BY_POT == {"1h": 240, "24h_crypto": 60, "24h_eq": 96}


def test_departed_key_cannot_bridge():
    a, gone, c = (1, 1), (2, 1), (3, 1)
    pairs = [(a, gone, 0.05, 300, 0.4), (gone, c, 0.05, 300, 0.4)]
    assert S.clusters_from_pairs([a, c], pairs, min_overlap=240) == []
    assert [sorted(g) for g in S.clusters_from_pairs([a, gone, c], pairs, min_overlap=240)] == [[a, gone, c]]


def test_shifted_copy_detected_by_centered_distance():
    rng = np.random.default_rng(3)
    base = _shape(rng, 60)
    up = np.array([S.shift_counts(r[None, :], 0.6)[0] for r in base])
    down = np.array([S.shift_counts(r[None, :], -0.6)[0] for r in base])
    other = _shape(rng, 60, loc=0.0, scale=1.8)
    data = {"up": {i: up[i] for i in range(60)}, "down": {i: down[i] for i in range(60)},
            "base": {i: base[i] for i in range(60)}, "other": {i: other[i] for i in range(60)}}
    keys, pairs = S.block_pairs(data, min_overlap=60)
    got = {(keys[i], keys[j]): (cc, m) for i, j, cc, ov, m in pairs}
    cc, m = got[("down", "up")]
    assert cc < S.CC_THRESHOLD and m >= S.MEAN_SHIFT_MIN
    assert got[("other", "up")][0] > S.CC_THRESHOLD
    clusters = S.clusters_from_pairs(keys, [(keys[i], keys[j], cc, ov, m) for i, j, cc, ov, m in pairs], min_overlap=60)
    flat = sorted(k for g in clusters for k in g)
    assert "up" in flat and "down" in flat and "other" not in flat


def test_lean_at_one_horizon_is_caught_by_mean_shift():
    # Same forecast at 3 of 4 horizons, opposite lean at the fourth: the pooled median difference is 0 but the mean
    # |median difference| over the common rows is about a quarter of the lean.
    rng = np.random.default_rng(5)
    rows = 80
    base = _shape(rng, rows)
    a, b = {}, {}
    for i in range(rows):
        lean = 0.8 if i % 4 == 3 else 0.0
        a[i] = S.shift_counts(base[i][None, :], lean)[0]
        b[i] = S.shift_counts(base[i][None, :], -lean)[0]
    keys, pairs = S.block_pairs({"a": a, "b": b}, min_overlap=1)
    (_, _, cc, ov, m), = pairs
    meds_a = S.median_z(np.array(list(a.values())))
    meds_b = S.median_z(np.array(list(b.values())))
    assert abs(np.median(meds_a - meds_b)) < 0.05            # the 2.24 test misses it
    assert ov == rows and cc < S.CC_THRESHOLD and m >= S.MEAN_SHIFT_MIN


def test_open_bin_rows_are_left_out_of_the_pair_check():
    rng = np.random.default_rng(7)
    rows = 40
    base = _shape(rng, rows)
    tail = base.copy()
    tail[:, -1] += 0.2 * tail.sum(1)                            # 1/6 of the mass in the top open bin
    assert S.open_bin_rows(tail).all() and not S.open_bin_rows(base).any()
    data = {"a": {i: base[i] for i in range(rows)}, "b": {i: tail[i] for i in range(rows)},
            "c": {i: base[i] for i in range(rows)}}
    keys, pairs = S.block_pairs(data, min_overlap=1)
    got = {(keys[i], keys[j]): ov for i, j, cc, ov, m in pairs}
    assert ("a", "b") not in got and ("a", "c") in got and got[("a", "c")] == rows
    keys, pairs = S.block_pairs(data, min_overlap=1, open_bin_max=None)
    assert len(pairs) == 3


def test_apply_pay_time_records_errors_and_pays_unpooled():
    class Boom:
        def execute(self, *a, **k):
            raise RuntimeError("database is locked")
    credits = {"1h": {int(NOW - B): {(1, 1): 1.0}}}
    regs = {(1, 1): _reg((1, 1))}
    out, rep = S.apply_pay_time(Boom(), credits, regs, NOW, {}, {"1h": "1h"}, {"1h": ["BTC"]})
    assert out["1h"] is credits["1h"]
    assert "database is locked" in rep["errors"]["1h"] and rep["rule"] == S.RULE_VERSION
