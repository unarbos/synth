"""2.24 shifted-copy straddle hotfix: pay-time pooling of centered-copy clusters."""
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


def _shape(rng, rows, loc=0.0, scale=1.0):
    out = []
    for _ in range(rows):
        z = rng.normal(loc, scale, 1000)
        out.append(np.histogram(z, bins=S.EDGES)[0].astype(float))
    return np.array(out)


def _straddle(blocks, a, b, early, late):
    credits = {blk: {a: 0.0, b: 0.0} for blk in blocks}
    for blk in blocks[:6]:
        credits[blk][a], credits[blk][b] = early
    for blk in blocks[6:]:
        credits[blk][a], credits[blk][b] = late
    return credits


def test_same_coldkey_straddle_is_neutralized():
    # 'up' wins early; later 'up' loses big while the sister 'down' collects.
    blocks = _hist()
    up, down = (16, 1), (208, 1)
    credits = _straddle(blocks, up, down, (3.0, -0.05), (-4.0, 2.0))
    regs = {up: _reg(up), down: _reg(down)}
    w0, _ = _pay(regs, credits)
    assert w0[down] > 0.9                       # today the sister collects
    pooled = S.pool_cluster_credits(credits, [[up, down]], regs, NOW)
    w1, det = _pay(regs, pooled)
    assert w1[up] == 0.0 and w1[down] == 0.0    # cluster net is negative: nobody in it is paid
    assert credits[blocks[0]][up] == 3.0        # stored credits untouched


def test_cross_coldkey_straddle_is_neutralized():
    blocks = _hist()
    a, b = (11, 1), (246, 1)                    # different owners
    credits = _straddle(blocks, a, b, (-0.2, 2.5), (2.0, -3.0))
    regs = {a: _reg(a), b: _reg(b)}
    w0, _ = _pay(regs, credits)
    assert w0[a] > 0.9
    pooled = S.pool_cluster_credits(credits, [[a, b]], regs, NOW)
    w1, _ = _pay(regs, pooled)
    assert w1[a] == 0.0 and w1[b] == 0.0


def test_positive_net_cluster_is_paid_once_on_its_net():
    blocks = _hist()
    a, b = (11, 1), (246, 1)
    credits = _straddle(blocks, a, b, (-0.2, 2.5), (2.0, -1.0))
    regs = {a: _reg(a), b: _reg(b)}
    _, d0 = _pay(regs, credits)
    _, d1 = _pay(regs, S.pool_cluster_credits(credits, [[a, b]], regs, NOW))
    before = sum(max(0.0, d0[k]["v"]) for k in (a, b))
    after = sum(max(0.0, d1[k]["v"]) for k in (a, b))
    assert 0.0 < after < before


def test_honest_single_key_unchanged():
    blocks = _hist()
    k, other = (5, 1), (7, 1)
    credits = {b: {k: 1.0, other: 0.5} for b in blocks}
    regs = {k: _reg(k), other: _reg(other)}
    w0, _ = _pay(regs, credits)
    pooled = S.pool_cluster_credits(credits, [], regs, NOW)
    assert pooled == credits
    w1, _ = _pay(regs, pooled)
    assert w0 == w1


def test_distinct_multikey_miner_unaffected_when_not_clustered():
    blocks = _hist()
    a, b = (30, 1), (31, 1)
    credits = {blk: {a: 1.0, b: -0.4} for blk in blocks}
    clusters = S.clusters_from_pairs([a, b], [(a, b, 3.5, 200, 0.0)])
    assert clusters == []
    assert S.pool_cluster_credits(credits, clusters) == credits


def test_unshifted_duplicates_are_not_linked_but_shifted_copies_are():
    a, b, c = (1, 1), (2, 1), (3, 1)
    pairs = [(a, b, 0.01, 200, 0.00),     # identical copies: not a shifted straddle
             (b, c, 0.05, 200, -0.30)]    # shifted copy
    clusters = S.clusters_from_pairs([a, b, c], pairs)
    assert [sorted(g) for g in clusters] == [[b, c]]


def test_shifted_copy_detected_by_centered_distance():
    rng = np.random.default_rng(3)
    base = _shape(rng, 60)
    up = np.array([S.shift_counts(r[None, :], 0.6)[0] for r in base])
    down = np.array([S.shift_counts(r[None, :], -0.6)[0] for r in base])
    other = _shape(rng, 60, loc=0.0, scale=1.8)
    data = {"up": {i: up[i] for i in range(60)}, "down": {i: down[i] for i in range(60)},
            "base": {i: base[i] for i in range(60)}, "other": {i: other[i] for i in range(60)}}
    keys, pairs = S.block_pairs(data)
    got = {(keys[i], keys[j]): (cc, sh) for i, j, cc, ov, sh in pairs}
    cc, sh = got[("down", "up")]
    assert cc < S.CC_THRESHOLD and abs(sh) > S.SHIFT_MIN
    assert got[("other", "up")][0] > S.CC_THRESHOLD
    clusters = S.clusters_from_pairs(keys, [(keys[i], keys[j], cc, ov, sh) for i, j, cc, ov, sh in pairs])
    flat = sorted(k for g in clusters for k in g)
    assert "up" in flat and "down" in flat and "other" not in flat


def test_pool_keeps_cluster_net_and_leaves_others():
    blocks = _hist(4)
    a, b, c = (1, 1), (2, 1), (3, 1)
    credits = {blk: {a: 2.0, b: -0.5, c: 1.0} for blk in blocks}
    pooled = S.pool_cluster_credits(credits, [[a, b]])
    for blk in blocks:
        assert abs(pooled[blk][a] + pooled[blk][b] - 1.5) < 1e-12
        assert pooled[blk][c] == 1.0
    assert credits[blocks[0]][a] == 2.0
