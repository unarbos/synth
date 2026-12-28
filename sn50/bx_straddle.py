"""Pay-time neutralization of shifted-copy straddles (2.24).

A shifted copy is the same predictive shape moved up or down. The uncentered CDF
distance C and the error correlation R both miss it. C_centered aligns the
medians first, then uses the same CDF distance.

Live pay is per registration: the rolling window pays the side that was right,
and the losing side's debt stays on that registration. Sister keys, including
keys on other coldkeys, still collect the winning side.

This module does not rewrite stored block credits. At pay time it groups keys
whose forecasts are centered copies and nets credit and debt inside each group,
so the group is paid on its net result. Grouping does not use coldkeys.
"""
from __future__ import annotations

import numpy as np

# Audited on the finalized Dec 22-26 blocks of all three pots (llm.txt 2.24).
CC_THRESHOLD = 0.40
SHIFT_MIN = 0.05      # |median shift| in z units a linked pair must exceed: a straddle is a shifted copy
LOOKBACK_BLOCKS = 6   # links are collected over the trailing pay window (3 days = 6 blocks)
MIN_OVERLAP = 8

EDGES = np.concatenate([[-6.4], np.round(np.arange(-6.0, 6.0001, 0.4), 6), [6.4]])


def median_z(c):
    c = np.asarray(c, float)
    tot = c.sum(1)
    cdf = np.cumsum(c, 1)
    target = 0.5 * tot
    k = (cdf < target[:, None]).sum(1)
    k = np.clip(k, 0, 31)
    prev = np.where(k > 0, cdf[np.arange(len(c)), np.clip(k - 1, 0, 31)], 0.0)
    mass = c[np.arange(len(c)), k]
    frac = np.divide(target - prev, mass, out=np.zeros(len(c)), where=mass > 0)
    frac = np.clip(frac, 0.0, 1.0)
    out = EDGES[k] + frac * (EDGES[k + 1] - EDGES[k])
    out[tot <= 0] = np.nan
    return out


def shift_counts(c, delta):
    c = np.asarray(c, float)
    delta = np.asarray(delta, float).reshape(-1)
    if delta.size == 1 and c.shape[0] != 1:
        delta = np.full(c.shape[0], float(delta[0]))
    s = delta / 0.4
    k = np.floor(s).astype(int)
    f = s - k
    R, B = c.shape
    out = np.zeros_like(c)
    rows = np.arange(R)
    for b in range(B):
        src = c[:, b]
        dest0 = b + k
        np.add.at(out, (rows, np.clip(dest0, 0, B - 1)), (1.0 - f) * src)
        np.add.at(out, (rows, np.clip(dest0 + 1, 0, B - 1)), f * src)
    return out


def absorb_cluster_losses(credits: dict, clusters: list) -> dict:
    """Net each cluster's losses against its gains, without double counting.

    If the cluster has no negative credit, nothing changes. Otherwise the
    negative mass is absorbed by the positive mass:
      absorbed = min(sum positive, -sum negative)
    Positives are scaled down by absorbed, and negatives are moved toward zero
    by the same amount. The cluster's total credit becomes its net credit.
    """
    out = dict(credits)
    for group in clusters:
        members = [k for k in group if k in out]
        if len(members) < 2:
            continue
        vals = [float(out[k]) for k in members]
        pos = sum(v for v in vals if v > 0.0)
        neg = sum(v for v in vals if v < 0.0)
        if pos <= 0.0 or neg >= 0.0:
            continue
        absorbed = min(pos, -neg)
        pos_scale = (pos - absorbed) / pos
        neg_scale = ((-neg) - absorbed) / (-neg)
        for k, v in zip(members, vals):
            if v > 0.0:
                out[k] = v * pos_scale
            elif v < 0.0:
                out[k] = v * neg_scale
    return out


def connected_components(keys, linked):
    parent = {k: k for k in keys}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for a, b in linked:
        if a in parent and b in parent:
            union(a, b)
    groups = {}
    for k in keys:
        groups.setdefault(find(k), []).append(k)
    return [g for g in groups.values() if len(g) > 1]


def coldkey_groups(keys, coldkey_of: dict):
    buckets = {}
    for k in keys:
        ck = coldkey_of.get(k)
        if not ck:
            continue
        buckets.setdefault(ck, []).append(k)
    return [g for g in buckets.values() if len(g) > 1]



def clusters_from_pairs(keys, pairs, threshold=CC_THRESHOLD, shift_min=SHIFT_MIN, min_overlap=MIN_OVERLAP):
    """pairs: iterable of (key_a, key_b, c_centered, overlap, median_shift). A pair links when the median-aligned
    CDF distance is below threshold, the overlap is enough, and the medians are actually shifted apart."""
    linked = []
    for a, b, cc, ov, sh in pairs:
        if ov is None or ov < min_overlap or cc is None or not np.isfinite(cc):
            continue
        if cc < threshold and sh is not None and np.isfinite(sh) and abs(sh) > shift_min:
            linked.append((a, b))
    return connected_components(list(keys), linked)


def pool_cluster_credits(credits: dict, clusters: list, regs: dict = None, now: float = None) -> dict:
    """Pay-time view of one pot's credits: {block_start: {key: nats}} -> new dict (input untouched).

    Inside each cluster the members' stored credits are summed block by block and carried by one representative
    registration; the other members carry 0. The representative then has the cluster's combined history, so its
    trailing credit and its debt are the cluster's, and a loss parked on one sister key offsets a gain on another.
    The stored block credits are not modified."""
    out = {b: dict(c) for b, c in credits.items()}
    for group in clusters:
        members = list(group)
        if len(members) < 2:
            continue
        rep = _representative(members, regs, now)
        for b, c in out.items():
            present = [k for k in members if k in c]
            if not present:
                continue
            total = float(sum(float(c[k]) for k in present))
            for k in present:
                c[k] = 0.0
            c[rep] = total
    return out


def _representative(members, regs, now):
    if not regs:
        return sorted(members, key=str)[0]
    from sn50 import bx
    def rank(k):
        r = regs.get(k)
        ramp = bx.ramp_of(r, now) if (r is not None and now is not None) else (1.0 if r is not None else -1.0)
        return (ramp, str(k))
    return max(members, key=rank)



def _features_w(X):
    d = np.sqrt(2.0) * np.sqrt(X + 0.375)
    return d[:, :, 0:28] - 4 * d[:, :, 1:29] + 6 * d[:, :, 2:30] - 4 * d[:, :, 3:31] + d[:, :, 4:32]


def _pair_matrices(X, present):
    K, R, _ = X.shape
    N = X.sum(2)
    Nsafe = np.where(N <= 0, 1.0, N)
    F = np.cumsum(X, 2)[:, :, :-1] / Nsafe[:, :, None]
    w = _features_w(X)
    num = np.zeros((K, K)); den = np.zeros((K, K))
    rnum = np.zeros((K, K)); rcnt = np.zeros((K, K))
    overlap = np.zeros((K, K))
    for r in range(R):
        idx = np.flatnonzero(present[:, r])
        if len(idx) < 2:
            continue
        Fr = F[idx, r]
        Nr = Nsafe[idx, r]
        diff = Fr[:, None, :] - Fr[None, :, :]
        Favg = (Fr[:, None, :] + Fr[None, :, :]) / 2.0
        ii = np.ix_(idx, idx)
        num[ii] += np.sum(diff * diff, axis=2)
        den[ii] += np.sum(2.0 * Favg * (1.0 - Favg) / ((Nr[:, None] + Nr[None, :]) / 2.0)[:, :, None], axis=2)
        overlap[ii] += 1
        wr = w[idx, r]
        xr = X[idx, r]
        dw = wr[:, None, :] - wr[None, :, :]
        pm = np.minimum(xr[:, None, :], xr[None, :, :])
        mins = pm[:, :, 0:28].copy()
        for j in range(1, 5):
            mins = np.minimum(mins, pm[:, :, j:j + 28])
        filled = mins >= 15
        rnum[ii] += np.sum((dw * dw) * filled, axis=2)
        rcnt[ii] += np.sum(filled, axis=2)
    with np.errstate(invalid="ignore", divide="ignore"):
        gap = num / den
        rp = np.ones((K, K))
        ok = rcnt > 0
        rp[ok] = (rnum[ok] / rcnt[ok]) / 70.0
    return gap, rp, overlap


def _own_jagged(X, present, avg, avg_present):
    K = X.shape[0]
    out = np.ones(K)
    wX = _features_w(X)
    wA = _features_w(avg[None, :, :])[0]
    for i in range(K):
        m = present[i] & avg_present
        if m.sum() == 0:
            continue
        dw = wX[i, m] - wA[m]
        pm = np.minimum(X[i, m], avg[m])
        mins = pm[:, 0:28].copy()
        for j in range(1, 5):
            mins = np.minimum(mins, pm[:, j:j + 28])
        filled = mins >= 15
        if filled.any():
            out[i] = float(np.mean((dw * dw)[filled]) / 70.0)
    return out


def _center_all(X, present):
    K, R, B = X.shape
    Y = np.zeros_like(X)
    med = np.full((K, R), np.nan)
    for i in range(K):
        rows = np.flatnonzero(present[i])
        if len(rows) == 0:
            continue
        mz = median_z(X[i, rows])
        med[i, rows] = mz
        Y[i, rows] = shift_counts(X[i, rows], -mz)
    return Y, med


def block_pairs(data: dict):
    """data: {key: {row_id: counts (32,)}}. Returns (keys, list of (i, j, C_centered, overlap, median_shift))."""
    keys = sorted(data, key=str)
    rows = sorted({r for d in data.values() for r in d}, key=str)
    rid = {r: n for n, r in enumerate(rows)}
    K, R = len(keys), len(rows)
    if K < 2 or R == 0:
        return keys, []
    X = np.zeros((K, R, 32))
    present = np.zeros((K, R), dtype=bool)
    for i, k in enumerate(keys):
        for r, vec in data[k].items():
            X[i, rid[r]] = vec
            present[i, rid[r]] = True
    cnt = present.sum(0)
    avg = np.zeros((R, 32))
    for i in range(K):
        avg[present[i]] += X[i, present[i]]
    avg_present = cnt > 0
    avg[avg_present] /= cnt[avg_present, None]
    own = _own_jagged(X, present, avg, avg_present)
    cap = np.maximum(1.0, np.minimum(2 * own[:, None], 2 * own[None, :]))
    Y, med = _center_all(X, present)
    gapc, rpc, overlap = _pair_matrices(Y, present)
    Cc = gapc - np.minimum(rpc, cap)
    pairs = []
    for i in range(K):
        for j in range(i + 1, K):
            if overlap[i, j] < MIN_OVERLAP:
                continue
            m = present[i] & present[j]
            d = med[i, m] - med[j, m]
            sh = float(np.nanmedian(d)) if m.any() else np.nan
            pairs.append((i, j, float(Cc[i, j]), int(overlap[i, j]), sh))
    return keys, pairs



_PAIR_CACHE = {}


def pot_clusters(con, pot, comp, assets, starts, hk2key, lookback=LOOKBACK_BLOCKS):
    """Shifted-copy clusters of one pot from the counted forecasts of its last lookback blocks."""
    from sn50.bx_data import on_stride
    starts = sorted(starts)[-lookback:]
    links = set()
    seen = set()
    q = ",".join("?" * len(assets))
    sql = ("SELECT asset, T, uid, hotkey, counts FROM ens WHERE comp=? AND T>=? AND T<? AND src='spool' AND asset IN ("
           + q + ")")
    for start in starts:
        ck = (pot, int(start))
        if ck not in _PAIR_CACHE:
            data = {}
            row_ids = {}
            for asset, T, uid, hotkey, blob in con.execute(sql, (comp, start, start + 12 * 3600, *assets)):
                if not on_stride(comp, T):
                    continue
                key = hk2key.get((int(uid), hotkey))
                if key is None:
                    continue
                arr = np.frombuffer(blob, dtype=np.uint16).astype(np.float64).reshape(4, 32)
                d = data.setdefault(key, {})
                for h in range(4):
                    rid = (asset, int(T), h)
                    if rid not in row_ids:
                        row_ids[rid] = len(row_ids)
                    d[row_ids[rid]] = arr[h]
            keys, pairs = block_pairs(data)
            _PAIR_CACHE[ck] = [(keys[i], keys[j], cc, ov, sh) for i, j, cc, ov, sh in pairs
                               if np.isfinite(cc) and cc < CC_THRESHOLD]
            if len(_PAIR_CACHE) > 200:
                for old in sorted(_PAIR_CACHE)[:50]:
                    _PAIR_CACHE.pop(old, None)
        for a, b, cc, ov, sh in _PAIR_CACHE[ck]:
            seen.add(a); seen.add(b)
            if np.isfinite(sh) and abs(sh) > SHIFT_MIN:
                links.add((a, b))
    return connected_components(sorted(seen, key=str), sorted(links, key=str))


def apply_pay_time(con, credits_by_pot: dict, regs: dict, now: float, hk2key: dict, pot_comp: dict, pot_assets: dict):
    """Pay-time copy of credits_by_pot with shifted-copy clusters pooled, plus a small report.
    Stored block credits (pblocks) are never written."""
    out = {}
    report = {}
    for pot, credits in credits_by_pot.items():
        clusters = pot_clusters(con, pot, pot_comp[pot], pot_assets[pot], sorted(credits), hk2key)
        clusters = [[k for k in g if k in regs] for g in clusters]
        clusters = [g for g in clusters if len(g) > 1]
        out[pot] = pool_cluster_credits(credits, clusters, regs, now) if clusters else credits
        report[pot] = [[list(k) if isinstance(k, tuple) else k for k in g] for g in clusters]
    return out, report
