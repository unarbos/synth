"""Pay-time neutralization of shifted-copy straddles (2.24, hardened in 2.25).

A shifted copy is the same predictive shape moved up or down. The uncentered CDF
distance C and the error correlation R both miss it. C_centered aligns the
medians first, then uses the same CDF distance.

Live pay is per registration: the rolling window pays the side that was right,
and the losing side's debt stays on that registration. Sister keys, including
keys on other coldkeys, still collect the winning side.

This module does not rewrite stored block credits. At pay time it groups keys
whose forecasts are centered copies and nets credit and debt inside each group,
so the group is paid on its net result. Grouping does not use coldkeys.

2.25 link rule, per block of the trailing window (6 blocks):
  * rows: a key's row is left out of the pair check when more than OPEN_BIN_MAX
    of its mass sits in one open end bin (centering cannot move that mass);
  * overlap: at least a quarter of a block of common rows (MIN_OVERLAP_BY_POT);
  * shape: C_centered < CC_THRESHOLD on the common rows;
  * shift: mean over the common rows of |median difference| >= MEAN_SHIFT_MIN,
    so a lean at a single horizon counts (a pooled median over all horizons
    reads it as zero);
  * only currently registered keys are grouped (a departed key cannot bridge).
Pooled pay is shared by the members' own positive claims (2.25): the group's
combined block history is split in proportion to each member's positive
individual value v = D + trail (members with ramp > 0 only). A member with no
positive claim of its own gets none of the group's pay. A group with no positive
claim is left unpooled (nobody in it is paid from performance anyway).
"""
from __future__ import annotations

import hashlib
import traceback

import numpy as np

RULE_VERSION = "2.25"
CC_THRESHOLD = 0.40
MEAN_SHIFT_MIN = 0.15  # mean |median difference| (z units) over the common rows a linked pair must reach
OPEN_BIN_MAX = 0.05    # a row with more than this share of its mass in one open end bin is left out of the pair check
LOOKBACK_BLOCKS = 6    # links are collected over the trailing pay window (3 days = 6 blocks)
MIN_OVERLAP_BY_POT = {"1h": 240, "24h_crypto": 60, "24h_eq": 96}   # a quarter of a block's rows per key
MIN_OVERLAP = min(MIN_OVERLAP_BY_POT.values())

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


def open_bin_rows(c, limit=OPEN_BIN_MAX):
    """True for rows with more than limit of their mass in the first or the last (open) bin."""
    c = np.asarray(c, float)
    tot = c.sum(-1)
    safe = np.where(tot > 0, tot, 1.0)
    return (tot > 0) & ((c[..., 0] / safe > limit) | (c[..., -1] / safe > limit))


def absorb_cluster_losses(credits: dict, clusters: list) -> dict:
    """Net each cluster's losses against its gains, without double counting (kept for audits; pay uses
    pool_cluster_credits)."""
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


def is_link(cc, ov, msh, min_overlap=MIN_OVERLAP, threshold=CC_THRESHOLD, shift_min=MEAN_SHIFT_MIN):
    if ov is None or cc is None or msh is None or ov < min_overlap:
        return False
    if not (np.isfinite(cc) and np.isfinite(msh)):
        return False
    return bool(cc < threshold and msh >= shift_min)


def clusters_from_pairs(keys, pairs, threshold=CC_THRESHOLD, shift_min=MEAN_SHIFT_MIN, min_overlap=MIN_OVERLAP):
    """pairs: iterable of (key_a, key_b, c_centered, overlap, mean_abs_median_difference). Only keys listed in keys
    are grouped, so a key that is not in keys (e.g. departed) can never bridge two others."""
    keys = list(keys)
    allowed = set(keys)
    linked = [(a, b) for a, b, cc, ov, msh in pairs
              if a in allowed and b in allowed and is_link(cc, ov, msh, min_overlap, threshold, shift_min)]
    return connected_components(keys, linked)


def pool_cluster_credits(credits: dict, clusters: list, claims: dict = None) -> dict:
    """Pay-time view of one pot's credits: {block_start: {key: nats}} -> new dict (input untouched).

    Inside each cluster the members' stored credits are summed block by block. The sum is shared by the members'
    claims: member k carries claims[k] / sum(claims) of every block total (claims None = equal shares). Members with
    claim 0 carry 0. A cluster whose claims sum to 0 is left as it is. Because debt is a running min(0, .) of window
    sums, scaling a history by a positive share scales its debt and value by the same share, so the cluster's pay is
    its net result divided by the members' positive claims. The stored block credits are not modified."""
    out = {b: dict(c) for b, c in credits.items()}
    for group in clusters:
        members = list(group)
        if len(members) < 2:
            continue
        if claims is None:
            share = {k: 1.0 / len(members) for k in members}
        else:
            cl = {k: max(0.0, float(claims.get(k, 0.0) or 0.0)) for k in members}
            tot = sum(cl.values())
            if not tot > 0.0:
                continue
            share = {k: v / tot for k, v in cl.items()}
        for b, c in out.items():
            present = [k for k in members if k in c]
            if not present:
                continue
            total = float(sum(float(c[k]) for k in present))
            for k in members:
                if share[k] > 0.0:
                    c[k] = total * share[k]
                elif k in c:
                    c[k] = 0.0
    return out


def member_claims(regs: dict, credits: dict, members, now: float, pot=None, debt_from=None, d0_from=None,
                  matured_window=False) -> dict:
    """Positive individual claim of each member on its own (unpooled) history: max(0, D + trail) if its ramp is > 0."""
    from sn50 import bx
    sub = {k: regs[k] for k in members if k in regs}
    if not sub:
        return {}
    _, det, _ = bx.bx_weights(sub, credits, now, pot=pot, debt_from=debt_from, d0_from=d0_from,
                              matured_window=matured_window)
    return {k: (max(0.0, float(d["v"])) if float(d["ramp"]) > 0.0 else 0.0) for k, d in det.items()}


def _features_w(X):
    d = np.sqrt(2.0) * np.sqrt(X + 0.375)
    return d[:, :, 0:28] - 4 * d[:, :, 1:29] + 6 * d[:, :, 2:30] - 4 * d[:, :, 3:31] + d[:, :, 4:32]


def _pair_matrices(X, present, med=None):
    K, R, _ = X.shape
    N = X.sum(2)
    Nsafe = np.where(N <= 0, 1.0, N)
    F = np.cumsum(X, 2)[:, :, :-1] / Nsafe[:, :, None]
    w = _features_w(X)
    num = np.zeros((K, K)); den = np.zeros((K, K))
    rnum = np.zeros((K, K)); rcnt = np.zeros((K, K))
    overlap = np.zeros((K, K))
    shabs = np.zeros((K, K))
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
        if med is not None:
            m = med[idx, r]
            shabs[ii] += np.abs(m[:, None] - m[None, :])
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
        mshift = np.where(overlap > 0, shabs / np.maximum(overlap, 1), np.nan)
    return gap, rp, overlap, mshift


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


def block_pairs(data: dict, min_overlap: int = 1, open_bin_max: float = OPEN_BIN_MAX):
    """data: {key: {row_id: counts (32,)}}. Returns (keys, list of (i, j, C_centered, overlap, mean_abs_shift)).

    The block average and each key's own roughness use every row. The pair check (C_centered, overlap and the mean
    |median difference|) uses only rows of both keys that are not open-bin rows (open_bin_rows)."""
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
    present &= X.sum(2) > 0
    cnt = present.sum(0)
    avg = np.zeros((R, 32))
    for i in range(K):
        avg[present[i]] += X[i, present[i]]
    avg_present = cnt > 0
    avg[avg_present] /= cnt[avg_present, None]
    own = _own_jagged(X, present, avg, avg_present)
    cap = np.maximum(1.0, np.minimum(2 * own[:, None], 2 * own[None, :]))
    usable = present & ~open_bin_rows(X, open_bin_max) if open_bin_max is not None else present
    Y, med = _center_all(X, usable)
    gapc, rpc, overlap, mshift = _pair_matrices(Y, usable, med)
    Cc = gapc - np.minimum(rpc, cap)
    pairs = []
    for i in range(K):
        for j in range(i + 1, K):
            if overlap[i, j] < max(1, min_overlap):
                continue
            pairs.append((i, j, float(Cc[i, j]), int(overlap[i, j]), float(mshift[i, j])))
    return keys, pairs


_PAIR_CACHE = {}


def _block_data(con, comp, assets, start, hk2key):
    from sn50.bx_data import on_stride
    q = ",".join("?" * len(assets))
    sql = ("SELECT asset, T, uid, hotkey, counts FROM ens WHERE comp=? AND T>=? AND T<? AND src='spool' AND asset IN ("
           + q + ")")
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
    return data


def _block_fingerprint(con, comp, assets, start):
    """Cheap fingerprint of the spool ensemble rows of one block.

    INSERT OR REPLACE can rewrite counts (and the hotkey) while keeping the row count, and it assigns a new
    rowid, so the fingerprint covers the row count plus every (asset, T, uid, hotkey, counts) value, in a
    stable order. A changed block therefore misses the pair cache.
    """
    q = ",".join("?" * len(assets))
    sql = ("SELECT asset, T, uid, hotkey, counts FROM ens WHERE comp=? AND T>=? AND T<? AND src='spool' AND asset IN ("
           + q + ") ORDER BY asset, T, uid, hotkey")
    h = hashlib.sha256()
    n = 0
    for asset, T, uid, hotkey, blob in con.execute(sql, (comp, int(start), int(start) + 12 * 3600, *assets)):
        n += 1
        for part in (asset, int(T), int(uid), hotkey):
            b = str(part).encode()
            h.update(len(b).to_bytes(4, "little"))
            h.update(b)
        blob = b"" if blob is None else bytes(blob)
        h.update(len(blob).to_bytes(4, "little"))
        h.update(blob)
    return n, h.hexdigest()


def block_links(con, pot, comp, assets, start, hk2key, min_overlap=None):
    """Candidate pairs of one block (C_centered below the threshold), cached per (rule, pot, block, data)."""
    min_overlap = MIN_OVERLAP_BY_POT.get(pot, MIN_OVERLAP) if min_overlap is None else min_overlap
    ck = (RULE_VERSION, pot, int(start), int(min_overlap), _block_fingerprint(con, comp, assets, start))
    if ck not in _PAIR_CACHE:
        keys, pairs = block_pairs(_block_data(con, comp, assets, start, hk2key), min_overlap=min_overlap)
        _PAIR_CACHE[ck] = [(keys[i], keys[j], cc, ov, msh) for i, j, cc, ov, msh in pairs
                           if np.isfinite(cc) and cc < CC_THRESHOLD]
        if len(_PAIR_CACHE) > 200:
            for old in sorted(_PAIR_CACHE, key=str)[:50]:
                _PAIR_CACHE.pop(old, None)
    return _PAIR_CACHE[ck]


def pot_clusters(con, pot, comp, assets, starts, hk2key, regs=None, lookback=LOOKBACK_BLOCKS, min_overlap=None):
    """Shifted-copy clusters of one pot from the counted forecasts of its last lookback blocks. With regs, only
    currently registered keys are grouped (filtered BEFORE the connected components)."""
    min_overlap = MIN_OVERLAP_BY_POT.get(pot, MIN_OVERLAP) if min_overlap is None else min_overlap
    starts = sorted(starts)[-lookback:]
    links = set()
    for start in starts:
        for a, b, cc, ov, msh in block_links(con, pot, comp, assets, start, hk2key, min_overlap):
            if regs is not None and (a not in regs or b not in regs):
                continue
            if is_link(cc, ov, msh, min_overlap):
                links.add((a, b))
    nodes = sorted({k for ab in links for k in ab}, key=str)
    return connected_components(nodes, sorted(links, key=str))


def _jsonable(k):
    return list(k) if isinstance(k, tuple) else k


def apply_pay_time(con, credits_by_pot: dict, regs: dict, now: float, hk2key: dict, pot_comp: dict, pot_assets: dict,
                   debt_from=None, d0_from=None, matured_window=False):
    """Pay-time copy of credits_by_pot with shifted-copy clusters pooled, plus a report
    {"rule", "clusters": {pot: [[key, ...]]}, "shares": {pot: [[share, ...]]}, "errors": {pot: str}}.
    A pot whose clustering fails is paid unpooled and its error is listed (never silent).
    Stored block credits (pblocks) are never written."""
    out = {}
    report = {"rule": RULE_VERSION, "clusters": {}, "shares": {}, "errors": {}}
    for pot, credits in credits_by_pot.items():
        try:
            clusters = pot_clusters(con, pot, pot_comp[pot], pot_assets[pot], sorted(credits), hk2key, regs=regs)
            claims = {}
            for g in clusters:
                claims.update(member_claims(regs, credits, g, now, pot=pot, debt_from=debt_from, d0_from=d0_from,
                                            matured_window=matured_window))
            out[pot] = pool_cluster_credits(credits, clusters, claims) if clusters else credits
            report["clusters"][pot] = [[_jsonable(k) for k in g] for g in clusters]
            shares = []
            for g in clusters:
                tot = sum(claims.get(k, 0.0) for k in g)
                shares.append([round(claims.get(k, 0.0) / tot, 6) if tot > 0 else None for k in g])
            report["shares"][pot] = shares
        except Exception as e:
            traceback.print_exc()
            out[pot] = credits
            report["errors"][pot] = f"{type(e).__name__}: {e}"[:500]
    return out, report
