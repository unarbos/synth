"""Regression test for grouping after a correction to an already-read block.

Place this file at the root of the validator checkout and run
    python -m unittest -v test_bx_pair_cache

Requires the checkout's sn50 modules and NumPy. All inputs are generated here.
Each case uses a private in-memory database and an isolated pair cache. The six
cases expect the corrected warm and cold results to agree. On 2.28 (45a9d57)
the final comparison fails in both directions for each of the three pots.
"""

import sqlite3
import unittest
from contextlib import closing
from copy import deepcopy
from unittest.mock import patch

import numpy as np

from sn50 import bx, bx_data as data, bx_straddle as groups


A, B = (10001, 1), (10002, 1)
HOTKEY = {A: "demo-A", B: "demo-B"}
DAYS = {A: (1, 2, 3, 4), B: (3, 5, 6)}  # one-based half-days
STARTS = tuple((100 + i) * bx.BLOCK_S for i in range(6))
SHARED = STARTS[2]
TOGETHER = ((A, B),)
SEPARATE = ()


def histograms(n):
    """Two versions of B, using the synthetic shapes from test_bx_straddle."""
    rng = np.random.default_rng(3)

    def sample(scale):
        draws = rng.normal(0.0, scale, size=(4 * n, 1000))
        return np.array([np.histogram(row, bins=groups.EDGES)[0]
                         for row in np.clip(draws, -6.39, 6.39)], dtype=float)

    def pack(rows):
        # Double the mass to store half-bin interpolation as integral counts.
        arr = np.rint(2 * rows).astype(np.uint16).reshape(n, 4, 32)
        if not np.all(arr.sum(axis=2) == 2000):
            raise ValueError("Invalid synthetic row mass")
        return [row.tobytes() for row in arr]

    base = sample(1.0)
    return (pack(groups.shift_counts(base, 0.6)), pack(sample(1.8)),
            pack(groups.shift_counts(base, -0.6)))


def populate(db, pot, initially_grouped):
    db.executescript(
        "CREATE TABLE rmeta(comp TEXT,T INT,asset TEXT,PRIMARY KEY(comp,T,asset));"
        "CREATE TABLE ens(comp TEXT,T INT,asset TEXT,uid INT,hotkey TEXT,counts BLOB,"
        "src TEXT,PRIMARY KEY(comp,T,asset,uid,hotkey));"
    )
    comp = data.POT_COMP[pot]
    grid = [(t, asset) for t in range(0, bx.BLOCK_S, data.STRIDE_S[comp])
            for asset in data.POT_ASSETS[pot]]
    a, apart, together = histograms(len(grid))
    before, after = (together, apart) if initially_grouped else (apart, together)
    for day, start in enumerate(STARTS, 1):
        for i, (offset, asset) in enumerate(grid):
            row = (comp, start + offset, asset)
            db.execute("INSERT INTO rmeta VALUES (?, ?, ?)", row)
            for key, counts in ((A, a), (B, before)):
                if day in DAYS[key]:
                    db.execute("INSERT INTO ens VALUES (?, ?, ?, ?, ?, ?, 'spool')",
                               row + (key[0], HOTKEY[key], counts[i]))
    db.commit()
    return [(after[i], comp, SHARED + offset, asset, B[0], HOTKEY[B])
            for i, (offset, asset) in enumerate(grid)]


class TestPairCache(unittest.TestCase):
    def snapshot(self, db, pot, regs, credits, now):
        # Raw participation uses the trailing clock, separate from the six
        # matured credit blocks. This fixture has a single pot per database.
        lo = now - bx.WIN_S
        total = db.execute("SELECT COUNT(*) FROM rmeta WHERE T>=? AND T<?",
                           (lo, now)).fetchone()[0]
        self.assertGreater(total, 0)
        counts = {}
        for key in DAYS:
            times = [t for (t,) in db.execute(
                "SELECT T FROM ens WHERE uid=? AND hotkey=?", (key[0], HOTKEY[key]))]
            own = sorted({1 + (t - STARTS[0]) // bx.BLOCK_S for t in times})
            self.assertEqual(tuple(own), DAYS[key])
            counts[key] = sum(lo <= t < now for t in times)
        presence = {key: n / total for key, n in counts.items()}
        lookup = {(key[0], name): key for key, name in HOTKEY.items()}
        out, report = groups.apply_pay_time(
            db, {pot: credits}, regs, now, lookup, data.POT_COMP, data.POT_ASSETS,
            matured_window=True)
        self.assertFalse(report["errors"], report["errors"])
        clusters = tuple(sorted(tuple(sorted(map(tuple, cluster)))
                                for cluster in report["clusters"][pot]))
        self.assertIn(clusters, (SEPARATE, TOGETHER))
        view = out[pot]
        weights, detail, _ = bx.bx_weights(
            regs, view, now, pot=pot, presence=presence, matured_window=True)
        entries, participation = {}, {}
        for key in DAYS:
            entries[key] = tuple(i for i, t in enumerate(STARTS, 1) if key in view[t])
            self.assertEqual(entries[key], tuple(range(1, 7)) if clusters else DAYS[key])
            info = detail[key]
            self.assertTrue(info["played"])
            self.assertAlmostEqual(info["presence"], presence[key], places=4)
            self.assertAlmostEqual(info["trail"], len(DAYS[key]))
            participation[key] = (counts[key], total, info["played"], info["keepalive"],
                                  round(weights[key], 12))
        return clusters, entries, participation

    def compare(self, pot, initially_grouped):
        now = STARTS[-1] + bx.BLOCK_S + bx.PAY_LAG_S[pot]
        regs = {k: bx.Registration(k, k[0], now - 30 * 86400, 0.0, [HOTKEY[k]])
                for k in DAYS}
        credits = {t: {k: 1.0 for k in DAYS if i in DAYS[k]}
                   for i, t in enumerate(STARTS, 1)}
        original = deepcopy(credits)
        self.assertEqual(bx.pay_window_start(credits, now, pot, True), STARTS[0])
        with closing(sqlite3.connect(":memory:")) as db, patch.object(groups, "_PAIR_CACHE", {}):
            updates = populate(db, pot, initially_grouped)

            def read():
                result = self.snapshot(db, pot, regs, credits, now)
                self.assertEqual(credits, original)
                return result

            before = read()
            self.assertEqual(before[0], TOGETHER if initially_grouped else SEPARATE)
            self.assertEqual(read(), before)  # unchanged input control

            # Change only the count blobs for B in half-day 3. No cache reset here.
            changed = db.executemany(
                "UPDATE ens SET counts=? WHERE comp=? AND T=? AND asset=? "
                "AND uid=? AND hotkey=?", updates)
            self.assertEqual(changed.rowcount, len(updates))
            db.commit()
            db.execute("PRAGMA query_only=ON")
            warm = read()
            groups._PAIR_CACHE.clear()
            cold = read()
            self.assertEqual(cold[0], SEPARATE if initially_grouped else TOGETHER)
            self.assertEqual(read(), cold)
            self.assertEqual(before[2], warm[2])
            self.assertEqual(before[2], cold[2])
            self.assertEqual(warm[:2], cold[:2],
                             f"{pot}: corrected groups and credit entries differ (warm vs cold)")

    def test_1h_join(self):
        self.compare("1h", False)

    def test_1h_split(self):
        self.compare("1h", True)

    def test_crypto_join(self):
        self.compare("24h_crypto", False)

    def test_crypto_split(self):
        self.compare("24h_crypto", True)

    def test_eq_join(self):
        self.compare("24h_eq", False)

    def test_eq_split(self):
        self.compare("24h_eq", True)


if __name__ == "__main__":
    unittest.main()
