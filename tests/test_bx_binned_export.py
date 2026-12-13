"""Daily binned counts export: schema, exact counts, and the publication rule (nothing before its raw partition is public)."""
import os
import sqlite3
from datetime import date, datetime, timezone

import numpy as np

os.environ.setdefault("SN50_BUCKET", "")
from sn50 import bx_binned_export as X, bx_density as D, config as C

DAY = date(2026, 12, 1)
T0 = int(datetime(2026, 12, 1, 5, 0, tzinfo=timezone.utc).timestamp())


def _db(rows_per_round=3):
    con = sqlite3.connect(":memory:")
    con.execute("CREATE TABLE ens(comp TEXT, asset TEXT, T INTEGER, uid INTEGER, hotkey TEXT, n INTEGER, counts BLOB, src TEXT, "
                "PRIMARY KEY(comp, asset, T, uid))")
    con.execute("CREATE TABLE rmeta(comp TEXT, asset TEXT, T INTEGER, sigma REAL, status TEXT, PRIMARY KEY(comp, asset, T))")
    rng = np.random.default_rng(0)
    for asset, T in (("BTC", T0), ("BTC", T0 + 900), ("ETH", T0 + 3600)):
        con.execute("INSERT INTO rmeta VALUES('1h',?,?,?,?)", (asset, T, 0.004, "ok:3"))
        for u in range(rows_per_round):
            paths = 100 * np.exp(np.cumsum(rng.normal(0, 0.002, (1000, 61)), 1)); paths[:, 0] = 100
            c = D.counts_from_paths(paths, 0.004, "1h")
            con.execute("INSERT INTO ens VALUES('1h',?,?,?,?,?,?,?)", (asset, T, u, f"hk{u}", int(c[0].sum()), c.tobytes(), "spool"))
    return con


def test_columns_and_exact_counts():
    con = _db()
    tab, info = X.day_table(con, "1h", DAY, lambda items: {i: True for i in items})
    df = tab.to_pandas()
    assert list(df.columns[:8]) == list(X.KEY_COLS) and len(df.columns) == 8 + 128
    assert df.columns[8] == "h5_b00" and df.columns[-1] == "h60_b31"
    assert str(df["h5_b00"].dtype) == "uint16" and info["rows"] == 9
    for _, r in df.iterrows():
        raw = con.execute("SELECT counts FROM ens WHERE asset=? AND T=? AND uid=?", (r.asset, r.start_time, r.uid)).fetchone()[0]
        assert np.array_equal(r[X.count_cols("1h")].to_numpy(np.uint16).reshape(4, 32), np.frombuffer(raw, "<u2").reshape(4, 32))
        assert r.n == 1000 and r.sigma == 0.004


def test_round_only_if_partition_public():
    con = _db()
    pub = lambda items: {i: not (i[2] == "ETH") for i in items}      # ETH partition not public
    tab, info = X.day_table(con, "1h", DAY, pub)
    assert set(tab.column("asset").to_pylist()) == {"BTC"}
    assert info["rounds_skipped_not_public"] == 1 and info["rows_skipped_not_public"] == 3
    none, info = X.day_table(con, "1h", DAY, lambda items: {i: False for i in items})
    assert none is None and info["rows"] == 0


def test_day_complete_only_after_last_hour_public():
    last = datetime(2026, 12, 1, 23, tzinfo=timezone.utc)
    ready = X.hour_public_at(last)
    assert ready == datetime(2026, 12, 3, 0, 5, tzinfo=timezone.utc)
    assert not X.day_complete(DAY, ready.replace(minute=4)) and X.day_complete(DAY, ready)


def test_non_spool_and_null_sigma_rows_excluded():
    con = _db()
    con.execute("UPDATE ens SET src='r10' WHERE uid=0")
    con.execute("UPDATE rmeta SET sigma=NULL WHERE asset='ETH'")
    tab, info = X.day_table(con, "1h", DAY, lambda items: {i: True for i in items})
    assert info["rows"] == 4 and set(tab.column("uid").to_pylist()) == {1, 2}
