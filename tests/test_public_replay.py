"""Unit tests for the public replay helper (no network, no live services)."""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'tools')); import public_replay as R

def test_compare_credits_exact():
    pub = {(1, 10): 0.5, (2, 20): -0.1}
    got = {(1, 10): 0.5, (2, 20): -0.1}
    res = R.compare_credits(got, pub)
    assert res["n_paired"] == 2 and res["share_1e_9"] == 1.0 and res["max_abs"] == 0.0

def test_compare_credits_uid_fallback():
    pub = {(7, 100): 1.25}
    got = {(7, "unmapped"): 1.25}
    res = R.compare_credits(got, pub)
    assert res["n_paired"] == 1 and res["max_abs"] == 0.0

def test_window_for_lookback():
    b0, t0, t1, p0, p1, comp = R.window_for("2026-12-02T00:00:00Z", 10, "1h")
    assert comp == "1h" and t1 - b0 == 12 * 3600 and b0 - t0 == 10 * 86400


def test_set_aside_unregistered():
    import json, sqlite3
    con = sqlite3.connect(":memory:")
    con.execute("CREATE TABLE regs(uid INTEGER, hotkeys TEXT)")
    con.execute("CREATE TABLE ens(uid INTEGER, hotkey TEXT, v INTEGER)")
    con.execute("INSERT INTO regs VALUES(1, ?)", (json.dumps(["hkA"]),))
    con.executemany("INSERT INTO ens VALUES(?,?,?)", [(1, "hkA", 1), (1, "hkB", 2), (2, "hkC", 3)])
    assert R.set_aside_unregistered(con) == 2
    assert con.execute("SELECT hotkey FROM ens").fetchall() == [("hkA",)]
    assert con.execute("SELECT COUNT(*) FROM ens_unregistered").fetchone()[0] == 2
    assert R.set_aside_unregistered(con) == 0


def test_px1m_units_seconds_or_minutes(tmp_path):
    """Published px1m.parquet minute_ts is Unix seconds; bx.sqlite px1m.minute is Unix minutes."""
    import sqlite3
    import pyarrow as pa
    import pyarrow.parquet as pq

    minute = 29_945_859                      # 2026-12-08T17:39Z in Unix minutes
    assert R.px1m_to_minute(minute * 60) == minute   # published file: seconds
    assert R.px1m_to_minute(minute) == minute        # older minute-based file

    con = sqlite3.connect(":memory:")
    con.execute("CREATE TABLE px(asset TEXT, minute INTEGER, price REAL, PRIMARY KEY(asset, minute))")
    con.execute("CREATE TABLE px1m(asset TEXT, minute INTEGER, price REAL, PRIMARY KEY(asset, minute))")
    d = tmp_path / "bx_pot_credit"; d.mkdir()
    pq.write_table(pa.table({"asset": ["XAU", "HYPE"], "minute_ts": [minute * 60, (minute + 1) * 60],
                             "close": [2600.0, 30.0]}), d / "px1m.parquet")
    R.load_prices_into_db(con, tmp_path)
    assert con.execute("SELECT asset, minute FROM px1m ORDER BY asset").fetchall() == [("HYPE", minute + 1), ("XAU", minute)]
