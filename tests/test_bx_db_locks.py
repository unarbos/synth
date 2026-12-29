
import json, sqlite3, types
import pytest
from sn50 import bx_shadow as S


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(S, "BX_DIR", tmp_path / "bx")
    src = tmp_path / "scores.sqlite"
    c = sqlite3.connect(src)
    c.execute("CREATE TABLE prices(competition TEXT, asset TEXT, grid_ts INTEGER, price REAL)")
    c.executemany("INSERT INTO prices VALUES(?,?,?,?)", [
        ("1h", "BTC", 6000, 100.0),
        ("24h", "ETH", 6060, 20.0),
    ])
    c.commit(); c.close()
    monkeypatch.setattr(S, "SCORES_DB", str(src))
    monkeypatch.setattr(S, "time", types.SimpleNamespace(**{k: getattr(__import__("time"), k) for k in dir(__import__("time")) if not k.startswith("__")}))
    S.time.sleep = lambda _: None
    con = S.db()
    yield con, tmp_path
    try:
        con.close()
    except sqlite3.Error:
        pass


def committed(con):
    c = sqlite3.connect(S.BX_DIR / "bx.sqlite")
    try:
        return c.execute("SELECT asset, minute, price FROM px ORDER BY asset").fetchall(), S.meta(c, "px_rowid")
    finally:
        c.close()


def test_writer_timeout_and_reopen_preserve_journal_mode(env):
    con, _ = env
    assert con.execute("PRAGMA busy_timeout").fetchone()[0] == 60000
    assert con.execute("PRAGMA journal_mode").fetchone()[0] == "delete"
    assert con.execute("PRAGMA journal_mode=WAL").fetchone()[0] == "wal"
    again = S.db()
    try:
        assert again.execute("PRAGMA busy_timeout").fetchone()[0] == 60000
        assert again.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    finally:
        again.close()


def test_sync_prices_retries_real_read_lock_and_is_idempotent(env, monkeypatch):
    con, _ = env
    con.execute("PRAGMA busy_timeout=1")
    reader = sqlite3.connect(S.BX_DIR / "bx.sqlite", isolation_level=None)
    reader.execute("BEGIN")
    reader.execute("SELECT * FROM px").fetchall()
    observed = []

    def release(_):
        observed.append(con.in_transaction)
        reader.execute("COMMIT")

    monkeypatch.setattr(S.time, "sleep", release)
    try:
        assert S.sync_prices(con) == 2
        assert observed == [False]
        expected = ([("BTC", 100, 100.0), ("ETH", 101, 20.0)], "2")
        assert committed(con) == expected
        assert S.sync_prices(con) == 0
        assert committed(con) == expected
    finally:
        reader.close()


def test_sync_prices_exhausted_lock_leaves_cursor_and_prices_unchanged(env):
    con, _ = env
    con.execute("PRAGMA busy_timeout=1")
    S.meta(con, "px_rowid", 0); con.commit()
    reader = sqlite3.connect(S.BX_DIR / "bx.sqlite", isolation_level=None)
    reader.execute("BEGIN"); reader.execute("SELECT * FROM px").fetchall()
    try:
        with pytest.raises(sqlite3.OperationalError, match="locked"):
            S.sync_prices(con)
        assert not con.in_transaction
        assert committed(con) == ([], "0")
    finally:
        reader.rollback(); reader.close()
    assert S.sync_prices(con) == 2
    assert committed(con)[1] == "2"


def test_sync_prices_rolls_back_writer_lock_and_preserves_existing_price(env):
    con, _ = env
    con.execute("INSERT INTO px VALUES('BTC',100,99.0)"); con.commit()
    con.execute("PRAGMA busy_timeout=1")
    other = sqlite3.connect(S.BX_DIR / "bx.sqlite", isolation_level=None)
    other.execute("BEGIN IMMEDIATE")
    try:
        with pytest.raises(sqlite3.OperationalError, match="locked"):
            S.sync_prices(con)
        assert not con.in_transaction
    finally:
        other.rollback(); other.close()
    S.sync_prices(con)
    assert committed(con) == ([("BTC", 100, 99.0), ("ETH", 101, 20.0)], "2")


def test_sync_prices_does_not_retry_non_lock_error(env, monkeypatch):
    con, _ = env
    calls = []
    original = S.meta

    def broken(c, k, v=None):
        if v is not None:
            calls.append(k)
            raise sqlite3.OperationalError("no such table: broken")
        return original(c, k, v)

    monkeypatch.setattr(S, "meta", broken)
    with pytest.raises(sqlite3.OperationalError, match="no such table"):
        S.sync_prices(con)
    assert calls == ["px_rowid"]
    assert not con.in_transaction
    assert committed(con) == ([], None)


class StopLoop(BaseException):
    pass


def prepare_main(con, monkeypatch):
    S.meta(con, "schema", "density2")
    S.meta(con, "schema_rt", "redteam1")
    S.meta(con, "started_utc", "started")
    con.commit()
    clock = [100000.0]
    monkeypatch.setattr(S.time, "time", lambda: clock[0])

    monkeypatch.setattr(S, "db", lambda: con)
    monkeypatch.setattr(S, "FeedCollector", lambda _: types.SimpleNamespace(poll=lambda: None, write=lambda _: None))
    monkeypatch.setattr(S, "sync_hl_1m", lambda *a: 0)
    if hasattr(S, "sync_binance_1m"):
        monkeypatch.setattr(S, "sync_binance_1m", lambda *a: 0)
    monkeypatch.setattr(S, "extract_spool", lambda *a: 0)
    monkeypatch.setattr(S, "sync_rounds", lambda *a: 0)
    monkeypatch.setattr(S, "chain_reads", lambda: ({}, 0.8))
    monkeypatch.setattr(S, "sync_regs", lambda *a: None)

    class Seeds:
        def __init__(self, con): pass
        def close(self): pass
    monkeypatch.setattr(S, "ChainSeedSource", Seeds)


def add_reg(con, uid):
    con.execute("INSERT OR REPLACE INTO regs(key,uid,born,d0,hotkeys,coldkey,reg_block,ramp_start) VALUES(?,?,?,?,?,?,?,?)",
                (json.dumps([uid, 1]), uid, 1.0, "0", json.dumps([f"h{uid}"]), "ck", 1, None))


def test_main_rolls_back_failed_epoch_commit_reloads_ledger_and_retries(env, monkeypatch):
    con, _ = env
    prepare_main(con, monkeypatch)
    con.execute("PRAGMA busy_timeout=1")
    calls, sleeps = [], []

    clock = [S.time.time()]
    monkeypatch.setattr(S.time, "time", lambda: clock[0])

    def epoch(c, led, now, T_reg, seeds=None):
        calls.append(len(led.t.regs))
        c.execute("INSERT OR REPLACE INTO epochs VALUES(?,?,?,?,?,?,?)",
                  ("epoch", "launch", 1, "{}", "{}", 1.0, 0.8))
        n = int(S.meta(c, "count") or 0)
        S.meta(c, "count", n + 1)
        if len(calls) == 1:
            add_reg(c, 7)
            led.__init__(c)
            reader = sqlite3.connect(S.BX_DIR / "bx.sqlite", isolation_level=None)
            try:
                reader.execute("BEGIN"); reader.execute("SELECT * FROM meta").fetchall()
                c.commit()
            finally:
                reader.rollback(); reader.close()
        c.commit()
        return {"weights_by_uid": {}, "mode": "launch", "blocks": {}}

    monkeypatch.setattr(S, "epoch", epoch)

    def sleep(seconds):
        sleeps.append(seconds)
        if len(sleeps) == 1:
            assert not con.in_transaction
            assert con.execute("SELECT count(*) FROM epochs").fetchone()[0] == 0
            assert S.meta(con, "count") is None
        clock[0] += 30
        if len(sleeps) >= 3:
            raise StopLoop

    monkeypatch.setattr(S.time, "sleep", sleep)
    with pytest.raises(StopLoop):
        S.main()
    assert calls == [0, 0]
    assert con.execute("SELECT count(*) FROM epochs").fetchone()[0] == 1
    assert S.meta(con, "count") == "1"


@pytest.mark.parametrize("handler", ["hl", "extract"])
def test_main_cleans_up_locks_and_repeats_sync(env, monkeypatch, handler):
    con, _ = env
    prepare_main(con, monkeypatch)
    clock = [100000.0]
    monkeypatch.setattr(S.time, "time", lambda: clock[0])
    seen = []

    def fail(c, *args):
        seen.append(1)
        S.meta(c, "partial", "yes")
        raise sqlite3.OperationalError("database is locked")

    if handler == "hl":
        monkeypatch.setattr(S, "sync_hl_1m", fail)
    else:
        monkeypatch.setattr(S, "extract_spool", fail)
    epochs = []
    monkeypatch.setattr(S, "epoch", lambda *a, **k: epochs.append(1))
    loops = []

    def sleep(_):
        loops.append((con.in_transaction, S.meta(con, "partial")))
        clock[0] += 30
        if len(loops) == 2:
            raise StopLoop

    monkeypatch.setattr(S.time, "sleep", sleep)
    with pytest.raises(StopLoop):
        S.main()
    assert loops == [(False, None), (False, None)]
    assert len(seen) == 2
    assert epochs == []


def test_extract_spool_propagates_lock_instead_of_marking_round_complete(env, monkeypatch):
    pytest.importorskip("zstandard")
    try:
        import orjson
    except ImportError:
        # The test data uses only plain JSON, so a standard-library stand-in is sufficient locally.
        import sys
        orjson = types.SimpleNamespace(dumps=lambda v: json.dumps(v).encode(), loads=json.loads)
        monkeypatch.setitem(sys.modules, "orjson", orjson)
    con, tmp = env
    root = tmp / "spool"
    now = 200000
    T = now - 120
    d = root / "1h" / str(T) / "BTC"
    d.mkdir(parents=True)
    import zstandard
    (d / "_counted.json").write_bytes(orjson.dumps({"hotkey": "s1"}))
    (d / "s1.body.zst").write_bytes(zstandard.ZstdCompressor().compress(
        orjson.dumps({"simulation_output": [0, 0, [1]]})))
    (d / "s1.meta.json").write_bytes(orjson.dumps({"format_validation": "CORRECT", "uid": 1}))
    monkeypatch.setattr(S, "SPOOL", root)
    monkeypatch.setattr(S.time, "time", lambda: now)
    monkeypatch.setattr(S, "_keep", lambda *a: True)
    if hasattr(S, "_late_limit"):
        monkeypatch.setattr(S, "_late_limit", lambda *a: 1000)
        monkeypatch.setattr(S, "_sigma_detail", lambda *a: (1.0, 0, 0, True))
    else:
        monkeypatch.setattr(S, "_sigma", lambda *a: 1.0)
    monkeypatch.setattr(S.D, "counts_from_paths", lambda *a: __import__("numpy").array([1]))

    class Wrap:
        def __getattr__(self, name): return getattr(con, name)
        def execute(self, sql, *args):
            if sql.startswith("INSERT OR REPLACE INTO ens"):
                raise sqlite3.OperationalError("database is locked")
            return con.execute(sql, *args)

    with pytest.raises(sqlite3.OperationalError, match="locked"):
        S.extract_spool(Wrap(), "1h")
    con.rollback()
    assert con.execute("SELECT count(*) FROM rmeta").fetchone()[0] == 0
    assert S.extract_spool(con, "1h") == 1
    assert S.extract_spool(con, "1h") == 0
    assert con.execute("SELECT count(*) FROM ens").fetchone()[0] == 1
    assert con.execute("SELECT status FROM rmeta").fetchone()[0] == "ok:1"


@pytest.mark.parametrize("retry_fails", [False, True])
def test_shadow_lock_retries_only_shadow_and_rolls_back(env, monkeypatch, retry_fails):
    # Exercise the actual epoch with a minimal synthetic payout path.
    con, _ = env
    now = S.LEDGER_START + 10 * 86400
    for k, v in (("launch_init", "{}"), ("launch_ramp_v2", "{}"), ("d0_reprice_v24", "{}")):
        S.meta(con, k, v)
    con.commit()
    monkeypatch.setattr(S, "score_blocks", lambda *a, **k: {p: {} for p in S.bx.POTS})
    monkeypatch.setattr(S.bx_straddle, "apply_pay_time",
                        lambda con, credits, *a, **k: (credits, {"rule": S.bx_straddle.RULE_VERSION, "clusters": {}, "shares": {}, "errors": {}}))
    monkeypatch.setattr(S, "answer_presence", lambda *a: {})
    calls = []

    def shadow(c, *a):
        calls.append(1)
        if len(calls) == 1 or retry_fails:
            S.meta(c, "shadow_partial", "yes")
            raise sqlite3.OperationalError("database is locked")
        return {"wide_seconds": 1}

    monkeypatch.setattr(S, "shadow_outputs", shadow)
    out = S.epoch(con, S.Ledger(con), now, 0.8, seeds=None, shadow=True)
    assert len(calls) == 2
    assert not con.in_transaction
    assert S.meta(con, "shadow_partial") is None
    assert con.execute("SELECT count(*) FROM epochs").fetchone()[0] == 1
    assert json.loads((S.BX_DIR / "latest.json").read_text())["at_utc"] == out["at_utc"]
    assert ("shadow" in out) is (not retry_fails)


def test_locked_schema_migration_is_not_ignored(env, monkeypatch):
    con, _ = env
    real_connect = sqlite3.connect

    class Wrapped:
        def __init__(self, c): self.c = c
        def __getattr__(self, k): return getattr(self.c, k)
        def execute(self, sql, *args):
            if sql.startswith("ALTER TABLE"):
                raise sqlite3.OperationalError("database is locked")
            return self.c.execute(sql, *args)

    monkeypatch.setattr(S.sqlite3, "connect", lambda *a, **k: Wrapped(real_connect(*a, **k)))
    with pytest.raises(sqlite3.OperationalError, match="locked"):
        S.db()


@pytest.mark.skipif(not hasattr(S, "sync_binance_1m"), reason="Binance sync is live-only")
def test_binance_lock_rolls_back_and_retry_is_idempotent(env, monkeypatch):
    import io, urllib.request
    con, _ = env
    monkeypatch.setattr(S, "BINANCE_SYMBOL", {"BTC": "BTCUSDT", "ETH": "ETHUSDT"})
    now = 12000
    data = json.dumps([[6000000, "1", "1", "1", "100", "1", 6059999]]).encode()

    def fetch(*args, **kwargs):
        return io.BytesIO(data)

    monkeypatch.setattr(urllib.request, "urlopen", fetch)
    class Wrap:
        def __getattr__(self, name): return getattr(con, name)
        def __enter__(self): return con.__enter__()
        def __exit__(self, *args): return con.__exit__(*args)
        def executemany(self, sql, rows):
            if rows and rows[0][0] == "ETH":
                con.execute("INSERT OR IGNORE INTO px VALUES(?,?,?)", rows[0])
                raise sqlite3.OperationalError("database is locked")
            return con.executemany(sql, rows)

    with pytest.raises(sqlite3.OperationalError, match="locked"):
        S.sync_binance_1m(Wrap(), now=now)
    assert not con.in_transaction
    assert committed(con)[0] == [("BTC", 100, 100.0)]
    S.sync_binance_1m(con, now=now)
    S.sync_binance_1m(con, now=now)
    assert committed(con)[0] == [("BTC", 100, 100.0), ("ETH", 100, 100.0)]


def test_main_retries_locked_ledger_reload(env, monkeypatch):
    con, _ = env
    prepare_main(con, monkeypatch)
    original = S.Ledger
    calls = []

    def ledger(c):
        calls.append(1)
        if len(calls) == 2:
            raise sqlite3.OperationalError("database is locked")
        return original(c)

    monkeypatch.setattr(S, "Ledger", ledger)
    epochs = []

    def epoch(c, *args, **kwargs):
        epochs.append(1)
        if len(epochs) == 1:
            c.execute("INSERT OR REPLACE INTO meta(k,v) VALUES('x','y')")
            raise sqlite3.OperationalError("database is locked")
        raise StopLoop

    monkeypatch.setattr(S, "epoch", epoch)
    with pytest.raises(StopLoop):
        S.main()
    assert len(calls) == 3
    assert len(epochs) == 2
    assert S.meta(con, "x") is None
