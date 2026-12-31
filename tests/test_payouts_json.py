import copy, importlib.util, pathlib

APP = pathlib.Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("payouts_json", APP / "site/generators/payouts_json.py")
P = importlib.util.module_from_spec(spec)
spec.loader.exec_module(P)

HALT = {"p": 9833817, "b": 9834177, "tp": 1798610256, "t": 1798628160}
BURN = {"p": 9835977, "b": 9836337, "tp": 1798649760, "t": 1798654080}


def rec(base, **kw):
    r = dict(base, e_all=360 * P.RAO, e_miner=180 * P.RAO, m={"2": 180 * P.RAO}, hk={"2": "miner"})
    r.update(kw)
    return r


def test_normal_windows_keep_existing_limits():
    tp = 1798610256
    base = {"p": 1000, "b": 1360, "tp": tp}
    for w, ok in [(2159, False), (2160, True), (4320, True), (13560, True), (13561, False), (0, False), (-12, False)]:
        assert P.window_ok(dict(base, t=tp + w)) is ok


def test_recorded_stall_accepts_only_exact_epoch():
    assert P.window_ok(rec(HALT))
    for k in ("p", "b", "tp", "t"):
        for delta in (-1, 1):
            r = rec(HALT)
            r[k] += delta
            assert not P.window_ok(r), (k, delta)
    shifted = {k: v + (360 if k in ("p", "b") else 86400) for k, v in HALT.items()}
    assert not P.window_ok(rec(shifted))


def test_bad_or_missing_windows_still_rejected():
    assert not P.window_ok({})
    for k in ("p", "b", "tp", "t"):
        r = rec(HALT)
        del r[k]
        assert not P.window_ok(r)
    for tp in (0, None, 1798628160, 1798629000):
        assert not P.window_ok(rec(HALT, tp=tp))
    assert not P.window_ok(rec(HALT, p=HALT["b"]))
    assert not P.window_ok(rec(HALT, b=0))


def test_burn_is_reported_separately_and_not_paid_to_miners():
    burn = rec(BURN, m={}, hk={}, burn_uid0=180 * P.RAO)
    normal = rec(HALT)
    d0 = P.parse_utc("2026-12-30T00:00:00Z")
    day = P.aggregate([normal, burn], [d0], 2.0)[0]
    assert day["miner_alpha"] == 180
    assert day["miners_paid"] == 1
    assert [row[0] for row in day["top"]] == [2]
    assert day["burned_alpha"] == 180
    assert day["burned_usd"] == 360
    assert day["burned_epochs"][0]["block"] == 9836337
    assert day["burned_epochs"][0]["uid"] == 0
    assert day["chain_stalls"][0]["block"] == 9834177
    assert day["bad_windows"] == 0


def test_burn_is_split_across_days_and_requires_verified_recipient():
    midnight = P.parse_utc("2026-12-31T00:00:00Z")
    burn = rec({"p": 1000, "b": 1360, "tp": midnight - 2160, "t": midnight + 2160},
               m={}, hk={}, burn_uid0=180 * P.RAO)
    days = P.aggregate([burn], [midnight - P.DAY, midnight], 1.0)
    assert [d["burned_alpha"] for d in days] == [90, 90]
    assert [d["miner_alpha"] for d in days] == [0, 0]
    unknown = copy.deepcopy(burn)
    del unknown["burn_uid0"]
    assert P.aggregate([unknown], [midnight], 1.0)[0]["burned_alpha"] == 0


class FakeQuery:
    def __init__(self, value):
        self.value = value


class FakeChain:
    def __init__(self, head):
        self.lite = self
        self.substrate = self
        self.head = head

    def query(self, *args):
        return FakeQuery(self.head)


def test_cached_burn_is_refetched_once(monkeypatch):
    old = rec(BURN, m={}, hk={})
    new = dict(old, burn_uid0=180 * P.RAO)
    calls = []

    def fetch(ch, b, head):
        calls.append(b)
        return dict(new)

    monkeypatch.setattr(P, "fetch_epoch", fetch)
    cache = {str(BURN["b"]): old}
    ch = FakeChain(BURN["b"])
    assert P.epoch_chain(ch, BURN["b"], BURN["tp"], cache) == [new]
    assert P.epoch_chain(ch, BURN["b"], BURN["tp"], cache) == [new]
    assert calls == [BURN["b"]]


def test_daily_publish_guards_remain():
    d0 = P.parse_utc("2026-12-30T00:00:00Z")
    day = P.aggregate([rec(HALT, t=HALT["t"] + 1)], [d0], 1.0)[0]
    why = P.day_ok(day, [])
    assert any("implausible" in w for w in why)
    assert any("only 1 epochs" in w for w in why)
