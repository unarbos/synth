"""Requester-pays checks and leaderboard reads. All requests are mocked."""
import datetime as dt
import importlib.util
import io
import json
import pathlib
import time

import pytest
from botocore.exceptions import ClientError

from sn50 import bx_binned_export as X, config as C

APP = pathlib.Path(__file__).resolve().parents[1]
ROW = dict(uid=1, hotkey="hk1", final_weight=0.5, credit_trailing=2.0, debt=0.0, ramp=1.0,
           at_utc="2027-01-01T00:00:00Z", chain_block=10)


@pytest.fixture
def audit():
    spec = importlib.util.spec_from_file_location("public_audit_requester_test", APP / "tools" / "public_audit.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def bucket(monkeypatch):
    monkeypatch.setattr(C, "BUCKET", "test-bucket")
    monkeypatch.setattr(C, "BUCKET_REGION", "us-east-2")
    monkeypatch.setattr(C, "BUCKET_PREFIX", "v1/")
    monkeypatch.delenv("SN50_BUCKET_URL", raising=False)
    return "https://test-bucket.s3.us-east-2.amazonaws.com/v1/"


def no_http(*args, **kwargs):
    raise AssertionError("unexpected anonymous HTTP request")


class FakeS3:
    def __init__(self, data=None, errors=None):
        self.data = data
        self.errors = errors or {}
        self.calls = []
        self.puts = []

    def head_object(self, **kw):
        self.calls.append(kw)
        for asset, err in self.errors.items():
            if f"asset={asset}/" in kw["Key"]:
                raise ClientError({"Error": {"Code": str(err)}, "ResponseMetadata": {"HTTPStatusCode": err}}, "HeadObject")
        return {}

    def get_object(self, **kw):
        self.calls.append(kw)
        return {"Body": io.BytesIO(self.data)}

    def put_object(self, **kw):
        self.puts.append(kw)


def install(monkeypatch, fake):
    import boto3
    monkeypatch.setattr(boto3, "client", lambda *a, **kw: fake)


def test_signed_head_respects_publication_delay(bucket, monkeypatch):
    fake = FakeS3(errors={"MISSING": 404, "DENIED": 403})
    install(monkeypatch, fake)
    monkeypatch.setattr(X.urllib.request, "urlopen", no_http)
    past = dt.datetime(2026, 12, 1, tzinfo=dt.timezone.utc)
    future = dt.datetime.now(dt.timezone.utc).replace(minute=0, second=0, microsecond=0)
    ok, missing, embargo = ("1h", past, "BTC"), ("1h", past, "MISSING"), ("1h", future, "BTC")
    check = X.make_public_checker(bucket, workers=2)
    assert check([ok, missing, embargo]) == {ok: True, missing: False, embargo: False}
    assert len(fake.calls) == 2
    assert all(c["Bucket"] == "test-bucket" and c["RequestPayer"] == "requester" for c in fake.calls)
    assert {c["Key"] for c in fake.calls} == {
        "v1/" + X.submissions_key(*ok), "v1/" + X.submissions_key(*missing)}
    with pytest.raises(ClientError):
        check([("1h", past, "DENIED")])


def test_other_base_urls_keep_http_head(bucket, monkeypatch):
    import boto3

    def unexpected(*a, **kw):
        raise AssertionError("unexpected S3 client")

    monkeypatch.setattr(boto3, "client", unexpected)
    calls = []

    class Response:
        status = 200
        def __enter__(self): return self
        def __exit__(self, *args): return False

    def urlopen(req, timeout):
        calls.append((req.full_url, req.get_method()))
        return Response()

    monkeypatch.setattr(X.urllib.request, "urlopen", urlopen)
    item = ("1h", dt.datetime(2026, 12, 1, tzinfo=dt.timezone.utc), "BTC")
    assert X.make_public_checker("https://mirror.example/v1/", workers=1)([item]) == {item: True}
    assert calls == [("https://mirror.example/v1/" + X.submissions_key(*item), "HEAD")]


def write_credit(www, age=0):
    p = www / "latest" / "bx_pot_credit.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    generated = dt.datetime.fromtimestamp(time.time() - age, dt.timezone.utc).isoformat().replace("+00:00", "Z")
    p.write_text(json.dumps({"generated_utc": generated, "rows": [ROW]}))
    return p


@pytest.fixture
def board(audit, bucket, monkeypatch, tmp_path):
    monkeypatch.setattr(C, "WWW", tmp_path)
    monkeypatch.setattr(audit.urllib.request, "urlopen", no_http)
    monkeypatch.setattr(audit, "load_last_good", lambda: None)
    fake = FakeS3(audit.parquet_bytes([dict(ROW, hotkey="fallback")]))
    install(monkeypatch, fake)
    return tmp_path, fake


def read_board(www):
    doc = json.loads((www / "latest" / "bx_leaderboard.json").read_text())
    return next(r for r in doc["rows"] if r["uid"] == 1)


def test_leaderboard_prefers_fresh_local_credit(audit, board):
    www, fake = board
    write_credit(www)
    assert audit.cmd_bx_leaderboard(upload=False) == 1
    assert read_board(www)["hotkey"] == "hk1"
    assert fake.calls == [] and fake.puts == []


def test_leaderboard_uses_local_parquet_if_credit_stale(audit, board):
    www, fake = board
    write_credit(www, age=7200)
    (www / "data").mkdir()
    (www / "data" / "current.parquet").write_bytes(audit.parquet_bytes([ROW]))
    audit.cmd_bx_leaderboard(upload=False)
    assert read_board(www)["hotkey"] == "hk1"
    assert fake.calls == []


@pytest.mark.parametrize("upload", [False, True])
def test_leaderboard_falls_back_to_signed_requester_pays(audit, board, upload):
    www, fake = board
    write_credit(www, age=7200)
    audit.cmd_bx_leaderboard(upload=upload)
    assert read_board(www)["hotkey"] == "fallback"
    assert fake.calls == [dict(Bucket="test-bucket", Key="v1/bx_pot_credit/current.parquet", RequestPayer="requester")]
    assert len(fake.puts) == (1 if upload else 0)
