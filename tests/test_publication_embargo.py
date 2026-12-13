"""Red-team BREAK A invariant: a forecast is public only once it is >= PUB_LAG_S old AND already in the BX house."""
import os
from datetime import datetime, timedelta, timezone
os.environ.setdefault("SN50_BUCKET", "")
from sn50 import config as C, bx


def test_constants_shared():
    assert C.PUB_LAG_S == bx.PUB_LAG_S == 24 * 3600


def test_every_round_public_only_after_house_inclusion():
    src = open(os.path.join(os.path.dirname(C.__file__), "publisher.py")).read()
    assert "C.SUB_PUBLISH_DELAY_S" in src
    delay = C.SUB_PUBLISH_DELAY_S
    h = datetime(2026, 11, 25, 7, tzinfo=timezone.utc)
    pub = h + timedelta(seconds=delay)                         # hour partition release time
    for m in range(60):                                        # every round T in [h, h+1h)
        T = h + timedelta(minutes=m)
        in_house = T + timedelta(seconds=bx.PUB_LAG_S)         # row T+24h uses round T; its accept window closes then
        assert pub >= in_house and pub - T >= timedelta(hours=24)
    assert delay == 25 * 3600 + 300
