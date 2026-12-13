"""Shared configuration for the SN50 push validator.

All times are UTC. Paths default to /srv/sn50 and can be overridden with SN50_ROOT.
"""
import json
import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(os.environ.get("SN50_ROOT", "/srv/sn50"))
SPOOL = ROOT / "spool"
STATE = ROOT / "state"
DB_PATH = ROOT / "db" / "scores.sqlite"
METAGRAPH_DIR = ROOT / "metagraph"
KEYS_DIR = ROOT / "keys"
WWW = Path(os.environ.get("SN50_WWW", "/var/www/sn50"))
REGISTERED_FILE = STATE / "registered.json"      # hotkey -> {uid, coldkey, source}
TEST_ALLOWLIST_FILE = STATE / "test_allowlist.json"  # TEST-MODE OVERRIDE (simulated hotkeys)
CHAIN_HEAD_FILE = STATE / "chain_head.json"
VALIDATOR_SS58_FILE = STATE / "validator_ss58.txt"   # public address only, never a key

NETUID = 50
FINNEY = os.environ.get("SN50_CHAIN", "finney")
FALLBACK_CHAIN = "wss://archive.chain.opentensor.ai:443"

# TEST MODE: accept the simulated hotkeys in TEST_ALLOWLIST_FILE in addition to the
# real SN50 metagraph. Must be false in production.
TEST_MODE = os.environ.get("SN50_TEST_MODE", "1") == "1"
# Include every real registered UID as a prompt row (misses -> p95 fill), as Synth does.
SCORE_REAL_UIDS = os.environ.get("SN50_SCORE_REAL_UIDS", "1") == "1"
# DRY RUN: never set weights. There is no code path that loads a wallet.
DRY_RUN = True

# Publication embargo (red-team BREAK A, 2026-11-25): a forecast for round T enters the BX house model as a
# published-forecast feature at row T + PUB_LAG_S (sn50.bx.PUB_LAG_S must equal this), whose accept window closes at
# T + PUB_LAG_S. Raw submissions are therefore never public before T + PUB_LAG_S. Submissions are published per
# start-time hour h (rounds T in [h, h+1h)), so hour h goes out at h + 1h + PUB_LAG_S + PUB_MARGIN_S (= 25h05m)
# for BOTH competitions: the newest forecast in a partition is >= 24h05m old and already in the house model.
PUB_LAG_S = 24 * 3600
PUB_MARGIN_S = 300
SUB_PUBLISH_DELAY_S = 3600 + PUB_LAG_S + PUB_MARGIN_S
BUCKET = os.environ.get("SN50_BUCKET", "")
BUCKET_REGION = os.environ.get("SN50_BUCKET_REGION", "us-east-2")
BUCKET_PREFIX = "v1/"

ASSETS_1H = ["BTC", "ETH", "SOL", "XRP", "HYPE"]
ASSETS_24H = ["BTC", "ETH", "SOL", "XRP", "HYPE", "XAU", "SP500", "NVDAX",
              "GOOGLX", "TSLAX", "AAPLX", "WTIOIL", "SPCX"]
NUM_SIMULATIONS = 1000


@dataclass(frozen=True)
class Comp:
    name: str            # "1h" | "24h"
    time_increment: int
    time_length: int
    window_before_s: int  # accept window: T - window_before_s <= arrival < T
    max_body_plain: int
    max_body_gzip: int
    max_decoded: int
    gzip_required: bool
    trailing_void_s: int  # voiding lookback


COMPS = {
    "1h": Comp("1h", 60, 3600, 120, 2_000_000, 1_000_000, 1_000_000, False, 3600),
    "24h": Comp("24h", 300, 86400, 240, 0, 2_000_000, 3_500_000, True, 86400),
}

SCORING_GATE_S = 90           # score at T + time_length + 90 s (Synth's gate)
EPISTULA_MAX_SKEW_MS = 10_000
MAX_PER_PROMPT = 1            # one submission per (hotkey, comp, asset, T): the first accepted counts, a second is rejected
MAX_PER_HOTKEY_MIN = 40
PRE_SIG_PER_HOTKEY_IP_MIN = 60
VOID_RATIO = 0.8
TEMPO = 360
WEIGHT_BLOCK_OFFSET = 300


def assets_due_24h(t_minute: int) -> list[str]:
    """24h grid: asset i is due at T where (minutes since epoch) mod 5 == i mod 5."""
    return [a for i, a in enumerate(ASSETS_24H) if t_minute % 5 == i % 5]


def on_grid(comp: str, asset: str, t: int) -> bool:
    if t % 60:
        return False
    if comp == "1h":
        return asset in ASSETS_1H
    if asset not in ASSETS_24H:
        return False
    return (t // 60) % 5 == ASSETS_24H.index(asset) % 5


def load_json(path: Path, default=None):
    try:
        return json.loads(path.read_text())
    except Exception:
        return default


def atomic_write(path: Path, data: bytes):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp{os.getpid()}")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
