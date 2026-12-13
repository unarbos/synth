"""Weight computation once per tempo, DRY RUN ONLY.

Computes the vector the weight-setter would emit (latest combined rewards, no owner
burn, L1-normalised, Synth's process_weights_for_netuid -> uint16) and logs it.
This module never imports or loads a wallet and never calls set_weights.
"""
import time
from datetime import datetime, timezone

import bittensor as bt
import numpy as np
import orjson
from bittensor.utils.weight_utils import convert_weights_and_uids_for_emit, process_weights_for_netuid

from sn50 import config as C
from sn50.db import connect

assert C.DRY_RUN, "this test deployment is dry-run only"


def epoch_info(block: int, tempo: int = C.TEMPO, netuid: int = C.NETUID):
    # bittensor: blocks_until_next_epoch = tempo - (block + netuid + 1) % (tempo + 1)
    pos = (block + netuid + 1) % (tempo + 1)
    return (block + netuid + 1) // (tempo + 1), pos


def compute(st, block, epoch, pos):
    rewards = C.load_json(C.STATE / "rewards_latest.json", {})
    mg = st.metagraph(netuid=C.NETUID, lite=True)
    n = int(mg.n)
    scores = np.zeros(n, dtype=np.float32)
    logical = {}
    for r in rewards.get("combined", []):
        logical[str(r["uid"])] = r["weight"]
        if r["uid"] is not None and 0 <= r["uid"] < n and r.get("hotkey") == mg.hotkeys[r["uid"]]:
            scores[r["uid"]] = r["weight"]
    norm = np.linalg.norm(scores, ord=1)
    raw = scores / norm if norm > 0 else scores
    puids, pw = process_weights_for_netuid(uids=mg.uids, weights=raw, netuid=C.NETUID, subtensor=st, metagraph=mg)
    uu, uw = convert_weights_and_uids_for_emit(uids=puids, weights=pw)
    note = (f"DRY RUN (no set_weights). rewards_at={rewards.get('at')}; logical vector covers "
            f"{len(logical)} scored identities incl. TEST hotkeys; chain vector covers real UIDs only")
    now = datetime.now(timezone.utc).isoformat()
    con = connect()
    con.execute("INSERT INTO weights VALUES(?,?,?,?,?,?,?,?,?)", (now, block, epoch, 1, n,
                orjson.dumps(logical).decode(), orjson.dumps(list(map(int, uu))).decode(),
                orjson.dumps(list(map(int, uw))).decode(), note))
    con.commit()
    out = {"at": now, "block": block, "epoch": epoch, "epoch_pos": pos, "dry_run": True,
           "owner_burn": 0.0, "logical_weights": logical, "uint_uids": list(map(int, uu)),
           "uint_weights": list(map(int, uw)), "note": note}
    C.atomic_write(C.STATE / "weights_latest.json", orjson.dumps(out))
    print(f"{now} DRY-RUN weights epoch={epoch} block={block} pos={pos} nonzero={int((np.array(uw) > 0).sum())}", flush=True)


def main():
    st, last_epoch = None, None
    force = True  # compute once at start so the pipeline is visible
    while True:
        try:
            head = C.load_json(C.CHAIN_HEAD_FILE, {})
            block = head.get("block")
            if block:
                epoch, pos = epoch_info(int(block))
                if force or (pos >= C.WEIGHT_BLOCK_OFFSET and epoch != last_epoch):
                    st = st or bt.Subtensor(network=C.FINNEY)
                    compute(st, int(block), epoch, pos)
                    last_epoch = epoch if not force else (epoch if pos >= C.WEIGHT_BLOCK_OFFSET else None)
                    force = False
        except Exception as e:
            print(f"weights dry-run error: {type(e).__name__}: {e}", flush=True)
            st = None
        time.sleep(30)


if __name__ == "__main__":
    main()
