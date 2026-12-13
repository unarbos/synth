"""Read-only SN50 metagraph sync from the public finney endpoint (every 60 s).

Writes the registered-hotkey map for ingest, a per-minute snapshot for scoring
(prompt rows at deadline T use the latest snapshot taken at or before T), and the
chain head for the weight dry-run. Never loads a wallet; never submits extrinsics.
"""
import random
import time
from datetime import datetime, timezone

import bittensor as bt
import orjson

from sn50 import config as C


def connect(endpoint):
    return bt.Subtensor(network=endpoint)


def main():
    endpoints = [C.FINNEY, C.FALLBACK_CHAIN]
    ep_i, fails, backoff, st = 0, 0, 1.0, None
    while True:
        t0 = time.time()
        try:
            if st is None:
                st = connect(endpoints[ep_i])
            mg = st.metagraph(netuid=C.NETUID, lite=True)
            block = int(mg.block)
            now = datetime.now(timezone.utc)
            hk = {h: {"uid": int(u), "coldkey": c, "source": "mainnet"}
                  for h, u, c in zip(mg.hotkeys, mg.uids.tolist(), mg.coldkeys)}
            snap = {"block": block, "fetched_at": now.isoformat(), "endpoint": endpoints[ep_i],
                    "n": int(mg.n), "hotkeys": hk,
                    "validator_permit": [int(u) for u, p in zip(mg.uids.tolist(), mg.validator_permit.tolist()) if p]}
            C.atomic_write(C.REGISTERED_FILE, orjson.dumps(snap))
            C.atomic_write(C.METAGRAPH_DIR / now.strftime("%Y-%m-%d") / f"{now.strftime('%H%M')}.json", orjson.dumps(snap))
            C.atomic_write(C.CHAIN_HEAD_FILE, orjson.dumps({"block": block, "at": now.isoformat(),
                                                            "endpoint": endpoints[ep_i]}))
            print(f"{now.isoformat()} block={block} n={mg.n} endpoint={endpoints[ep_i]}", flush=True)
            fails, backoff = 0, 1.0
            time.sleep(max(1.0, 60 - (time.time() - t0)))
        except Exception as e:
            fails += 1
            print(f"{datetime.now(timezone.utc).isoformat()} metagraph error #{fails}: {type(e).__name__}: {e}", flush=True)
            st = None
            if fails >= 5:
                ep_i, fails = (ep_i + 1) % len(endpoints), 0
            time.sleep(backoff + random.random())
            backoff = min(backoff * 2, 60)


if __name__ == "__main__":
    main()
