"""Phase A check: the per-prompt partition adaptation equals Synth's original on
single-asset data, and fixes the multi-asset backfill. Run: python -m pytest -q tests/"""
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from synth.validator import competition_config as CC
from synth.validator.moving_average import compute_smoothed_score, prepare_df_for_moving_average

from sn50.scoring_adapter import UidResolver, competition_rewards


def to_unix(s):
    return ((pd.to_datetime(s) - pd.Timestamp(0)).dt.total_seconds()).astype("int64")


def make(assets, n_times=30, n_miners=6, late_miner=5, seed=0):
    rng = np.random.default_rng(seed)
    t0 = datetime(2026, 11, 20)
    rows = []
    for k in range(n_times):
        st = t0 + timedelta(minutes=k)
        for a in assets:
            raw = rng.gamma(2.0, 1.0, n_miners)
            p95, low = float(np.percentile(raw, 95)), float(raw.min())
            for m in range(n_miners):
                if m == late_miner and k < n_times // 2:
                    continue
                rows.append({"miner_id": m, "prompt_score_v3": float(raw[m] - low), "scored_time": st,
                             "asset": a, "percentile95": p95, "lowest_score": low})
    return pd.DataFrame(rows), t0 + timedelta(minutes=n_times)


def test_single_asset_matches_synth():
    df, now = make(["BTC"])
    res = UidResolver({m: m for m in range(6)})
    ref = compute_smoothed_score(res, prepare_df_for_moving_average(df), now, CC.CRYPTO_1H)
    ours_df = df.copy()
    ours_df["scored_time"] = to_unix(ours_df["scored_time"])
    ours = competition_rewards(ours_df, pd.Timestamp(now), CC.CRYPTO_1H, res)
    a = {r["miner_uid"]: r["reward_weight"] for r in ref}
    b = {r["miner_uid"]: r["reward_weight"] for r in ours}
    assert a.keys() == b.keys()
    for k in a:
        assert a[k] == b[k], (k, a[k], b[k])


def test_multi_asset_backfills_every_prompt():
    df, now = make(["BTC", "ETH", "SOL", "XRP", "HYPE"])
    d = df.copy()
    d["scored_time"] = to_unix(d["scored_time"])
    from sn50.scoring_adapter import prompt_key_time
    d["scored_time"] = prompt_key_time(d["scored_time"], d["asset"])
    out = prepare_df_for_moving_average(d)
    late = out[out.miner_id == 5]
    assert len(late) == 30 * 5  # backfilled for all 5 assets, not one per minute
