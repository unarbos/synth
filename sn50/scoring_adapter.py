"""Thin adapters around Synth's unchanged reference scoring code (commit 8e91962).

Only documented deviation (spec §4.1): Synth's ramp backfill and p95/lowest lookup are
partitioned by scored_time alone, which only works when one asset matures at a time.
We partition by prompt (competition, asset, scored_time) by giving each prompt a
unique scored_time key (scored_time + asset index nanoseconds) before calling
Synth's prepare_df_for_moving_average. On single-asset data this is an identity map,
so results match Synth exactly (tests/test_partition.py).
"""
import numpy as np
import pandas as pd

from synth.validator.moving_average import (
    combine_moving_averages, compute_smoothed_score, prepare_df_for_moving_average)

from sn50 import config as C


def prompt_key_time(scored_time_s: pd.Series, asset: pd.Series) -> pd.Series:
    idx = asset.map({a: i for i, a in enumerate(C.ASSETS_24H)}).fillna(0).astype("int64")
    return pd.to_datetime(scored_time_s, unit="s", utc=True).dt.tz_localize(None) + pd.to_timedelta(idx, unit="ns")


class UidResolver:
    """Stands in for MinerDataHandler.populate_miner_uid_in_miner_data."""

    def __init__(self, miner_id_to_uid: dict[int, int | None]):
        self.m = miner_id_to_uid

    def populate_miner_uid_in_miner_data(self, miner_data):
        return [{**d, "miner_uid": self.m.get(int(d["miner_id"]))} for d in miner_data]


def competition_rewards(df: pd.DataFrame, now, comp, resolver):
    """df columns: miner_id, prompt_score_v3, scored_time (unix s), asset, percentile95, lowest_score."""
    if df.empty:
        return None
    df = df.copy()
    df["scored_time"] = prompt_key_time(df["scored_time"], df["asset"])
    prepared = prepare_df_for_moving_average(df)
    return compute_smoothed_score(resolver, prepared, pd.Timestamp(now).tz_localize(None), comp)


__all__ = ["competition_rewards", "combine_moving_averages", "UidResolver", "np"]
