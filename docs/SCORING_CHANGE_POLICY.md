# SN50 Scoring-Change Policy and eq_24h Sigma Pre-Registration

Frozen on 2027-01-01 (v2.36), before any 2027-01-01..2027-01-03 holiday block variant score is computed.

## 1. General Activation Rule (Rule (c))

- Any scoring or sigma-scale variant that passes its pre-registered bar applies only from a block start announced in Discord `#50 synth` before that block's first submission opens.
- Forecasts already submitted keep their original scale. No finalized or already-submitted block is retroactively rescaled or rescored.
- A trial with its own frozen file keeps the switch rule of that file.

## 2. Standing Pre-Registration Bar for Stock/Commodity (`24h_eq`) Sigma Variants

Agreed in `#50 synth` (msg `1588525167645302926`; objections open until 2027-01-04 UTC). Applies to any `24h_eq` sigma variant proposed to replace `F2bmid` or run next to it:

1. **Single named variant & frozen code**: one named variant, with its exact code posted before its first fresh block. Holiday blocks may be used to select/nominate it, but those blocks do not count again toward the pass bar.
2. **Evaluation metric**: full blend scored on the original live grid from raw paths across all matched rows (384 rows per block for `24h_eq`, using `pre10` out-of-sample H0 window `[b0 - 10d, b0 - 3d)`).
3. **Looks & pass threshold**: looks at 28 and 56 fresh blocks. Pass requires the lower 95% bound above 0 (or 97.5% for each variant when two variants run side by side).
4. **Session breakdown & open-hours veto**: `open`, `overnight`, `weekend`, and `holiday` hours are reported separately. A loss in `open` hours fails even if the total is positive.
5. **Activation**: Rule (c) above (announced before the cutover block's first submission).

## 3. Frozen Recipes: `F2`, `F2b`, `F2mid`, `F2bmid`

Scope: `24h_eq` rows with horizon `h >= 180` minutes only (5m and 30m horizons keep live `sigma_6h`). Assets:
- **Equities** (`NVDAX`, `GOOGLX`, `TSLAX`, `AAPLX`, `SPCX`, `SP500`): NYSE regular session 09:30-16:00 US Eastern Time (ET, DST-aware) (13:00 ET on early-close days `2026-11-27`, `2026-12-24`) = `open`; other weekday time and Sunday >= 18:00 ET = `overnight`; Friday >= 16:00 ET through Sunday < 18:00 ET and NYSE full holidays (`2026-11-26`, `2026-12-25`, `2027-01-01`, `2027-01-18`, `2027-02-15`, `2027-03-26`, `2027-05-31`) = `weekend`.
- **Commodities** (`XAU`, `WTIOIL`): CME Globex Sunday 18:00 ET through Friday 17:00 ET excluding daily break 17:00-18:00 ET = `open`; daily break, weekend, and CME full holidays (`2026-12-25`, `2027-01-01`) = `closed`.

All variance series use the robust trailing 1-minute close series (`bx_data.robust_trailing`, gaps > 15 min skipped). For each round `(a, T)` and horizon `h >= 180` min:

- Let `sigma_6h` be the live 6h trailing hourly volatility at `T`, and `sc = sigma_6h * sqrt(h / 60)`.
- Over 15-minute steps `k = 0 .. (h / 15) - 1`, evaluate `c_k = cls_ex(a, T + k*900 + 450)` and sum `window_var = sum_k (var_class[c_k] / 4)`.
- **`F2`**: trailing **7-day** lookback, **2 classes** for every asset (`open` vs pooled non-`open`). Requires >= 120 minutes and positive squared-return sum in each class.
- **`F2b`**: identical to `F2` for commodities (7-day, 2 classes). For equities, trailing **14-day** lookback with **3 classes** (`open`, `overnight`, `weekend`), falling back to the 14-day pooled non-`open` variance whenever `overnight` or `weekend` has < 120 minutes of data in the lookback.
- **Scale ratio**: `r_h(a, T) = max(1.0, sqrt(window_var) / sc)` (or `1.0` if `window_var` is unavailable). The rescaled hourly sigma is `sigma'_h = r_h * sigma_6h`, so standardized returns become `z' = z / r_h`.
- **`F2mid` and `F2bmid`**: when raw paths are unavailable and only stored 32-bin miner counts (binned at live `sigma_6h`) exist, miner counts are re-binned from the stored CDF via piecewise-linear interpolation inside `[-6, +6]` with tail mass beyond `+-6` placed at `mid = 0.5 * (F_far + F_near)` (`F_far` keeps old tail mass beyond every new edge; `F_near` places it just past the old `+-6` edge).
- **Equivalence on raw paths**: when raw miner paths are binned directly at `sigma'_h = r_h * sigma_6h` (no CDF approximation), `F2b` and `F2bmid` use the exact same sigma formula and produce identical bin counts. Under the nomination rule below, they therefore count as one arm on raw paths.

## 4. Handling of Pre-January Paths

- **Jan 1–3 holiday blocks and prospective blocks**: raw `24h_eq` stride-round paths are retained locally before `publisher.py` prunes the spool (retained from `2027-01-01T00:00Z` through `2027-01-05T00:00Z`, covering all six holiday blocks and the Monday reopening). Every eval row on these blocks is binned directly from raw paths.
- **Pre-January rounds** (historical blocks, or pre-January fit/H0 rounds inside a Jan 1–3 block's lookback): whenever raw paths exist (local spool or public S3 `submissions/competition=24h/...` parquet), bin directly from raw paths at `sigma'_h`. Only when raw paths for a pre-January round are permanently missing (e.g., an unarchived hour) does that round fall back to stored 32-bin CDF `mid` re-binning, with per-block raw-path coverage reported explicitly.
- Pre-January blocks are descriptive/historical only and do not count toward nomination or the prospective pass/fail bar.

## 5. Frozen Holiday Nomination & Prospective Rule (`F2` vs `F2b` / `F2bmid`)

Agreed in `#50 synth` (c0prhd msg `1588558647938523177`, reply `1588559457741176873`):

- **Jan 4 read unchanged**: 2027-01-04 remains the 28/56 block read for `F2bmid` vs original live.
- **Holiday nomination (six Jan 1–3 FINALs: `2027-01-01T00:00Z` through `2027-01-03T12:00Z`)**:
  - Score the full blend on the original live grid from raw paths (realized original-live bins, all 384 matched rows per block, `pre10`).
  - Nominate whichever distinct arm (`F2` or `F2b`) has the largest positive full-blend gain over `F2bmid` on the live grid.
  - `F2b` counts as the same arm as `F2bmid` if their raw paths are identical (leaving `F2` as the only distinct challenger arm on raw paths).
  - A tie, a missing/gapped block, or no positive gain means **no nomination**.
  - Session splits (`open`, `overnight`, `weekend`, `holiday`) and reopening splits are descriptive only for nomination.
- **Prospective trial (if an arm is nominated)**:
  - **Start**: the first Monday `00:00 UTC` after the 56 reserved blocks mature and the primary result and raw coverage are public (`2027-02-08T00:00Z` at the earliest).
  - **Single look**: one look after 8 fresh weeks (read from `2027-04-06T02:00Z` at the earliest).
  - **Metric**: raw paths and `pre10`; sum full-blend log probability ratios for the realized original-live bins across all 384 matched rows per block.
  - **Pass bar**: the nominated arm must beat **both** the original live rule and `F2bmid`, each by **>= 1 nat/block** on average, with a **one-sided 97.5% paired t lower bound above 0** across weekly means.
  - **Failure / missing data**: a late block waits; a permanently lost block, or any miss on either comparison, keeps the incumbent. There is **no runner-up**.
  - **Activation**: Rule (c) — announce any switch before submissions open for the cutover block.
