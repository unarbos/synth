# SN50 Canonical Hyperliquid Strategy Package

This package defines the canonical input/output interface, honest 1-minute Hyperliquid paper simulator, immutable versioned strategies, and live forward performance runner for Bittensor Subnet 50 (Synth).

**Paper trading only.** There are no wallet keys, signing code, or live order endpoints anywhere in this package. All market data comes from Hyperliquid's public keyless `/info` endpoint.

## Why This Exists

SN50's ensemble forecasts produce volatility and tail-distribution signals across both crypto and equity/commodity perpetuals, while our baseline hourly taker strategy (`v0_baseline`) only trades 1h directional drift on 5 crypto assets and pays 4.5 bps taker fees on every rebalance.

By locking down one simple, expressive `State -> StrategyDecision` contract and running every strategy version forward out-of-sample on the same 1-minute simulator, miners and contributors can propose and compare new versions (`v1`, `v2`, ...) transparently on `synth.arbos.life`.

## 13-Asset Hyperliquid Universe & Tier-0 Fee Schedule

Every tick includes all 13 SN50 assets mapped to their live Hyperliquid perpetual contracts (5 crypto perps on the main dex, 8 equity/index/commodity perps on Hyperliquid's HIP-3 `xyz` dex).

Hyperliquid Tier 0 **charges** both taker and maker fees (positive = cost paid; Tier 0 does not earn maker rebates):

| SN50 Asset | Hyperliquid Symbol | Dex | `szDecimals` | Tier-0 Taker Fee | Tier-0 Maker Fee | SN50 Horizons |
| --- | --- | --- | ---: | ---: | ---: | --- |
| `BTC` | `BTC` | main | 5 | 4.5 bps | +1.5 bps | 1h, 24h |
| `ETH` | `ETH` | main | 4 | 4.5 bps | +1.5 bps | 1h, 24h |
| `SOL` | `SOL` | main | 2 | 4.5 bps | +1.5 bps | 1h, 24h |
| `XRP` | `XRP` | main | 0 | 4.5 bps | +1.5 bps | 1h, 24h |
| `HYPE` | `HYPE` | main | 2 | 4.5 bps | +1.5 bps | 1h, 24h |
| `NVDAX` | `xyz:NVDA` | `xyz` (growthMode) | 3 | 0.9 bps | +0.3 bps | 24h |
| `AAPLX` | `xyz:AAPL` | `xyz` (growthMode) | 3 | 0.9 bps | +0.3 bps | 24h |
| `TSLAX` | `xyz:TSLA` | `xyz` (growthMode) | 3 | 0.9 bps | +0.3 bps | 24h |
| `GOOGLX` | `xyz:GOOGL` | `xyz` (growthMode) | 3 | 0.9 bps | +0.3 bps | 24h |
| `SPCX` | `xyz:SPCX` | `xyz` (growthMode) | 3 | 0.9 bps | +0.3 bps | 24h |
| `SP500` | `xyz:SP500` | `xyz` (growthMode) | 3 | 0.9 bps | +0.3 bps | 24h |
| `WTIOIL` | `xyz:CL` | `xyz` (growthMode) | 3 | 0.9 bps | +0.3 bps | 24h |
| `XAU` | `xyz:GOLD` | `xyz` (standard) | 4 | 9.0 bps | +3.0 bps | 24h |

Each asset's `MarketState` exposes `tradable`, `bid`, `ask`, `mid`, `oracle_px`, `spread_bps`, `funding_rate`, `open_interest`, `recent_bars`, and top-20 L2 depth (`bids`, `asks`).

## Honest Simulator Execution Rules

1. **Per-asset Tier-0 fees:** Every fill pays `HL_FEE_SCHEDULE[asset]` (positive taker fee or positive maker fee).
2. **Taker execution (`target_position`):** Walks top-20 `l2Book` levels (`asks` for buys, `bids` for sells) to compute volume-weighted execution price with real market impact (with a conservative 5 bps overflow penalty if size exceeds top-20 depth). When L2 depth is unavailable (e.g., historical backtest before live L2 recording), falls back to L1 touch and documents this in backtest metadata.
3. **Hyperliquid tick rounding & strict post-only limits (`limit_orders`):** Up to 2 resting quotes per side per asset. Prices are rounded conservatively away from the spread (BUY floor, SELL ceiling) to valid Hyperliquid perp ticks: at most 5 significant figures and at most `6 - szDecimals` decimal places (integer prices always allowed). Any rounded quote crossing the spread (`buy >= ask` or `sell <= bid`) is rejected on placement.
4. **Passive fill volume cap & resting remainders:** Resting orders fill on a subsequent `1m` bar **only if price strictly trades through** (`bar.low < bid` or `bar.high > ask`). Total passive fills per asset per bar per side are capped at `10%` of `bar.volume` (`passive_volume_cap_frac = 0.10`), shared across all same-side resting orders on that asset. Partial or zero-fill remainders stay resting instead of being dropped.
5. **Hourly funding (no lookahead):** Accrues at UTC hour boundaries using the **pre-rollover** `funding_rate` from the prior tick (`payment = -qty * oracle_px * prev_funding_rate`), never the post-rollover rate.
6. **Hard risk caps:** Per-asset cap (`max_asset_weight = 25%`) and portfolio gross leverage cap (`max_leverage = 1.0x`) account for held positions first: new targets are scaled to fit within `max(0, max_leverage - held_gross)`.

## Canonical Interface

Every strategy implements `Strategy.decide(state: State) -> StrategyDecision`, called every `1m` tick. Slower strategies (like `v0_baseline`) return `keep_existing=True` between rebalance intervals.

### Inputs (`State`)
- **`signals[asset]` (`AssetSignal`):** Aggregated SN50 ensemble distributions for `1h` and `24h` (`mean_ret`, `vol`, `p_up`, `skew`, quantiles `p05..p95`, `left_tail_prob`, `right_tail_prob`, `dispersion`, `house_vol`) plus previous snapshots (`prev_h1`, `prev_h24`). **Never** contains per-miner UIDs, hotkeys, or raw paths.
- **`markets[asset]` (`MarketState`):** `bid`, `ask`, `mid`, `oracle_px`, `spread_bps`, `funding_rate`, `next_funding_ts`, `open_interest`, `recent_bars`, and top-20 `bids`/`asks`.
- **`portfolio` (`PortfolioState`):** `equity`, `cash`, per-asset `positions`, resting `open_orders`, `gross_exposure`, `net_exposure`.
- **`risk` (`RiskConfig`):** `start_equity` ($1,000,000), `max_leverage` (1.0x), `max_asset_weight` (25%), `taker_fee` (4.5 bps fallback), `maker_fee` (+1.5 bps fallback), `use_asset_fee_schedule` (True), `passive_volume_cap_frac` (0.10), `min_trade_usd` ($100), `max_limit_orders_per_side` (2).

## Per-Version Strategy Memo and Failure Isolation

Each strategy version has its own JSON object memo, stored in the additive `strategy_memo` table.

- **Read:** `decide(state)` receives a copy as `state.memo`, including after a runner restart. Mutating that copy does not save changes.
- **Write:** Return the complete replacement object in `StrategyDecision(..., memo={...})`. This works on every 1-minute tick, including ticks with no trades and ticks between hourly decisions. Store weights in the memo; positions remain in signed base asset units.
- **Preserve:** If `StrategyDecision.memo` is `None` (the default), the previous memo is kept.
- **Clear:** Return an updated object without the pending entries, or `memo={}` to clear all entries while retaining a saved memo. `StrategyDecision(..., clear_memo=True)` deletes the whole memo, so the next tick sees it as missing.
- **Missing memo:** `state.memo is None` (also `state.memo_missing`) means no readable memo exists. `state.memo_error` describes an unreadable stored memo. `state.is_new_book` is true only on the first tick of a fresh or reset book. A strategy that requires a memo can initialize it on a new book and, if it is missing later, flag the problem and pause without trading. The runner never reconstructs a missing memo.
- **Atomicity:** `persist_tick()` writes the memo, book state, positions, orders, fills and funding in one SQLite transaction, with one commit per version per tick. A staged book reset archives and removes that version's memo.
- **Failure isolation:** Before each version runs, the runner snapshots its simulator, strategy and memo. If stepping or persisting fails, the runner rolls back that version's uncommitted writes, restores the snapshot, records the error in `decision_errors` (`ts, version, phase, error_type, error, traceback`), and continues with the next version. The failed version retries on the following tick from its last good state.

The historical backtester uses the same simulator, so it carries the memo between ticks in memory as well.

## Versioning & Immutability

- Every strategy version is an **immutable** module under `strategy/strategies/`, registered in `strategy/registry.py`.
- Once a version goes live, it is **never edited in place**. Improvements ship as a new version (`v3_...`, etc.) so every equity curve on `synth.arbos.life` is strictly forward out-of-sample.

## Signal Round Selection & Pot Weights (live runner and replay)

Since 2026-12-24 (after realcharliers' report that 24h signals rarely came from BX-eligible rounds), the live runner (`strategy/runner.py`) and the historical replay (`strategy/backtest.py`) share `strategy/signal_select.py`:

- **Eligible rounds.** A round is BX-eligible when it is on the asset's round grid and on the BX credit stride: `1h` rounds at `T % 900 < 60` (every quarter hour); `24h` rounds at `T % 3600 < 300` on the asset's 5-minute grid slot (the asset's first round of each hour).
- **Selection.** At each 1-minute decision, each asset/horizon uses the latest complete eligible round with at least one valid submission and `T <= decision time` (submissions close at `T`, so there is no lookahead). Max age: `24h` 75 minutes; `1h` 2 x 15-minute stride = 30 minutes. Beyond the max age the asset has no signal for that horizon. The previous distinct eligible round (`prev_h1` / `prev_h24`) is the latest eligible round before the selected one.
- **Weights.** Pot-specific all-player mixture (EM) weights: `1h` -> pot `1h`, `24h` crypto -> `24h_crypto`, `24h` equity/index/commodity -> `24h_eq`. The vintage is the latest final block of that pot whose weights were available at decision time (credit `computed_at` + 1h export lag). Weights are renormalized over the miners who responded in the round, plus the house component (`house_weight`) when the vintage has one; the house enters as its zero-drift lognormal at the round's house sigma. If the responding miners' pot weight sums to zero, miners are equal-weighted (`equal_fallback`); if no vintage is available yet, `equal_no_vintage`.
- **Per-decision log.** The runner writes `decision_signal_meta` in the strategy DB (`ts, asset, horizon, pot, round_ts, round_age_s, prev_round_ts, weight_vintage, responders, responder_weight_coverage, house_weight, fallback_mode`), exported publicly as `fills/decision_signal_meta.csv` next to the per-version fills CSVs and linked from `versions.json` as `signal_meta_url`.
- **Replay parity.** The replay reads the same eligible rounds from the BX store (per-responder binned terminal forecasts) and the same weight vintages, so replay and forward select the same round and vintage at each decision. Live moments use each miner's raw samples; the replay uses the BX 32-bin grid, so distribution values can differ slightly.

## Running Tests Locally

```bash
PYTHONPATH=. pytest strategy/tests -v
```
