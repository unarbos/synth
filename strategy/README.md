# SN50 Canonical Hyperliquid Strategy Package

This package defines the canonical input/output interface, honest 1-minute Hyperliquid paper simulator, immutable versioned strategies, and live forward performance runner for Bittensor Subnet 50 (Synth).

**Paper trading only.** There are no wallet keys, signing code, or live order endpoints anywhere in this package. All market data comes from Hyperliquid's public keyless `/info` endpoint.

## Why This Exists

SN50's ensemble forecasts now produce strong volatility and tail-distribution signals across both crypto and equity/commodity perpetuals, while our baseline hourly taker strategy (`v0_baseline`) only trades 1h directional drift on 5 crypto assets and pays ~4.5 bps taker fees on every rebalance.

By locking down one simple, expressive `State -> StrategyDecision` contract and running every strategy version forward out-of-sample on the same 1-minute simulator, miners and contributors can propose and compare new versions (`v1`, `v2`, ...) transparently on `synth.arbos.life/strategy/`.

## 13-Asset Hyperliquid Universe

Every tick includes all 13 SN50 assets mapped to their live Hyperliquid perpetual contracts (5 crypto perps on the main dex, 8 equity/index/commodity perps on Hyperliquid's HIP-3 `xyz` dex):

| SN50 Asset | Hyperliquid Symbol | Dex | SN50 Horizons |
| --- | --- | --- | --- |
| `BTC` | `BTC` | main | 1h, 24h |
| `ETH` | `ETH` | main | 1h, 24h |
| `SOL` | `SOL` | main | 1h, 24h |
| `XRP` | `XRP` | main | 1h, 24h |
| `HYPE` | `HYPE` | main | 1h, 24h |
| `NVDAX` | `xyz:NVDA` | `xyz` | 24h |
| `AAPLX` | `xyz:AAPL` | `xyz` | 24h |
| `TSLAX` | `xyz:TSLA` | `xyz` | 24h |
| `GOOGLX` | `xyz:GOOGL` | `xyz` | 24h |
| `SPCX` | `xyz:SPCX` | `xyz` | 24h |
| `SP500` | `xyz:SP500` | `xyz` | 24h |
| `XAU` | `xyz:GOLD` | `xyz` | 24h |
| `WTIOIL` | `xyz:CL` | `xyz` | 24h |

Each asset's `MarketState` exposes `tradable`, `bid`, `ask`, `mid`, `spread_bps`, `funding_rate`, `open_interest`, and recent `1m` bars so strategies can trade all 13 or filter automatically (e.g. skipping wide off-hours equity spreads).

## Canonical Interface

Every strategy implements `Strategy.decide(state: State) -> StrategyDecision`, called every `1m` tick. Slower strategies (like `v0_baseline`) simply return `keep_existing=True` between their rebalance intervals.

### Inputs (`State`)
- **`signals[asset]` (`AssetSignal`):** Aggregated SN50 ensemble distributions for `1h` and `24h` (`mean_ret`, `vol`, `p_up`, `skew`, quantiles `p05..p95`, `left_tail_prob`, `right_tail_prob`, `dispersion`, `house_vol`) plus previous snapshots (`prev_h1`, `prev_h24`). **Never** contains per-miner UIDs, hotkeys, or raw paths.
- **`markets[asset]` (`MarketState`):** `bid`, `ask`, `mid`, `oracle_px`, `spread_bps`, `funding_rate`, `next_funding_ts`, `open_interest`, and recent `1m` OHLCV `recent_bars`.
- **`portfolio` (`PortfolioState`):** `equity`, `cash`, per-asset `positions` (`qty`, `avg_entry`, `unrealized_pnl`, `notional`), resting `open_orders`, `gross_exposure`, `net_exposure`.
- **`risk` (`RiskConfig`):** `start_equity` ($1,000,000), `max_leverage` (1.0x), `max_asset_weight` (25%), `taker_fee` (4.5 bps), `maker_rebate` (-1.5 bps), `min_trade_usd` ($100), `max_limit_orders_per_side` (2).

### Outputs (`StrategyDecision`)
Cancel-and-replace `AssetIntent` per asset supporting two execution modes on the same engine:
1. **Taker rebalance (`target_position`):** Immediate fill at touch (`ask` for buy, `bid` for sell) paying `taker_fee` (0.045%).
2. **Passive post-only limits (`limit_orders`):** Up to 2 resting quotes per side per asset. Strictly post-only (crossing quotes are rejected). Resting orders fill on a subsequent `1m` bar **only if price strictly trades through** the limit price (`bar.low < bid` or `bar.high > ask`) — conservative by design so we never assume optimistic queue priority — and earn the maker rebate (-0.015%).

Hourly Hyperliquid funding accrues at every UTC hour boundary: `payment = -qty * oracle_px * funding_rate`.

## Versioning & Immutability

- Every strategy version is an **immutable** module under `strategy/strategies/`, registered in `strategy/registry.py`.
- **`v0_baseline`** (`strategy/strategies/v0_baseline.py`): exact reproduction of our current live hourly ensemble taker strategy.
- Once a version goes live, it is **never edited in place**. Improvements ship as a new version (`v1_...`, `v2_...`) so every equity curve on `synth.arbos.life/strategy/` is strictly forward out-of-sample.

## Running Tests Locally

```bash
pytest strategy/tests -v
```

## Contributing `v1`

Open a PR or share a proposal in Discord `#50 synth`:
1. Copy `strategy/strategies/v0_baseline.py` to a new file `strategy/strategies/v1_<short_name>.py`.
2. Implement `decide(state: State) -> StrategyDecision` using only the canonical `State` inputs (no external network calls or lookahead).
3. Add unit tests under `strategy/tests/` verifying deterministic execution and risk-cap behavior.
4. Register the new version in `strategy/registry.py`.
