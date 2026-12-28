"""Canonical types and asset universe for SN50 Hyperliquid strategies.

All timestamps are UTC unix seconds. All returns are simple fractional returns
(e.g. 0.01 = +1%) unless explicitly noted.

Strategies receive ONLY aggregated ensemble distributions (never per-miner UIDs,
hotkeys, or raw forecast paths) alongside public Hyperliquid market state and
portfolio state.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, runtime_checkable

# All 13 SN50 assets, mapped to their live Hyperliquid perpetual symbols.
# Crypto perps trade on the main Hyperliquid dex (""); equity/index/commodity
# perps trade on Hyperliquid's HIP-3 "xyz" dex.
ASSET_UNIVERSE: tuple[str, ...] = (
    "BTC",
    "ETH",
    "SOL",
    "XRP",
    "HYPE",
    "NVDAX",
    "AAPLX",
    "TSLAX",
    "GOOGLX",
    "SPCX",
    "SP500",
    "XAU",
    "WTIOIL",
)

ASSETS_1H: tuple[str, ...] = ("BTC", "ETH", "SOL", "XRP", "HYPE")
ASSETS_24H: tuple[str, ...] = ASSET_UNIVERSE

# SN50 asset -> (hyperliquid_dex, hyperliquid_coin)
HL_SYMBOLS: dict[str, tuple[str, str]] = {
    "BTC": ("", "BTC"),
    "ETH": ("", "ETH"),
    "SOL": ("", "SOL"),
    "XRP": ("", "XRP"),
    "HYPE": ("", "HYPE"),
    "NVDAX": ("xyz", "xyz:NVDA"),
    "AAPLX": ("xyz", "xyz:AAPL"),
    "TSLAX": ("xyz", "xyz:TSLA"),
    "GOOGLX": ("xyz", "xyz:GOOGL"),
    "SPCX": ("xyz", "xyz:SPCX"),
    "SP500": ("xyz", "xyz:SP500"),
    "XAU": ("xyz", "xyz:GOLD"),
    "WTIOIL": ("xyz", "xyz:CL"),
}

# Verified Hyperliquid Tier-0 fee schedule: asset -> (taker_fee, maker_fee).
# Positive values are fees PAID (Hyperliquid Tier 0 charges maker fees, not rebates).
# - Main-dex crypto perps: 4.5 bps taker / +1.5 bps maker
# - HIP-3 xyz growthMode=enabled perps: 0.9 bps taker / +0.3 bps maker
# - HIP-3 xyz non-growthMode (xyz:GOLD): 9.0 bps taker / +3.0 bps maker
HL_FEE_SCHEDULE: dict[str, tuple[float, float]] = {
    "BTC": (0.00045, 0.00015),
    "ETH": (0.00045, 0.00015),
    "SOL": (0.00045, 0.00015),
    "XRP": (0.00045, 0.00015),
    "HYPE": (0.00045, 0.00015),
    "NVDAX": (0.00009, 0.00003),
    "AAPLX": (0.00009, 0.00003),
    "TSLAX": (0.00009, 0.00003),
    "GOOGLX": (0.00009, 0.00003),
    "SPCX": (0.00009, 0.00003),
    "SP500": (0.00009, 0.00003),
    "WTIOIL": (0.00009, 0.00003),
    "XAU": (0.00090, 0.00030),
}

# Verified Hyperliquid szDecimals per asset (used for perp tick-size rounding:
# max 5 significant figures and max (6 - szDecimals) decimal places; integers allowed).
HL_SZ_DECIMALS: dict[str, int] = {
    "BTC": 5,
    "ETH": 4,
    "SOL": 2,
    "XRP": 0,
    "HYPE": 2,
    "NVDAX": 3,
    "AAPLX": 3,
    "TSLAX": 3,
    "GOOGLX": 3,
    "SPCX": 3,
    "SP500": 3,
    "XAU": 4,
    "WTIOIL": 3,
}

QUANTILE_KEYS: tuple[str, ...] = ("p05", "p10", "p25", "p50", "p75", "p90", "p95")
QUANTILE_PROBS: tuple[float, ...] = (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95)


@dataclass(frozen=True)
class EnsembleDistribution:
    """Aggregated SN50 miner ensemble forecast distribution for one horizon.

    Contains only mixture summary statistics (quantiles, moments, tail mass).
    Never contains raw per-miner forecasts, UIDs, or hotkeys.
    """

    horizon: Literal["1h", "24h"]
    round_ts: int
    n_miners: int
    weight_mode: str  # "credit" | "equal"
    mean_ret: float   # E[simple return]
    vol: float        # mixture std of simple return
    p_up: float       # P(return > 0)
    skew: float       # standardized skewness of simple return
    quantiles: dict[str, float]  # keys in QUANTILE_KEYS
    left_tail_prob: float        # P(return < -2 * vol)
    right_tail_prob: float       # P(return > +2 * vol)
    dispersion: float = 0.0      # std of miner mean returns
    house_vol: float | None = None
    house_p_up: float | None = None


@dataclass(frozen=True)
class AssetSignal:
    """Current and previous ensemble snapshots for one SN50 asset."""

    asset: str
    h1: EnsembleDistribution | None = None
    h24: EnsembleDistribution | None = None
    prev_h1: EnsembleDistribution | None = None
    prev_h24: EnsembleDistribution | None = None


@dataclass(frozen=True)
class Candle:
    """One 1-minute OHLCV bar from Hyperliquid."""

    ts: int  # bar start UTC unix seconds
    open: float
    high: float
    low: float
    close: float
    volume: float = 0.0


@dataclass(frozen=True)
class MarketState:
    """Public Hyperliquid market snapshot for one asset."""

    asset: str
    hl_symbol: str
    tradable: bool
    bid: float
    ask: float
    mid: float
    oracle_px: float
    spread_bps: float
    funding_rate: float   # DECISION-TIME hourly HL funding quote (longs pay positive rates):
                          # live runner = current predicted funding from metaAndAssetCtxs;
                          # historical replay = last settled rate at or before the current hour.
    next_funding_ts: int  # next top-of-hour UTC unix seconds
    open_interest: float
    recent_bars: tuple[Candle, ...] = ()
    bids: tuple[tuple[float, float], ...] = ()  # top-20 L2 bids ((px, sz), ...) desc
    asks: tuple[tuple[float, float], ...] = ()  # top-20 L2 asks ((px, sz), ...) asc
    # SETTLEMENT funding rate: the rate that will settle at next_funding_ts, as known at the
    # prior tick. Used ONLY by Simulator._process_funding at the UTC hour rollover.
    # None => fall back to funding_rate (live runner: predicted quote ~= settlement rate).
    settlement_funding_rate: float | None = None


@dataclass(frozen=True)
class Position:
    """Current open position in one asset."""

    asset: str
    qty: float             # signed base asset units (>0 long, <0 short)
    avg_entry: float       # volume-weighted entry price (0.0 when flat)
    unrealized_pnl: float
    notional: float        # abs(qty) * mid


@dataclass(frozen=True)
class OpenOrder:
    """A resting post-only passive limit order."""

    asset: str
    side: Literal["BUY", "SELL"]
    price: float
    size: float  # positive base asset units
    placed_ts: int
    # Real (unfloored) wall-clock unix seconds when the order became active.
    # None means unknown (legacy rows): placed_ts is used instead.
    activated_ts: int | None = None
    # Real (unfloored) unix seconds when the order was cancelled/replaced (None while resting).
    cancelled_ts: int | None = None


@dataclass(frozen=True)
class PortfolioState:
    """Current portfolio snapshot passed to a strategy."""

    equity: float
    cash: float
    positions: dict[str, Position]
    open_orders: dict[str, tuple[OpenOrder, ...]]
    gross_exposure: float  # sum(|notional|) / equity
    net_exposure: float    # sum(qty * mid) / equity


@dataclass(frozen=True)
class RiskConfig:
    """Hard risk limits and fee schedule enforced by the simulator."""

    start_equity: float = 1_000_000.0
    max_leverage: float = 1.00           # max gross notional / equity
    max_asset_weight: float = 0.25       # max |notional| / equity per asset
    taker_fee: float = 0.00045           # 4.5 bps default taker fee (fallback)
    maker_fee: float = 0.00015           # +1.5 bps default Tier-0 maker fee (positive = paid)
    use_asset_fee_schedule: bool = True  # use per-asset HL_FEE_SCHEDULE when available
    passive_volume_cap_frac: float = 0.10  # max fraction of 1m bar volume fillable per side
    min_trade_usd: float = 100.0         # skip taker dust unless flattening to 0
    max_limit_orders_per_side: int = 2   # max resting passive quotes per side per asset


@dataclass(frozen=True)
class State:
    """Canonical input passed to Strategy.decide(state) on every 1m tick."""

    ts: int  # UTC unix seconds (aligned to 1m tick)
    tick: int  # monotonic minute index (ts // 60)
    signals: dict[str, AssetSignal]
    markets: dict[str, MarketState]
    portfolio: PortfolioState
    risk: RiskConfig
    # This version's last committed JSON memo. None means missing or unreadable;
    # an empty dict is a valid saved memo. This is a copy: return a replacement
    # in StrategyDecision.memo to save changes.
    memo: dict[str, Any] | None = None
    memo_error: str | None = None
    # True only before this book's first tick (fresh start or staged reset).
    is_new_book: bool = False

    @property
    def memo_missing(self) -> bool:
        return self.memo is None


@dataclass(frozen=True)
class LimitOrder:
    """Desired post-only passive limit order."""

    side: Literal["BUY", "SELL"]
    price: float
    size: float  # positive base asset units


@dataclass(frozen=True)
class AssetIntent:
    """Per-asset cancel-and-replace intent returned by a strategy.

    Modes:
      - keep_existing=True: no-op on this tick; keep existing resting orders and
        do not submit a taker rebalance. Useful for slower strategies (e.g. 5m, 1h).
      - target_position != None: execute an immediate taker rebalance to reach
        target_position (in signed base asset units), subject to risk caps.
      - limit_orders: cancel previous resting orders and place up to
        max_limit_orders_per_side post-only quotes per side.
    """

    target_position: float | None = None
    limit_orders: tuple[LimitOrder, ...] = ()
    keep_existing: bool = False
    reason: str = ""


@dataclass(frozen=True)
class StrategyDecision:
    """Canonical output returned by Strategy.decide(state)."""

    intents: dict[str, AssetIntent] = field(default_factory=dict)
    note: str = ""
    # Replacement JSON object for this version's memo. None keeps the previous
    # memo. Return {} or an updated object to clear pending entries.
    memo: dict[str, Any] | None = None
    # Delete the whole memo (the next tick sees it as missing).
    clear_memo: bool = False


@runtime_checkable
class Strategy(Protocol):
    """Canonical interface implemented by every versioned strategy."""

    version: str
    name: str
    description: str
    source_path: str
    live_since_utc: str

    def decide(self, state: State) -> StrategyDecision:
        """Return cancel-and-replace intents for the current 1-minute tick."""
        ...
