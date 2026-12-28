"""Canonical 1-minute Hyperliquid paper simulator for SN50 strategies.

PAPER ONLY. No keys, no wallets, no order endpoints.

Honest execution model:
  - Per-asset Hyperliquid Tier-0 fee schedule (both taker and maker fees are
    positive costs paid; Tier 0 does NOT earn maker rebates):
      * Main-dex crypto (BTC, ETH, SOL, XRP, HYPE): 4.5 bps taker / +1.5 bps maker
      * HIP-3 xyz growthMode (NVDAX..WTIOIL): 0.9 bps taker / +0.3 bps maker
      * HIP-3 xyz non-growthMode (XAU / xyz:GOLD): 9.0 bps taker / +3.0 bps maker
  - Taker intents walk the top-20 L2 orderbook (asks for BUY, bids for SELL) to
    compute volume-weighted execution price with real market impact, falling
    back cleanly to L1 touch when L2 depth is unavailable.
  - Passive limit orders are rounded conservatively to valid Hyperliquid perp
    ticks (max 5 significant figures, max 6 - szDecimals decimal places) and
    are strictly post-only: a BUY with rounded price >= ask or SELL with
    rounded price <= bid is rejected on placement.
  - Resting passive limit orders fill on a subsequent 1m bar ONLY when price
    strictly trades through the limit price (bar.low < bid or bar.high > ask),
    capped at risk.passive_volume_cap_frac (default 10%) of bar.volume shared
    across all same-side resting orders on that asset, and pay the Tier-0 maker
    fee. Partial/unfilled remainders stay resting instead of being dropped.
  - Hyperliquid hourly funding accrues on every UTC hour boundary using the
    pre-rollover settled funding rate from the prior tick (no lookahead):
    payment = -qty * oracle_px * prev_funding_rate.
  - Hard risk caps (max_asset_weight, max_leverage) are enforced across both
    targeted and held positions.
"""
from __future__ import annotations

import copy
import dataclasses
import json
import math
from dataclasses import dataclass
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_EVEN
from collections.abc import Iterable, Mapping
from typing import Literal

from .types import (
    ASSET_UNIVERSE,
    HL_FEE_SCHEDULE,
    HL_SZ_DECIMALS,
    AssetIntent,
    AssetSignal,
    Candle,
    LimitOrder,
    MarketState,
    OpenOrder,
    PortfolioState,
    Position,
    RiskConfig,
    State,
    Strategy,
    StrategyDecision,
)


def encode_memo(memo: dict) -> str:
    """Encode a JSON object strictly; reject values JSON would silently change."""
    if not isinstance(memo, dict):
        raise ValueError("strategy memo must be a JSON object (dict)")

    def check(value: object) -> None:
        if isinstance(value, dict):
            for k, v in value.items():
                if not isinstance(k, str):
                    raise ValueError("strategy memo keys must be strings")
                check(v)
        elif isinstance(value, (list, tuple)):
            for v in value:
                check(v)
        elif value is not None and not isinstance(value, (str, int, float, bool)):
            raise ValueError(f"strategy memo contains non-JSON value of type {type(value).__name__}")

    check(memo)
    return json.dumps(memo, separators=(",", ":"), allow_nan=False)


def decode_memo(raw: str) -> dict:
    def reject_constant(value: str) -> None:
        raise ValueError(f"invalid JSON constant {value}")

    memo = json.loads(raw, parse_constant=reject_constant)
    if not isinstance(memo, dict):
        raise ValueError("strategy memo must be a JSON object (dict)")
    return memo


# Conservative extra penalty (5 bps) if a taker order overflows top-20 L2 depth
_L2_OVERFLOW_PENALTY = 0.0005


def ceil_to_minute(ts: int) -> int:
    """Smallest 1m bar start >= ts (ts itself when ts is exactly on a minute)."""
    ts = int(ts)
    return ts if ts % 60 == 0 else (ts // 60 + 1) * 60


def round_hl_price(
    price: float,
    sz_decimals: int,
    side: Literal["BUY", "SELL"] | None = None,
) -> float:
    """Round a price to a valid Hyperliquid perpetual tick.

    Hyperliquid perp tick rules:
      - At most 5 significant figures (integer prices are always allowed).
      - At most (6 - szDecimals) decimal places.
      - When side is given, round conservatively away from the spread:
        BUY rounds down (floor), SELL rounds up (ceiling).
    """
    if not math.isfinite(price) or price <= 0.0:
        return 0.0

    max_dec = max(0, 6 - int(sz_decimals))
    if price >= 100_000.0:
        # Integer prices are always valid regardless of significant figures
        dec_places = 0
    else:
        exp = math.floor(math.log10(price))
        sig_dec = 4 - exp
        dec_places = min(max_dec, max(0, sig_dec))

    step = Decimal(10) ** (-dec_places)
    if side == "BUY":
        rounding = ROUND_FLOOR
    elif side == "SELL":
        rounding = ROUND_CEILING
    else:
        rounding = ROUND_HALF_EVEN

    d_px = Decimal(str(price))
    ticks = (d_px / step).to_integral_value(rounding=rounding)
    return float(ticks * step)


@dataclass
class Fill:
    ts: int
    asset: str
    side: Literal["BUY", "SELL"]
    liquidity: Literal["taker", "maker"]
    qty: float        # positive base asset units
    price: float
    mid: float
    notional: float
    fee: float        # positive = cost paid
    slip_bps: float
    reason: str = ""


@dataclass
class FundingEvent:
    ts: int
    asset: str
    rate: float
    qty: float
    oracle_px: float
    payment: float    # positive = received; negative = paid


@dataclass
class Mark:
    ts: int
    equity: float
    cash: float
    gross_exposure: float
    net_exposure: float
    gross_pnl: float  # price PnL before fees and funding
    fees: float       # cumulative net fees (taker fees + maker fees)
    funding: float    # cumulative net funding
    turnover: float
    n_trades: int


@dataclass
class TickResult:
    ts: int
    mark: Mark
    fills: list[Fill]
    funding_events: list[FundingEvent]
    decision: StrategyDecision


@dataclass
class _AssetLedger:
    qty: float = 0.0
    avg_entry: float = 0.0
    realized_price_pnl: float = 0.0
    fees: float = 0.0
    funding: float = 0.0


class Simulator:
    """Stateful 1-minute paper trading simulator for a single strategy version."""

    def __init__(
        self,
        strategy: Strategy,
        risk: RiskConfig | None = None,
        assets: tuple[str, ...] = ASSET_UNIVERSE,
    ) -> None:
        self.strategy = strategy
        self.risk = risk or RiskConfig()
        self.assets = assets

        self.cash: float = self.risk.start_equity
        self.fees: float = 0.0
        self.funding: float = 0.0
        self.turnover: float = 0.0
        self.n_trades: int = 0
        self.n_maker_fills: int = 0
        self.n_taker_fills: int = 0
        self.last_ts: int | None = None
        self.last_funding_hour: int | None = None

        self._ledger: dict[str, _AssetLedger] = {a: _AssetLedger() for a in assets}
        self._open_orders: dict[str, list[OpenOrder]] = {a: [] for a in assets}
        self._prev_funding_rate: dict[str, float] = {}
        # Per-asset start ts of the last 1m bar consumed for passive fills: each
        # candle is consumed at most once (no duplicate-bar double fills).
        self.last_processed_bar_ts: dict[str, int] = {}
        # Orders cancelled/replaced since the last drain (audit trail, persisted by runner).
        self.cancelled_orders: list[OpenOrder] = []
        self.marks: list[Mark] = []
        self.fills: list[Fill] = []
        self.funding_events: list[FundingEvent] = []
        self.memo: dict | None = None
        self.memo_error: str | None = None
        self.has_book: bool = False

    def fee_rate_for(self, asset: str, liquidity: Literal["taker", "maker"]) -> float:
        """Return the applicable Hyperliquid fee rate (positive = cost paid)."""
        if self.risk.use_asset_fee_schedule and asset in HL_FEE_SCHEDULE:
            taker_r, maker_r = HL_FEE_SCHEDULE[asset]
            return taker_r if liquidity == "taker" else maker_r
        return self.risk.taker_fee if liquidity == "taker" else self.risk.maker_fee

    def _mid(self, asset: str, markets: dict[str, MarketState]) -> float:
        m = markets.get(asset)
        if m is not None and m.mid > 0:
            return m.mid
        return self._ledger[asset].avg_entry

    def equity(self, markets: dict[str, MarketState]) -> float:
        return self.cash + sum(
            led.qty * self._mid(a, markets) for a, led in self._ledger.items()
        )

    def portfolio_state(self, markets: dict[str, MarketState]) -> PortfolioState:
        eq = self.equity(markets)
        positions: dict[str, Position] = {}
        gross_notional = 0.0
        net_notional = 0.0
        for a, led in self._ledger.items():
            mid = self._mid(a, markets)
            notional = abs(led.qty) * mid
            gross_notional += notional
            net_notional += led.qty * mid
            upnl = led.qty * (mid - led.avg_entry) if abs(led.qty) > 1e-12 else 0.0
            positions[a] = Position(
                asset=a,
                qty=led.qty,
                avg_entry=led.avg_entry,
                unrealized_pnl=upnl,
                notional=notional,
            )
        denom = eq if eq > 0 else self.risk.start_equity
        return PortfolioState(
            equity=eq,
            cash=self.cash,
            positions=positions,
            open_orders={a: tuple(v) for a, v in self._open_orders.items()},
            gross_exposure=gross_notional / denom,
            net_exposure=net_notional / denom,
        )

    def _taker_exec_price(
        self,
        side: Literal["BUY", "SELL"],
        qty: float,
        market: MarketState,
    ) -> float:
        """Compute volume-weighted taker execution price by walking L2 book depth.

        Falls back to L1 touch (ask for BUY, bid for SELL) when L2 levels are absent.
        """
        levels = market.asks if side == "BUY" else market.bids
        if not levels or qty <= 0.0:
            return market.ask if side == "BUY" else market.bid

        rem = qty
        cost = 0.0
        last_px = market.ask if side == "BUY" else market.bid
        for px, sz in levels:
            if px <= 0.0 or sz <= 0.0:
                continue
            last_px = px
            take = min(rem, sz)
            cost += take * px
            rem -= take
            if rem <= 1e-12:
                break

        if rem > 1e-12:
            # Order exceeded top-20 depth: price overflow conservatively past worst level
            overflow_px = (
                last_px * (1.0 + _L2_OVERFLOW_PENALTY)
                if side == "BUY"
                else last_px * (1.0 - _L2_OVERFLOW_PENALTY)
            )
            cost += rem * overflow_px

        return cost / qty

    def _apply_fill(
        self,
        ts: int,
        asset: str,
        dq: float,
        price: float,
        mid: float,
        liquidity: Literal["taker", "maker"],
        reason: str,
    ) -> Fill:
        led = self._ledger[asset]
        side: Literal["BUY", "SELL"] = "BUY" if dq > 0 else "SELL"
        qty_abs = abs(dq)
        notional = qty_abs * price
        fee_rate = self.fee_rate_for(asset, liquidity)
        fee = notional * fee_rate

        old_qty = led.qty
        new_qty = old_qty + dq

        # Track realized price PnL and volume-weighted avg_entry cleanly
        if abs(old_qty) < 1e-12:
            led.avg_entry = price if abs(new_qty) > 1e-12 else 0.0
        elif (old_qty > 0 and dq > 0) or (old_qty < 0 and dq < 0):
            # Increasing existing position
            led.avg_entry = (abs(old_qty) * led.avg_entry + qty_abs * price) / abs(new_qty)
        else:
            # Reducing, flattening, or reversing position
            closed = min(abs(old_qty), qty_abs)
            direction = 1.0 if old_qty > 0 else -1.0
            led.realized_price_pnl += direction * closed * (price - led.avg_entry)
            if abs(new_qty) < 1e-12:
                new_qty = 0.0
                led.avg_entry = 0.0
            elif (old_qty > 0 and new_qty < 0) or (old_qty < 0 and new_qty > 0):
                # Reversed across zero: new leg opens at fill price
                led.avg_entry = price

        led.qty = new_qty
        led.fees += fee
        self.cash -= dq * price + fee
        self.fees += fee
        self.turnover += notional
        self.n_trades += 1
        if liquidity == "maker":
            self.n_maker_fills += 1
        else:
            self.n_taker_fills += 1

        slip_bps = ((price - mid) / mid * 1e4 * (1.0 if dq > 0 else -1.0)) if mid > 0 else 0.0
        fill = Fill(
            ts=ts,
            asset=asset,
            side=side,
            liquidity=liquidity,
            qty=qty_abs,
            price=price,
            mid=mid,
            notional=notional,
            fee=fee,
            slip_bps=slip_bps,
            reason=reason,
        )
        self.fills.append(fill)
        return fill

    def _cap_passive_fill_qty(
        self,
        asset: str,
        side: Literal["BUY", "SELL"],
        size: float,
        markets: dict[str, MarketState],
    ) -> float:
        """Enforce hard per-asset and gross leverage caps on passive fills.

        Risk-reducing fills are always allowed in full. Risk-increasing fills are
        clipped so neither max_asset_weight nor max_leverage is breached.
        """
        m = markets.get(asset)
        if m is None or m.mid <= 0:
            return 0.0
        eq = self.equity(markets)
        if eq <= 0:
            return 0.0

        dq = size if side == "BUY" else -size
        cur_qty = self._ledger[asset].qty
        new_qty = cur_qty + dq

        # Always allow fills that reduce absolute exposure in this asset
        if abs(new_qty) <= abs(cur_qty) + 1e-12:
            return size

        max_asset_qty = (self.risk.max_asset_weight * eq) / m.mid
        other_gross = sum(
            abs(led.qty) * self._mid(a, markets)
            for a, led in self._ledger.items()
            if a != asset
        )
        max_gross_asset_notional = max(0.0, self.risk.max_leverage * eq - other_gross)
        max_gross_qty = max_gross_asset_notional / m.mid

        allowed_abs_qty = min(max_asset_qty, max_gross_qty)
        if abs(new_qty) <= allowed_abs_qty + 1e-12:
            return size

        # Clip new_qty to allowed_abs_qty in the direction of new_qty
        clipped_new_qty = math.copysign(allowed_abs_qty, new_qty)
        clipped_dq = clipped_new_qty - cur_qty
        if (side == "BUY" and clipped_dq <= 1e-12) or (side == "SELL" and clipped_dq >= -1e-12):
            return 0.0
        return min(size, abs(clipped_dq))

    def _normalize_bars(
        self,
        bars: Mapping[str, Candle | Iterable[Candle]] | None,
    ) -> dict[str, list[Candle]]:
        out: dict[str, list[Candle]] = {}
        if not bars:
            return out
        for asset, b in bars.items():
            if b is None:
                continue
            lst = [b] if isinstance(b, Candle) else [x for x in b if x is not None]
            # One entry per bar ts, chronological
            uniq: dict[int, Candle] = {}
            for c in lst:
                uniq.setdefault(int(c.ts), c)
            out[asset] = [uniq[t] for t in sorted(uniq)]
        return out

    def _process_passive_fills(
        self,
        ts: int,
        markets: dict[str, MarketState],
        bars: Mapping[str, Candle | Iterable[Candle]] | None,
    ) -> list[Fill]:
        """Process resting passive limit orders against completed 1m bars.

        - Strict trade-through rule (bar.low < buy.price or bar.high > sell.price).
        - Total passive fills per asset per bar per side are capped at
          risk.passive_volume_cap_frac * bar.volume (shared across all same-side
          resting orders on that asset).
        - Unfilled remainders (including when fill_size == 0) stay resting.
        - Each asset may receive one bar or a chronological list of bars.
        - A bar is consumed at most once per asset: bars with
          bar.ts <= last_processed_bar_ts[asset] are ignored.
        - No look-back: an order is eligible only on bars that started at or after
          it became active, i.e. bar.ts >= ceil_to_minute(activated_ts). An order
          activated at M:45 is first eligible on the (M+1):00 bar.
        """
        tick_fills: list[Fill] = []
        norm = self._normalize_bars(bars)
        if not norm:
            return tick_fills

        vol_cap_frac = max(0.0, float(self.risk.passive_volume_cap_frac))

        for asset in self.assets:
            asset_bars = norm.get(asset) or []
            m = markets.get(asset)
            if not asset_bars or m is None:
                continue
            last = self.last_processed_bar_ts.get(asset)
            for bar in asset_bars:
                if last is not None and int(bar.ts) <= int(last):
                    continue  # already consumed: never reuse a candle's volume budget
                self.last_processed_bar_ts[asset] = int(bar.ts)
                last = int(bar.ts)
                resting = self._open_orders.get(asset)
                if not resting or not m.tradable:
                    continue
                tick_fills.extend(self._process_passive_bar(ts, asset, bar, m, markets, vol_cap_frac))
        return tick_fills

    def _process_passive_bar(
        self,
        ts: int,
        asset: str,
        bar: Candle,
        m: MarketState,
        markets: dict[str, MarketState],
        vol_cap_frac: float,
    ) -> list[Fill]:
        tick_fills: list[Fill] = []
        resting = self._open_orders.get(asset)
        if not resting:
            return tick_fills

        vol_budget = max(0.0, float(bar.volume)) * vol_cap_frac
        side_vol_remaining: dict[str, float] = {
            "BUY": vol_budget,
            "SELL": vol_budget,
        }

        remaining: list[OpenOrder] = []
        for order in resting:
            # No look-back: only bars that began at/after activation can fill
            act = order.activated_ts if order.activated_ts is not None else order.placed_ts
            if int(bar.ts) < ceil_to_minute(int(act)):
                remaining.append(order)
                continue
            # Strict trade-through rule: conservative passive fill assumption
            traded_through = (
                (order.side == "BUY" and bar.low < order.price)
                or (order.side == "SELL" and bar.high > order.price)
            )
            if not traded_through:
                remaining.append(order)
                continue

            vol_allowed = min(order.size, side_vol_remaining[order.side])
            if vol_allowed > 1e-12:
                fill_size = self._cap_passive_fill_qty(asset, order.side, vol_allowed, markets)
            else:
                fill_size = 0.0

            if fill_size > 1e-12:
                side_vol_remaining[order.side] = max(
                    0.0, side_vol_remaining[order.side] - fill_size
                )
                dq = fill_size if order.side == "BUY" else -fill_size
                f = self._apply_fill(
                    ts=ts,
                    asset=asset,
                    dq=dq,
                    price=order.price,
                    mid=m.mid,
                    liquidity="maker",
                    reason="passive limit fill",
                )
                tick_fills.append(f)

            # Never drop partial or zero-fill remainders: keep unfilled size resting
            unfilled = order.size - fill_size
            if unfilled > 1e-12:
                remaining.append(
                    OpenOrder(
                        asset=order.asset,
                        side=order.side,
                        price=order.price,
                        size=unfilled,
                        placed_ts=order.placed_ts,
                        activated_ts=order.activated_ts,
                        cancelled_ts=order.cancelled_ts,
                    )
                )

        self._open_orders[asset] = remaining
        return tick_fills

    def _process_funding(self, ts: int, markets: dict[str, MarketState]) -> list[FundingEvent]:
        """Accrue hourly funding at UTC hour boundaries using the pre-rollover rate."""
        events: list[FundingEvent] = []
        cur_hour = ts // 3600
        should_settle = False

        if self.last_funding_hour is None:
            self.last_funding_hour = cur_hour
            if ts % 3600 == 0:
                should_settle = True
        elif cur_hour > self.last_funding_hour:
            self.last_funding_hour = cur_hour
            should_settle = True

        if should_settle:
            for asset, led in self._ledger.items():
                if abs(led.qty) < 1e-12:
                    continue
                m = markets.get(asset)
                if m is None or m.oracle_px <= 0:
                    continue
                # Use the pre-rollover SETTLEMENT funding rate from the prior tick (no lookahead).
                # settlement_funding_rate is separate from the decision-time funding_rate quote.
                fallback = (
                    m.settlement_funding_rate
                    if m.settlement_funding_rate is not None
                    else m.funding_rate
                )
                rate = self._prev_funding_rate.get(asset, fallback)
                payment = -led.qty * m.oracle_px * rate
                led.funding += payment
                self.cash += payment
                self.funding += payment
                ev = FundingEvent(
                    ts=ts,
                    asset=asset,
                    rate=rate,
                    qty=led.qty,
                    oracle_px=m.oracle_px,
                    payment=payment,
                )
                self.funding_events.append(ev)
                events.append(ev)

        # Record current tick's settlement funding rates for the next hour rollover
        for asset, m in markets.items():
            settle = (
                m.settlement_funding_rate
                if m.settlement_funding_rate is not None
                else m.funding_rate
            )
            self._prev_funding_rate[asset] = float(settle)

        return events

    def _enforce_target_caps(
        self,
        raw_targets: dict[str, float],
        markets: dict[str, MarketState],
        eq: float,
    ) -> dict[str, float]:
        """Apply per-asset weight cap and portfolio gross leverage cap to target positions.

        Held positions not in raw_targets consume leverage headroom first; raw_targets
        are scaled to fit within max(0, max_leverage - held_gross).
        """
        if eq <= 0:
            return {a: 0.0 for a in raw_targets}

        weights: dict[str, float] = {}
        for a in self.assets:
            m = markets.get(a)
            mid = m.mid if (m is not None and m.mid > 0) else 0.0
            if a in raw_targets and mid > 0:
                w = (raw_targets[a] * mid) / eq
                # Clip per-asset weight to [-max_asset_weight, +max_asset_weight]
                w = max(-self.risk.max_asset_weight, min(self.risk.max_asset_weight, w))
                weights[a] = w
            elif mid > 0:
                weights[a] = (self._ledger[a].qty * mid) / eq
            else:
                weights[a] = 0.0

        held_gross = sum(abs(v) for a, v in weights.items() if a not in raw_targets)
        target_gross = sum(abs(weights[a]) for a in raw_targets)
        headroom = max(0.0, self.risk.max_leverage - held_gross)
        if target_gross > headroom and target_gross > 0:
            scale = headroom / target_gross
            for a in raw_targets:
                weights[a] *= scale

        capped: dict[str, float] = {}
        for a in raw_targets:
            m = markets.get(a)
            if m is None or m.mid <= 0:
                capped[a] = self._ledger[a].qty
            else:
                capped[a] = (weights[a] * eq) / m.mid
        return capped

    def _cancel_resting(self, asset: str, cancelled_ts: int) -> None:
        """Cancel resting orders on asset, recording the real cancellation time."""
        for o in self._open_orders.get(asset) or []:
            self.cancelled_orders.append(
                dataclasses.replace(o, cancelled_ts=int(cancelled_ts))
            )
        self._open_orders[asset] = []

    def _validate_post_only_orders(
        self,
        ts: int,
        asset: str,
        orders: tuple[LimitOrder, ...],
        market: MarketState,
        activated_ts: int | None = None,
    ) -> list[OpenOrder]:
        """Validate post-only passive limit orders with HL tick rounding."""
        if not market.tradable or market.bid <= 0 or market.ask <= 0:
            return []
        sz_dec = HL_SZ_DECIMALS.get(asset, 3)
        buys = 0
        sells = 0
        accepted: list[OpenOrder] = []
        for o in orders:
            if o.size <= 0 or o.price <= 0 or not math.isfinite(o.price) or not math.isfinite(o.size):
                continue
            if o.side not in ("BUY", "SELL"):
                continue

            rounded_px = round_hl_price(float(o.price), sz_dec, side=o.side)
            if rounded_px <= 0.0:
                continue

            if o.side == "BUY":
                if buys >= self.risk.max_limit_orders_per_side:
                    continue
                if rounded_px >= market.ask:
                    # Strictly post-only: reject orders that would cross the spread
                    continue
                buys += 1
            else:
                if sells >= self.risk.max_limit_orders_per_side:
                    continue
                if rounded_px <= market.bid:
                    continue
                sells += 1

            accepted.append(
                OpenOrder(
                    asset=asset,
                    side=o.side,
                    price=rounded_px,
                    size=float(o.size),
                    placed_ts=ts,
                    activated_ts=int(activated_ts) if activated_ts is not None else int(ts),
                )
            )
        return accepted

    def step(
        self,
        ts: int,
        signals: dict[str, AssetSignal],
        markets: dict[str, MarketState],
        completed_bars: Mapping[str, Candle | Iterable[Candle]] | None = None,
        activated_ts: int | None = None,
    ) -> TickResult:
        """Advance the simulator by one 1-minute tick.

        completed_bars: per asset, one completed 1m Candle or a chronological list
        of completed candles (each candle is consumed at most once per asset).
        activated_ts: real unfloored unix time at which this tick's orders are
        placed/cancelled (defaults to ts). Passive orders placed here are only
        eligible on bars with bar.ts >= ceil_to_minute(activated_ts).
        """
        event_ts = int(activated_ts) if activated_ts is not None else int(ts)
        tick_fills: list[Fill] = []

        # 1. Process resting passive limit fills against the just-completed 1m bar
        tick_fills.extend(self._process_passive_fills(ts, markets, completed_bars))

        # 2. Accrue hourly Hyperliquid funding on UTC hour boundaries (pre-rollover rate)
        tick_funding = self._process_funding(ts, markets)

        # 3. Build canonical State and invoke strategy.decide(state)
        state = State(
            ts=ts,
            tick=ts // 60,
            signals=signals,
            markets=markets,
            portfolio=self.portfolio_state(markets),
            risk=self.risk,
            memo=copy.deepcopy(self.memo),
            memo_error=self.memo_error,
            is_new_book=not self.has_book and self.last_ts is None,
        )
        decision = self.strategy.decide(state)

        next_memo = self.memo
        memo_changed = False
        if decision.clear_memo:
            if decision.memo is not None:
                raise ValueError("cannot set and clear strategy memo in the same decision")
            next_memo = None
            memo_changed = True
        elif decision.memo is not None:
            next_memo = decode_memo(encode_memo(decision.memo))
            memo_changed = True

        # 4. Apply cancel-and-replace intents
        eq_before = self.equity(markets)
        raw_targets: dict[str, float] = {}
        for asset in self.assets:
            intent = decision.intents.get(asset)
            if intent is None:
                # Cancel-and-replace default: clear resting orders, hold position
                self._cancel_resting(asset, event_ts)
                continue
            if intent.keep_existing:
                continue
            self._cancel_resting(asset, event_ts)
            if intent.target_position is not None:
                raw_targets[asset] = float(intent.target_position)

        capped_targets = self._enforce_target_caps(raw_targets, markets, eq_before)

        for asset in self.assets:
            intent = decision.intents.get(asset)
            if intent is None or intent.keep_existing:
                continue
            m = markets.get(asset)
            if m is None or not m.tradable or m.bid <= 0 or m.ask <= 0 or m.mid <= 0:
                continue

            if asset in capped_targets:
                tgt_qty = capped_targets[asset]
                cur_qty = self._ledger[asset].qty
                dq = tgt_qty - cur_qty
                flatten = abs(tgt_qty) < 1e-12 and abs(cur_qty) > 1e-12
                if abs(dq) >= 1e-12 and (flatten or abs(dq) * m.mid >= self.risk.min_trade_usd):
                    side: Literal["BUY", "SELL"] = "BUY" if dq > 0 else "SELL"
                    px = self._taker_exec_price(side, abs(dq), m)
                    f = self._apply_fill(
                        ts=ts,
                        asset=asset,
                        dq=dq,
                        price=px,
                        mid=m.mid,
                        liquidity="taker",
                        reason=intent.reason or "taker rebalance",
                    )
                    tick_fills.append(f)

            if intent.limit_orders:
                self._open_orders[asset] = self._validate_post_only_orders(
                    ts, asset, intent.limit_orders, m, activated_ts=event_ts
                )

        # 5. Mark to market
        port = self.portfolio_state(markets)
        gross_pnl = (port.equity - self.risk.start_equity) + self.fees - self.funding
        mark = Mark(
            ts=ts,
            equity=port.equity,
            cash=port.cash,
            gross_exposure=port.gross_exposure,
            net_exposure=port.net_exposure,
            gross_pnl=gross_pnl,
            fees=self.fees,
            funding=self.funding,
            turnover=self.turnover,
            n_trades=self.n_trades,
        )
        self.memo = next_memo
        if memo_changed:
            self.memo_error = None
        self.has_book = True
        self.marks.append(mark)
        self.last_ts = ts
        return TickResult(
            ts=ts,
            mark=mark,
            fills=tick_fills,
            funding_events=tick_funding,
            decision=decision,
        )


def compute_metrics(marks: list[Mark], start_equity: float = 1_000_000.0) -> dict[str, float | int | None]:
    """Compute forward performance summary metrics from simulator marks.

    Sharpe is computed on hourly equity returns annualized by sqrt(8760).
    """
    if not marks:
        return {
            "equity": start_equity,
            "net_pnl": 0.0,
            "return_pct": 0.0,
            "sharpe": None,
            "max_dd": 0.0,
            "gross_pnl": 0.0,
            "fees": 0.0,
            "funding": 0.0,
            "turnover": 0.0,
            "n_trades": 0,
            "n_hours": 0,
        }

    peak = start_equity
    max_dd = 0.0
    hourly: dict[int, float] = {}
    for m in marks:
        if m.equity > peak:
            peak = m.equity
        if peak > 0:
            dd = (peak - m.equity) / peak
            if dd > max_dd:
                max_dd = dd
        hourly[m.ts // 3600 * 3600] = m.equity

    ts_sorted = sorted(hourly)
    rets: list[float] = []
    for t0, t1 in zip(ts_sorted[:-1], ts_sorted[1:]):
        e0, e1 = hourly[t0], hourly[t1]
        if e0 > 0:
            rets.append(e1 / e0 - 1.0)

    sharpe: float | None = None
    if len(rets) >= 2:
        mean_r = sum(rets) / len(rets)
        var_r = sum((r - mean_r) ** 2 for r in rets) / (len(rets) - 1)
        std_r = math.sqrt(var_r)
        if std_r > 1e-12:
            sharpe = (mean_r / std_r) * math.sqrt(8760.0)

    last = marks[-1]
    net_pnl = last.equity - start_equity
    return {
        "equity": last.equity,
        "net_pnl": net_pnl,
        "return_pct": (net_pnl / start_equity) if start_equity > 0 else 0.0,
        "sharpe": sharpe,
        "max_dd": max_dd,
        "gross_pnl": last.gross_pnl,
        "fees": last.fees,
        "funding": last.funding,
        "turnover": last.turnover,
        "n_trades": last.n_trades,
        "n_hours": len(ts_sorted),
    }
