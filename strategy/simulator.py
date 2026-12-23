"""Canonical 1-minute Hyperliquid paper simulator for SN50 strategies.

PAPER ONLY. No keys, no wallets, no order endpoints.

Honest execution model:
  - Taker intents fill immediately at touch (ask for BUY, bid for SELL) and pay
    risk.taker_fee (default 0.045%).
  - Passive limit orders are strictly post-only: a BUY with price >= ask or SELL
    with price <= bid is rejected on placement.
  - Resting passive limit orders fill on a subsequent 1m bar ONLY when price
    strictly trades through the limit price (bar.low < bid or bar.high > ask),
    avoiding optimistic queue-priority assumptions, and earn risk.maker_rebate.
  - Hyperliquid hourly funding accrues on every UTC hour boundary:
    payment = -qty * oracle_px * funding_rate (longs pay positive rates).
  - Hard risk caps (max_asset_weight, max_leverage) are enforced by the simulator.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal

from .types import (
    ASSET_UNIVERSE,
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
    fee: float        # positive = cost paid; negative = maker rebate earned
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
    fees: float       # cumulative net fees (taker fees + maker rebates)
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
        self.marks: list[Mark] = []
        self.fills: list[Fill] = []
        self.funding_events: list[FundingEvent] = []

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
        fee_rate = self.risk.taker_fee if liquidity == "taker" else self.risk.maker_rebate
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

    def _process_passive_fills(
        self,
        ts: int,
        markets: dict[str, MarketState],
        bars: dict[str, Candle] | None,
    ) -> list[Fill]:
        tick_fills: list[Fill] = []
        if not bars:
            return tick_fills

        for asset in self.assets:
            resting = self._open_orders.get(asset)
            bar = bars.get(asset)
            m = markets.get(asset)
            if not resting or bar is None or m is None or not m.tradable:
                continue

            remaining: list[OpenOrder] = []
            for order in resting:
                # Strict trade-through rule: conservative passive fill assumption
                filled = (
                    (order.side == "BUY" and bar.low < order.price)
                    or (order.side == "SELL" and bar.high > order.price)
                )
                if not filled:
                    remaining.append(order)
                    continue

                fill_size = self._cap_passive_fill_qty(asset, order.side, order.size, markets)
                if fill_size <= 1e-12:
                    continue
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
            self._open_orders[asset] = remaining
        return tick_fills

    def _process_funding(self, ts: int, markets: dict[str, MarketState]) -> list[FundingEvent]:
        events: list[FundingEvent] = []
        cur_hour = ts // 3600
        if self.last_funding_hour is None:
            # Accrue on exact top-of-hour only if positions exist, otherwise initialize
            self.last_funding_hour = cur_hour
            if ts % 3600 != 0:
                return events
        elif cur_hour <= self.last_funding_hour:
            return events
        else:
            self.last_funding_hour = cur_hour

        for asset, led in self._ledger.items():
            if abs(led.qty) < 1e-12:
                continue
            m = markets.get(asset)
            if m is None or m.oracle_px <= 0:
                continue
            payment = -led.qty * m.oracle_px * m.funding_rate
            led.funding += payment
            self.cash += payment
            self.funding += payment
            ev = FundingEvent(
                ts=ts,
                asset=asset,
                rate=m.funding_rate,
                qty=led.qty,
                oracle_px=m.oracle_px,
                payment=payment,
            )
            self.funding_events.append(ev)
            events.append(ev)
        return events

    def _enforce_target_caps(
        self,
        raw_targets: dict[str, float],
        markets: dict[str, MarketState],
        eq: float,
    ) -> dict[str, float]:
        """Apply per-asset weight cap and portfolio gross leverage cap to target positions."""
        if eq <= 0:
            return {a: 0.0 for a in raw_targets}

        # Combine requested targets with held positions for untouched assets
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

        gross = sum(abs(v) for v in weights.values())
        if gross > self.risk.max_leverage and gross > 0:
            scale = self.risk.max_leverage / gross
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

    def _validate_post_only_orders(
        self,
        ts: int,
        asset: str,
        orders: tuple[LimitOrder, ...],
        market: MarketState,
    ) -> list[OpenOrder]:
        """Validate post-only passive limit orders (reject crossing quotes, enforce side cap)."""
        if not market.tradable or market.bid <= 0 or market.ask <= 0:
            return []
        buys = 0
        sells = 0
        accepted: list[OpenOrder] = []
        for o in orders:
            if o.size <= 0 or o.price <= 0 or not math.isfinite(o.price) or not math.isfinite(o.size):
                continue
            if o.side == "BUY":
                if buys >= self.risk.max_limit_orders_per_side:
                    continue
                if o.price >= market.ask:
                    # Strictly post-only: reject orders that would cross the spread
                    continue
                buys += 1
            elif o.side == "SELL":
                if sells >= self.risk.max_limit_orders_per_side:
                    continue
                if o.price <= market.bid:
                    continue
                sells += 1
            else:
                continue
            accepted.append(
                OpenOrder(
                    asset=asset,
                    side=o.side,
                    price=float(o.price),
                    size=float(o.size),
                    placed_ts=ts,
                )
            )
        return accepted

    def step(
        self,
        ts: int,
        signals: dict[str, AssetSignal],
        markets: dict[str, MarketState],
        completed_bars: dict[str, Candle] | None = None,
    ) -> TickResult:
        """Advance the simulator by one 1-minute tick."""
        tick_fills: list[Fill] = []

        # 1. Process resting passive limit fills against the just-completed 1m bar
        tick_fills.extend(self._process_passive_fills(ts, markets, completed_bars))

        # 2. Accrue hourly Hyperliquid funding on UTC hour boundaries
        tick_funding = self._process_funding(ts, markets)

        # 3. Build canonical State and invoke strategy.decide(state)
        state = State(
            ts=ts,
            tick=ts // 60,
            signals=signals,
            markets=markets,
            portfolio=self.portfolio_state(markets),
            risk=self.risk,
        )
        decision = self.strategy.decide(state)

        # 4. Apply cancel-and-replace intents
        eq_before = self.equity(markets)
        raw_targets: dict[str, float] = {}
        for asset in self.assets:
            intent = decision.intents.get(asset)
            if intent is None:
                # Cancel-and-replace default: clear resting orders, hold position
                self._open_orders[asset] = []
                continue
            if intent.keep_existing:
                continue
            self._open_orders[asset] = []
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
                    px = m.ask if dq > 0 else m.bid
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
                    ts, asset, intent.limit_orders, m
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
