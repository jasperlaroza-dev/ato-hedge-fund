"""Paper trading broker for ATO Hedge Fund.

Simulates order execution without a real broker. Tracks positions,
equity, and P&L in memory. Used for backtesting and risk-free testing.

This is NOT a broker connector — it's a simulated execution engine
that the HedgeFundEngine can use in paper mode.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import pandas as pd

from ato_hedge_fund.risk.types import Signal, SignalDirection, Position

logger = logging.getLogger("ato_hedge_fund.paper")


@dataclass
class PaperTrade:
    """Record of a completed paper trade."""
    symbol: str
    direction: str
    entry_price: float
    exit_price: float
    size: float
    pnl: float
    entry_time: str
    exit_time: str
    strategy: str
    stop_loss: float
    take_profit: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "symbol": self.symbol,
            "direction": self.direction,
            "entry_price": self.entry_price,
            "exit_price": self.exit_price,
            "size": self.size,
            "pnl": self.pnl,
            "entry_time": self.entry_time,
            "exit_time": self.exit_time,
            "strategy": self.strategy,
            "stop_loss": self.stop_loss,
            "take_profit": self.take_profit,
        }


class PaperBroker:
    """Simulated broker for paper trading and backtesting.

    Tracks open positions and closed trades. Checks stop loss and
    take profit on each price update. Records all trades for analysis.

    Usage:
        broker = PaperBroker(initial_capital=10000)
        broker.open_position(signal, size=10.0)
        broker.update_prices({"EURUSD=X": 1.1050})
        trades = broker.closed_trades
    """

    def __init__(
        self,
        initial_capital: float = 10000.0,
        currency: str = "USD",
        commission_per_trade: float = 0.0,
    ) -> None:
        self.initial_capital = initial_capital
        self.cash = initial_capital
        self.currency = currency
        self.commission = commission_per_trade

        self.open_positions: list[Position] = []
        self.closed_trades: list[PaperTrade] = []
        self.equity = initial_capital
        self.peak_equity = initial_capital
        self.consecutive_losses = 0

    def open_position(
        self,
        signal: Signal,
        size: float,
        current_price: float | None = None,
    ) -> Position | None:
        """Open a new position from a signal."""
        entry = current_price or signal.entry
        pos = Position(
            symbol=signal.symbol,
            direction=signal.direction,
            size=size,
            entry_price=entry,
            stop_loss=signal.stop_loss,
            take_profit=signal.take_profit,
            opened_at=datetime.now(timezone.utc),
            broker="paper",
            strategy=signal.strategy,
        )
        self.open_positions.append(pos)
        self.cash -= self.commission
        logger.info(
            "OPEN %s %s size=%.4f entry=%.5f SL=%.5f TP=%.5f",
            signal.symbol, signal.direction.value, size,
            entry, signal.stop_loss, signal.take_profit,
        )
        return pos

    def update_prices(self, prices: dict[str, float]) -> list[PaperTrade]:
        """Update prices and check for SL/TP hits. Returns newly closed trades."""
        newly_closed: list[PaperTrade] = []
        still_open: list[Position] = []

        for pos in self.open_positions:
            price = prices.get(pos.symbol)
            if price is None:
                still_open.append(pos)
                continue

            direction_mult = 1.0 if pos.direction == SignalDirection.LONG else -1.0

            # Check stop loss
            hit_sl = (direction_mult == 1 and price <= pos.stop_loss) or \
                     (direction_mult == -1 and price >= pos.stop_loss)

            # Check take profit
            hit_tp = (direction_mult == 1 and price >= pos.take_profit) or \
                     (direction_mult == -1 and price <= pos.take_profit)

            if hit_sl or hit_tp:
                exit_price = pos.stop_loss if hit_sl else pos.take_profit
                pnl = direction_mult * (exit_price - pos.entry_price) * pos.size
                self.cash += pnl - self.commission
                self.equity = self.cash

                trade = PaperTrade(
                    symbol=pos.symbol,
                    direction=pos.direction.value,
                    entry_price=pos.entry_price,
                    exit_price=exit_price,
                    size=pos.size,
                    pnl=pnl,
                    entry_time=pos.opened_at.isoformat(),
                    exit_time=datetime.now(timezone.utc).isoformat(),
                    strategy=pos.strategy,
                    stop_loss=pos.stop_loss,
                    take_profit=pos.take_profit,
                )
                self.closed_trades.append(trade)
                newly_closed.append(trade)

                if pnl > 0:
                    self.consecutive_losses = 0
                else:
                    self.consecutive_losses += 1

                self.peak_equity = max(self.peak_equity, self.equity)
                logger.info(
                    "CLOSE %s %s exit=%.5f pnl=%.2f (%s)",
                    pos.symbol, pos.direction.value, exit_price, pnl,
                    "SL" if hit_sl else "TP",
                )
            else:
                still_open.append(pos)

        self.open_positions = still_open
        return newly_closed

    def get_equity(self, prices: dict[str, float] | None = None) -> float:
        """Calculate total equity including unrealized P&L."""
        if not prices:
            return self.cash

        unrealized = 0.0
        for pos in self.open_positions:
            price = prices.get(pos.symbol)
            if price is not None:
                direction_mult = 1.0 if pos.direction == SignalDirection.LONG else -1.0
                unrealized += direction_mult * (price - pos.entry_price) * pos.size
        return self.cash + unrealized

    @property
    def open_count(self) -> int:
        return len(self.open_positions)

    @property
    def win_rate(self) -> float:
        if not self.closed_trades:
            return 0.0
        wins = sum(1 for t in self.closed_trades if t.pnl > 0)
        return wins / len(self.closed_trades)

    @property
    def profit_factor(self) -> float:
        gross_profit = sum(t.pnl for t in self.closed_trades if t.pnl > 0)
        gross_loss = abs(sum(t.pnl for t in self.closed_trades if t.pnl < 0))
        return gross_profit / gross_loss if gross_loss > 0 else float("inf")

    @property
    def max_drawdown(self) -> float:
        """Calculate max drawdown from closed trade equity curve."""
        if not self.closed_trades:
            return 0.0
        equity = self.initial_capital
        peak = equity
        max_dd = 0.0
        for trade in self.closed_trades:
            equity += trade.pnl
            peak = max(peak, equity)
            dd = (peak - equity) / peak if peak > 0 else 0
            max_dd = max(max_dd, dd)
        return max_dd

    def summary(self) -> dict[str, Any]:
        """Get trading summary statistics."""
        total_trades = len(self.closed_trades)
        wins = sum(1 for t in self.closed_trades if t.pnl > 0)
        losses = sum(1 for t in self.closed_trades if t.pnl <= 0)
        total_pnl = sum(t.pnl for t in self.closed_trades)

        return {
            "initial_capital": self.initial_capital,
            "final_equity": self.get_equity(),
            "total_pnl": total_pnl,
            "total_return": total_pnl / self.initial_capital if self.initial_capital > 0 else 0,
            "total_trades": total_trades,
            "wins": wins,
            "losses": losses,
            "win_rate": self.win_rate,
            "profit_factor": self.profit_factor,
            "max_drawdown": self.max_drawdown,
            "open_positions": self.open_count,
            "consecutive_losses": self.consecutive_losses,
        }