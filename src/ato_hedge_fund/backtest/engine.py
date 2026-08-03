"""Backtest engine for ATO Hedge Fund.

Simulates the full pipeline on historical data. Uses the same signal
generation, combiner, and risk layer as live trading — ensuring backtest
results are representative of live performance.

Usage:
    from ato_hedge_fund.backtest.engine import BacktestEngine
    bt = BacktestEngine()
    result = bt.run(symbol="EURUSD=X", timeframe="15m")
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from ato_hedge_fund.pipeline.engine import HedgeFundEngine, EngineConfig
from ato_hedge_fund.risk.types import Signal, SignalDirection, Position

logger = logging.getLogger("ato_hedge_fund.backtest")


@dataclass
class BacktestResult:
    """Backtest performance metrics."""
    symbol: str
    timeframe: str
    initial_capital: float
    final_equity: float
    total_return: float
    total_trades: int
    wins: int
    losses: int
    win_rate: float
    profit_factor: float
    max_drawdown: float
    sharpe_ratio: float
    trades: list[dict] = field(default_factory=list)

    def summary(self) -> str:
        return (
            f"=== Backtest: {self.symbol} {self.timeframe} ===\n"
            f"Capital: {self.initial_capital:.2f} → {self.final_equity:.2f} "
            f"({self.total_return:+.2%})\n"
            f"Trades: {self.total_trades} | Win rate: {self.win_rate:.1%}\n"
            f"Profit factor: {self.profit_factor:.2f} | "
            f"Max DD: {self.max_drawdown:.2%}\n"
            f"Sharpe: {self.sharpe_ratio:.2f}"
        )


class BacktestEngine:
    """Simulates the hedge fund pipeline on historical candle data.

    Uses the same HedgeFundEngine for signal generation and risk management,
    ensuring consistency between backtest and live performance.
    """

    def __init__(
        self,
        config: EngineConfig | None = None,
        initial_capital: float = 10000.0,
    ) -> None:
        self.config = config or EngineConfig()
        self.initial_capital = initial_capital
        self.engine = HedgeFundEngine(config=self.config)
        self.engine.broker_equities = []

    def run(
        self,
        symbol: str,
        timeframe: str = "15m",
        df: pd.DataFrame | None = None,
        data_fetcher: Any = None,
    ) -> BacktestResult:
        """Run a backtest on historical data.

        Args:
            symbol: Trading symbol
            timeframe: Bar timeframe
            df: Historical OHLCV data (or None to use data_fetcher)
            data_fetcher: Object with get_candles() method

        Returns:
            BacktestResult with performance metrics.
        """
        if df is None and data_fetcher is not None:
            df = data_fetcher.get_candles(symbol, timeframe=timeframe)

        if df is None or len(df) < 100:
            return BacktestResult(
                symbol=symbol, timeframe=timeframe,
                initial_capital=self.initial_capital,
                final_equity=self.initial_capital,
                total_return=0.0, total_trades=0, wins=0, losses=0,
                win_rate=0.0, profit_factor=0.0,
                max_drawdown=0.0, sharpe_ratio=0.0,
            )

        # Initialize
        equity = self.initial_capital
        peak_equity = equity
        max_dd = 0.0
        trades: list[dict] = []
        position: Position | None = None
        consecutive_losses = 0
        equity_curve = []

        # Walk through bars
        for i in range(100, len(df)):
            window = df.iloc[:i + 1]

            # Update equity for open position
            if position is not None:
                current_price = window["close"].iloc[-1]
                direction_mult = 1.0 if position.direction == SignalDirection.LONG else -1.0
                unrealized = direction_mult * (current_price - position.entry_price) * position.size

                # Check stop loss / take profit
                hit_sl = (direction_mult == 1 and current_price <= position.stop_loss) or \
                         (direction_mult == -1 and current_price >= position.stop_loss)
                hit_tp = (direction_mult == 1 and current_price >= position.take_profit) or \
                        (direction_mult == -1 and current_price <= position.take_profit)

                if hit_sl or hit_tp:
                    pnl = direction_mult * (
                        (position.stop_loss if hit_sl else position.take_profit)
                        - position.entry_price
                    ) * position.size
                    equity += pnl
                    trades.append({
                        "symbol": symbol,
                        "direction": position.direction.value,
                        "entry": position.entry_price,
                        "exit": position.stop_loss if hit_sl else position.take_profit,
                        "pnl": pnl,
                        "result": "win" if pnl > 0 else "loss",
                    })
                    if pnl > 0:
                        consecutive_losses = 0
                    else:
                        consecutive_losses += 1
                    position = None
            else:
                # Try to generate a signal
                # Update engine equity
                self.engine.broker_equities = [_make_equity(equity)]

                # Run signal generation on the window
                class WindowFetcher:
                    def __init__(self, df):
                        self.df = df
                    def get_candles(self, sym):
                        return self.df

                fetcher = WindowFetcher(window)
                signals = self.engine.run_cycle(
                    symbols=[symbol],
                    data_fetcher=fetcher,
                )

                if signals:
                    sig = signals[0]
                    stop_distance = abs(sig.entry - sig.stop_loss)
                    if stop_distance > 0:
                        risk_amount = equity * self.config.risk_per_trade
                        size = risk_amount / stop_distance
                        position = Position(
                            symbol=symbol,
                            direction=sig.direction,
                            size=size,
                            entry_price=sig.entry,
                            stop_loss=sig.stop_loss,
                            take_profit=sig.take_profit,
                            strategy=sig.strategy,
                        )

            # Track drawdown
            peak_equity = max(peak_equity, equity)
            dd = (peak_equity - equity) / peak_equity if peak_equity > 0 else 0
            max_dd = max(max_dd, dd)
            equity_curve.append(equity)

        # Calculate metrics
        total_trades = len(trades)
        wins = sum(1 for t in trades if t["result"] == "win")
        losses = sum(1 for t in trades if t["result"] == "loss")
        win_rate = wins / total_trades if total_trades > 0 else 0

        gross_profit = sum(t["pnl"] for t in trades if t["pnl"] > 0)
        gross_loss = abs(sum(t["pnl"] for t in trades if t["pnl"] < 0))
        profit_factor = gross_profit / gross_loss if gross_loss > 0 else float("inf")

        total_return = (equity - self.initial_capital) / self.initial_capital

        # Sharpe ratio (simplified)
        if len(equity_curve) > 1:
            returns = pd.Series(equity_curve).pct_change().dropna()
            sharpe = returns.mean() / returns.std() * np.sqrt(252) if returns.std() > 0 else 0
        else:
            sharpe = 0.0

        return BacktestResult(
            symbol=symbol,
            timeframe=timeframe,
            initial_capital=self.initial_capital,
            final_equity=equity,
            total_return=total_return,
            total_trades=total_trades,
            wins=wins,
            losses=losses,
            win_rate=win_rate,
            profit_factor=profit_factor,
            max_drawdown=max_dd,
            sharpe_ratio=sharpe,
            trades=trades,
        )


def _make_equity(equity: float):
    """Create a BrokerEquity without importing the class (avoid circular import)."""
    from ato_hedge_fund.risk.types import BrokerEquity
    from datetime import datetime, timezone
    return BrokerEquity(broker="paper", equity=equity, currency="USD")
