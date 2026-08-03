"""Kelly Criterion position sizer.

Adapted from ATO's kelly_sizer.py. Uses half-Kelly with a cap based on
configured risk_per_trade. Backed by strategy ledger for win-rate/payoff
estimation.

The Kelly fraction is: f = (p*b - q) / b
where:
    p = probability of winning
    b = win/loss payoff ratio
    q = 1 - p

We use half-Kelly (f/2) for safety, capped at risk_per_trade from config.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Any

from ato_hedge_fund.risk.types import Signal, SignalDirection

logger = logging.getLogger("ato_hedge_fund.kelly_sizer")


@dataclass
class KellyResult:
    """Result of Kelly position sizing."""
    size: float              # position size in units
    risk_pct: float          # fraction of equity risked
    kelly_fraction: float    # raw Kelly fraction (before half + cap)
    method: str              # "kelly" | "fixed" | "fallback"
    info: dict[str, Any] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "size": self.size,
            "risk_pct": self.risk_pct,
            "kelly_fraction": self.kelly_fraction,
            "method": self.method,
            "info": self.info or {},
        }


class KellySizer:
    """Half-Kelly position sizer.

    Estimates win probability and payoff ratio from strategy history,
    then applies half-Kelly capped at the configured risk_per_trade.
    """

    def __init__(
        self,
        risk_per_trade: float = 0.025,
        max_risk_pct: float = 0.05,
        min_trades_for_kelly: int = 10,
        fallback_risk_pct: float = 0.01,
    ) -> None:
        self.risk_per_trade = risk_per_trade
        self.max_risk_pct = max_risk_pct
        self.min_trades_for_kelly = min_trades_for_kelly
        self.fallback_risk_pct = fallback_risk_pct

    def size_position(
        self,
        signal: Signal,
        equity: float,
        entry: float,
        stop: float,
        account_currency: str = "USD",
        strategy_history: dict[str, Any] | None = None,
    ) -> tuple[float, KellyResult]:
        """Size a position using half-Kelly criterion.

        Args:
            signal: The trade signal.
            equity: Account equity in account_currency.
            entry: Entry price.
            stop: Stop loss price.
            account_currency: Account currency for FX conversion.
            strategy_history: Dict with 'win_rate', 'avg_win', 'avg_loss'.

        Returns:
            Tuple of (size_in_units, KellyResult).
        """
        stop_distance = abs(entry - stop)
        if stop_distance == 0 or equity <= 0:
            logger.warning("Invalid entry/stop/equity for Kelly sizing")
            return 0.0, KellyResult(0.0, 0.0, 0.0, "fallback",
                                    {"reason": "invalid_inputs"})

        # Try Kelly if we have enough history
        if strategy_history and len(strategy_history.get("trades", [])) >= self.min_trades_for_kelly:
            kelly_f = self._compute_kelly(strategy_history)
            risk_pct = min(kelly_f / 2.0, self.risk_per_trade)  # half-Kelly, capped
            method = "kelly"
        else:
            kelly_f = 0.0
            risk_pct = self.fallback_risk_pct
            method = "fallback"

        risk_pct = min(risk_pct, self.max_risk_pct)

        # Position size = (equity * risk_pct) / stop_distance
        risk_amount = equity * risk_pct
        size = risk_amount / stop_distance

        info = {
            "equity": equity,
            "stop_distance": stop_distance,
            "risk_amount": risk_amount,
            "strategy_history_available": strategy_history is not None,
            "kelly_raw": kelly_f,
        }

        logger.debug(
            "Kelly sizing: method=%s risk_pct=%.4f size=%.4f kelly_f=%.4f",
            method, risk_pct, size, kelly_f
        )

        return size, KellyResult(size, risk_pct, kelly_f, method, info)

    def _compute_kelly(self, history: dict[str, Any]) -> float:
        """Compute Kelly fraction from strategy history.

        Args:
            history: Dict with trades list containing pnl values.

        Returns:
            Kelly fraction (0 to 1, negative = no trade).
        """
        trades = history.get("trades", [])
        if len(trades) < self.min_trades_for_kelly:
            return 0.0

        pnls = [t.get("pnl", 0) if isinstance(t, dict) else t for t in trades]
        wins = [p for p in pnls if p > 0]
        losses = [p for p in pnls if p < 0]

        if not wins or not losses:
            return 0.0

        p = len(wins) / len(pnls)
        q = 1.0 - p
        avg_win = sum(wins) / len(wins)
        avg_loss = abs(sum(losses) / len(losses))

        if avg_loss == 0:
            return 0.0

        b = avg_win / avg_loss  # payoff ratio
        kelly_f = (p * b - q) / b

        # Clamp to [0, 1]
        return max(0.0, min(1.0, kelly_f))
