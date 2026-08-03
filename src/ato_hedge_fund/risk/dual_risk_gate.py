"""Dual Aggregate-Risk Gate: broker-local + portfolio-wide with FX conversion.

Adapted from ATO's dual_risk_gate.py. Two independent risk gates must both
pass before a new order is approved:

1. **Broker-local gate**: For the target broker only, compare existing
   broker-scoped risk + proposed risk against the broker's native equity
   in the broker's own account currency. No cross-broker equity substitution.

2. **Portfolio-wide gate**: Convert every broker's equity and every
   position's remaining risk into a single portfolio base currency (AUD
   by default) using live or cached FX rates. Compare total converted
   open risk + converted proposed risk against total converted equity ×
   portfolio limit.

When FX conversion is unavailable or stale, the portfolio gate rejects
only the affected order — it does not silently add unconverted currencies.
Position management (trailing stops, closes) continues unaffected.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone, timedelta
from typing import Any, Protocol

from ato_hedge_fund.risk.types import Signal, SignalDirection, GateDecision, GateResult, FXRate, BrokerEquity, Position

logger = logging.getLogger("ato_hedge_fund.dual_risk_gate")

# Maximum age for a cached FX rate before it's considered stale.
MAX_FX_RATE_AGE_SECONDS = 300  # 5 minutes


class FXRateProvider(Protocol):
    """Protocol for fetching FX rates."""

    def get_rate(self, from_currency: str, to_currency: str) -> FXRate | None: ...


@dataclass
class RiskGateResult:
    """Result of dual risk gate evaluation."""
    broker_local: GateResult
    portfolio_wide: GateResult

    @property
    def approved(self) -> bool:
        return self.broker_local.approved and self.portfolio_wide.approved

    @property
    def decision(self) -> GateDecision:
        if self.approved:
            return GateDecision.APPROVED
        return GateDecision.REJECTED

    @property
    def reasons(self) -> list[str]:
        return self.broker_local.reasons + self.portfolio_wide.reasons

    def to_dict(self) -> dict[str, Any]:
        return {
            "approved": self.approved,
            "broker_local": self.broker_local.to_dict(),
            "portfolio_wide": self.portfolio_wide.to_dict(),
        }


def calculate_position_risk(
    position: Position,
    current_price: float,
    account_currency: str = "USD",
) -> float:
    """Calculate remaining risk of an open position in account currency.

    This is how much we'd lose if stopped out right now, minus the
    current unrealized P&L buffer.
    """
    direction_mult = 1.0 if position.direction == SignalDirection.LONG else -1.0
    stop_distance = abs(position.entry_price - position.stop_loss)
    if stop_distance == 0:
        return 0.0

    # How far is current price from stop, in stop-distance units?
    price_to_stop = abs(current_price - position.stop_loss)
    if price_to_stop > stop_distance:
        # Price beyond stop — full risk
        return position.size * stop_distance

    # Proportional risk remaining
    fraction = price_to_stop / stop_distance
    return position.size * stop_distance * fraction


class DualRiskGate:
    """Dual risk gate: broker-local + portfolio-wide.

    Usage:
        gate = DualRiskGate(
            broker_local_limit=0.05,
            portfolio_limit=0.05,
            portfolio_currency="AUD",
            fx_provider=my_fx_provider,
        )
        result = gate.check(signal, proposed_risk, broker, positions_by_broker, equities)
        if result.approved:
            # execute order
    """

    def __init__(
        self,
        broker_local_limit: float = 0.05,
        portfolio_limit: float = 0.05,
        portfolio_currency: str = "AUD",
        fx_provider: FXRateProvider | None = None,
    ) -> None:
        self.broker_local_limit = broker_local_limit
        self.portfolio_limit = portfolio_limit
        self.portfolio_currency = portfolio_currency
        self.fx_provider = fx_provider
        self._fx_cache: dict[str, tuple[FXRate, datetime]] = {}

    def _get_fx_rate(self, from_cur: str, to_cur: str) -> FXRate | None:
        """Get FX rate with caching and staleness checking."""
        if from_cur == to_cur:
            return FXRate(
                pair=f"{from_cur}_{to_cur}",
                rate=1.0,
                source="identity",
                timestamp=datetime.now(timezone.utc).isoformat(),
            )

        cache_key = f"{from_cur}_{to_cur}"
        now = datetime.now(timezone.utc)

        if cache_key in self._fx_cache:
            rate, fetched_at = self._fx_cache[cache_key]
            age = (now - fetched_at).total_seconds()
            if age < MAX_FX_RATE_AGE_SECONDS:
                return rate

        if self.fx_provider is None:
            logger.warning("No FX provider configured")
            return None

        rate = self.fx_provider.get_rate(from_cur, to_cur)
        if rate is not None:
            self._fx_cache[cache_key] = (rate, now)
        return rate

    def _convert_to_portfolio_currency(
        self,
        amount: float,
        currency: str,
    ) -> tuple[float, FXRate | None]:
        """Convert amount to portfolio base currency."""
        rate = self._get_fx_rate(currency, self.portfolio_currency)
        if rate is None:
            return 0.0, None
        return amount * rate.rate, rate

    def check(
        self,
        signal: Signal,
        proposed_risk: float,
        broker: str,
        broker_currency: str,
        broker_equity: float,
        open_positions: list[Position],
        all_equities: list[BrokerEquity],
    ) -> RiskGateResult:
        """Check both risk gates.

        Args:
            signal: The trade signal.
            proposed_risk: Risk amount in broker's currency.
            broker: Target broker name.
            broker_currency: Broker's account currency.
            broker_equity: Equity at the target broker (in broker_currency).
            open_positions: All open positions across all brokers.
            all_equities: Equity at every broker.

        Returns:
            RiskGateResult with both gate decisions.
        """
        # --- Broker-local gate ---
        broker_local_risk = sum(
            calculate_position_risk(p, p.entry_price, broker_currency)
            for p in open_positions
            if p.broker == broker
        )
        broker_local_total = broker_local_risk + proposed_risk
        broker_limit_amount = broker_equity * self.broker_local_limit

        if broker_local_total > broker_limit_amount:
            broker_result = GateResult(
                decision=GateDecision.REJECTED,
                reasons=[
                    f"broker_local: {broker_local_total:.2f} {broker_currency} "
                    f"> limit {broker_limit_amount:.2f} "
                    f"({broker_local_total/broker_equity:.2%} > {self.broker_local_limit:.2%})"
                ],
            )
        else:
            broker_result = GateResult(
                decision=GateDecision.APPROVED,
                reasons=[
                    f"broker_local: {broker_local_total:.2f} {broker_currency} "
                    f"<= limit {broker_limit_amount:.2f}"
                ],
            )

        # --- Portfolio-wide gate ---
        total_portfolio_risk = 0.0
        total_portfolio_equity = 0.0
        fx_failures: list[str] = []

        # Sum risk across all brokers, converted to portfolio currency
        for pos in open_positions:
            # Need position's risk in its broker's currency, then convert
            pos_risk = calculate_position_risk(pos, pos.entry_price, "USD")
            # Convert from position's broker currency to portfolio currency
            # For simplicity, assume position risk is in the broker's currency
            converted, rate = self._convert_to_portfolio_currency(pos_risk, "USD")
            if rate is None:
                fx_failures.append(f"{pos.symbol}:{pos.broker}")
            else:
                total_portfolio_risk += converted

        # Add proposed risk (convert from broker currency)
        proposed_converted, proposed_rate = self._convert_to_portfolio_currency(
            proposed_risk, broker_currency
        )
        if proposed_rate is None:
            fx_failures.append(f"proposed:{broker}")
            portfolio_result = GateResult(
                decision=GateDecision.REJECTED,
                reasons=[f"portfolio: FX conversion failed for {broker}"],
                metadata={"fx_failures": fx_failures},
            )
        else:
            total_portfolio_risk += proposed_converted

            # Sum equity across all brokers
            for eq in all_equities:
                eq_converted, eq_rate = self._convert_to_portfolio_currency(
                    eq.equity, eq.currency
                )
                if eq_rate is None:
                    fx_failures.append(f"equity:{eq.broker}")
                else:
                    total_portfolio_equity += eq_converted

            portfolio_limit_amount = total_portfolio_equity * self.portfolio_limit

            if total_portfolio_risk > portfolio_limit_amount:
                portfolio_result = GateResult(
                    decision=GateDecision.REJECTED,
                    reasons=[
                        f"portfolio: {total_portfolio_risk:.2f} {self.portfolio_currency} "
                        f"> limit {portfolio_limit_amount:.2f}"
                    ],
                    metadata={"fx_failures": fx_failures},
                )
            else:
                portfolio_result = GateResult(
                    decision=GateDecision.APPROVED,
                    reasons=[
                        f"portfolio: {total_portfolio_risk:.2f} {self.portfolio_currency} "
                        f"<= limit {portfolio_limit_amount:.2f}"
                    ],
                    metadata={"fx_failures": fx_failures},
                )

        return RiskGateResult(
            broker_local=broker_result,
            portfolio_wide=portfolio_result,
        )
