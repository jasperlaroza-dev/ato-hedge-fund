"""Circuit Breaker — halts trading on drawdown, loss, or inactivity.

Adapted from ATO's circuit_breaker.py. This is the first line of defense:
if the circuit breaker is OPEN, no new positions are opened regardless of
signal quality. Position management (trailing stops, closes) continues.

States:
    CLOSED   — normal trading
    OPEN     — trading halted (cooldown period)
    HALF_OPEN — testing (one trade allowed, then re-evaluated)

Trip conditions:
    - Daily drawdown limit exceeded
    - Open drawdown limit exceeded
    - Daily loss limit ($ amount) exceeded
    - Max consecutive losses reached
    - Manual trip
    - Inactivity timeout (no trading for N hours)
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Any

logger = logging.getLogger("ato_hedge_fund.circuit_breaker")


@dataclass
class CircuitBreakerState:
    state: str = "closed"          # closed | open | half_open
    daily_high: float = 0.0
    last_trip_reason: str = ""
    last_trip_at: str = ""
    manual_trip: bool = False
    last_check_date: str = ""
    half_open_tested: bool = False
    last_activity_at: str = ""
    inactivity_timeout_hours: float = 24.0


class CircuitBreaker:
    """Halt trading when daily drawdown, consecutive losses, or daily loss limit exceeded."""

    def __init__(
        self,
        state_file: str | Path,
        daily_drawdown_limit: float = 0.05,
        cooldown_minutes: int = 30,
        inactivity_timeout_hours: float = 24.0,
        open_drawdown_limit: float = 0.08,
        daily_loss_limit: float = 500.0,
        max_consecutive_losses: int = 5,
    ) -> None:
        self.state_file = Path(state_file)
        self.daily_drawdown_limit = daily_drawdown_limit
        self.cooldown_minutes = cooldown_minutes
        self.inactivity_timeout_hours = inactivity_timeout_hours
        self.open_drawdown_limit = open_drawdown_limit
        self.daily_loss_limit = daily_loss_limit
        self.max_consecutive_losses = max_consecutive_losses

        self._state = self._load_state()

    def _load_state(self) -> CircuitBreakerState:
        if self.state_file.exists():
            try:
                data = json.loads(self.state_file.read_text())
                return CircuitBreakerState(**data)
            except Exception as e:
                logger.warning("Failed to load circuit breaker state: %s", e)
        return CircuitBreakerState()

    def _save_state(self) -> None:
        self.state_file.parent.mkdir(parents=True, exist_ok=True)
        self.state_file.write_text(json.dumps(asdict(self._state), indent=2))

    def _now(self) -> str:
        return datetime.now(timezone.utc).isoformat()

    def _today(self) -> str:
        return datetime.now(timezone.utc).strftime("%Y-%m-%d")

    def can_trade(self) -> bool:
        """Check if new positions can be opened."""
        self._check_cooldown()
        self._check_inactivity()
        result = self._state.state in ("closed", "half_open")
        if self._state.state == "half_open" and self._state.half_open_tested:
            result = False
        self._save_state()
        return result

    def _check_cooldown(self) -> None:
        """Move from OPEN -> HALF_OPEN -> CLOSED based on cooldown."""
        if self._state.state == "open" and self._state.last_trip_at:
            trip_time = datetime.fromisoformat(self._state.last_trip_at)
            elapsed = (datetime.now(timezone.utc) - trip_time).total_seconds() / 60
            if elapsed >= self.cooldown_minutes:
                self._state.state = "half_open"
                self._state.half_open_tested = False
                logger.info("Circuit breaker -> HALF_OPEN (cooldown elapsed)")

    def _check_inactivity(self) -> None:
        """Trip on inactivity timeout."""
        if self._state.state == "closed" and self._state.last_activity_at:
            last = datetime.fromisoformat(self._state.last_activity_at)
            elapsed_hours = (datetime.now(timezone.utc) - last).total_seconds() / 3600
            if elapsed_hours >= self.inactivity_timeout_hours:
                self._trip("inactivity_timeout")
                logger.warning(
                    "Circuit breaker tripped: inactivity %.1f hours", elapsed_hours
                )

    def record_activity(self) -> None:
        """Record that trading activity occurred."""
        self._state.last_activity_at = self._now()
        self._save_state()

    def _trip(self, reason: str) -> None:
        self._state.state = "open"
        self._state.last_trip_reason = reason
        self._state.last_trip_at = self._now()
        logger.warning("Circuit breaker TRIPPED: %s", reason)
        self._save_state()

    def manual_trip(self) -> None:
        """Manually halt trading."""
        self._state.manual_trip = True
        self._trip("manual")

    def manual_reset(self) -> None:
        """Manually reset the circuit breaker."""
        self._state.state = "closed"
        self._state.manual_trip = False
        self._state.half_open_tested = False
        self._state.last_trip_reason = ""
        self._state.last_trip_at = ""
        self._state.daily_high = 0.0
        self._save_state()
        logger.info("Circuit breaker manually reset")

    def record_trade_result(
        self,
        pnl: float,
        equity: float,
        consecutive_losses: int = 0,
    ) -> None:
        """Record trade outcome and check trip conditions."""
        self.record_activity()

        # Daily high watermark
        today = self._today()
        if self._state.last_check_date != today:
            self._state.daily_high = equity  # seed with first equity of the day
            self._state.last_check_date = today

        self._state.daily_high = max(self._state.daily_high, equity)

        # Check daily drawdown
        if self._state.daily_high > 0:
            dd = (self._state.daily_high - equity) / self._state.daily_high
            if dd >= self.daily_drawdown_limit:
                self._trip(f"daily_drawdown {dd:.2%}")

        # Check daily loss limit
        if pnl < 0 and abs(pnl) >= self.daily_loss_limit:
            self._trip(f"daily_loss_limit ${abs(pnl):.2f}")

        # Check consecutive losses
        if consecutive_losses >= self.max_consecutive_losses:
            self._trip(f"consecutive_losses {consecutive_losses}")

        self._save_state()

    def record_open_drawdown(self, equity: float, peak_equity: float) -> None:
        """Check open (unrealized) drawdown against limit."""
        if peak_equity > 0:
            dd = (peak_equity - equity) / peak_equity
            if dd >= self.open_drawdown_limit:
                self._trip(f"open_drawdown {dd:.2%}")
                self._save_state()

    @property
    def state(self) -> CircuitBreakerState:
        return self._state

    def to_dict(self) -> dict[str, Any]:
        return asdict(self._state)
