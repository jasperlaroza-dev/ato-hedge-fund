"""Core types for the risk layer.

Adapted from ATO's broker.py, dual_risk_gate.py, and pre_trade_gate.py.
These are the shared data structures that flow through the entire pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any


class SignalDirection(str, Enum):
    LONG = "long"
    SHORT = "short"
    NEUTRAL = "neutral"


class GateDecision(str, Enum):
    APPROVED = "approved"
    REJECTED = "rejected"
    DEFERRED = "deferred"


class RiskState(str, Enum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


@dataclass
class Signal:
    """Unified trade signal from any source (patterns, agents, factors).

    This is the canonical signal type that flows through the entire pipeline:
    generation -> pre-trade gate -> kelly sizer -> dual risk gate -> execution.
    """
    symbol: str
    direction: SignalDirection
    entry: float
    stop_loss: float
    take_profit: float
    confidence: float = 0.0          # 0-1, from signal source
    score: float = 0.0               # 0-100, gated score
    source: str = ""                 # "pattern" | "agent" | "factor" | "combined"
    strategy: str = ""               # strategy name
    rationale: str = ""              # human-readable explanation
    htf_sweep_level: float = 0.0
    mtf_confirmation: str = ""
    ltf_entry_type: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def risk_per_unit(self) -> float:
        """Absolute risk per unit (entry to stop distance)."""
        return abs(self.entry - self.stop_loss)

    @property
    def rr_ratio(self) -> float:
        """Risk-reward ratio."""
        if self.risk_per_unit == 0:
            return 0.0
        return abs(self.take_profit - self.entry) / self.risk_per_unit

    def to_dict(self) -> dict[str, Any]:
        return {
            "symbol": self.symbol,
            "direction": self.direction.value,
            "entry": self.entry,
            "stop_loss": self.stop_loss,
            "take_profit": self.take_profit,
            "confidence": self.confidence,
            "score": self.score,
            "source": self.source,
            "strategy": self.strategy,
            "rationale": self.rationale,
            "rr_ratio": self.rr_ratio,
            "metadata": self.metadata,
        }


@dataclass
class Position:
    """Open position state."""
    symbol: str
    direction: SignalDirection
    size: float
    entry_price: float
    stop_loss: float
    take_profit: float
    opened_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    broker: str = "paper"
    strategy: str = ""
    remaining_risk: float = 0.0     # current risk if stopped out now

    def to_dict(self) -> dict[str, Any]:
        return {
            "symbol": self.symbol,
            "direction": self.direction.value,
            "size": self.size,
            "entry_price": self.entry_price,
            "stop_loss": self.stop_loss,
            "take_profit": self.take_profit,
            "opened_at": self.opened_at.isoformat(),
            "broker": self.broker,
            "strategy": self.strategy,
            "remaining_risk": self.remaining_risk,
        }


@dataclass
class FXRate:
    """A single FX conversion rate with provenance."""
    pair: str           # e.g. "AUD_USD"
    rate: float          # multiplier: 1 unit of base = rate units of quote
    source: str          # "live_oanda", "cache", "fallback"
    timestamp: str       # ISO timestamp
    stale: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "pair": self.pair,
            "rate": self.rate,
            "source": self.source,
            "timestamp": self.timestamp,
            "stale": self.stale,
        }


@dataclass
class BrokerEquity:
    """Equity for a specific broker account."""
    broker: str
    equity: float
    currency: str
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    def to_dict(self) -> dict[str, Any]:
        return {
            "broker": self.broker,
            "equity": self.equity,
            "currency": self.currency,
            "timestamp": self.timestamp.isoformat(),
        }


@dataclass
class GateResult:
    """Result of a pre-trade gate evaluation."""
    decision: GateDecision
    reasons: list[str] = field(default_factory=list)
    score: float = 0.0
    approved_signal: Signal | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def approved(self) -> bool:
        return self.decision == GateDecision.APPROVED

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision": self.decision.value,
            "reasons": self.reasons,
            "score": self.score,
            "approved": self.approved,
            "metadata": self.metadata,
        }
