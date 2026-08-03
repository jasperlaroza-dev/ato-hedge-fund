"""Agent state for the multi-agent hedge fund.

Adapted from ai-hedge-fund's graph/state.py. Key difference: agents produce
structured SignalContribution objects, not free-form text. These feed into
the signal combiner with weights.

The state flows through a LangGraph:
    User Task → Director → [Analyst Agents] → Risk Reviewer → Signal Output
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Annotated

from ato_hedge_fund.risk.types import SignalDirection


class AgentSignal(str, Enum):
    """Agent recommendation."""
    BULLISH = "bullish"
    BEARISH = "bearish"
    NEUTRAL = "neutral"


@dataclass
class SignalContribution:
    """A single agent's contribution to the combined signal.

    Each agent produces a direction, confidence (0-1), and rationale.
    The signal combiner weights these by agent_weight and source_weight.
    """
    agent_name: str
    symbol: str
    signal: AgentSignal
    confidence: float = 0.0       # 0-1
    rationale: str = ""
    key_levels: dict[str, float] = field(default_factory=dict)  # support, resistance, pivot
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def direction(self) -> SignalDirection:
        if self.signal == AgentSignal.BULLISH:
            return SignalDirection.LONG
        elif self.signal == AgentSignal.BEARISH:
            return SignalDirection.SHORT
        return SignalDirection.NEUTRAL

    @property
    def score(self) -> float:
        """Score 0-100: confidence * 100, negative for bearish."""
        if self.signal == AgentSignal.BULLISH:
            return self.confidence * 100
        elif self.signal == AgentSignal.BEARISH:
            return -self.confidence * 100
        return 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "agent_name": self.agent_name,
            "symbol": self.symbol,
            "signal": self.signal.value,
            "confidence": self.confidence,
            "rationale": self.rationale,
            "key_levels": self.key_levels,
            "score": self.score,
        }


@dataclass
class AgentState:
    """State that flows through the LangGraph agent pipeline.

    This is the TypedDict equivalent for LangGraph compatibility,
    implemented as a dataclass for clarity.
    """
    # Input
    task: str = ""
    symbols: list[str] = field(default_factory=list)

    # Accumulated agent contributions
    contributions: list[SignalContribution] = field(default_factory=list)

    # Market data context (populated by data fetcher)
    market_data: dict[str, Any] = field(default_factory=dict)

    # Pattern context (from ATO's PatternDetector)
    pattern_context: dict[str, Any] = field(default_factory=dict)

    # Risk context (from ATO's risk layer)
    risk_context: dict[str, Any] = field(default_factory=dict)

    # Output
    final_signals: list[SignalContribution] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "task": self.task,
            "symbols": self.symbols,
            "contributions": [c.to_dict() for c in self.contributions],
            "final_signals": [s.to_dict() for s in self.final_signals],
            "errors": self.errors,
        }
