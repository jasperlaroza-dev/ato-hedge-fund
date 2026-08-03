"""Pre-Trade Gate — deterministic signal filtering before execution.

Adapted from ATO's pre_trade_gate.py. This is a passive, stateless filter
that evaluates every signal before it reaches position sizing or the
dual risk gate. The gate is:
    - Passive: never executes trades or modifies signals
    - Stateless: same inputs always produce the same output
    - Serializable: gate config is part of the backtest config_hash
    - Composable: multiple rules chained with AND/OR semantics

Shadow mode: runs alongside live without blocking, for A/B comparison.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from ato_hedge_fund.risk.types import Signal, GateDecision, GateResult

logger = logging.getLogger("ato_hedge_fund.pre_trade_gate")


class GateRule(ABC):
    """Abstract rule for the pre-trade gate."""

    @property
    @abstractmethod
    def name(self) -> str: ...

    @abstractmethod
    def evaluate(self, signal: Signal, context: dict[str, Any] | None = None) -> bool:
        """Return True if the signal passes this rule."""
        ...


class MinScoreRule(GateRule):
    """Require signal score >= threshold."""

    def __init__(self, min_score: float = 70.0) -> None:
        self._min_score = min_score

    @property
    def name(self) -> str:
        return "min_score"

    def evaluate(self, signal: Signal, context: dict[str, Any] | None = None) -> bool:
        return signal.score >= self._min_score


class MinConfidenceRule(GateRule):
    """Require signal confidence >= threshold."""

    def __init__(self, min_confidence: float = 0.6) -> None:
        self._min_confidence = min_confidence

    @property
    def name(self) -> str:
        return "min_confidence"

    def evaluate(self, signal: Signal, context: dict[str, Any] | None = None) -> bool:
        return signal.confidence >= self._min_confidence


class MinRRRule(GateRule):
    """Require minimum risk-reward ratio."""

    def __init__(self, min_rr: float = 1.5) -> None:
        self._min_rr = min_rr

    @property
    def name(self) -> str:
        return "min_rr"

    def evaluate(self, signal: Signal, context: dict[str, Any] | None = None) -> bool:
        return signal.rr_ratio >= self._min_rr


class MaxConcurrentPositionsRule(GateRule):
    """Reject if too many positions already open."""

    def __init__(self, max_positions: int = 4) -> None:
        self._max_positions = max_positions

    @property
    def name(self) -> str:
        return "max_concurrent_positions"

    def evaluate(self, signal: Signal, context: dict[str, Any] | None = None) -> bool:
        open_count = (context or {}).get("open_positions_count", 0)
        return open_count < self._max_positions


class MaxPerSymbolRule(GateRule):
    """Reject if too many positions on same symbol."""

    def __init__(self, max_per_symbol: int = 2) -> None:
        self._max = max_per_symbol

    @property
    def name(self) -> str:
        return "max_per_symbol"

    def evaluate(self, signal: Signal, context: dict[str, Any] | None = None) -> bool:
        symbol_count = (context or {}).get("symbol_positions_count", {}).get(
            signal.symbol, 0
        )
        return symbol_count < self._max


class PreTradeGate:
    """Composable pre-trade gate with shadow mode support.

    Usage:
        gate = PreTradeGate(rules=[MinScoreRule(70), MinRRRule(1.5)], mode="all")
        result = gate.evaluate(signal, context={"open_positions_count": 2})
        if result.approved:
            # proceed to Kelly sizing
    """

    def __init__(
        self,
        rules: list[GateRule] | None = None,
        mode: str = "all",  # "all" (AND) or "any" (OR)
        shadow: bool = False,
        fail_closed: bool = True,
    ) -> None:
        self.rules = rules or []
        self.mode = mode
        self.shadow = shadow  # if True, never reject (just log)
        self.fail_closed = fail_closed

    def evaluate(
        self,
        signal: Signal,
        context: dict[str, Any] | None = None,
    ) -> GateResult:
        """Evaluate signal against all rules."""
        if not self.rules:
            return GateResult(decision=GateDecision.APPROVED, reasons=["no_rules"])

        passed = []
        failed = []

        for rule in self.rules:
            try:
                if rule.evaluate(signal, context):
                    passed.append(rule.name)
                else:
                    failed.append(rule.name)
            except Exception as e:
                logger.error("Gate rule %s raised: %s", rule.name, e)
                if self.fail_closed:
                    failed.append(f"{rule.name}:error")
                else:
                    passed.append(f"{rule.name}:error_skip")

        all_passed = len(failed) == 0
        any_passed = len(passed) > 0

        if self.mode == "all":
            decision_logic = all_passed
        else:
            decision_logic = any_passed

        if decision_logic:
            return GateResult(
                decision=GateDecision.APPROVED,
                reasons=[f"passed: {', '.join(passed)}"],
                score=signal.score,
                approved_signal=signal,
            )
        elif self.shadow:
            return GateResult(
                decision=GateDecision.APPROVED,  # shadow mode: don't block
                reasons=[f"shadow: failed {' '.join(failed)}"],
                score=signal.score,
                approved_signal=signal,
                metadata={"shadow_failed": failed},
            )
        else:
            return GateResult(
                decision=GateDecision.REJECTED,
                reasons=[f"failed: {' '.join(failed)}"],
                score=signal.score,
            )
