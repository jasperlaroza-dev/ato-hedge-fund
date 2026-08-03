"""Signal Combiner — fuses pattern, agent, and factor signals into one.

This is the core of ATO Hedge Fund: it takes signals from three sources,
weights them, and produces a single unified Signal that flows through
the risk layer.

Weights (configurable):
    patterns:  50% — ICT/SMC patterns (primary, deterministic)
    agents:    30% — LLM investor persona agents (macro thesis overlay)
    factors:   20% — Quant factor zoo (statistical confluence)

The combiner:
1. Normalizes each source to a [-1, 1] conviction score
2. Weight-averages them
3. Converts the composite score to a Signal with direction, confidence, and score
4. Sets entry/SL/TP from the pattern signal (if available) or agent key levels
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

from ato_hedge_fund.risk.types import Signal, SignalDirection

logger = logging.getLogger("ato_hedge_fund.combiner")


class SignalCombiner:
    """Combine signals from patterns, agents, and factors into one unified signal.

    Usage:
        combiner = SignalCombiner(
            pattern_weight=0.5,
            agent_weight=0.3,
            factor_weight=0.2,
        )
        signal = combiner.combine(
            pattern_signal=pattern_sig,
            agent_contributions=agent_contribs,
            factor_score=factor_df,
            symbol="EURUSD=X",
        )
    """

    def __init__(
        self,
        pattern_weight: float = 0.5,
        agent_weight: float = 0.3,
        factor_weight: float = 0.2,
        min_composite_confidence: float = 0.5,
        min_composite_score: float = 70.0,
    ) -> None:
        total = pattern_weight + agent_weight + factor_weight
        self.pattern_weight = pattern_weight / total
        self.agent_weight = agent_weight / total
        self.factor_weight = factor_weight / total
        self.min_confidence = min_composite_confidence
        self.min_score = min_composite_score

    def combine(
        self,
        pattern_signal: Signal | None,
        agent_contributions: list | None,
        factor_score: pd.DataFrame | None,
        symbol: str,
        current_price: float = 0.0,
        strategy: str = "",
    ) -> Signal | None:
        """Combine all signal sources into one unified Signal.

        Args:
            pattern_signal: Signal from PatternDetector (or None if no pattern)
            agent_contributions: List of SignalContribution from agents
            factor_score: Composite factor score DataFrame (or None)
            symbol: Trading symbol
            current_price: Current market price (for fallback entry)
            strategy: Strategy name

        Returns:
            Unified Signal, or None if no source has a signal.
        """
        pattern_score = self._score_pattern(pattern_signal)
        agent_score, agent_levels = self._score_agents(agent_contributions, symbol)
        factor_val = self._score_factors(factor_score)

        # Weighted composite
        composite = (
            pattern_score * self.pattern_weight
            + agent_score * self.agent_weight
            + factor_val * self.factor_weight
        )

        # Determine direction
        if composite > 0.1:
            direction = SignalDirection.LONG
        elif composite < -0.1:
            direction = SignalDirection.SHORT
        else:
            return None  # No clear signal

        confidence = min(abs(composite), 1.0)
        score = abs(composite) * 100

        if confidence < self.min_confidence or score < self.min_score:
            logger.debug(
                "Signal rejected: confidence=%.3f score=%.1f (min_conf=%.2f min_score=%.1f)",
                confidence, score, self.min_confidence, self.min_score,
            )
            return None

        # Build the unified signal
        if pattern_signal is not None:
            # Use pattern's entry/SL/TP (most precise)
            entry = pattern_signal.entry
            stop_loss = pattern_signal.stop_loss
            take_profit = pattern_signal.take_profit
            htf_sweep = pattern_signal.htf_sweep_level
            mtf_conf = pattern_signal.mtf_confirmation
            ltf_entry = pattern_signal.ltf_entry_type
            rationale = pattern_signal.rationale
        else:
            # Fallback: use agent levels or current price
            entry = agent_levels.get("entry", current_price)
            stop_loss = agent_levels.get("support", entry * 0.98)
            take_profit = agent_levels.get("resistance", entry * 1.02)
            htf_sweep = 0.0
            mtf_conf = ""
            ltf_entry = ""
            rationale = "Agent + factor signal (no pattern)"

        # Append agent/factor context to rationale
        if agent_contributions:
            agent_names = [c.agent_name for c in agent_contributions
                           if c.symbol == symbol and c.signal.value != "neutral"]
            if agent_names:
                rationale += f" | Agents: {', '.join(agent_names)}"

        return Signal(
            symbol=symbol,
            direction=direction,
            entry=entry,
            stop_loss=stop_loss,
            take_profit=take_profit,
            confidence=confidence,
            score=score,
            source="combined",
            strategy=strategy,
            rationale=rationale,
            htf_sweep_level=htf_sweep,
            mtf_confirmation=mtf_conf,
            ltf_entry_type=ltf_entry,
            metadata={
                "pattern_score": pattern_score,
                "agent_score": agent_score,
                "factor_score": factor_val,
                "weights": {
                    "pattern": self.pattern_weight,
                    "agent": self.agent_weight,
                    "factor": self.factor_weight,
                },
            },
        )

    def _score_pattern(self, signal: Signal | None) -> float:
        """Score pattern signal to [-1, 1]."""
        if signal is None:
            return 0.0
        if signal.direction == SignalDirection.LONG:
            return signal.confidence
        elif signal.direction == SignalDirection.SHORT:
            return -signal.confidence
        return 0.0

    def _score_agents(
        self,
        contributions: list | None,
        symbol: str,
    ) -> tuple[float, dict[str, float]]:
        """Score agent contributions to [-1, 1] and extract key levels."""
        if not contributions:
            return 0.0, {}

        relevant = [c for c in contributions if c.symbol == symbol]
        if not relevant:
            return 0.0, {}

        # Weight by agent registry weights
        from ato_hedge_fund.agents.prompts import AGENT_REGISTRY
        total_weight = 0.0
        weighted_score = 0.0
        levels = {}

        for contrib in relevant:
            agent_config = AGENT_REGISTRY.get(contrib.agent_name, {})
            weight = agent_config.get("default_weight", 0.2)

            if contrib.signal.value == "bullish":
                weighted_score += contrib.confidence * weight
            elif contrib.signal.value == "bearish":
                weighted_score -= contrib.confidence * weight

            total_weight += weight

            # Merge key levels
            for k, v in contrib.key_levels.items():
                if k not in levels and v is not None:
                    levels[k] = v

        return (weighted_score / total_weight if total_weight > 0 else 0.0), levels

    def _score_factors(self, factor_score: pd.DataFrame | None) -> float:
        """Score factor composite to [-1, 1]."""
        if factor_score is None or factor_score.empty:
            return 0.0

        # Get the latest value
        col = factor_score.columns[-1] if len(factor_score.columns) > 0 else 0
        latest = factor_score[col].iloc[-1] if len(factor_score) > 0 else 0.0

        # Clip to [-1, 1]
        return float(np.clip(latest, -1.0, 1.0))
