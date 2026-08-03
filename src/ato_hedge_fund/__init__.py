"""ATO Hedge Fund — institutional-grade autonomous hedge fund.

Combines:
    - ATO's risk engine (dual risk gate, Kelly, circuit breaker, pre-trade gate)
    - ai-hedge-fund's multi-agent architecture (LangGraph investor personas)
    - Vibe-Trading's factor zoo (450 quant factors adapted for intraday)
    - ATO's ICT/SMC pattern detection (FVG, OB, breakers, liquidity sweeps)

Usage:
    from ato_hedge_fund import HedgeFundEngine, EngineConfig

    engine = HedgeFundEngine()
    signals = engine.run_cycle(symbols=["EURUSD=X", "BTCUSDT"])
"""

__version__ = "0.1.0"

from ato_hedge_fund.risk import (
    Signal, SignalDirection, Position, GateDecision,
    CircuitBreaker, KellySizer, PreTradeGate, DualRiskGate,
)
from ato_hedge_fund.patterns import IndicatorLibrary, PatternDetector
from ato_hedge_fund.agents import AgentRunner, AgentState, SignalContribution
from ato_hedge_fund.factors import FactorRegistry
from ato_hedge_fund.portfolio import get_optimizer
from ato_hedge_fund.pipeline import HedgeFundEngine, EngineConfig, SignalCombiner
