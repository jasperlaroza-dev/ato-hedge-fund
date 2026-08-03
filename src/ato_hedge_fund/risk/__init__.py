"""Risk layer for ATO Hedge Fund.

This package contains the institutional-grade risk management components
adapted from ATO (Autonomous Trading Orchestrator).

Components:
    - CircuitBreaker: Halts trading on drawdown/loss/inactivity
    - KellySizer: Half-Kelly position sizing from strategy history
    - PreTradeGate: Deterministic signal filtering with shadow mode
    - DualRiskGate: Broker-local + portfolio-wide risk with FX conversion
"""

from ato_hedge_fund.risk.types import (
    Signal,
    SignalDirection,
    Position,
    BrokerEquity,
    FXRate,
    GateDecision,
    GateResult,
    RiskState,
)
from ato_hedge_fund.risk.circuit_breaker import CircuitBreaker, CircuitBreakerState
from ato_hedge_fund.risk.kelly_sizer import KellySizer, KellyResult
from ato_hedge_fund.risk.pre_trade_gate import (
    PreTradeGate,
    GateRule,
    MinScoreRule,
    MinConfidenceRule,
    MinRRRule,
    MaxConcurrentPositionsRule,
    MaxPerSymbolRule,
)
from ato_hedge_fund.risk.dual_risk_gate import (
    DualRiskGate,
    RiskGateResult,
    FXRateProvider,
    calculate_position_risk,
)

__all__ = [
    # Types
    "Signal",
    "SignalDirection",
    "Position",
    "BrokerEquity",
    "FXRate",
    "GateDecision",
    "GateResult",
    "RiskState",
    # Circuit breaker
    "CircuitBreaker",
    "CircuitBreakerState",
    # Kelly sizer
    "KellySizer",
    "KellyResult",
    # Pre-trade gate
    "PreTradeGate",
    "GateRule",
    "MinScoreRule",
    "MinConfidenceRule",
    "MinRRRule",
    "MaxConcurrentPositionsRule",
    "MaxPerSymbolRule",
    # Dual risk gate
    "DualRiskGate",
    "RiskGateResult",
    "FXRateProvider",
    "calculate_position_risk",
]
