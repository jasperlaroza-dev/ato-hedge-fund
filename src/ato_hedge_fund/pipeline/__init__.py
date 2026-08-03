"""Signal pipeline for ATO Hedge Fund.

The pipeline that ties all signal sources together:
    Data → Patterns → Agents → Factors → Combiner → Pre-Trade Gate →
    Kelly → Portfolio Optimizer → Dual Risk Gate → Circuit Breaker → Execute
"""
from ato_hedge_fund.pipeline.combiner import SignalCombiner
from ato_hedge_fund.pipeline.engine import HedgeFundEngine, EngineConfig

__all__ = ["SignalCombiner", "HedgeFundEngine", "EngineConfig"]
