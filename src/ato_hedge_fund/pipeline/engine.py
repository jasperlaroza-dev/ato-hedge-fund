"""Execution Pipeline — the full signal-to-trade flow.

This is the main entry point for running the hedge fund. It ties together:
1. Data fetch (broker candles)
2. Pattern detection (IndicatorLibrary + PatternDetector)
3. Agent analysis (AgentRunner)
4. Factor computation (FactorRegistry)
5. Signal combination (SignalCombiner)
6. Pre-trade gate
7. Kelly position sizing
8. Portfolio optimization
9. Dual risk gate
10. Circuit breaker check
11. Order execution (broker)

Usage:
    from ato_hedge_fund.pipeline.engine import HedgeFundEngine

    engine = HedgeFundEngine(config_path="config/default.yaml")
    engine.run_cycle()
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from ato_hedge_fund.risk.types import Signal, SignalDirection, Position, BrokerEquity
from ato_hedge_fund.risk.circuit_breaker import CircuitBreaker
from ato_hedge_fund.risk.kelly_sizer import KellySizer
from ato_hedge_fund.risk.pre_trade_gate import PreTradeGate, MinScoreRule, MinConfidenceRule, MinRRRule
from ato_hedge_fund.risk.dual_risk_gate import DualRiskGate
from ato_hedge_fund.patterns.indicators import IndicatorLibrary
from ato_hedge_fund.patterns.detector import PatternDetector
from ato_hedge_fund.agents.runner import AgentRunner
from ato_hedge_fund.agents.state import AgentState
from ato_hedge_fund.factors.registry import FactorRegistry
from ato_hedge_fund.pipeline.combiner import SignalCombiner
from ato_hedge_fund.portfolio.optimizers import get_optimizer

logger = logging.getLogger("ato_hedge_fund.engine")


@dataclass
class EngineConfig:
    """Configuration for the hedge fund engine."""
    # Signal source weights
    pattern_weight: float = 0.5
    agent_weight: float = 0.3
    factor_weight: float = 0.2

    # Signal source toggles
    enable_agents: bool = True
    enable_factors: bool = True

    # Risk parameters
    risk_per_trade: float = 0.025
    max_positions: int = 4
    max_positions_per_symbol: int = 2
    max_aggregate_risk_pct: float = 0.05
    daily_drawdown_limit: float = 0.005
    open_drawdown_limit: float = 0.08
    daily_loss_limit: float = 500.0
    max_consecutive_losses: int = 5
    circuit_breaker_cooldown_minutes: int = 30

    # Gate parameters
    min_score: float = 70.0
    min_confidence: float = 0.5
    min_rr: float = 1.5

    # Kelly
    kelly_enabled: bool = True
    min_trades_for_kelly: int = 10

    # Portfolio optimizer
    portfolio_optimizer: str = "risk_parity"  # none | risk_parity | equal_vol | max_div | mean_variance

    # Agents
    agents: list[str] = field(default_factory=lambda: [
        "druckenmiller", "taleb", "technical_analyst", "sentiment", "burry"
    ])

    # State
    state_file: str = "data/circuit_breaker_state.json"

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "EngineConfig":
        """Create config from dict, ignoring unknown keys."""
        known = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**known)


class HedgeFundEngine:
    """The main hedge fund engine — runs the full signal-to-trade pipeline.

    Flow:
        Data → Patterns → Agents → Factors → Combiner → Pre-Trade Gate →
        Kelly → Portfolio Optimizer → Dual Risk Gate → Circuit Breaker → Execute
    """

    def __init__(
        self,
        config: EngineConfig | None = None,
        config_path: str | None = None,
    ) -> None:
        if config_path:
            import yaml
            with open(config_path) as f:
                config_dict = yaml.safe_load(f)
            config = EngineConfig.from_dict(config_dict)
        elif config is None:
            config = EngineConfig()

        self.config = config

        # Initialize components
        self.circuit_breaker = CircuitBreaker(
            state_file=config.state_file,
            daily_drawdown_limit=config.daily_drawdown_limit,
            cooldown_minutes=config.circuit_breaker_cooldown_minutes,
            open_drawdown_limit=config.open_drawdown_limit,
            daily_loss_limit=config.daily_loss_limit,
            max_consecutive_losses=config.max_consecutive_losses,
        )

        self.kelly_sizer = KellySizer(
            risk_per_trade=config.risk_per_trade,
            min_trades_for_kelly=config.min_trades_for_kelly,
        )

        self.pre_trade_gate = PreTradeGate(
            rules=[
                MinScoreRule(config.min_score),
                MinConfidenceRule(config.min_confidence),
                MinRRRule(config.min_rr),
            ],
            mode="all",
            fail_closed=True,
        )

        self.dual_risk_gate = DualRiskGate(
            broker_local_limit=config.max_aggregate_risk_pct,
            portfolio_limit=config.max_aggregate_risk_pct,
        )

        self.agent_runner = AgentRunner(agent_names=config.agents)
        self.factor_registry = FactorRegistry()
        self.signal_combiner = SignalCombiner(
            pattern_weight=config.pattern_weight,
            agent_weight=config.agent_weight,
            factor_weight=config.factor_weight,
            min_composite_confidence=config.min_confidence,
            min_composite_score=config.min_score,
        )

        self.portfolio_optimizer = get_optimizer(
            config.portfolio_optimizer
        ) if config.portfolio_optimizer != "none" else None

        # State
        self.open_positions: list[Position] = []
        self.broker_equities: list[BrokerEquity] = []
        self.strategy_history: dict[str, dict[str, Any]] = {}

    def run_cycle(
        self,
        symbols: list[str],
        data_fetcher: Any = None,
        broker: Any = None,
    ) -> list[Signal]:
        """Run one complete trading cycle.

        Args:
            symbols: List of symbols to analyze
            data_fetcher: Object with get_candles(symbol) -> DataFrame method
            broker: Object with get_balance(), get_open_positions(), place_order() methods

        Returns:
            List of approved signals (that passed all gates)
        """
        if not self.circuit_breaker.can_trade():
            logger.warning("Circuit breaker is OPEN — no new positions")
            return []

        approved_signals: list[Signal] = []

        # 1. Fetch data and detect patterns for each symbol
        pattern_signals: dict[str, Signal | None] = {}
        pattern_contexts: dict[str, dict] = {}
        market_data: dict[str, dict] = {}

        for symbol in symbols:
            if data_fetcher is None:
                continue

            df = data_fetcher.get_candles(symbol)
            if df is None or len(df) < 50:
                logger.debug("Insufficient data for %s", symbol)
                continue

            # Compute indicators
            df = IndicatorLibrary.compute_all(df, [
                "swing_points", "fvg", "order_blocks", "atr",
            ])

            # Detect patterns
            df = PatternDetector.detect_all(df, [
                "liquidity_sweep_with_confirm", "fvg_retest_entry",
            ])

            # Extract pattern signal from last bar
            pattern_sig = self._extract_pattern_signal(df, symbol)
            pattern_signals[symbol] = pattern_sig
            pattern_contexts[symbol] = self._extract_pattern_context(df)
            market_data[symbol] = {
                "price": df["close"].iloc[-1],
                "htf_trend": "neutral",
            }

        # 2. Run agents (skip if disabled)
        agent_state = AgentState(
            task=f"Analyze {', '.join(symbols)} for trading opportunities",
            symbols=symbols,
        )
        agent_state.pattern_context = pattern_contexts
        agent_state.market_data = market_data
        if self.config.enable_agents:
            agent_state = self.agent_runner.run(agent_state)

        # 3. Compute factors (skip if disabled)
        factor_results: dict[str, pd.DataFrame] = {}
        if self.config.enable_factors:
            for symbol in symbols:
                if data_fetcher is None:
                    continue
                df = data_fetcher.get_candles(symbol)
                if df is not None and len(df) > 50:
                    panel = {
                        "close": df[["close"]],
                        "open": df[["open"]],
                        "high": df[["high"]],
                        "low": df[["low"]],
                        "volume": df[["volume"]] if "volume" in df.columns else pd.DataFrame(0, index=df.index, columns=["volume"]),
                    }
                    composite = self.factor_registry.compute_composite(panel)
                    factor_results[symbol] = composite

        # 4. Combine signals for each symbol
        for symbol in symbols:
            current_price = market_data.get(symbol, {}).get("price", 0.0)
            signal = self.signal_combiner.combine(
                pattern_signal=pattern_signals.get(symbol),
                agent_contributions=agent_state.contributions,
                factor_score=factor_results.get(symbol),
                symbol=symbol,
                current_price=current_price,
            )

            if signal is None:
                continue

            # 5. Pre-trade gate
            gate_result = self.pre_trade_gate.evaluate(signal, context={
                "open_positions_count": len(self.open_positions),
            })
            if not gate_result.approved:
                logger.info("Signal for %s rejected by gate: %s", symbol, gate_result.reasons)
                continue

            # 6. Kelly sizing
            equity = self._get_equity_for_symbol(symbol)
            if equity <= 0:
                logger.warning("No equity available for %s", symbol)
                continue

            strategy_hist = self.strategy_history.get(signal.strategy)
            size, kelly_info = self.kelly_sizer.size_position(
                signal=signal,
                equity=equity,
                entry=signal.entry,
                stop=signal.stop_loss,
                strategy_history=strategy_hist,
            )
            signal.metadata["kelly"] = kelly_info.to_dict()
            signal.metadata["position_size"] = size

            # 7. Dual risk gate
            broker_name = self._get_broker_for_symbol(symbol)
            broker_currency = "USD"  # simplified
            broker_equity = self._get_broker_equity(broker_name)
            proposed_risk = equity * kelly_info.risk_pct

            risk_result = self.dual_risk_gate.check(
                signal=signal,
                proposed_risk=proposed_risk,
                broker=broker_name,
                broker_currency=broker_currency,
                broker_equity=broker_equity,
                open_positions=self.open_positions,
                all_equities=self.broker_equities,
            )

            if not risk_result.approved:
                logger.info("Signal for %s rejected by risk gate: %s", symbol, risk_result.reasons)
                continue

            # 8. All gates passed — add to approved signals
            self.circuit_breaker.record_activity()
            approved_signals.append(signal)
            logger.info(
                "APPROVED signal for %s: %s entry=%.5f SL=%.5f TP=%.5f size=%.4f score=%.1f",
                symbol, signal.direction.value, signal.entry,
                signal.stop_loss, signal.take_profit, size, signal.score,
            )

        return approved_signals

    def _extract_pattern_signal(self, df: pd.DataFrame, symbol: str) -> Signal | None:
        """Extract a Signal from the last bar of an enriched DataFrame."""
        if len(df) == 0:
            return None

        last = df.iloc[-1]
        price = last["close"]

        # Check for bullish pattern
        if last.get("fvg_retest_bull", False) or last.get("liq_sweep_bull", False):
            entry = last.get("fvg_retest_price", price)
            atr = last.get("atr_14", price * 0.001)
            stop = entry - max(atr * 1.5, price * 0.003)
            tp = entry + (entry - stop) * 2.0
            return Signal(
                symbol=symbol,
                direction=SignalDirection.LONG,
                entry=entry,
                stop_loss=stop,
                take_profit=tp,
                confidence=0.7,
                score=70.0,
                source="pattern",
                strategy="fvg_retest" if last.get("fvg_retest_bull") else "liq_sweep",
                rationale=f"Bullish {('FVG retest' if last.get('fvg_retest_bull') else 'liquidity sweep')} detected",
                ltf_entry_type="fvg_retest" if last.get("fvg_retest_bull") else "liq_sweep",
            )

        # Check for bearish pattern
        if last.get("fvg_retest_bear", False) or last.get("liq_sweep_bear", False):
            entry = last.get("fvg_retest_price", price)
            atr = last.get("atr_14", price * 0.001)
            stop = entry + max(atr * 1.5, price * 0.003)
            tp = entry - (stop - entry) * 2.0
            return Signal(
                symbol=symbol,
                direction=SignalDirection.SHORT,
                entry=entry,
                stop_loss=stop,
                take_profit=tp,
                confidence=0.7,
                score=70.0,
                source="pattern",
                strategy="fvg_retest" if last.get("fvg_retest_bear") else "liq_sweep",
                rationale=f"Bearish {('FVG retest' if last.get('fvg_retest_bear') else 'liquidity sweep')} detected",
                ltf_entry_type="fvg_retest" if last.get("fvg_retest_bear") else "liq_sweep",
            )

        return None

    def _extract_pattern_context(self, df: pd.DataFrame) -> dict[str, Any]:
        """Extract pattern context for agents."""
        if len(df) == 0:
            return {}
        last = df.iloc[-1]
        return {
            "fvg_bull": bool(last.get("fvg_bull", False)),
            "fvg_bear": bool(last.get("fvg_bear", False)),
            "fvg_retest_bull": bool(last.get("fvg_retest_bull", False)),
            "fvg_retest_bear": bool(last.get("fvg_retest_bear", False)),
            "liq_sweep_bull": bool(last.get("liq_sweep_bull", False)),
            "liq_sweep_bear": bool(last.get("liq_sweep_bear", False)),
            "bos_bull": bool(last.get("bos_bull", False)),
            "bos_bear": bool(last.get("bos_bear", False)),
            "atr": float(last.get("atr_14", 0)),
            "key_levels": {
                "swing_high": float(last.get("swing_high_price", 0)) if not pd.isna(last.get("swing_high_price", 0)) else None,
                "swing_low": float(last.get("swing_low_price", 0)) if not pd.isna(last.get("swing_low_price", 0)) else None,
            },
        }

    def _get_equity_for_symbol(self, symbol: str) -> float:
        """Get equity available for a symbol."""
        for eq in self.broker_equities:
            return eq.equity
        return 10000.0  # paper trading default

    def _get_broker_for_symbol(self, symbol: str) -> str:
        """Get broker name for a symbol."""
        if "USDT" in symbol or "BTC" in symbol or "ETH" in symbol:
            return "bybit"
        return "oanda"

    def _get_broker_equity(self, broker: str) -> float:
        """Get equity for a specific broker."""
        for eq in self.broker_equities:
            if eq.broker == broker:
                return eq.equity
        return 10000.0
