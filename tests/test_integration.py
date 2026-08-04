"""End-to-end integration test for ATO Hedge Fund.

Tests the full pipeline:
    Data → Patterns → Factors → Combiner → Pre-Trade Gate → Kelly → Risk Gate → Execute

Uses synthetic data (no broker credentials needed). Verifies that:
1. The HedgeFundEngine initializes correctly
2. The DataFetcher provides synthetic candles
3. The pattern detector runs on the data
4. The factor registry computes factors
5. The signal combiner produces a signal (or correctly returns None)
6. The risk layer processes any signals
7. The paper broker can execute and track trades
8. The full backtest engine produces results
"""

import pytest
import numpy as np
import pandas as pd
from datetime import datetime, timezone

from ato_hedge_fund.pipeline.engine import HedgeFundEngine, EngineConfig
from ato_hedge_fund.data.fetcher import DataFetcher
from ato_hedge_fund.patterns import IndicatorLibrary, PatternDetector
from ato_hedge_fund.factors import FactorRegistry
from ato_hedge_fund.risk.types import Signal, SignalDirection
from ato_hedge_fund.brokers.paper import PaperBroker


class TestFullPipeline:
    """End-to-end tests of the complete hedge fund pipeline."""

    @pytest.fixture
    def engine(self):
        """Create a hedge fund engine with paper mode config."""
        config = EngineConfig(
            risk_per_trade=0.025,
            max_positions=4,
            min_score=50.0,
            min_confidence=0.3,
            min_rr=1.0,
        )
        return HedgeFundEngine(config=config)

    @pytest.fixture
    def fetcher(self):
        return DataFetcher({"symbols": [
            {"ticker": "EURUSD=X", "broker": "paper", "active": True},
        ]})

    def test_engine_initializes(self, engine):
        """Engine should initialize all components."""
        assert engine.circuit_breaker is not None
        assert engine.kelly_sizer is not None
        assert engine.pre_trade_gate is not None
        assert engine.dual_risk_gate is not None
        assert engine.agent_runner is not None
        assert engine.factor_registry is not None
        assert engine.signal_combiner is not None

    def test_data_fetcher_provides_candles(self, fetcher):
        """DataFetcher should provide synthetic candles."""
        df = fetcher.get_candles("EURUSD=X", timeframe="15m", limit=200)
        assert df is not None
        assert len(df) == 200
        assert "open" in df.columns
        assert "close" in df.columns
        assert isinstance(df.index, pd.DatetimeIndex)

    def test_pattern_detection_runs(self, fetcher):
        """PatternDetector should run on fetched data."""
        df = fetcher.get_candles("EURUSD=X", timeframe="15m", limit=200)
        df = IndicatorLibrary.compute_all(df, [
            "swing_points", "fvg", "order_blocks", "atr", "breakers", "bos",
        ])
        df = PatternDetector.detect_all(df, [
            "liquidity_sweep_with_confirm", "fvg_retest_entry",
        ])
        # Should have pattern columns
        assert "liq_sweep_bull" in df.columns or "liq_sweep_bear" in df.columns
        assert "fvg_retest_bull" in df.columns or "fvg_retest_bear" in df.columns

    def test_factor_registry_discovers_factors(self):
        """FactorRegistry should discover and compute factors."""
        registry = FactorRegistry()
        factors = registry.list_factors()
        assert len(factors) >= 10  # at least 10 factors

    def test_factor_compute_on_synthetic_data(self, fetcher):
        """Factors should compute on synthetic OHLCV data."""
        df = fetcher.get_candles("EURUSD=X", timeframe="15m", limit=200)
        panel = {
            "close": df[["close"]],
            "volume": df[["volume"]],
        }
        registry = FactorRegistry()
        composite = registry.compute_composite(panel)
        assert not composite.empty
        assert "composite_factor_score" in composite.columns

    def test_signal_combiner_with_pattern_only(self):
        """SignalCombiner should produce a signal from pattern alone."""
        from ato_hedge_fund.pipeline.combiner import SignalCombiner

        combiner = SignalCombiner(
            pattern_weight=1.0,
            agent_weight=0.0,
            factor_weight=0.0,
            min_composite_confidence=0.3,
            min_composite_score=50.0,
        )
        pattern_signal = Signal(
            symbol="EURUSD=X",
            direction=SignalDirection.LONG,
            entry=1.1000,
            stop_loss=1.0950,
            take_profit=1.1100,
            confidence=0.8,
            score=80.0,
            source="pattern",
            strategy="fvg_retest",
        )
        signal = combiner.combine(
            pattern_signal=pattern_signal,
            agent_contributions=None,
            factor_score=None,
            symbol="EURUSD=X",
        )
        assert signal is not None
        assert signal.direction == SignalDirection.LONG
        assert signal.score >= 50.0

    def test_paper_broker_executes_trades(self):
        """PaperBroker should open and close positions correctly."""
        broker = PaperBroker(initial_capital=10000)

        signal = Signal(
            symbol="EURUSD=X",
            direction=SignalDirection.LONG,
            entry=1.1000,
            stop_loss=1.0950,
            take_profit=1.1100,
            confidence=0.8,
            score=80.0,
            source="pattern",
            strategy="test",
        )

        pos = broker.open_position(signal, size=1000)
        assert pos is not None
        assert broker.open_count == 1

        # Price hits take profit
        closed = broker.update_prices({"EURUSD=X": 1.1150})
        assert len(closed) == 1
        assert closed[0].pnl > 0
        assert broker.open_count == 0
        assert broker.win_rate == 1.0

    def test_paper_broker_stop_loss(self):
        """PaperBroker should close on stop loss."""
        broker = PaperBroker(initial_capital=10000)

        signal = Signal(
            symbol="EURUSD=X",
            direction=SignalDirection.LONG,
            entry=1.1000,
            stop_loss=1.0950,
            take_profit=1.1100,
            confidence=0.8,
            score=80.0,
            source="pattern",
            strategy="test",
        )

        broker.open_position(signal, size=1000)
        # Price hits stop loss
        closed = broker.update_prices({"EURUSD=X": 1.0900})
        assert len(closed) == 1
        assert closed[0].pnl < 0

    def test_backtest_engine_runs(self, fetcher):
        """BacktestEngine should run end-to-end on synthetic data."""
        from ato_hedge_fund.backtest.engine import BacktestEngine, BacktestResult

        engine = BacktestEngine(
            config=EngineConfig(
                min_score=30.0,
                min_confidence=0.2,
                min_rr=0.5,
                enable_agents=False,
                enable_factors=False,
            ),
            initial_capital=10000.0,
        )

        df = fetcher.get_candles("EURUSD=X", timeframe="15m", limit=300)
        result = engine.run(symbol="EURUSD=X", timeframe="15m", df=df)

        assert result is not None
        assert result.symbol == "EURUSD=X"
        assert result.initial_capital == 10000.0
        # Backtest should complete without errors
        assert isinstance(result.total_return, float)

    def test_circuit_breaker_integration(self, engine):
        """Circuit breaker should prevent trading when tripped."""
        engine.circuit_breaker.manual_trip()
        signals = engine.run_cycle(symbols=["EURUSD=X"], data_fetcher=DataFetcher({}))
        assert signals == []  # no signals when circuit breaker is open
        engine.circuit_breaker.manual_reset()