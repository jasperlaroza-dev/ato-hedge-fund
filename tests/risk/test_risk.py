"""Tests for the risk layer."""

import pytest
import tempfile
from pathlib import Path

from ato_hedge_fund.risk import (
    Signal, SignalDirection, GateDecision,
    CircuitBreaker, KellySizer, PreTradeGate,
    MinScoreRule, MinConfidenceRule, MinRRRule,
    DualRiskGate, calculate_position_risk,
    Position,
)


class TestSignal:
    def test_signal_properties(self):
        sig = Signal(
            symbol="EURUSD=X", direction=SignalDirection.LONG,
            entry=1.1000, stop_loss=1.0950, take_profit=1.1100,
            confidence=0.8, score=80.0,
        )
        assert sig.risk_per_unit == pytest.approx(0.005, rel=1e-4)
        assert sig.rr_ratio == pytest.approx(2.0, rel=1e-4)

    def test_short_signal(self):
        sig = Signal(
            symbol="EURUSD=X", direction=SignalDirection.SHORT,
            entry=1.1000, stop_loss=1.1050, take_profit=1.0900,
        )
        assert sig.risk_per_unit == pytest.approx(0.005, rel=1e-4)
        assert sig.rr_ratio == pytest.approx(2.0, rel=1e-4)


class TestCircuitBreaker:
    def test_starts_closed(self):
        cb = CircuitBreaker(state_file=tempfile.mktemp(suffix=".json"))
        assert cb.can_trade()

    def test_trips_on_drawdown(self):
        cb = CircuitBreaker(
            state_file=tempfile.mktemp(suffix=".json"),
            daily_drawdown_limit=0.05,
        )
        # First set a high at 100
        cb.record_trade_result(pnl=0, equity=100, consecutive_losses=0)
        # Then drop to 94 = 6% drawdown
        cb.record_trade_result(pnl=-6, equity=94, consecutive_losses=0)
        assert not cb.can_trade()

    def test_trips_on_consecutive_losses(self):
        cb = CircuitBreaker(
            state_file=tempfile.mktemp(suffix=".json"),
            max_consecutive_losses=3,
        )
        cb.record_trade_result(pnl=-1, equity=99, consecutive_losses=3)
        assert not cb.can_trade()

    def test_manual_reset(self):
        cb = CircuitBreaker(state_file=tempfile.mktemp(suffix=".json"))
        cb.manual_trip()
        assert not cb.can_trade()
        cb.manual_reset()
        assert cb.can_trade()


class TestKellySizer:
    def test_fallback_without_history(self):
        sizer = KellySizer(risk_per_trade=0.025)
        signal = Signal(
            symbol="EURUSD=X", direction=SignalDirection.LONG,
            entry=1.1000, stop_loss=1.0950, take_profit=1.1100,
        )
        size, result = sizer.size_position(signal, equity=10000, entry=1.1, stop=1.095)
        assert result.method == "fallback"
        assert size > 0

    def test_kelly_with_history(self):
        sizer = KellySizer(risk_per_trade=0.025, min_trades_for_kelly=5)
        history = {"trades": [{"pnl": 100}, {"pnl": -50}, {"pnl": 80}, {"pnl": -30}, {"pnl": 120}]}
        signal = Signal(
            symbol="EURUSD=X", direction=SignalDirection.LONG,
            entry=1.1000, stop_loss=1.0950, take_profit=1.1100,
        )
        size, result = sizer.size_position(signal, equity=10000, entry=1.1, stop=1.095, strategy_history=history)
        assert result.method == "kelly"
        assert size > 0

    def test_zero_on_invalid_inputs(self):
        sizer = KellySizer()
        signal = Signal(
            symbol="EURUSD=X", direction=SignalDirection.LONG,
            entry=1.1000, stop_loss=1.1000, take_profit=1.1100,
        )
        size, result = sizer.size_position(signal, equity=10000, entry=1.1, stop=1.1)
        assert size == 0.0


class TestPreTradeGate:
    def test_approves_good_signal(self):
        gate = PreTradeGate(rules=[MinScoreRule(70), MinRRRule(1.5)], mode="all")
        signal = Signal(
            symbol="EURUSD=X", direction=SignalDirection.LONG,
            entry=1.1000, stop_loss=1.0950, take_profit=1.1100,
            score=80.0, confidence=0.8,
        )
        result = gate.evaluate(signal)
        assert result.approved

    def test_rejects_low_score(self):
        gate = PreTradeGate(rules=[MinScoreRule(70)], mode="all")
        signal = Signal(
            symbol="EURUSD=X", direction=SignalDirection.LONG,
            entry=1.1000, stop_loss=1.0950, take_profit=1.1100,
            score=50.0,
        )
        result = gate.evaluate(signal)
        assert not result.approved

    def test_shadow_mode_never_blocks(self):
        gate = PreTradeGate(rules=[MinScoreRule(90)], mode="all", shadow=True)
        signal = Signal(
            symbol="EURUSD=X", direction=SignalDirection.LONG,
            entry=1.1000, stop_loss=1.0950, take_profit=1.1100,
            score=50.0,
        )
        result = gate.evaluate(signal)
        assert result.approved  # shadow mode


class TestDualRiskGate:
    def test_approves_within_limits(self):
        gate = DualRiskGate(broker_local_limit=0.05, portfolio_limit=0.05, portfolio_currency='USD')
        signal = Signal(
            symbol="EURUSD=X", direction=SignalDirection.LONG,
            entry=1.1000, stop_loss=1.0950, take_profit=1.1100,
        )
        from ato_hedge_fund.risk.types import BrokerEquity
        result = gate.check(
            signal=signal, proposed_risk=100, broker="oanda",
            broker_currency="USD", broker_equity=10000,
            open_positions=[],
            all_equities=[BrokerEquity(broker="oanda", equity=10000, currency="USD")],
        )
        assert result.approved

    def test_rejects_over_limit(self):
        gate = DualRiskGate(broker_local_limit=0.01, portfolio_limit=0.01)
        signal = Signal(
            symbol="EURUSD=X", direction=SignalDirection.LONG,
            entry=1.1000, stop_loss=1.0950, take_profit=1.1100,
        )
        result = gate.check(
            signal=signal, proposed_risk=200, broker="oanda",
            broker_currency="USD", broker_equity=10000,
            open_positions=[], all_equities=[],
        )
        assert not result.approved
