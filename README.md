# ATO Hedge Fund

**Institutional-grade autonomous hedge fund combining multi-agent intelligence, quantitative factors, and ICT/SMC pattern detection with real risk management.**

[![Python 3.11+](https://img.shields.io/badge/Python-3.11+-3776AB?style=flat&logo=python&logoColor=white)](https://python.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

## Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                        SIGNAL GENERATION                            │
│                                                                     │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐                 │
│  │ LLM Agents  │  │ Quant Factor│  │  ICT/SMC   │                 │
│  │ (LangGraph) │  │    Zoo      │  │  Patterns  │                 │
│  │             │  │ (450 alphas)│  │ (Registry) │                 │
│  └──────┬──────┘  └──────┬──────┘  └──────┬──────┘                 │
│         │                │                │                         │
│         └────────────────┼────────────────┘                         │
│                          ▼                                          │
│                ┌─────────────────┐                                  │
│                │ Signal Combiner │  ← weighted fusion + confluence   │
│                └────────┬────────┘                                  │
└─────────────────────────┼──────────────────────────────────────────┘
                          ▼
┌─────────────────────────────────────────────────────────────────────┐
│                        RISK LAYER (from ATO)                        │
│                                                                     │
│  ┌─────────────┐  ┌──────────────┐  ┌─────────────┐                │
│  │ Pre-Trade  │→ │  Kelly Sizer  │→ │ Dual Risk  │                │
│ │   Gate     │  │ (per-position)│  │    Gate    │                │
│  └─────────────┘  └──────────────┘  └─────┬─────┘                │
│                                          │                         │
│  ┌─────────────┐  ┌──────────────┐       │                         │
│  │  Circuit   │  │  Portfolio    │◄──────┘                         │
│  │  Breaker  │  │  Optimizer    │                                 │
│  └─────────────┘  └──────────────┘                                 │
└─────────────────────────┬──────────────────────────────────────────┘
                          ▼
┌─────────────────────────────────────────────────────────────────────┐
│                      EXECUTION LAYER                                │
│                                                                     │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐                │
│  │   OANDA    │  │   Bybit     │  │   Paper    │                │
│  │  (forex)  │  │  (crypto)   │  │  (testing) │                │
│  └─────────────┘  └─────────────┘  └─────────────┘                │
└─────────────────────────────────────────────────────────────────────┘
```

## What This Combines

| Source | What We Take | What We Improve |
|---|---|---|
| **ATO** | Dual risk gate, Kelly sizer, circuit breaker, pre-trade gate, ICT/SMC pattern detector, MTF validator, broker connectors (OANDA + Bybit), backtest engine, autoresearch loop | Proven risk layer, real execution, institutional-grade pattern detection |
| **ai-hedge-fund** | Multi-agent LangGraph architecture, investor persona agents (Buffett, Druckenmiller, Taleb, etc.), agent state protocol | LLM-driven thesis generation with real risk enforcement |
| **Vibe-Trading** | Alpha101 (101 factors), GTJA191 (191), Qlib158 (154), academic factors; portfolio optimizers (risk parity, mean-variance, max diversification, equal vol) | Quant factor confluence adapted for intraday + multi-asset |

## Key Design Decisions

1. **Patterns are primary, agents and factors are overlays.** ATO's ICT/SMC patterns are the core signal. LLM agents provide macro thesis context. Quant factors provide statistical confluence. No single source alone generates a trade.

2. **Risk is deterministic, never LLM-generated.** All sizing, gating, and halting is done via math (Kelly, dual risk gate, circuit breaker) — never by asking an LLM "assess the risk."

3. **Multi-timeframe confluence required.** Every signal must pass HTF→MTF→LTF validation before entering the risk layer.

4. **Factor zoo adapted for intraday.** Cross-sectional `rank()` operators replaced with `ts_rank()` for single-instrument time-series. Daily warmup windows converted to intraday bar equivalents.

5. **Broker-native data only.** No yfinance. OANDA for forex/CFDs, Bybit for crypto.

## Quick Start

```bash
# Install
pip install -e .

# Run with paper trading
ato-hedge-fund --mode paper --symbols EURUSD=X BTCUSDT XAUUSD=X

# Run backtest
ato-hedge-fund --backtest --strategy all --symbol EURUSD=X --timeframe 15m

# Run with live trading (requires broker credentials)
ato-hedge-fund --mode live --symbols EURUSD=X
```

## Configuration

```yaml
# config.yaml
mode: paper  # paper | live | backtest

symbols:
  - ticker: EURUSD=X
    type: forex
    brokers: [oanda]
    strategies: [ict_session, ict_pdh, liquidity_void_fill]
  - ticker: BTCUSDT
    type: crypto
    brokers: [bybit]
    strategies: [ict_three_step, liquidity_void_fill]

# Signal sources
signal_sources:
  patterns:
    enabled: true
    weight: 0.5  # 50% of final signal
  agents:
    enabled: true
    weight: 0.3  # 30% of final signal
    agents: [druckenmiller, taleb, burry, technical_analyst]
  factors:
    enabled: true
    weight: 0.2  # 20% of final signal
    zoo: [alpha101, qlib158, academic]

# Risk layer (from ATO)
risk:
  risk_per_trade: 0.025
  max_positions: 4
  max_positions_per_symbol: 2
  max_aggregate_risk_pct: 0.05
  daily_drawdown_limit: 0.005
  open_drawdown_limit: 0.08
  daily_loss_limit: 21.37
  max_consecutive_losses: 5
  circuit_breaker_cooldown_minutes: 30
  kelly_enabled: true
  portfolio_optimizer: risk_parity  # none | risk_parity | mean_variance | max_div | equal_vol

# Brokers
brokers:
  oanda:
    api_key: ${OANDA_API_KEY}
    account_id: ${OANDA_ACCOUNT_ID}
  bybit:
    api_key: ${BYBIT_API_KEY}
    api_secret: ${BYBIT_API_SECRET}
    testnet: true
```

## License

MIT