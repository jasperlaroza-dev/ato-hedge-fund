# Contributing to ATO Hedge Fund

## Development Setup

```bash
git clone https://github.com/jasperlaroza-dev/ato-hedge-fund.git
cd ato-hedge-fund
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Running Tests

```bash
# All tests
python -m pytest tests/ -v

# With coverage
python -m pytest tests/ --cov=ato_hedge_fund --cov-report=term-missing

# Specific module
python -m pytest tests/risk/ -v
python -m pytest tests/patterns/ -v
python -m pytest tests/brokers/ -v
```

## Architecture

The system has 7 layers, each independently testable:

```
src/ato_hedge_fund/
├── risk/        # Deterministic risk management (from ATO)
├── patterns/    # ICT/SMC indicator + pattern detection (from ATO)
├── agents/      # LLM investor persona agents (from ai-hedge-fund)
├── factors/      # Quant factor zoo (from Vibe-Trading, adapted)
├── portfolio/   # Cross-position optimizers (from Vibe-Trading)
├── brokers/     # Broker connectors (Tiger, OANDA, Bybit, Paper)
├── data/        # Unified data fetcher
├── pipeline/    # Signal combiner + execution engine
└── backtest/    # Backtesting engine
```

### Key Design Principles

1. **Patterns are primary.** ICT/SMC patterns are 50% of the signal. Agents (30%) and factors (20%) are overlays.
2. **Risk is deterministic.** All sizing, gating, and halting is done via math — never by asking an LLM.
3. **No yfinance.** Broker-native data only (OANDA, Bybit, Tiger).
4. **Fail closed.** When in doubt, reject the trade. Every gate defaults to rejection on error.

### Adding a New Factor

1. Create `src/ato_hedge_fund/factors/zoo/<zoo_name>/<factor_name>.py`
2. Export `__factor_meta__` dict and `compute(panel)` function
3. The registry auto-discovers it on next run

```python
__factor_meta__ = {
    "id": "my_zoo_001",
    "theme": ["momentum"],
    "columns_required": ["close"],
    "min_warmup_bars": 20,
    "frequency": ["1D", "1H", "15m", "5m"],
    "universe": ["any"],
}

def compute(panel: dict) -> pd.DataFrame:
    close = panel["close"]
    return close.pct_change(10)
```

### Adding a New Pattern

1. Add the indicator to `patterns/indicators.py` with `_registry["name"] = "method_name"`
2. Add the pattern to `patterns/detector.py` with `_registry["name"] = "method_name"`
3. Write a test in `tests/patterns/test_patterns.py`

### Adding a New Broker

1. Create `brokers/<name>.py` with read + write operations
2. All write operations must return envelope dicts — never raise
3. Add a fail-closed profile guard (paper vs live)
4. Export from `brokers/__init__.py`
5. Write tests in `tests/brokers/`

## Code Style

- Line length: 100 characters
- Type hints required on all public functions
- Docstrings on all public classes and functions
- No `print()` — use `logging.getLogger(__name__)`
- No bare `except:` — catch specific exceptions
- Tests for all new code

## Pull Requests

1. Create a feature branch: `git checkout -b feature/your-feature`
2. Write tests for your changes
3. Ensure all tests pass: `python -m pytest tests/ -v`
4. Submit PR with a clear description of what changed and why