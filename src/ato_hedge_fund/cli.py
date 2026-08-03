"""CLI entry point for ATO Hedge Fund.

Usage:
    ato-hedge-fund --mode paper --symbols EURUSD=X BTCUSDT
    ato-hedge-fund --backtest --symbol EURUSD=X --timeframe 15m
"""

from __future__ import annotations

import argparse
import logging
import sys

from ato_hedge_fund.pipeline.engine import HedgeFundEngine, EngineConfig


def main():
    parser = argparse.ArgumentParser(
        description="ATO Hedge Fund — institutional-grade autonomous trading"
    )
    parser.add_argument(
        "--mode", choices=["paper", "live", "backtest"],
        default="paper", help="Trading mode"
    )
    parser.add_argument(
        "--symbols", nargs="+", default=["EURUSD=X"],
        help="Symbols to trade (e.g. EURUSD=X BTCUSDT XAUUSD=X)"
    )
    parser.add_argument(
        "--config", default=None, help="Path to config YAML"
    )
    parser.add_argument(
        "--timeframe", default="15m", help="Trading timeframe"
    )
    parser.add_argument(
        "--verbose", "-v", action="store_true", help="Verbose logging"
    )

    args = parser.parse_args()

    level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(level=level, format="%(asctime)s [%(name)s] %(levelname)s: %(message)s")

    if args.mode == "backtest":
        from ato_hedge_fund.backtest.engine import BacktestEngine
        bt = BacktestEngine()
        bt.run(symbol=args.symbols[0], timeframe=args.timeframe)
    else:
        engine = HedgeFundEngine(
            config=EngineConfig.from_dict({}) if not args.config else None,
            config_path=args.config,
        )
        # In paper mode, run one cycle
        signals = engine.run_cycle(symbols=args.symbols)
        for sig in signals:
            print(f"APPROVED: {sig.symbol} {sig.direction.value} "
                  f"entry={sig.entry:.5f} SL={sig.stop_loss:.5f} "
                  f"TP={sig.take_profit:.5f} score={sig.score:.1f}")


if __name__ == "__main__":
    main()
