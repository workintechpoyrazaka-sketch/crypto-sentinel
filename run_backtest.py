"""Entry point: run a single-strategy backtest and write an HTML report."""
from __future__ import annotations

import argparse
import logging

import pandas as pd

from backtester.engine import BacktestEngine
from backtester.visualizer import plot
from config.settings import DATA_DIR
from strategy.rsi_meanrev import RSIMeanReversionStrategy

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pair", default="BTC_USDT")
    args = parser.parse_args()

    path = DATA_DIR / "features" / f"{args.pair}_features.parquet"
    features = pd.read_parquet(path)
    print(f"loaded {len(features):,} rows from {path.name}")

    strategy = RSIMeanReversionStrategy()
    engine = BacktestEngine(strategy)
    result = engine.run(features, pair=args.pair)

    out = plot(result, pair=args.pair, strategy_name="RSIMeanReversion")
    print(f"trades={len(result.trades)}")
    print(f"report -> {out}")


if __name__ == "__main__":
    main()
