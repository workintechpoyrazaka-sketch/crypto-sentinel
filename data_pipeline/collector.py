import time
import logging
import pandas as pd
import ccxt
from datetime import datetime
from config.settings import BINANCE_PUBLIC, TRADING_PAIRS, TIMEFRAMES, HISTORICAL_START

logger = logging.getLogger(__name__)


def fetch_ohlcv(exchange, symbol: str, timeframe: str, since_date: str) -> pd.DataFrame:
    since_ms = exchange.parse8601(f"{since_date}T00:00:00Z")
    all_candles = []

    logger.info(f"Fetching {symbol} [{timeframe}] from {since_date}")

    while True:
        candles = exchange.fetch_ohlcv(symbol, timeframe, since=since_ms, limit=1000)
        if not candles:
            break

        all_candles.extend(candles)
        last_ts = candles[-1][0]
        logger.debug(f"  Fetched {len(candles)} candles, last: {datetime.utcfromtimestamp(last_ts / 1000)}")

        if len(candles) < 1000:
            break

        since_ms = last_ts + 1
        time.sleep(0.5)

    df = pd.DataFrame(all_candles, columns=["timestamp", "open", "high", "low", "close", "volume"])
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    return df


def collect_all() -> dict:
    exchange = ccxt.binance(BINANCE_PUBLIC)

    results = {}

    for symbol in TRADING_PAIRS:
        for timeframe, label in TIMEFRAMES.items():
            logger.info(f"Starting collection: {symbol} | {label} ({timeframe})")
            try:
                df = fetch_ohlcv(exchange, symbol, timeframe, HISTORICAL_START)
                results[(symbol, timeframe)] = df
                logger.info(f"Collected {len(df)} candles for {symbol} [{timeframe}]")
            except Exception as e:
                logger.error(f"Failed to fetch {symbol} [{timeframe}]: {e}")

    return results
