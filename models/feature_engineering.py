import logging
import pandas as pd
from config.settings import DATA_DIR, TRADING_PAIRS

logger = logging.getLogger(__name__)

OHLCV_COLS = ["open", "high", "low", "close", "volume"]
INDICATOR_COLS = [
    "rsi_14", "ema_12", "ema_26", "macd", "macd_signal",
    "macd_histogram", "bb_upper", "bb_middle", "bb_lower", "volume_sma_20",
]


def _load_gold(symbol: str, timeframe: str) -> pd.DataFrame:
    filename = f"{symbol.replace('/', '_')}_{timeframe}.parquet"
    path = DATA_DIR / "gold" / filename
    df = pd.read_parquet(path)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    return df.sort_values("timestamp").reset_index(drop=True)


def _merge_daily(df_1h: pd.DataFrame, df_1d: pd.DataFrame) -> pd.DataFrame:
    daily_cols = ["timestamp"] + OHLCV_COLS + INDICATOR_COLS
    df_1d_slim = df_1d[daily_cols].copy()
    df_1d_slim.columns = ["timestamp"] + [f"daily_{c}" for c in daily_cols[1:]]
    return pd.merge_asof(df_1h, df_1d_slim, on="timestamp", direction="backward")


def _aggregate_15m(df_15m: pd.DataFrame) -> pd.DataFrame:
    df = df_15m.copy()
    df["hour"] = df["timestamp"].dt.floor("1h")
    agg = (
        df.groupby("hour")
        .agg(
            m15_high_max=("high", "max"),
            m15_low_min=("low", "min"),
            m15_close_std=("close", "std"),
            m15_volume_sum=("volume", "sum"),
            m15_rsi_mean=("rsi_14", "mean"),
        )
        .reset_index()
        .rename(columns={"hour": "timestamp"})
    )
    return agg


def build_features(symbol: str) -> pd.DataFrame:
    logger.info(f"Building features for {symbol}")

    df_1h  = _load_gold(symbol, "1h")
    df_1d  = _load_gold(symbol, "1d")
    df_15m = _load_gold(symbol, "15m")

    # Merge daily context into 1H — uses most recent closed daily candle (no lookahead)
    df = _merge_daily(df_1h, df_1d)

    # Aggregate 15m into hourly windows and merge backward
    m15_agg = _aggregate_15m(df_15m)
    df = pd.merge_asof(df, m15_agg, on="timestamp", direction="backward")

    rows_before = len(df)
    df = df.dropna().reset_index(drop=True)
    dropped = rows_before - len(df)

    logger.info(
        f"{symbol} features: rows={len(df)} cols={len(df.columns)} "
        f"dropped={dropped} (NaN warm-up)"
    )

    return df


def build_all_features() -> dict:
    features_dir = DATA_DIR / "features"
    features_dir.mkdir(parents=True, exist_ok=True)

    results = {}
    for pair in TRADING_PAIRS:
        symbol = pair.replace("/", "_")
        df = build_features(pair)
        out_path = features_dir / f"{symbol}_features.parquet"
        df.to_parquet(out_path, index=False)
        logger.info(f"Saved {out_path}")
        results[pair] = df

    return results


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    build_all_features()
