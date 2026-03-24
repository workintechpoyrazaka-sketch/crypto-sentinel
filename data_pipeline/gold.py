import logging
import pandas as pd
from ta.momentum import RSIIndicator
from ta.trend import EMAIndicator, MACD, SMAIndicator
from ta.volatility import BollingerBands
from config.settings import DATA_DIR

logger = logging.getLogger(__name__)

WARMUP_ROWS = 34  # 26 (slow EMA) + 9 (signal EMA) - 1


def _add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    close = df["close"]
    vol   = df["volume"]

    df["rsi_14"]         = RSIIndicator(close, window=14).rsi()
    df["ema_12"]         = EMAIndicator(close, window=12).ema_indicator()
    df["ema_26"]         = EMAIndicator(close, window=26).ema_indicator()

    macd = MACD(close, window_slow=26, window_fast=12, window_sign=9)
    df["macd"]           = macd.macd()
    df["macd_signal"]    = macd.macd_signal()
    df["macd_histogram"] = macd.macd_diff()

    bb = BollingerBands(close, window=20, window_dev=2)
    df["bb_upper"]       = bb.bollinger_hband()
    df["bb_middle"]      = bb.bollinger_mavg()
    df["bb_lower"]       = bb.bollinger_lband()

    df["volume_sma_20"]  = SMAIndicator(vol, window=20).sma_indicator()

    return df


def save_gold() -> dict:
    silver_dir = DATA_DIR / "silver"
    gold_dir   = DATA_DIR / "gold"
    gold_dir.mkdir(parents=True, exist_ok=True)

    results = {}

    for parquet_file in sorted(silver_dir.glob("*.parquet")):
        df = pd.read_parquet(parquet_file)
        rows_in = len(df)

        logger.info(f"Processing {parquet_file.name} ({rows_in} rows)")

        df = _add_indicators(df)

        df = df.iloc[WARMUP_ROWS:].reset_index(drop=True)
        rows_dropped = rows_in - len(df)

        out_path = gold_dir / parquet_file.name
        df.to_parquet(out_path, index=False)

        indicators = [
            "rsi_14", "ema_12", "ema_26", "macd", "macd_signal",
            "macd_histogram", "bb_upper", "bb_middle", "bb_lower", "volume_sma_20",
        ]
        logger.info(
            f"Saved {out_path} | rows={len(df)} "
            f"dropped={rows_dropped} (warm-up) | indicators={len(indicators)}"
        )
        results[parquet_file.stem] = df

    return results


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    save_gold()
