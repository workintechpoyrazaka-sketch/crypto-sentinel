import logging
import pandas as pd
from pathlib import Path
from config.settings import DATA_DIR

logger = logging.getLogger(__name__)

TIMEFRAME_FREQ = {
    "1d": "1D",
    "1h": "1h",
    "15m": "15min",
}

MAX_FFILL_GAPS = 3


def _parse_timeframe(filename: str) -> str:
    """Extract timeframe suffix from filename like BTC_USDT_1h.parquet -> '1h'."""
    stem = Path(filename).stem          # e.g. BTC_USDT_1h
    return stem.rsplit("_", 1)[-1]      # e.g. 1h


def _clean(df: pd.DataFrame, timeframe: str) -> tuple[pd.DataFrame, dict]:
    stats = {"duplicates_removed": 0, "gaps_found": 0, "gaps_filled": 0, "validation_failures": 0}

    # Sort and deduplicate
    df = df.sort_values("timestamp").reset_index(drop=True)
    before = len(df)
    df = df.drop_duplicates(subset="timestamp").reset_index(drop=True)
    stats["duplicates_removed"] = before - len(df)

    # Gap detection and filling
    freq = TIMEFRAME_FREQ.get(timeframe)
    df = df.set_index("timestamp")
    df["gap_filled"] = False

    if freq:
        full_idx = pd.date_range(df.index.min(), df.index.max(), freq=freq, tz="UTC")
        missing = full_idx.difference(df.index)
        stats["gaps_found"] = len(missing)

        df = df.reindex(full_idx)
        df["gap_filled"] = df["gap_filled"].isna()  # True for newly inserted rows

        # Forward-fill runs of <= MAX_FFILL_GAPS consecutive missing candles
        ohlcv_cols = ["open", "high", "low", "close", "volume"]
        gap_group = (~df["gap_filled"]).cumsum()
        for col in ohlcv_cols:
            df[col] = df.groupby(gap_group)[col].transform(
                lambda s: s.ffill(limit=MAX_FFILL_GAPS)
            )

        # Rows still NaN after limited ffill become unfillable — drop them
        still_missing = df["open"].isna()
        if still_missing.any():
            logger.warning(f"  {still_missing.sum()} candles could not be filled (gap > {MAX_FFILL_GAPS}) — dropping")
            df = df[~still_missing]

        stats["gaps_filled"] = int(df["gap_filled"].sum())

    df = df.reset_index().rename(columns={"index": "timestamp"})

    # Type validation
    ohlcv_cols = ["open", "high", "low", "close", "volume"]
    for col in ohlcv_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    failures = 0
    failures += (df[ohlcv_cols] < 0).any(axis=1).sum()
    failures += (df["high"] < df["low"]).sum()
    failures += (df["high"] < df["open"]).sum()
    failures += (df["high"] < df["close"]).sum()
    failures += (df["low"] > df["open"]).sum()
    failures += (df["low"] > df["close"]).sum()
    stats["validation_failures"] = int(failures)
    if failures:
        logger.warning(f"  {failures} validation failure(s) detected (rows kept, flagged in logs)")

    return df, stats


def save_silver() -> dict:
    bronze_dir = DATA_DIR / "bronze"
    silver_dir = DATA_DIR / "silver"
    silver_dir.mkdir(parents=True, exist_ok=True)

    results = {}

    for parquet_file in sorted(bronze_dir.glob("*.parquet")):
        timeframe = _parse_timeframe(parquet_file.name)
        df = pd.read_parquet(parquet_file)

        logger.info(f"Processing {parquet_file.name} ({len(df)} rows)")

        df, stats = _clean(df, timeframe)

        out_path = silver_dir / parquet_file.name
        df.to_parquet(out_path, index=False)

        logger.info(
            f"Saved {out_path} | rows={len(df)} | dupes_removed={stats['duplicates_removed']} "
            f"gaps_found={stats['gaps_found']} gaps_filled={stats['gaps_filled']} "
            f"validation_failures={stats['validation_failures']}"
        )
        results[parquet_file.stem] = df

    return results


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    save_silver()
