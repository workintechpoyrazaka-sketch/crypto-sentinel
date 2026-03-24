import logging
from config.settings import DATA_DIR
from data_pipeline.collector import collect_all

logger = logging.getLogger(__name__)


def save_bronze() -> dict:
    results = collect_all()

    bronze_dir = DATA_DIR / "bronze"
    bronze_dir.mkdir(parents=True, exist_ok=True)

    for (symbol, timeframe), df in results.items():
        filename = f"{symbol.replace('/', '_')}_{timeframe}.parquet"
        path = bronze_dir / filename
        df.to_parquet(path, index=False)
        logger.info(f"Saved {path} ({len(df)} rows)")

    return results


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    save_bronze()
