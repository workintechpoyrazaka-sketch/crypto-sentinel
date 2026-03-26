from pathlib import Path
from dotenv import load_dotenv
import os

load_dotenv()

# Project root is one level up from config/
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"

TRADING_PAIRS = ["BTC/USDT", "ETH/USDT"]

TIMEFRAMES = {
    "1d": "Daily",
    "1h": "Hourly",
    "15m": "15-Minute",
}

# Public config for market data — no keys needed, hits real Binance
BINANCE_PUBLIC = {
    "options": {"defaultType": "spot"},
}

# Authenticated config for order execution — testnet/sandbox
BINANCE_CONFIG = {
    "apiKey": os.getenv("BINANCE_API_KEY"),
    "secret": os.getenv("BINANCE_API_SECRET"),
    "sandbox": True,  # testnet
}

HISTORICAL_START = "2024-03-24"

POSITION_SIZE_PCT = 0.20  # fraction of portfolio per trade
SLIPPAGE_BPS = 0          # basis points of slippage (0 = ideal fill)
