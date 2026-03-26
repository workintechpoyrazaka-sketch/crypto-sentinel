import pandas as pd
from backtester.engine import BaseStrategy, BUY, SELL, HOLD


class RSIMeanReversionStrategy(BaseStrategy):
    """
    BUY when rsi_14 drops below 30 (oversold).
    SELL when rsi_14 rises above 70 (overbought).
    """

    def generate_signal(self, row: pd.Series) -> str:
        rsi = row["rsi_14"]

        if rsi < 30:
            return BUY
        if rsi > 70:
            return SELL
        return HOLD
