import pandas as pd
from backtester.engine import BaseStrategy, BUY, SELL, HOLD


class SMACrossoverStrategy(BaseStrategy):
    """
    BUY when ema_12 crosses above ema_26.
    SELL when ema_12 crosses below ema_26.
    Requires two consecutive rows to detect a crossover, so the strategy
    tracks the previous row's values internally.
    """

    def __init__(self):
        self._prev_ema_12: float | None = None
        self._prev_ema_26: float | None = None

    def generate_signal(self, row: pd.Series) -> str:
        ema_12 = row["ema_12"]
        ema_26 = row["ema_26"]

        signal = HOLD

        if self._prev_ema_12 is not None:
            was_below = self._prev_ema_12 <= self._prev_ema_26
            was_above = self._prev_ema_12 >= self._prev_ema_26

            if was_below and ema_12 > ema_26:
                signal = BUY
            elif was_above and ema_12 < ema_26:
                signal = SELL

        self._prev_ema_12 = ema_12
        self._prev_ema_26 = ema_26

        return signal
