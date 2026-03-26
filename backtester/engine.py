from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass

import pandas as pd

from backtester.metrics import generate_report
from config.settings import POSITION_SIZE_PCT, SLIPPAGE_BPS

logger = logging.getLogger(__name__)

FEE_RATE = 0.001        # 0.1% per side
SLIPPAGE = SLIPPAGE_BPS / 10_000


# ---------------------------------------------------------------------------
# Signal constants
# ---------------------------------------------------------------------------

BUY  = "BUY"
SELL = "SELL"
HOLD = "HOLD"


# ---------------------------------------------------------------------------
# BaseStrategy interface
# ---------------------------------------------------------------------------

class BaseStrategy(ABC):
    @abstractmethod
    def generate_signal(self, row: pd.Series) -> str:
        """Return BUY, SELL, or HOLD given a single feature row."""


# ---------------------------------------------------------------------------
# Result
# ---------------------------------------------------------------------------

@dataclass
class BacktestResult:
    equity_curve: pd.Series
    trades: list[dict]
    metrics: dict


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------

class BacktestEngine:
    def __init__(
        self,
        strategy: BaseStrategy,
        initial_capital: float = 10_000.0,
        tax_rate: float = 0.0,
    ):
        self.strategy = strategy
        self.initial_capital = initial_capital
        self.tax_rate = tax_rate

    def run(self, features: pd.DataFrame, pair: str) -> BacktestResult:
        capital = self.initial_capital
        position = None          # dict when open, None when flat
        trades: list[dict] = []
        equity_points: list[tuple] = []

        for _, row in features.iterrows():
            timestamp = row["timestamp"]
            price = row["close"]

            # Mark-to-market equity (unrealised P&L included)
            unrealised = 0.0
            if position is not None:
                unrealised = (price - position["entry_price"]) * position["size"]
            equity_points.append((timestamp, capital + unrealised))

            signal = self.strategy.generate_signal(row)

            if signal == BUY and position is None:
                capital, position = self._open(capital, price, timestamp, pair)

            elif signal == SELL and position is not None:
                capital, trade = self._close(position, price, timestamp, capital)
                trades.append(trade)
                position = None

        # Close any open position at the last price
        if position is not None:
            last_row = features.iloc[-1]
            capital, trade = self._close(
                position, last_row["close"], last_row["timestamp"], capital,
                forced=True,
            )
            trades.append(trade)

        equity_curve = pd.Series(
            [e for _, e in equity_points],
            index=[t for t, _ in equity_points],
            name="equity",
        )

        metrics = generate_report(trades, equity_curve, self.initial_capital)

        logger.info(
            f"Backtest complete | pair={pair} trades={len(trades)} "
            f"return={metrics['total_return']:.2%} sharpe={metrics['sharpe_ratio']:.2f} "
            f"max_dd={metrics['max_drawdown']:.2%}"
        )

        return BacktestResult(equity_curve=equity_curve, trades=trades, metrics=metrics)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _open(self, capital: float, price: float, timestamp, pair: str) -> tuple[float, dict]:
        fill_price = price * (1 + SLIPPAGE)
        notional = capital * POSITION_SIZE_PCT
        size = notional / fill_price
        fee = notional * FEE_RATE
        capital -= fee   # entry fee hits capital immediately
        logger.debug(f"OPEN  {pair} @ {fill_price:.4f}  size={size:.6f}  fee={fee:.4f}  t={timestamp}")
        position = {
            "entry_time":  timestamp,
            "pair":        pair,
            "direction":   "long",
            "entry_price": fill_price,
            "size":        size,
            "entry_fee":   fee,
        }
        return capital, position

    def _close(
        self,
        position: dict,
        price: float,
        timestamp,
        capital: float,
        forced: bool = False,
    ) -> tuple[float, dict]:
        fill_price = price * (1 - SLIPPAGE)
        proceeds = fill_price * position["size"]
        entry_cost = position["entry_price"] * position["size"]
        gross_pnl = proceeds - entry_cost
        exit_fee = proceeds * FEE_RATE
        fees_paid = position["entry_fee"] + exit_fee  # total fees for reporting

        # Tax applied only on profitable trades
        tax = max(gross_pnl, 0) * self.tax_rate
        net_pnl = gross_pnl - fees_paid - tax

        # entry_fee already deducted at open — only subtract exit_fee and tax here
        capital += gross_pnl - exit_fee - tax

        trade = {
            "entry_time":  position["entry_time"],
            "exit_time":   timestamp,
            "pair":        position["pair"],
            "direction":   position["direction"],
            "entry_price": position["entry_price"],
            "exit_price":  fill_price,
            "size":        position["size"],
            "pnl":         gross_pnl,
            "fees_paid":   fees_paid,
            "tax":         tax,
            "net_pnl":     net_pnl,
            "forced_exit": forced,
        }

        logger.debug(
            f"CLOSE {position['pair']} @ {fill_price:.4f}  pnl={net_pnl:.4f}  "
            f"fees={fees_paid:.4f}  forced={forced}  t={timestamp}"
        )
        return capital, trade
