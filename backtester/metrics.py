import math
from typing import Optional
import pandas as pd


# ---------------------------------------------------------------------------
# Individual metrics
# ---------------------------------------------------------------------------

def total_return(trades: list[dict], initial_capital: float) -> float:
    """Net PnL as a fraction of initial capital."""
    net_pnl = sum(t["pnl"] - t["fees_paid"] for t in trades)
    return net_pnl / initial_capital


def sharpe_ratio(equity_curve: pd.Series, risk_free_rate: float = 0.0) -> float:
    """
    Annualized Sharpe ratio from an hourly equity curve.
    Uses √8760 to annualize (24 × 365 hours in crypto).
    """
    returns = equity_curve.pct_change().dropna()
    if returns.std() == 0:
        return 0.0
    excess = returns - risk_free_rate / 8760
    return float((excess.mean() / excess.std()) * math.sqrt(8760))


def max_drawdown(equity_curve: pd.Series) -> dict:
    """
    Maximum drawdown as a fraction, with peak and trough timestamps.
    Returns {"max_drawdown": float, "peak_time": timestamp, "trough_time": timestamp}.
    """
    rolling_peak = equity_curve.cummax()
    drawdown = (equity_curve - rolling_peak) / rolling_peak

    trough_idx = drawdown.idxmin()
    peak_idx   = rolling_peak[:trough_idx].idxmax()

    return {
        "max_drawdown": float(drawdown.min()),
        "peak_time":    peak_idx,
        "trough_time":  trough_idx,
    }


def win_rate(trades: list[dict]) -> float:
    if not trades:
        return 0.0
    wins = sum(1 for t in trades if t["pnl"] - t["fees_paid"] > 0)
    return wins / len(trades)


def profit_factor(trades: list[dict]) -> float:
    """Gross profit / gross loss. Returns inf if there are no losing trades."""
    gross_profit = sum(t["pnl"] - t["fees_paid"] for t in trades if t["pnl"] - t["fees_paid"] > 0)
    gross_loss   = abs(sum(t["pnl"] - t["fees_paid"] for t in trades if t["pnl"] - t["fees_paid"] < 0))
    if gross_loss == 0:
        return float("inf")
    return gross_profit / gross_loss


def avg_win_loss_ratio(trades: list[dict]) -> float:
    """Average net PnL of winning trades / abs average net PnL of losing trades."""
    net = [t["pnl"] - t["fees_paid"] for t in trades]
    wins   = [p for p in net if p > 0]
    losses = [p for p in net if p < 0]
    if not wins or not losses:
        return 0.0
    return (sum(wins) / len(wins)) / abs(sum(losses) / len(losses))


def total_trades(trades: list[dict]) -> int:
    return len(trades)


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def generate_report(
    trades: list[dict],
    equity_curve: pd.Series,
    initial_capital: float,
    risk_free_rate: float = 0.0,
) -> dict:
    dd = max_drawdown(equity_curve)

    report = {
        "total_trades":        total_trades(trades),
        "total_return":        total_return(trades, initial_capital),
        "sharpe_ratio":        sharpe_ratio(equity_curve, risk_free_rate),
        "max_drawdown":        dd["max_drawdown"],
        "max_drawdown_peak":   dd["peak_time"],
        "max_drawdown_trough": dd["trough_time"],
        "win_rate":            win_rate(trades),
        "profit_factor":       profit_factor(trades),
        "avg_win_loss_ratio":  avg_win_loss_ratio(trades),
        "total_fees_paid":     sum(t["fees_paid"] for t in trades),
        "net_pnl":             sum(t["pnl"] - t["fees_paid"] for t in trades),
    }
    return report
