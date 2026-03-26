import logging
from pathlib import Path
from datetime import datetime

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from backtester.engine import BacktestResult
from backtester.metrics import max_drawdown

logger = logging.getLogger(__name__)

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def _drawdown_series(equity_curve: pd.Series) -> pd.Series:
    rolling_peak = equity_curve.cummax()
    return (equity_curve - rolling_peak) / rolling_peak


def _trade_markers(trades: list[dict], equity_curve: pd.Series):
    """Return (entry_times, entry_equity, exit_times, exit_equity) for scatter markers."""
    entry_times  = [t["entry_time"] for t in trades]
    exit_times   = [t["exit_time"]  for t in trades]
    entry_equity = [equity_curve.asof(t) for t in entry_times]
    exit_equity  = [equity_curve.asof(t) for t in exit_times]
    return entry_times, entry_equity, exit_times, exit_equity


def _trade_table(trades: list[dict]) -> go.Table:
    if not trades:
        return go.Table(header=dict(values=["No trades"]), cells=dict(values=[[]]))

    df = pd.DataFrame(trades)
    df["entry_time"] = pd.to_datetime(df["entry_time"]).dt.strftime("%Y-%m-%d %H:%M")
    df["exit_time"]  = pd.to_datetime(df["exit_time"]).dt.strftime("%Y-%m-%d %H:%M")
    df["pnl"]        = df["pnl"].map("{:+.2f}".format)
    df["net_pnl"]    = df["net_pnl"].map("{:+.2f}".format)
    df["fees_paid"]  = df["fees_paid"].map("{:.2f}".format)
    df["entry_price"] = df["entry_price"].map("{:.2f}".format)
    df["exit_price"]  = df["exit_price"].map("{:.2f}".format)

    cols = ["pair", "direction", "entry_time", "exit_time",
            "entry_price", "exit_price", "pnl", "fees_paid", "net_pnl", "forced_exit"]
    df = df[cols]

    cell_colors = [
        ["#fff0f0" if str(v).startswith("-") else "#f0fff0" if str(v).startswith("+") else "white"
         for v in df["net_pnl"]]
    ] * len(cols)

    return go.Table(
        header=dict(
            values=[c.replace("_", " ").title() for c in cols],
            fill_color="#2c2c2c",
            font=dict(color="white", size=12),
            align="left",
        ),
        cells=dict(
            values=[df[c].tolist() for c in cols],
            fill_color=cell_colors,
            align="left",
            font=dict(size=11),
        ),
    )


def plot(result: BacktestResult, pair: str, strategy_name: str) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    equity  = result.equity_curve
    trades  = result.trades
    metrics = result.metrics
    dd      = _drawdown_series(equity)

    entry_times, entry_equity, exit_times, exit_equity = _trade_markers(trades, equity)

    # 3-row layout: equity + markers | drawdown | trade table
    fig = make_subplots(
        rows=3, cols=1,
        row_heights=[0.45, 0.25, 0.30],
        shared_xaxes=False,
        vertical_spacing=0.06,
        subplot_titles=[
            f"{pair} — Equity Curve",
            "Drawdown",
            "Trade Log",
        ],
        specs=[[{"type": "xy"}], [{"type": "xy"}], [{"type": "table"}]],
    )

    # --- Equity curve ---
    fig.add_trace(go.Scatter(
        x=equity.index, y=equity.values,
        mode="lines", name="Equity",
        line=dict(color="#4e9af1", width=1.5),
    ), row=1, col=1)

    # Buy markers
    if entry_times:
        fig.add_trace(go.Scatter(
            x=entry_times, y=entry_equity,
            mode="markers", name="Buy",
            marker=dict(symbol="triangle-up", color="lime", size=9, line=dict(width=1, color="darkgreen")),
        ), row=1, col=1)

    # Sell markers
    if exit_times:
        fig.add_trace(go.Scatter(
            x=exit_times, y=exit_equity,
            mode="markers", name="Sell",
            marker=dict(symbol="triangle-down", color="tomato", size=9, line=dict(width=1, color="darkred")),
        ), row=1, col=1)

    # --- Drawdown ---
    fig.add_trace(go.Scatter(
        x=dd.index, y=dd.values * 100,
        mode="lines", name="Drawdown %",
        fill="tozeroy",
        line=dict(color="tomato", width=1),
        fillcolor="rgba(255,99,71,0.25)",
    ), row=2, col=1)

    # Max drawdown annotation
    dd_info = max_drawdown(equity)
    fig.add_annotation(
        x=dd_info["trough_time"],
        y=float(dd.min() * 100),
        text=f"Max DD {dd_info['max_drawdown']:.1%}",
        showarrow=True, arrowhead=2,
        font=dict(color="tomato", size=10),
        row=2, col=1,
    )

    # --- Trade table ---
    fig.add_trace(_trade_table(trades), row=3, col=1)

    # --- Layout ---
    total_ret = metrics["total_return"]
    sharpe    = metrics["sharpe_ratio"]
    win       = metrics["win_rate"]
    n_trades  = metrics["total_trades"]

    fig.update_layout(
        title=dict(
            text=(
                f"<b>{strategy_name} | {pair}</b><br>"
                f"<sup>Return: {total_ret:+.2%}  |  Sharpe: {sharpe:.2f}  |  "
                f"Win Rate: {win:.1%}  |  Trades: {n_trades}</sup>"
            ),
            font=dict(size=16),
        ),
        template="plotly_dark",
        height=1100,
        showlegend=True,
        legend=dict(orientation="h", y=1.02, x=0),
        margin=dict(t=100, b=40, l=60, r=40),
    )
    fig.update_yaxes(title_text="USD", row=1, col=1)
    fig.update_yaxes(title_text="Drawdown %", row=2, col=1)

    timestamp  = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_pair  = pair.replace("/", "_")
    filename   = f"{strategy_name}_{safe_pair}_{timestamp}.html"
    out_path   = RESULTS_DIR / filename

    fig.write_html(str(out_path))
    logger.info(f"Saved visualisation → {out_path}")

    return out_path
