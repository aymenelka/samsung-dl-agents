"""Portfolio and FX metrics. Net profit = V_T - V_0 on the mark-to-market close value; costs
are already inside V_T (they were paid in cash), so they are never subtracted twice."""
from __future__ import annotations

import numpy as np
import pandas as pd


def drawdown(equity: pd.Series) -> pd.Series:
    return equity / equity.cummax() - 1


def portfolio_metrics(equity: pd.Series, v0: float, cfg: dict, fees: float = 0.0,
                      slippage: float = 0.0, n_trades: int = 0, closed: list | None = None) -> dict:
    n = cfg["metrics"]["trading_days_per_year"]
    rf = cfg["metrics"]["risk_free_annual"]
    eq = pd.concat([pd.Series([v0]), equity.reset_index(drop=True)])
    r = eq.pct_change().dropna()
    vT = float(equity.iloc[-1])
    years = len(equity) / n
    ex = r - rf / n
    sharpe = float(ex.mean() / r.std() * np.sqrt(n)) if r.std() > 0 else 0.0
    closed = closed or []
    return {"final_value_krw": vT, "net_profit_krw": vT - v0, "total_return": vT / v0 - 1,
            "annual_return": (vT / v0) ** (1 / years) - 1 if years > 0 else np.nan,
            "max_drawdown": float(-drawdown(eq).min()), "sharpe": sharpe,
            "volatility_annual": float(r.std() * np.sqrt(n)), "n_trades": int(n_trades),
            "win_rate": float(np.mean([p > 0 for p in closed])) if closed else np.nan,
            "n_round_trips": len(closed), "fees_krw": fees, "slippage_krw": slippage,
            "costs_total_krw": fees + slippage,
            "exposure": np.nan, "sessions": int(len(equity))}


def fx_breakdown(v0_krw: float, vT_krw: float, fx0: float, fxT: float) -> dict:
    """USD result split into trading result (at the start FX rate) and FX effect."""
    usd0, usdT = v0_krw / fx0, vT_krw / fxT
    trading = (vT_krw - v0_krw) / fx0
    fx_effect = vT_krw / fxT - vT_krw / fx0
    return {"start_value_usd": usd0, "final_value_usd": usdT, "net_profit_usd": usdT - usd0,
            "trading_result_usd_at_start_fx": trading, "fx_effect_usd": fx_effect,
            "fx_start_krw_per_usd": fx0, "fx_end_krw_per_usd": fxT}


def orch_metrics(orch, v0: float, cfg: dict) -> dict:
    df = orch.frame()
    m = portfolio_metrics(df["equity"], v0, cfg, orch.pf.fees_paid, orch.pf.slippage_paid,
                          orch.pf.n_fills, orch.pf.closed_trades)
    m["exposure"] = float(df["weight"].mean())
    return m
