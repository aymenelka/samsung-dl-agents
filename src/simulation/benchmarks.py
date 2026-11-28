"""Benchmarks with the SAME costs and execution rule (decide at close t, trade at open t+1).

* Buy and Hold: buy the maximum whole number of shares at the first open of the period, hold.
* SMA crossover: hold the stock while SMA20 > SMA50 (adjusted close of day t), else cash.
"""
from __future__ import annotations

import pandas as pd

from src.simulation.metrics import portfolio_metrics
from src.simulation.portfolio import Costs, Portfolio, max_affordable


def _run(prices: pd.DataFrame, hold_from_open: pd.Series, capital: float, costs: Costs, cfg: dict):
    """`hold_from_open[t]` = True if the position should be held from the open of t."""
    pf = Portfolio(cash=capital)
    eq = []
    for t in prices.index:
        o, c = prices.at[t, "open"], prices.at[t, "close"]
        if hold_from_open[t] and pf.shares == 0:
            pf.buy(max_affordable(pf.cash, o, costs), o, costs)
        elif not hold_from_open[t] and pf.shares > 0:
            pf.sell(pf.shares, o, costs)
        eq.append(pf.value(c))
    eq = pd.Series(eq, index=prices.index)
    return eq, portfolio_metrics(eq, capital, cfg, pf.fees_paid, pf.slippage_paid,
                                 pf.n_fills, pf.closed_trades)


def buy_and_hold(prices, capital, cfg, cost_multiplier=1.0):
    return _run(prices, pd.Series(True, index=prices.index), capital, Costs.from_cfg(cfg, cost_multiplier), cfg)


def sma_crossover(prices, all_prices, capital, cfg, fast=20, slow=50, cost_multiplier=1.0):
    c = all_prices["adj_close"]
    decided_at_close = c.rolling(fast).mean() > c.rolling(slow).mean()
    hold = decided_at_close.shift(1).fillna(False).astype(bool).loc[prices.index]
    return _run(prices, hold, capital, Costs.from_cfg(cfg, cost_multiplier), cfg)
