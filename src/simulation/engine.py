"""Orchestrator: runs the four agents in order for each trading day. The same class serves
backtest, replay and live mode; only the data source and the ledger file differ.

Daily cycle for session t (after the Seoul close of t):
  0. ExecutionAgent fills the order decided on the previous session at TODAY's open
     (block "ExecutionAgent" of the previous decision_id).
  1. ForecastAgent  -> 2. StrategyAgent -> 3. RiskAgent   (three blocks for decision_id of t)
  The approved order stays pending until the next session's open.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.agents.agents import (ExecutionAgent, ForecastAgent, RiskAgent, RiskParams,
                               StrategyAgent, StrategyParams)
from src.agents.messages import MarketSnapshot, RiskMessage
from src.simulation.portfolio import Costs, Portfolio

MODE_PREFIX = {"backtest": "BT", "replay": "RP", "live": "LV", "validation": "VA"}


@dataclass
class DayRecord:
    date: str
    open: float
    close: float
    equity: float
    cash: float
    shares: int
    weight: float
    predicted_return: float
    signal_z: float
    signal: str
    trend: str
    risk_status: str
    order_side: str
    order_qty: int
    fill_side: str = "NONE"
    fill_qty: int = 0
    fill_price: float = float("nan")
    costs: float = 0.0


class Orchestrator:
    def __init__(self, cfg: dict, sp: StrategyParams, forecast_agent: ForecastAgent,
                 mode: str = "backtest", ledger=None, state: dict | None = None,
                 cost_multiplier: float = 1.0, capital_krw: float | None = None,
                 model_version: str = "", config_version: str = ""):
        self.cfg, self.mode = cfg, mode
        self.costs = Costs.from_cfg(cfg, cost_multiplier)
        state = state or {}
        self.pf = (Portfolio.from_dict(state["portfolio"]) if "portfolio" in state
                   else Portfolio(cash=float(capital_krw)))
        self.forecast = forecast_agent
        self.strategy = StrategyAgent(sp, state.get("strategy_state"))
        self.risk = RiskAgent(RiskParams.from_cfg(cfg), self.costs, state.get("risk_state"))
        self.execution = ExecutionAgent(self.costs, ledger, {"model_version": model_version,
                                                             "config_version": config_version})
        self.pending: dict | None = state.get("pending")
        self.last_date: str | None = state.get("last_date")
        self.records: list[DayRecord] = []

    # ------------------------------------------------------------------ one session
    def process_day(self, date, open_px: float, close_px: float, features: dict,
                    run_label: str | None = None, decide: bool = True) -> DayRecord:
        d = pd.Timestamp(date).strftime("%Y-%m-%d")
        ex = self.execution
        ex.context["run_label"] = run_label or self.mode
        fill_side, fill_qty, fill_px, fill_cost = "NONE", 0, float("nan"), 0.0

        # 0. execute yesterday's decision at today's open
        if self.pending is not None:
            order = RiskMessage(**self.pending["order"])
            em = ex.fill(order, self.pending["decision_date"], d, open_px, self.pf)
            ex.record("ExecutionAgent", em)
            fill_side, fill_qty, fill_px = em.side, em.quantity, em.fill_price
            fill_cost = em.commission + em.tax + em.slippage_cost
            self.pending = None

        snap = MarketSnapshot(d, float(close_px), features)
        did = f"{MODE_PREFIX.get(self.mode, 'XX')}-{d}"
        port = self.pf.snapshot(close_px)
        if not decide:
            self.last_date = d
            rec = DayRecord(d, open_px, close_px, self.pf.value(close_px), self.pf.cash, self.pf.shares,
                            self.pf.weight(close_px), np.nan, np.nan, "NONE", "", "", "NONE", 0,
                            fill_side, fill_qty, fill_px, fill_cost)
            self.records.append(rec)
            return rec

        # 1. forecast
        fm = self.forecast.run(did, snap)
        ex.record("ForecastAgent", fm, {"close": close_px, "portfolio": port,
                                         "forecast": {"predicted_return": fm.predicted_return,
                                                      "uncertainty": fm.uncertainty}})
        # 2. strategy
        sm = self.strategy.run(fm, snap, self.pf.weight(close_px))
        ex.record("StrategyAgent", sm, {"close": close_px, "portfolio": port,
                                         "forecast": {"predicted_return": fm.predicted_return},
                                         "signal": sm.signal})
        # 3. risk
        rm = self.risk.run(sm, snap, self.pf)
        ex.record("RiskAgent", rm, {"close": close_px, "portfolio": port, "signal": sm.signal})
        self.pending = {"decision_date": d, "order": rm.to_dict()}
        self.last_date = d

        rec = DayRecord(d, open_px, close_px, self.pf.value(close_px), self.pf.cash, self.pf.shares,
                        self.pf.weight(close_px), fm.predicted_return, fm.signal_z, sm.signal,
                        sm.trend_state, rm.status, rm.order_side, rm.order_quantity,
                        fill_side, fill_qty, fill_px, fill_cost)
        self.records.append(rec)
        return rec

    # ------------------------------------------------------------------ persistence (live)
    def state(self) -> dict:
        return {"portfolio": self.pf.to_dict(), "strategy_state": self.strategy.state,
                "risk_state": self.risk.state, "pending": self.pending, "last_date": self.last_date}

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame([r.__dict__ for r in self.records]).set_index("date")


def run_period(cfg: dict, prices: pd.DataFrame, X: pd.DataFrame, table: pd.DataFrame,
               sp: StrategyParams, start, end, capital_krw: float, horizon: int, model: str = "",
               ledger=None, mode: str = "backtest", cost_multiplier: float = 1.0,
               model_version: str = "", config_version: str = "", run_label: str | None = None
               ) -> Orchestrator:
    """Simulate every session in [start, end]. Decisions are made on each session's close and
    filled at the next session's open; the order from the last session stays pending."""
    idx = X.index[(X.index >= pd.Timestamp(start)) & (X.index <= pd.Timestamp(end))]
    fa = ForecastAgent(table, horizon, model, model_version, centered=sp.centered)
    orch = Orchestrator(cfg, sp, fa, mode, ledger, capital_krw=capital_krw,
                        cost_multiplier=cost_multiplier, model_version=model_version,
                        config_version=config_version)
    feats = X.loc[idx, ["sma_ratio_200", "sma200_slope", "sma_ratio_50", "vol_ratio"]].to_dict("index")
    op, cl = prices.loc[idx, "open"].to_numpy(), prices.loc[idx, "close"].to_numpy()
    for i, t in enumerate(idx):
        orch.process_day(t, float(op[i]), float(cl[i]), feats[t], run_label)
    return orch
