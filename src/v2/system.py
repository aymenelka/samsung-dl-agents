"""Version 2 of the trading system: simple, readable rules on top of the SAME frozen GRU model.

Why a v2?  The frozen v1 system lost 5.83 % on the test year because it sat in cash 93 % of
the time (its forecast signal was biased downward) and its only trade was closed by a
portfolio drawdown stop. v2 keeps the v1 model, data, costs, agents and blockchain, and
changes only the decision rules:

  StrategyAgent v2 (3 rules)
    1. Price above its N-day average  -> be invested (target 100 %, capped to 95 % by risk).
    2. ...but the GRU forecasts a fall (strength z < -z_cut)  -> hold only 50 %.
    3. Price below its N-day average  -> cash, unless the GRU forecasts a strong rise
       (z > +z_cut)  -> 50 %.
    The GRU strength z is "centred": today's forecast compared with its own recent forecasts,
    which removes the downward bias seen in v1.

  RiskAgent v2 (2 rules)
    1. Trailing stop: sell everything if the close falls `trailing_stop` below the highest
       close since we bought; then no new buys for `cooldown_days` sessions.
    2. Never more than 95 % of equity in the stock, whole shares, enough cash for costs.

Everything else (ForecastAgent, ExecutionAgent, costs, next-open execution, signed ledger) is
the v1 code, unchanged.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace

import pandas as pd

from src.agents.agents import ForecastAgent, RiskAgent, RiskParams, StrategyParams
from src.agents.messages import MarketSnapshot, StrategyMessage
from src.simulation.engine import Orchestrator

FULL, HALF, CASH = 1.0, 0.5, 0.0


@dataclass
class V2Params:
    trend_window: int = 200        # moving average used for the trend: 50 or 200 sessions
    use_forecast: bool = True      # False = trend rule only (reported for comparison, never selected)
    z_cut: float = 1.0             # GRU forecast strength needed to change the position
    trailing_stop: float = 0.15    # 0 = no trailing stop
    cooldown_days: int = 5         # no new buys for this many sessions after a trailing stop

    def label(self) -> str:
        dl = f"GRU z{self.z_cut}" if self.use_forecast else "no GRU"
        stop = f"trail {self.trailing_stop:.0%}" if self.trailing_stop else "no stop"
        return f"SMA{self.trend_window} + {dl} + {stop}"

    def to_dict(self) -> dict:
        return asdict(self)


# ----------------------------------------------------------------------------- agents
class StrategyAgentV2:
    agent_id = "StrategyAgent"

    def __init__(self, p: V2Params, state: dict | None = None):
        self.p = p
        self.state = state or {}

    def run(self, fc, snap: MarketSnapshot, current_weight: float) -> StrategyMessage:
        p, z = self.p, fc.signal_z
        gap = snap.features[f"sma_ratio_{p.trend_window}"]          # price vs its average
        uptrend = gap > 0
        where = f"price {gap:+.1%} vs its {p.trend_window}-day average"
        if uptrend:
            target, why = FULL, f"{where}: uptrend, stay invested"
            if p.use_forecast and z < -p.z_cut:
                target, why = HALF, f"{where} but the GRU forecasts a fall (z={z:+.2f}): hold only half"
        else:
            target, why = CASH, f"{where}: downtrend, stay in cash"
            if p.use_forecast and z > p.z_cut:
                target, why = HALF, f"{where} but the GRU forecasts a strong rise (z={z:+.2f}): half position"
        w, eps = current_weight, 0.05
        signal = "BUY" if target > w + eps else "SELL" if target < w - eps else "HOLD"
        return StrategyMessage(fc.decision_id, snap.date, signal, target, round(w, 4),
                               "UPTREND" if uptrend else "DOWNTREND", p.label(),
                               why[0].upper() + why[1:] + ".")


class RiskAgentV2(RiskAgent):
    """v1 risk agent with its drawdown stop and entry stop-loss switched off, plus a trailing
    stop. The v1 code still handles max exposure, cash, whole shares and the buy cooldown."""

    def __init__(self, p: V2Params, costs, state: dict | None = None):
        rp = RiskParams(max_exposure=0.95, stop_loss=1.0, stop_cooldown_days=p.cooldown_days,
                        max_drawdown_stop=1.0, drawdown_resume_days=0)
        super().__init__(rp, costs, state)
        self.trail, self.cooldown_days = p.trailing_stop, p.cooldown_days
        self.state.setdefault("high", None)

    def run(self, sm, snap, pf):
        st, px = self.state, snap.close
        st["high"] = (max(st["high"] or px, px)) if pf.shares > 0 else None
        hit = bool(self.trail and pf.shares > 0 and px <= st["high"] * (1 - self.trail))
        if hit:
            high = st["high"]
            sm = replace(sm, target_weight=CASH)
        msg = super().run(sm, snap, pf)
        if hit:
            st["cooldown"], st["high"] = self.cooldown_days, None
            msg.rules_applied.insert(0, "TRAILING_STOP")
            msg.reason = (f"Trailing stop: close {px:,.0f} is {px / high - 1:.1%} below the highest "
                          f"close {high:,.0f} since entry; sell and wait {self.cooldown_days} sessions. "
                          + msg.reason)
        return msg


class OrchestratorV2(Orchestrator):
    """The v1 orchestrator (same daily cycle and ledger) with the two v2 agents plugged in."""

    def __init__(self, cfg: dict, p: V2Params, forecast_agent: ForecastAgent, **kw):
        super().__init__(cfg, StrategyParams(), forecast_agent, **kw)
        state = kw.get("state") or {}                     # saved state of a live portfolio
        self.strategy = StrategyAgentV2(p, state.get("strategy_state"))
        self.risk = RiskAgentV2(p, self.costs, state.get("risk_state"))


def load_frozen_v2() -> V2Params | None:
    """The frozen v2 rules, or None if v2 has not been frozen."""
    import json
    from src.common import ROOT
    fp = ROOT / "reports/v2/frozen_v2.json"
    return V2Params(**json.loads(fp.read_text())["rules"]) if fp.exists() else None


# ----------------------------------------------------------------------------- simulation
def simulate(cfg: dict, ds: dict, forecasts: pd.DataFrame, p: V2Params, start, end,
             capital_krw: float, ledger=None, mode: str = "validation", cost_multiplier: float = 1.0,
             model_version: str = "", config_version: str = "", run_label: str | None = None
             ) -> OrchestratorV2:
    """Run every session in [start, end]: decide at the close, fill at the next open."""
    X, prices = ds["X"], ds["prices"]
    days = X.index[(X.index >= pd.Timestamp(start)) & (X.index <= pd.Timestamp(end))]
    fa = ForecastAgent(forecasts, cfg["frozen"]["horizon"], cfg["frozen"]["model"], model_version,
                       centered=True)
    orch = OrchestratorV2(cfg, p, fa, mode=mode, ledger=ledger, capital_krw=capital_krw,
                          cost_multiplier=cost_multiplier, model_version=model_version,
                          config_version=config_version)
    feats = X.loc[days].to_dict("index")
    for t in days:
        orch.process_day(t, float(prices.at[t, "open"]), float(prices.at[t, "close"]), feats[t], run_label)
    return orch


def candidates() -> list[V2Params]:
    """The small v2 search grid (24 rule sets: 18 with the GRU, 6 trend-only for comparison)."""
    out = []
    for n in (50, 200):
        for stop in (0.0, 0.10, 0.15):
            out.append(V2Params(n, use_forecast=False, z_cut=0.0, trailing_stop=stop))
            for zc in (0.5, 1.0, 1.5):
                out.append(V2Params(n, use_forecast=True, z_cut=zc, trailing_stop=stop))
    return out
