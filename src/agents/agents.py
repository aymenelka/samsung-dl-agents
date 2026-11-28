"""The four autonomous agents. Each has one `run(...)` method with a typed input and output
message. The same code is used in backtest, replay and live mode.

1. ForecastAgent   -> ForecastMessage  (predicted return + uncertainty)
2. StrategyAgent   -> StrategyMessage  (BUY / SELL / HOLD with fixed rules, trend state)
3. RiskAgent       -> RiskMessage      (approve / reduce / reject, with the rule applied)
4. ExecutionAgent  -> ExecutionMessage (virtual fill, portfolio update, ledger blocks)
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from src.agents.messages import (ExecutionMessage, ForecastMessage, MarketSnapshot,
                                 RiskMessage, StrategyMessage)
from src.simulation.portfolio import Costs, Portfolio, max_affordable

Z_WINDOW = 250  # past predictions used to normalise the forecast into a z-score


# =============================================================================== 1. Forecast
def forecast_table(mu: pd.Series, unc: pd.Series) -> pd.DataFrame:
    """Forecast strength from predictions made BEFORE day t only (past 250 sessions):
    z  = mu_t / std(mu_{t-250..t-1})                       (raw level)
    zc = (mu_t - mean(mu_{t-250..t-1})) / std(...)          (centred: removes model bias)"""
    sd = mu.rolling(Z_WINDOW, min_periods=60).std().shift(1)
    mean = mu.rolling(Z_WINDOW, min_periods=60).mean().shift(1)
    return pd.DataFrame({"mu": mu, "unc": unc, "z": mu / sd, "zc": (mu - mean) / sd})


class ForecastAgent:
    agent_id = "ForecastAgent"

    def __init__(self, table: pd.DataFrame, horizon: int, model: str, model_version: str,
                 centered: bool = False):
        self.table, self.horizon, self.model, self.model_version = table, horizon, model, model_version
        self.centered = centered

    def run(self, decision_id: str, snap: MarketSnapshot) -> ForecastMessage:
        r = self.table.loc[pd.Timestamp(snap.date)]
        mu, unc, z = float(r["mu"]), float(r["unc"]), float(r["zc" if self.centered else "z"])
        if not np.isfinite(z):
            z = 0.0
        direction = "a rise" if mu > 0 else "a fall"
        reason = (f"{self.model.upper()} ensemble predicts {direction} of {mu * 100:+.2f}% over the next "
                  f"{self.horizon} session(s) (seed spread {unc * 100:.2f}%, strength z={z:+.2f}"
                  + (" relative to its recent forecasts" if self.centered else "") + ").")
        return ForecastMessage(decision_id, snap.date, self.horizon, mu, unc, z, self.model,
                               self.model_version, reason)


# =============================================================================== 2. Strategy
@dataclass
class StrategyParams:
    kind: str = "threshold"          # threshold | sizing | hybrid
    buy_z: float = 0.5
    sell_z: float = 0.0
    size_k: float = 1.0
    protection: bool = True          # downtrend protection on/off
    dt_band: float = 0.03            # hysteresis band around SMA-200
    dt_slope: bool = True            # also require a falling SMA-200 to enter a downtrend
    dt_action: str = "close"         # close | reduce
    centered: bool = False           # use the centred forecast strength (zc) instead of z

    def to_dict(self):
        return asdict(self)

    def label(self) -> str:
        core = {"threshold": f"thr(b{self.buy_z},s{self.sell_z})",
                "sizing": f"size(k{self.size_k})",
                "hybrid": f"hyb(b{self.buy_z},s{self.sell_z})"}[self.kind]
        prot = (f"+DT(band{self.dt_band},{'slope' if self.dt_slope else 'level'},{self.dt_action})"
                if self.protection else "+noDT")
        return ("c" if self.centered else "") + core + prot


class StrategyAgent:
    agent_id = "StrategyAgent"

    def __init__(self, p: StrategyParams, state: dict | None = None):
        self.p = p
        self.state = state or {"trend": "UPTREND"}

    def _trend(self, f: dict) -> str:
        r, slope = f["sma_ratio_200"], f["sma200_slope"]
        b = self.p.dt_band
        if self.state["trend"] == "UPTREND":
            if r < -b and (slope < 0 or not self.p.dt_slope):
                self.state["trend"] = "DOWNTREND"
        elif r > b:
            self.state["trend"] = "UPTREND"
        return self.state["trend"]

    def run(self, fc: ForecastMessage, snap: MarketSnapshot, current_weight: float) -> StrategyMessage:
        p, f, z = self.p, snap.features, fc.signal_z
        trend = self._trend(f)
        w = current_weight
        if p.kind == "sizing":
            target = float(np.clip(p.size_k * z / max(f["vol_ratio"], 0.25), 0, 1)) if z > 0 else 0.0
            why = f"size = {p.size_k} x z / relative volatility ({f['vol_ratio']:.2f}) -> {target:.0%} of equity"
        else:
            trend_ok = f["sma_ratio_50"] > 0 if p.kind == "hybrid" else True
            if z > p.buy_z and trend_ok:
                target, why = 1.0, f"forecast strength z={z:+.2f} above buy level {p.buy_z}"
            elif z < p.sell_z:
                target, why = 0.0, f"forecast strength z={z:+.2f} below sell level {p.sell_z}"
            elif p.kind == "hybrid" and not trend_ok:
                target, why = 0.0, "price below its 50-day average (trend filter says exit/stay out)"
            else:
                target, why = w, f"forecast strength z={z:+.2f} inside the neutral zone: keep position"
            if p.kind == "hybrid" and z > p.buy_z and not trend_ok:
                why = f"forecast positive (z={z:+.2f}) but price below its 50-day average: no buy"
        if p.protection and trend == "DOWNTREND":
            capped = 0.0 if p.dt_action == "close" else min(target, w, 0.5)
            if capped < target - 1e-9 or target > w:
                act = ("close the holding" if w > 0 else "stay in cash") if p.dt_action == "close"                     else ("holding capped at 50%" if w > 0 else "stay in cash")
                why += (f"; DOWNTREND protection (price {f['sma_ratio_200']:+.1%} vs 200-day average): "
                        f"no new positions, {act}")
            target = min(target, capped)
        eps = 0.05  # same as the risk agent's minimum trade size
        signal = "BUY" if target > w + eps else "SELL" if target < w - eps else "HOLD"
        return StrategyMessage(fc.decision_id, snap.date, signal, round(target, 4), round(w, 4),
                               trend, p.label(), why[0].upper() + why[1:] + ".")


# =============================================================================== 3. Risk
@dataclass
class RiskParams:
    max_exposure: float = 0.95
    stop_loss: float = 0.08
    stop_cooldown_days: int = 5
    max_drawdown_stop: float = 0.15
    drawdown_resume_days: int = 10
    min_trade_weight: float = 0.05

    @classmethod
    def from_cfg(cls, cfg: dict) -> "RiskParams":
        r = cfg["risk"]
        return cls(r["max_exposure"], r["stop_loss"], r["stop_cooldown_days"],
                   r["max_drawdown_stop"], r["drawdown_resume_days"])


class RiskAgent:
    """Rules, in order: drawdown circuit breaker, stop-loss, cooldown, max exposure, cash,
    minimum trade size. Resume after a drawdown stop: at least `drawdown_resume_days` sessions
    in cash AND the market is not in a DOWNTREND; the drawdown peak is then reset to the
    current equity so the old peak cannot immediately trigger the stop again."""
    agent_id = "RiskAgent"

    def __init__(self, p: RiskParams, costs: Costs, state: dict | None = None):
        self.p, self.costs = p, costs
        self.state = state or {"peak": None, "halted": False, "halt_days": 0, "cooldown": 0}

    def run(self, sm: StrategyMessage, snap: MarketSnapshot, pf: Portfolio) -> RiskMessage:
        p, st, px = self.p, self.state, snap.close
        equity = pf.value(px)
        st["peak"] = equity if st["peak"] is None else max(st["peak"], equity)
        dd = 1 - equity / st["peak"]
        target, rules, notes = sm.target_weight, [], []
        if st["cooldown"] > 0:
            st["cooldown"] -= 1

        # 1. drawdown circuit breaker (with defined resume rule)
        if st["halted"]:
            st["halt_days"] += 1
            if st["halt_days"] >= p.drawdown_resume_days and sm.trend_state != "DOWNTREND":
                st.update(halted=False, halt_days=0, peak=equity)
                rules.append("DRAWDOWN_RESUME")
                notes.append(f"trading resumed after {p.drawdown_resume_days}+ sessions in cash "
                             "and no downtrend; drawdown peak reset")
            else:
                target = 0.0
                rules.append("DRAWDOWN_HALT")
                notes.append(f"drawdown stop active ({st['halt_days']} session(s) in cash)")
        elif dd >= p.max_drawdown_stop:
            st.update(halted=True, halt_days=0)
            target = 0.0
            rules.append("MAX_DRAWDOWN_STOP")
            notes.append(f"portfolio drawdown {dd:.1%} reached the {p.max_drawdown_stop:.0%} limit: go to cash")

        # 2. stop-loss on the open position
        if pf.shares > 0 and pf.avg_cost > 0 and px <= pf.avg_cost * (1 - p.stop_loss):
            target = 0.0
            st["cooldown"] = p.stop_cooldown_days
            rules.append("STOP_LOSS")
            notes.append(f"price {px:,.0f} is {px / pf.avg_cost - 1:.1%} below entry {pf.avg_cost:,.0f}")

        # 3. cooldown after a stop-loss: no new buys
        w = pf.weight(px)
        if st["cooldown"] > 0 and target > w and "STOP_LOSS" not in rules:
            target = w
            rules.append("STOP_COOLDOWN")
            notes.append(f"no new buys for {st['cooldown']} more session(s) after a stop-loss")

        # 4. maximum exposure
        at_cap = False
        if target > p.max_exposure:
            target = p.max_exposure
            if sm.signal == "BUY":
                rules.append("MAX_EXPOSURE")
                at_cap = w >= target - p.min_trade_weight
                notes.append("already at the maximum exposure" if at_cap
                             else f"target capped at {p.max_exposure:.0%} of equity")

        # 5. turn the weight into a whole-share order
        diff_value = target * equity - pf.shares * px
        side, qty = "NONE", 0
        if target <= 1e-9 and pf.shares > 0:
            side, qty = "SELL", pf.shares
        elif abs(diff_value) >= p.min_trade_weight * equity:
            if diff_value > 0:
                want = int(diff_value // self.costs.buy_unit_cost(px))
                # keep a 2 % cash buffer for an adverse opening gap
                cap = max_affordable(pf.cash * 0.98, px, self.costs)
                qty = min(want, cap)
                side = "BUY" if qty > 0 else "NONE"
                if qty < want:
                    rules.append("CASH_LIMIT")
                    notes.append("quantity limited by available cash")
            else:
                side, qty = "SELL", min(pf.shares, int(math.ceil(-diff_value / px)))
        elif sm.signal != "HOLD" and not at_cap:
            rules.append("MIN_TRADE_SIZE")
            notes.append(f"change smaller than {p.min_trade_weight:.0%} of equity: not worth the costs")

        wanted = sm.signal in ("BUY", "SELL")
        if side == "NONE":
            status = "REJECTED" if wanted and not at_cap else "NO_ORDER"
        elif sm.signal == "HOLD":
            status = "APPROVED"            # risk-driven order (stop-loss / drawdown stop)
        elif side != sm.signal:
            status = "REJECTED"            # e.g. BUY signal overridden by a stop-loss SELL
        elif {"MAX_EXPOSURE", "CASH_LIMIT"} & set(rules):
            status = "REDUCED"
        else:
            status = "APPROVED"
        if not notes:
            notes.append("all risk checks passed" if side != "NONE" else "nothing to trade")
        reason = (f"{status}: {side} {qty} share(s). " if side != "NONE" else f"{status}: no order. ") \
            + "; ".join(n[0].upper() + n[1:] for n in notes) + f". Drawdown {dd:.1%}."
        return RiskMessage(sm.decision_id, snap.date, status, side, int(qty),
                           round(target, 4), rules, reason)


# =============================================================================== 4. Execution
class ExecutionAgent:
    """Fills the approved order at the next session's open and writes every agent's message
    to the blockchain (one block per agent action)."""
    agent_id = "ExecutionAgent"

    def __init__(self, costs: Costs, ledger=None, context: dict | None = None):
        self.costs, self.ledger, self.context = costs, ledger, context or {}

    def fill(self, order: RiskMessage | None, decision_date: str, fill_date: str,
             open_price: float, pf: Portfolio) -> ExecutionMessage:
        before = pf.snapshot(open_price)
        did = order.decision_id if order else f"D-{decision_date}"
        if order is None or order.order_side == "NONE":
            return ExecutionMessage(did, decision_date, fill_date, "NO_ORDER", "NONE", 0, open_price,
                                    0.0, 0.0, 0.0, 0.0, before, before,
                                    f"No order from the decision of {decision_date}; portfolio unchanged "
                                    f"(valued at the {fill_date} open {open_price:,.0f} KRW).")
        f = (pf.buy if order.order_side == "BUY" else pf.sell)(order.order_quantity, open_price, self.costs)
        after = pf.snapshot(open_price)
        if f is None:
            return ExecutionMessage(did, decision_date, fill_date, "NOT_FILLED", order.order_side, 0,
                                    open_price, 0.0, 0.0, 0.0, 0.0, before, after,
                                    "Order could not be filled (not enough cash or shares at the open).")
        status = "FILLED" if f.quantity == order.order_quantity else "PARTIAL"
        reason = (f"{f.side} {f.quantity} share(s) at the {fill_date} open: quote {open_price:,.0f}, "
                  f"fill {f.fill_price:,.2f} KRW after slippage; commission {f.commission:,.0f}, "
                  f"tax {f.tax:,.0f}, slippage {f.slippage_cost:,.0f} KRW.")
        if status == "PARTIAL":
            reason += f" Only {f.quantity} of {order.order_quantity} affordable at the actual open price."
        if f.side == "SELL":
            reason += f" Realised P&L {f.realized_pnl:+,.0f} KRW."
        return ExecutionMessage(did, decision_date, fill_date, status, f.side, f.quantity, open_price,
                                f.fill_price, f.commission, f.tax, f.slippage_cost, before, after, reason)

    # ------------------------------------------------------------------ traceability
    def record(self, agent_id: str, msg, extra: dict | None = None) -> None:
        if self.ledger is None:
            return
        self.ledger.append_event(agent_id, msg.to_dict(), {**self.context, **(extra or {})})
