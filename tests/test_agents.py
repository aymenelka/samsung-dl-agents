"""Unit tests for portfolio accounting and risk rules."""
import pytest

from src.agents.agents import RiskAgent, RiskParams, StrategyAgent, StrategyParams
from src.agents.messages import ForecastMessage, MarketSnapshot, StrategyMessage
from src.simulation.portfolio import Costs, Portfolio

COSTS = Costs(0.00015, 0.0020, 0.0005)
F = {"sma_ratio_200": 0.05, "sma200_slope": 0.01, "sma_ratio_50": 0.02, "vol_ratio": 1.0}


def test_costs_not_double_counted():
    pf = Portfolio(cash=10_000_000)
    b = pf.buy(100, 50_000, COSTS)
    s = pf.sell(100, 50_000, COSTS)
    # round trip at an unchanged quote loses exactly slippage + commissions + tax
    loss = 10_000_000 - pf.cash
    assert loss == pytest.approx(b.commission + b.slippage_cost + s.commission + s.tax + s.slippage_cost)
    assert pf.shares == 0


def test_whole_shares_and_cash_limit():
    pf = Portfolio(cash=1_000_000)
    f = pf.buy(10_000, 70_000, COSTS)
    assert f.quantity == 14 and pf.cash >= 0


def _sm(target, signal="BUY", trend="UPTREND"):
    return StrategyMessage("D", "2024-01-02", signal, target, 0.0, trend, "t", "")


def test_stop_loss_sells():
    pf = Portfolio(cash=0, shares=100, avg_cost=100_000)
    ra = RiskAgent(RiskParams(), COSTS)
    r = ra.run(_sm(1.0, "HOLD"), MarketSnapshot("2024-01-02", 90_000, F), pf)
    assert r.order_side == "SELL" and r.order_quantity == 100 and "STOP_LOSS" in r.rules_applied
    assert ra.state["cooldown"] == RiskParams().stop_cooldown_days


def test_max_exposure_caps_buy():
    pf = Portfolio(cash=100_000_000)
    r = RiskAgent(RiskParams(), COSTS).run(_sm(1.0), MarketSnapshot("2024-01-02", 50_000, F), pf)
    assert r.order_side == "BUY" and r.order_quantity * 50_000 <= 0.95 * 100_000_000
    assert r.status == "REDUCED"


def test_drawdown_stop_and_resume():
    p = RiskParams(max_drawdown_stop=0.10, drawdown_resume_days=3)
    ra = RiskAgent(p, COSTS)
    pf = Portfolio(cash=0, shares=1000, avg_cost=10_000)
    ra.run(_sm(1.0, "HOLD"), MarketSnapshot("d0", 10_000, F), pf)
    r = ra.run(_sm(1.0, "HOLD"), MarketSnapshot("d1", 9_500, F), pf)
    assert "STOP_LOSS" not in r.rules_applied
    r = ra.run(_sm(1.0, "HOLD"), MarketSnapshot("d2", 9_300, F), pf)    # 7 % from peak... below 10 %
    pf = Portfolio(cash=0, shares=1000, avg_cost=8_000)
    r = ra.run(_sm(1.0, "HOLD"), MarketSnapshot("d3", 8_900, F), pf)    # 11 % drawdown
    assert "MAX_DRAWDOWN_STOP" in r.rules_applied and r.order_side == "SELL"
    pf = Portfolio(cash=8_900_000)
    for i in range(2):
        r = ra.run(_sm(1.0), MarketSnapshot(f"h{i}", 8_900, F), pf)
        assert r.status == "REJECTED" and "DRAWDOWN_HALT" in r.rules_applied
    r = ra.run(_sm(1.0), MarketSnapshot("h3", 8_900, F), pf)
    assert "DRAWDOWN_RESUME" in r.rules_applied and r.order_side == "BUY"


def test_downtrend_protection_blocks_buys_with_hysteresis():
    sa = StrategyAgent(StrategyParams(kind="threshold", buy_z=0.5, protection=True, dt_band=0.03))
    fc = ForecastMessage("D", "d", 5, 0.02, 0.0, 2.0, "gru", "v")
    down = {**F, "sma_ratio_200": -0.05, "sma200_slope": -0.01}
    assert sa.run(fc, MarketSnapshot("d", 1, down), 0.0).signal == "HOLD"
    # price back slightly above the average but inside the band: still downtrend
    mid = {**F, "sma_ratio_200": 0.01}
    assert sa.run(fc, MarketSnapshot("d", 1, mid), 0.0).trend_state == "DOWNTREND"
    up = {**F, "sma_ratio_200": 0.04}
    m = sa.run(fc, MarketSnapshot("d", 1, up), 0.0)
    assert m.trend_state == "UPTREND" and m.signal == "BUY"
