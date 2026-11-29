"""v2 rules: trend + GRU strategy and the trailing stop."""
from src.agents.messages import ForecastMessage, MarketSnapshot
from src.simulation.portfolio import Costs, Portfolio
from src.v2.system import RiskAgentV2, StrategyAgentV2, V2Params

P = V2Params(trend_window=200, use_forecast=True, z_cut=1.5, trailing_stop=0.15, cooldown_days=5)
COSTS = Costs(0.00015, 0.002, 0.0005)


def _fc(z):
    return ForecastMessage("T-1", "2026-01-02", 5, 0.01, 0.001, z, "gru", "v")


def _snap(gap, close=100.0):
    return MarketSnapshot("2026-01-02", close, {"sma_ratio_200": gap})


def test_strategy_rules():
    s = StrategyAgentV2(P)
    assert s.run(_fc(0.0), _snap(+0.05), 0.0).target_weight == 1.0     # uptrend -> invested
    assert s.run(_fc(-2.0), _snap(+0.05), 0.95).target_weight == 0.5    # uptrend, GRU says fall -> half
    assert s.run(_fc(0.0), _snap(-0.05), 0.0).target_weight == 0.0      # downtrend -> cash
    assert s.run(_fc(+2.0), _snap(-0.05), 0.0).target_weight == 0.5     # downtrend, GRU strong rise -> half


def test_strategy_without_gru_ignores_forecast():
    s = StrategyAgentV2(V2Params(use_forecast=False))
    assert s.run(_fc(-9.0), _snap(+0.05), 0.0).target_weight == 1.0


def test_trailing_stop_sells_and_blocks_buys():
    r, s = RiskAgentV2(P, COSTS), StrategyAgentV2(P)
    pf = Portfolio(cash=0.0, shares=100, avg_cost=100.0)
    for px in (100.0, 120.0):                                           # new high 120
        m = r.run(s.run(_fc(0.0), _snap(0.1, px), pf.weight(px)), _snap(0.1, px), pf)
        assert "TRAILING_STOP" not in m.rules_applied                  # (a small trim to the 95 % cap is fine)
    m = r.run(s.run(_fc(0.0), _snap(0.1, 101.0), 1.0), _snap(0.1, 101.0), pf)   # 15.8 % below the high
    assert m.order_side == "SELL" and m.order_quantity == 100 and m.rules_applied[0] == "TRAILING_STOP"
    pf = Portfolio(cash=10_000.0)                                       # sold; uptrend wants to buy again
    m = r.run(s.run(_fc(0.0), _snap(0.1, 101.0), 0.0), _snap(0.1, 101.0), pf)
    assert m.order_side == "NONE"                                       # cooldown blocks the buy
