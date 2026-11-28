"""Input/output messages exchanged by the four agents (plain dataclasses, JSON-serialisable)."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass
class MarketSnapshot:
    """What is known at the Seoul close of day t (input of every agent)."""
    date: str
    close: float                 # execution-scale close (split-adjusted)
    features: dict               # feature row of day t (past data only)


@dataclass
class ForecastMessage:
    decision_id: str
    date: str
    horizon: int
    predicted_return: float      # forward open-to-open log return over `horizon` sessions
    uncertainty: float           # std across ensemble seeds
    signal_z: float              # predicted_return / std of the model's past 250 predictions
    model: str
    model_version: str
    reason: str = ""

    def to_dict(self):
        return asdict(self)


@dataclass
class StrategyMessage:
    decision_id: str
    date: str
    signal: str                  # BUY / SELL / HOLD
    target_weight: float         # desired fraction of equity in the stock (before risk checks)
    current_weight: float
    trend_state: str             # UPTREND / DOWNTREND
    strategy: str
    reason: str = ""

    def to_dict(self):
        return asdict(self)


@dataclass
class RiskMessage:
    decision_id: str
    date: str
    status: str                  # APPROVED / REDUCED / REJECTED / NO_ORDER
    order_side: str              # BUY / SELL / NONE
    order_quantity: int
    approved_weight: float
    rules_applied: list = field(default_factory=list)
    reason: str = ""

    def to_dict(self):
        return asdict(self)


@dataclass
class ExecutionMessage:
    decision_id: str
    decision_date: str
    fill_date: str
    status: str                  # FILLED / PARTIAL / NO_ORDER / NOT_FILLED
    side: str
    quantity: int
    quote_price: float
    fill_price: float
    commission: float
    tax: float
    slippage_cost: float
    portfolio_before: dict
    portfolio_after: dict
    reason: str = ""

    def to_dict(self):
        return asdict(self)
