"""Virtual long-only portfolio in KRW with whole shares and explicit costs.

Costs per fill (identical for every strategy and benchmark):
* slippage: the fill price is moved against us by `slippage_per_side` (buy higher, sell lower);
  it is therefore already inside the cash flow and reported separately only for information.
* commission: `commission_per_side` x traded value, both sides.
* sell tax: `sell_tax` x sold value, sells only.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field


@dataclass
class Costs:
    commission_per_side: float
    sell_tax: float
    slippage_per_side: float

    @classmethod
    def from_cfg(cls, cfg: dict, multiplier: float = 1.0) -> "Costs":
        c = cfg["costs"]
        return cls(c["commission_per_side"] * multiplier, c["sell_tax"] * multiplier,
                   c["slippage_per_side"] * multiplier)

    def buy_unit_cost(self, price: float) -> float:
        """Cash needed per share bought at quoted `price`."""
        return price * (1 + self.slippage_per_side) * (1 + self.commission_per_side)


@dataclass
class Fill:
    side: str
    quantity: int
    quote_price: float
    fill_price: float
    gross: float
    commission: float
    tax: float
    slippage_cost: float
    realized_pnl: float = 0.0

    @property
    def total_costs(self) -> float:
        return self.commission + self.tax + self.slippage_cost


@dataclass
class Portfolio:
    cash: float
    shares: int = 0
    avg_cost: float = 0.0              # average entry cost per share, incl. buy costs
    fees_paid: float = 0.0             # commission + tax
    slippage_paid: float = 0.0
    n_fills: int = 0
    closed_trades: list = field(default_factory=list)   # realised pnl of each sell

    def value(self, price: float) -> float:
        return self.cash + self.shares * price

    def weight(self, price: float) -> float:
        v = self.value(price)
        return self.shares * price / v if v > 0 else 0.0

    def snapshot(self, price: float) -> dict:
        return {"cash_krw": round(self.cash, 2), "shares": int(self.shares),
                "price_krw": round(price, 2), "value_krw": round(self.value(price), 2)}

    def buy(self, qty: int, quote: float, costs: Costs) -> Fill | None:
        qty = min(int(qty), int(self.cash // costs.buy_unit_cost(quote)))
        if qty <= 0:
            return None
        px = quote * (1 + costs.slippage_per_side)
        gross = qty * px
        comm = gross * costs.commission_per_side
        self.avg_cost = (self.avg_cost * self.shares + gross + comm) / (self.shares + qty)
        self.cash -= gross + comm
        self.shares += qty
        self._book(comm, 0.0, qty * quote * costs.slippage_per_side)
        return Fill("BUY", qty, quote, px, gross, comm, 0.0, qty * quote * costs.slippage_per_side)

    def sell(self, qty: int, quote: float, costs: Costs) -> Fill | None:
        qty = min(int(qty), self.shares)
        if qty <= 0:
            return None
        px = quote * (1 - costs.slippage_per_side)
        gross = qty * px
        comm = gross * costs.commission_per_side
        tax = gross * costs.sell_tax
        pnl = gross - comm - tax - qty * self.avg_cost
        self.cash += gross - comm - tax
        self.shares -= qty
        if self.shares == 0:
            self.avg_cost = 0.0
        self.closed_trades.append(pnl)
        self._book(comm, tax, qty * quote * costs.slippage_per_side)
        return Fill("SELL", qty, quote, px, gross, comm, tax, qty * quote * costs.slippage_per_side, pnl)

    def _book(self, comm, tax, slip):
        self.fees_paid += comm + tax
        self.slippage_paid += slip
        self.n_fills += 1

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Portfolio":
        return cls(**d)


def max_affordable(cash: float, price: float, costs: Costs) -> int:
    return int(math.floor(cash / costs.buy_unit_cost(price)))
