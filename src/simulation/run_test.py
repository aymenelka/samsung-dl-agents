"""Simulation 1 - the last year (test period), run ONCE with the frozen configuration.

    python -m src.simulation.run_test

Day by day with the four agents, costs and the backtest ledger. The model was trained only on
data before the test (purged); the frozen rule is "retrain once every 12 months", so no
retraining happens inside the 12-month test. Also computes, for reporting only (never used
for any choice): benchmarks, doubled costs, and the same strategy without downtrend protection.
"""
from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime, timezone

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.agents.agents import StrategyParams, Z_WINDOW, forecast_table
from src.blockchain.chain import Ledger, load_private_key, verify_blocks
from src.blockchain.view import write_views
from src.common import config_version, get_logger, load_config, path
from src.features.build import build_dataset, load_clean
from src.models.forecasters import Ensemble
from src.models.train_final import MODEL_FILES, model_version
from src.models.walkforward import forecast_metrics
from src.simulation.benchmarks import buy_and_hold, sma_crossover
from src.simulation.engine import run_period
from src.simulation.metrics import drawdown, fx_breakdown, orch_metrics
from src.simulation.select import fx_at

log = get_logger("run_test")


def ensemble_table(ens: Ensemble, X: pd.DataFrame, start, end) -> pd.DataFrame:
    """Forecasts for [start, end] plus the 250 previous sessions (z-score warm-up)."""
    i0 = X.index.searchsorted(pd.Timestamp(start))
    rows = np.zeros(len(X), bool)
    rows[max(0, i0 - Z_WINDOW): X.index.searchsorted(pd.Timestamp(end), side="right")] = True
    mu, sd = ens.predict(X, rows)
    idx = X.index[rows]
    return forecast_table(pd.Series(mu, idx), pd.Series(sd, idx))


def archive_ledger(fp) -> str | None:
    fp = path(fp)
    if fp.exists():
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        dst = path(f"ledger/archive/{fp.stem}_{ts}.jsonl")
        shutil.move(fp, dst)
        return str(dst)
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rerun", action="store_true", help="run again (old ledger is archived, not deleted)")
    a = ap.parse_args()
    cfg = load_config()
    fz = cfg["frozen"]
    if not fz:
        raise SystemExit("Run `python -m src.freeze` first.")
    if path("reports/test_results.json").exists() and not a.rerun:
        raise SystemExit("Test already run. Use --rerun to repeat it (the previous ledger is archived).")

    clean = load_clean(cfg)
    ds = build_dataset(clean, cfg)
    start, end, h = cfg["split"]["test_start"], cfg["data"]["snapshot_end"], fz["horizon"]
    ens = Ensemble.load(path(MODEL_FILES["test"]))
    mv, cv = model_version(MODEL_FILES["test"]), config_version(cfg)
    tab = ensemble_table(ens, ds["X"], start, end)
    sp = StrategyParams(**fz["strategy"])
    fx = clean["fx"]["close"]
    fx0, fxT = fx_at(fx, start), fx_at(fx, end, strict=False)
    cap = cfg["portfolio"]["initial_capital_usd"] * fx0

    archived = archive_ledger(cfg["blockchain"]["ledgers"]["backtest"])
    led = Ledger(cfg["blockchain"]["ledgers"]["backtest"], "backtest", load_private_key(cfg))
    orch = run_period(cfg, ds["prices"], ds["X"], tab, sp, start, end, cap, h, fz["model"], ledger=led,
                      mode="backtest", model_version=mv, config_version=cv,
                      run_label=f"backtest {start}..{end}")
    m = orch_metrics(orch, cap, cfg)
    days = orch.frame()

    px = ds["prices"].loc[start:end]
    bh_eq, bh = buy_and_hold(px, cap, cfg)
    sma_eq, sma = sma_crossover(px, ds["all_prices"], cap, cfg)
    o2 = run_period(cfg, ds["prices"], ds["X"], tab, sp, start, end, cap, h, fz["model"], cost_multiplier=2.0)
    _, bh2 = buy_and_hold(px, cap, cfg, 2.0)
    _, sma2 = sma_crossover(px, ds["all_prices"], cap, cfg, cost_multiplier=2.0)
    o3 = run_period(cfg, ds["prices"], ds["X"], tab, StrategyParams(**{**fz["strategy"], "protection": False}),
                    start, end, cap, h, fz["model"])

    ev = tab.loc[start:end].join(ds["y"][f"y_{h}"].rename("y")).rename(columns={"mu": "pred"}).dropna(subset=["y"])
    fm = forecast_metrics(ev)
    naive_fm = forecast_metrics(ev.assign(pred=0.0))
    seed_fm = [forecast_metrics(ev.assign(pred=mm.predict(ds["X"], ds["X"].index.isin(ev.index))))
               for mm in ens.members]

    table = pd.DataFrame({
        "Agents (frozen DL strategy)": m, "Buy and Hold": bh, "SMA crossover 20/50": sma,
    }).T
    res = {
        "label": "EXECUTED - test period simulated once with the frozen configuration",
        "period": [start, end], "sessions": int(len(days)),
        "model": fz["model"], "horizon": h, "strategy": fz["strategy_label"], "model_version": mv,
        "config_version": cv, "initial_capital_usd": cfg["portfolio"]["initial_capital_usd"],
        "initial_capital_krw": cap,
        "agents": m, "agents_fx": fx_breakdown(cap, m["final_value_krw"], fx0, fxT),
        "buy_and_hold": bh, "buy_and_hold_fx": fx_breakdown(cap, bh["final_value_krw"], fx0, fxT),
        "sma_crossover": sma, "sma_fx": fx_breakdown(cap, sma["final_value_krw"], fx0, fxT),
        "doubled_costs": {"agents": orch_metrics(o2, cap, cfg), "buy_and_hold": bh2, "sma_crossover": sma2},
        "without_downtrend_protection_info_only": orch_metrics(o3, cap, cfg),
        "forecast_metrics_test": fm, "naive_zero_forecast_metrics_test": naive_fm,
        "forecast_metrics_per_seed": seed_fm,
        "decision_counts": {"signal": days["signal"].value_counts().to_dict(),
                            "risk_status": days["risk_status"].value_counts().to_dict(),
                            "trend": days["trend"].value_counts().to_dict()},
        "pending_order_at_end": orch.pending,
        "ledger": {"file": cfg["blockchain"]["ledgers"]["backtest"], "n_blocks": len(led.blocks),
                   "verify": verify_blocks(led.blocks, led.pk), "archived_previous": archived},
        "risk_free_annual": cfg["metrics"]["risk_free_annual"],
        "run_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    with open(path("reports/test_results.json"), "w") as f:
        json.dump(res, f, indent=2, default=float)
    table.to_csv(path("reports/test_comparison.csv"))
    days.to_csv(path("reports/test_days.csv"))
    tab.loc[start:end].to_csv(path("reports/test_forecasts.csv"))
    eq = pd.DataFrame({"agents": days["equity"].values, "buy_and_hold": bh_eq.values, "sma_crossover": sma_eq.values},
                      index=pd.to_datetime(days.index))
    eq.to_csv(path("reports/test_equity.csv"))
    _plots(eq, cap)
    write_views(cfg, "backtest")
    log.info("agents: net profit %.0f KRW (%.2f%%), maxDD %.2f%%, Sharpe %.2f | B&H %.2f%% | SMA %.2f%%",
             m["net_profit_krw"], 100 * m["total_return"], 100 * m["max_drawdown"], m["sharpe"],
             100 * bh["total_return"], 100 * sma["total_return"])


def _plots(eq: pd.DataFrame, cap: float) -> None:
    fig, ax = plt.subplots(2, 1, figsize=(11, 7), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    names = {"agents": "Agents (frozen DL strategy)", "buy_and_hold": "Buy and Hold", "sma_crossover": "SMA crossover"}
    style = {"agents": dict(color="tab:blue", lw=2.4, zorder=5), "buy_and_hold": dict(color="tab:orange", lw=1.2),
             "sma_crossover": dict(color="tab:green", lw=1.2, ls="--")}
    ax[0].axhline(cap / 1e9, color="grey", lw=0.8, ls=":", zorder=1, label="initial capital")
    for c in eq:
        ax[0].plot(eq.index, eq[c] / 1e9, label=names[c], **style[c])
        ax[1].plot(eq.index, 100 * drawdown(eq[c]), label=names[c], **style[c])
    ax[0].set_ylabel("Portfolio value (billion KRW)")
    ax[0].set_title("Test period (last 12 months): equity after all costs")
    ax[0].legend()
    ax[1].set_ylabel("Drawdown (%)")
    fig.tight_layout()
    fig.savefig(path("reports/figures/test_equity_drawdown.png"), dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    main()
