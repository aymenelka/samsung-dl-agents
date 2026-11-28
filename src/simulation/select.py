"""Model + strategy selection on the walk-forward VALIDATION folds only.

For every (model, horizon) with validation predictions and every strategy in the grid, the
full agent pipeline (forecast -> strategy -> risk -> execution, same costs) is simulated on
each fold separately, starting from 1,000,000 USD converted at the fold's start FX rate.

Selection rule (decided before looking at any test data):
  1. Deep Learning models only (assignment requirement); baselines are reported for honesty.
     LSTM/GRU are preferred unless another DL model is clearly better (stability score higher
     by more than one standard error of its mean fold Sharpe).
  2. Net profit > 0 in at least 2 of the 3 folds AND summed over the folds.
  3. Worst-fold maximum drawdown <= strategy_search.max_drawdown_limit (20 %).
  4. Highest stability score = mean fold Sharpe - 0.5 x std of fold Sharpe.
Outputs: reports/strategy_grid.csv, reports/model_comparison.csv, reports/selection.json
"""
from __future__ import annotations

import itertools
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from src.agents.agents import StrategyParams, forecast_table
from src.common import load_config, path
from src.features.build import build_dataset, load_clean
from src.models.walkforward import forecast_metrics
from src.simulation.benchmarks import buy_and_hold, sma_crossover
from src.simulation.engine import run_period
from src.simulation.metrics import orch_metrics

DL = ["lstm", "gru", "cnn", "cnn_lstm"]
KINDS = ["naive", "ridge", "gbm", *DL]


def strategy_grid() -> list[StrategyParams]:
    cores = [StrategyParams(kind=k, buy_z=b, sell_z=s)
             for k in ("threshold", "hybrid") for b in (0.0, 0.5, 1.0) for s in (-0.5, 0.0)]
    cores += [StrategyParams(kind="sizing", size_k=k) for k in (0.5, 1.0, 2.0)]
    prot = [dict(protection=False)] + [dict(protection=True, dt_band=b, dt_slope=sl, dt_action=a)
                                       for b, sl, a in itertools.product((0.0, 0.03), (True, False),
                                                                         ("close", "reduce"))]
    return [StrategyParams(**{**c.to_dict(), **p, "centered": cen})
            for cen in (False, True) for c in cores for p in prot]


def fx_at(fx: pd.Series, date, strict=True) -> float:
    s = fx[fx.index < pd.Timestamp(date)] if strict else fx[fx.index <= pd.Timestamp(date)]
    return float(s.iloc[-1])


def _eval_pair(args):
    kind, h = args
    cfg = load_config()
    clean = load_clean(cfg)
    ds = build_dataset(clean, cfg)
    wf = pd.read_csv(path(f"reports/predictions/wf_{kind}_h{h}.csv"), index_col=0, parse_dates=True)
    fx = clean["fx"]["close"]
    rows = []
    for fold, g in wf.groupby("fold"):
        a, b = cfg["split"]["validation_folds"][fold - 1]
        tab = forecast_table(g["pred"], g["pred_std"])
        cap = cfg["portfolio"]["initial_capital_usd"] * fx_at(fx, a)
        for sp in strategy_grid():
            o = run_period(cfg, ds["prices"], ds["X"], tab, sp, a, b, cap, h, kind, mode="validation")
            m = orch_metrics(o, cap, cfg)
            rows.append({"model": kind, "horizon": h, "strategy": sp.label(), "fold": fold,
                         **{f"p_{k}": v for k, v in sp.to_dict().items()}, **m})
    return rows


def benchmarks(cfg, ds, fx) -> pd.DataFrame:
    rows = []
    for fold, (a, b) in enumerate(cfg["split"]["validation_folds"], 1):
        cap = cfg["portfolio"]["initial_capital_usd"] * fx_at(fx, a)
        px = ds["prices"].loc[a:b]
        for name, (eq, m) in {"Buy and Hold": buy_and_hold(px, cap, cfg),
                              "SMA crossover 20/50": sma_crossover(px, ds["all_prices"], cap, cfg)}.items():
            rows.append({"model": name, "horizon": 0, "strategy": name, "fold": fold, **m})
    return pd.DataFrame(rows)


def summarise(grid: pd.DataFrame) -> pd.DataFrame:
    g = grid.groupby(["model", "horizon", "strategy"])
    s = pd.DataFrame({
        "profit_sum_krw": g["net_profit_krw"].sum(),
        "positive_folds": g["net_profit_krw"].apply(lambda x: int((x > 0).sum())),
        "mean_return": g["total_return"].mean(),
        "worst_fold_return": g["total_return"].min(),
        "worst_max_dd": g["max_drawdown"].max(),
        "mean_sharpe": g["sharpe"].mean(),
        "std_sharpe": g["sharpe"].std(ddof=0),
        "trades_per_fold": g["n_trades"].mean(),
        "costs_per_fold_krw": g["costs_total_krw"].mean(),
        "exposure": g["exposure"].mean(),
    })
    s["stability_score"] = s["mean_sharpe"] - 0.5 * s["std_sharpe"]
    return s.reset_index()


def eligible(s: pd.DataFrame, cfg: dict) -> pd.Series:
    return ((s["positive_folds"] >= 2) & (s["profit_sum_krw"] > 0)
            & (s["worst_max_dd"] <= cfg["strategy_search"]["max_drawdown_limit"]))


def model_table(cfg) -> pd.DataFrame:
    rows = []
    for kind in KINDS:
        for h in cfg["targets"]["horizons"]:
            fp = path(f"reports/predictions/wf_{kind}_h{h}.csv")
            if not fp.exists():
                continue
            wf = pd.read_csv(fp, index_col=0, parse_dates=True)
            ev = wf[wf["is_eval"]]
            m = forecast_metrics(ev)
            fold_ic = [forecast_metrics(g)["IC"] for _, g in ev.groupby("fold")]
            seed_cols = [c for c in ev.columns if c.startswith("seed_")]
            seed_da = [forecast_metrics(ev.assign(pred=ev[c]))["DA"] for c in seed_cols]
            seed_ic = [forecast_metrics(ev.assign(pred=ev[c]))["IC"] for c in seed_cols]
            rows.append({"model": kind, "horizon": h, **m, "IC_fold_min": min(fold_ic),
                         "seed_DA_mean": np.mean(seed_da), "seed_DA_std": np.std(seed_da),
                         "seed_IC_mean": np.mean(seed_ic), "seed_IC_std": np.std(seed_ic),
                         "n_seeds": len(seed_cols)})
    return pd.DataFrame(rows)


def main() -> None:
    cfg = load_config()
    clean = load_clean(cfg)
    ds = build_dataset(clean, cfg)
    pairs = [(k, h) for k in KINDS for h in cfg["targets"]["horizons"]
             if path(f"reports/predictions/wf_{k}_h{h}.csv").exists()]
    import sys
    if "--reuse" in sys.argv and path("reports/strategy_grid_folds.csv").exists():
        grid = pd.read_csv(path("reports/strategy_grid_folds.csv"))   # same simulations, re-ranked
    else:
        with ProcessPoolExecutor(max_workers=7) as ex:
            grid = pd.DataFrame([r for rows in ex.map(_eval_pair, pairs) for r in rows])
    bench = benchmarks(cfg, ds, clean["fx"]["close"])
    grid.to_csv(path("reports/strategy_grid_folds.csv"), index=False)
    bench.to_csv(path("reports/benchmarks_validation.csv"), index=False)
    s = summarise(grid)
    s["eligible"] = eligible(s, cfg)
    s = s.sort_values("stability_score", ascending=False)
    s.to_csv(path("reports/strategy_grid.csv"), index=False)

    mt = model_table(cfg)
    best_strat = s.sort_values("stability_score", ascending=False).groupby(["model", "horizon"]).head(1)
    mt = mt.merge(best_strat[["model", "horizon", "strategy", "profit_sum_krw", "mean_sharpe",
                              "worst_max_dd", "eligible"]].rename(columns={"strategy": "best_strategy"}),
                  on=["model", "horizon"], how="left")
    mt.to_csv(path("reports/model_comparison.csv"), index=False)

    dl = s[s["model"].isin(DL) & s["eligible"]]
    best_any = s[s["eligible"]].head(1)
    if dl.empty:
        raise SystemExit("No Deep Learning pair meets the selection rule - see reports/strategy_grid.csv")
    # Assignment preference: LSTM or GRU unless another DL model is CLEARLY better, defined as a
    # stability score higher by more than one standard error of its mean fold Sharpe.
    pref, other = dl[dl.model.isin(["lstm", "gru"])], dl[~dl.model.isin(["lstm", "gru"])]
    n_folds = len(cfg["split"]["validation_folds"])
    preference_note = "best eligible LSTM/GRU pair"
    pick = pref.iloc[0] if len(pref) else dl.iloc[0]
    if len(pref) and len(other):
        o = other.iloc[0]
        margin = o.stability_score - pick.stability_score
        se = o.std_sharpe / np.sqrt(n_folds)
        if margin > se:
            pick, preference_note = o, f"{o.model} is clearly better (margin {margin:.2f} > SE {se:.2f})"
        else:
            preference_note = (f"best other DL pair ({o.model} h{o.horizon}, score {o.stability_score:.3f}) is "
                               f"not clearly better: margin {margin:.2f} <= one standard error {se:.2f}")
    params = grid[(grid.model == pick.model) & (grid.horizon == pick.horizon)
                  & (grid.strategy == pick.strategy)].iloc[0]
    sp = {k[2:]: params[k] for k in params.index if k.startswith("p_")}
    sp = {k: (bool(v) if k in ("protection", "dt_slope", "centered") else v) for k, v in sp.items()}
    sp_nodt = {**sp, "protection": False}
    nodt_label = StrategyParams(**sp_nodt).label()
    nodt = s[(s.model == pick.model) & (s.horizon == pick.horizon) & (s.strategy == nodt_label)]
    sel = {
        "rule": __doc__.split("Selection rule")[1].split("Outputs")[0].strip(),
        "model": pick.model, "horizon": int(pick.horizon), "strategy_label": pick.strategy,
        "strategy_params": {k: (float(v) if isinstance(v, (np.floating, float)) else
                                bool(v) if isinstance(v, (np.bool_, bool)) else
                                int(v) if isinstance(v, (np.integer,)) else v) for k, v in sp.items()},
        "validation": {k: (float(v) if isinstance(v, (np.floating, float, np.integer, int)) else v)
                       for k, v in pick.items()},
        "same_pair_without_downtrend_protection": nodt.iloc[0].to_dict() if len(nodt) else None,
        "best_eligible_any_model": best_any.iloc[0].to_dict() if len(best_any) else None,
        "preference_rule": preference_note,
        "n_candidates": int(len(s)), "n_eligible": int(s["eligible"].sum()),
        "n_dl_eligible": int(len(dl)),
        "retrain_rule": "retrain once every 12 months on all data available (purged), "
                        "as in the yearly walk-forward folds",
    }
    with open(path("reports/selection.json"), "w") as f:
        json.dump(sel, f, indent=2, default=str)
    print(json.dumps({k: sel[k] for k in ("model", "horizon", "strategy_label", "n_eligible",
                                          "n_dl_eligible")}, indent=1))
    print(s.head(15)[["model", "horizon", "strategy", "profit_sum_krw", "positive_folds",
                      "worst_max_dd", "mean_sharpe", "stability_score", "eligible"]].to_string(index=False))


if __name__ == "__main__":
    main()
