"""Version 2 in three commands, run in this order:

    python -m src.v2.run validate   # try the 24 rule sets on the 3 validation years only
    python -m src.v2.run freeze     # lock the chosen rule set (time-stamped, hashed)
    python -m src.v2.run test       # run the locked system ONCE on the test year

Selection rule (the same as v1, fixed before the test is run):
  * the rule set must use the GRU forecast (trend-only sets are shown for comparison only);
  * net profit > 0 in at least 2 of the 3 validation years AND in total;
  * worst validation-year drawdown <= 20 %;
  * highest stability score = mean yearly Sharpe - 0.5 x its standard deviation.

Disclosure: v2 was designed AFTER the v1 test result was known, so its test-year result is not
a fully independent test. The live paper-trading period is the clean out-of-sample check.
Outputs go to reports/v2/ and ledger/v2_backtest_ledger.jsonl. No v1 file is changed.
"""
from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.agents.agents import forecast_table
from src.blockchain.chain import Ledger, load_private_key, verify_blocks
from src.blockchain.view import write_views
from src.common import get_logger, load_config, path
from src.features.build import build_dataset, load_clean
from src.simulation.benchmarks import buy_and_hold, sma_crossover
from src.simulation.metrics import drawdown, fx_breakdown, orch_metrics
from src.simulation.select import fx_at
from src.v2.system import V2Params, candidates, simulate

log = get_logger("v2")
OUT = "reports/v2"
LEDGER = "ledger/v2_backtest_ledger.jsonl"
SELECTION, FROZEN, RESULTS = f"{OUT}/selection.json", f"{OUT}/frozen_v2.json", f"{OUT}/test_results.json"


def _load():
    cfg = load_config()
    clean = load_clean(cfg)
    return cfg, clean, build_dataset(clean, cfg)


def _sha(rel: str) -> str:
    return hashlib.sha256(path(rel).read_bytes()).hexdigest()[:16]


# ----------------------------------------------------------------------------- 1. validate
def validate() -> None:
    cfg, clean, ds = _load()
    fz = cfg["frozen"]
    wf = pd.read_csv(path(f"reports/predictions/wf_{fz['model']}_h{fz['horizon']}.csv"),
                     index_col=0, parse_dates=True)
    fx = clean["fx"]["close"]
    rows = []
    for fold, g in wf.groupby("fold"):
        a, b = cfg["split"]["validation_folds"][fold - 1]
        table = forecast_table(g["pred"], g["pred_std"])
        cap = cfg["portfolio"]["initial_capital_usd"] * fx_at(fx, a)
        for p in candidates():
            m = orch_metrics(simulate(cfg, ds, table, p, a, b, cap), cap, cfg)
            rows.append({"rules": p.label(), "fold": fold, **p.to_dict(), **m})
        px = ds["prices"].loc[a:b]
        for name, (_, m) in {"Buy and Hold": buy_and_hold(px, cap, cfg),
                             "SMA crossover 20/50": sma_crossover(px, ds["all_prices"], cap, cfg)}.items():
            rows.append({"rules": name, "fold": fold, "use_forecast": None, **m})
    folds = pd.DataFrame(rows)
    folds.to_csv(path(f"{OUT}/validation_folds.csv"), index=False)

    g = folds.groupby("rules", sort=False)
    s = pd.DataFrame({
        "uses_gru": g["use_forecast"].first(),
        "profit_total_krw": g["net_profit_krw"].sum(),
        "positive_years": g["net_profit_krw"].apply(lambda x: int((x > 0).sum())),
        "return_y1": g["total_return"].nth(0).values, "return_y2": g["total_return"].nth(1).values,
        "return_y3": g["total_return"].nth(2).values,
        "worst_drawdown": g["max_drawdown"].max(),
        "mean_sharpe": g["sharpe"].mean(), "std_sharpe": g["sharpe"].std(ddof=0),
        "exposure": g["exposure"].mean(), "trades_per_year": g["n_trades"].mean(),
    })
    s["stability_score"] = s["mean_sharpe"] - 0.5 * s["std_sharpe"]
    s["eligible"] = ((s["uses_gru"] == True) & (s["positive_years"] >= 2) & (s["profit_total_krw"] > 0)  # noqa: E712
                     & (s["worst_drawdown"] <= cfg["strategy_search"]["max_drawdown_limit"]))
    s = s.sort_values("stability_score", ascending=False)
    s.to_csv(path(f"{OUT}/validation_summary.csv"))

    ok = s[s["eligible"]]
    pick = None
    if len(ok):
        name = ok.index[0]
        pick = next(p for p in candidates() if p.label() == name)
    sel = {"rule": __doc__.split("Selection rule")[1].split("Disclosure")[0].strip(),
           "chosen": pick.to_dict() if pick else None, "chosen_label": pick.label() if pick else None,
           "chosen_validation": json.loads(s.loc[pick.label()].to_json()) if pick else None,
           "n_candidates": len(candidates()), "n_eligible": int(s["eligible"].sum()),
           "run_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    path(SELECTION).write_text(json.dumps(sel, indent=2))
    cols = ["return_y1", "return_y2", "return_y3", "worst_drawdown", "mean_sharpe", "stability_score", "eligible"]
    with pd.option_context("display.width", 200, "display.float_format", "{:.3f}".format):
        print(s[cols].to_string())
    print("\nChosen:", sel["chosen_label"] or "NONE - no rule set meets the selection rule")


# ----------------------------------------------------------------------------- 2. freeze
def freeze() -> None:
    if path(FROZEN).exists():
        raise SystemExit(f"v2 is already frozen ({FROZEN}). It must not be changed.")
    sel = json.loads(path(SELECTION).read_text())
    if not sel["chosen"]:
        raise SystemExit("Nothing to freeze: no rule set met the selection rule.")
    frozen = {"frozen_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "rules": sel["chosen"], "label": sel["chosen_label"],
              "selection_file_sha256": _sha(SELECTION),
              "model": "frozen v1 GRU ensemble, unchanged (models/test_model.pkl)",
              "model_sha256": _sha("models/test_model.pkl"),
              "test_already_run": False}
    path(FROZEN).write_text(json.dumps(frozen, indent=2))
    with open(path(f"{OUT}/freeze_log.jsonl"), "a") as f:
        f.write(json.dumps(frozen) + "\n")
    print(json.dumps(frozen, indent=2))


# ----------------------------------------------------------------------------- 3. test
def test() -> None:
    if not path(FROZEN).exists():
        raise SystemExit("Freeze v2 first: python -m src.v2.run freeze")
    if path(RESULTS).exists():
        raise SystemExit("The v2 test was already run once. It is not run again.")
    from src.models.forecasters import Ensemble
    from src.models.train_final import MODEL_FILES, model_version
    from src.simulation.run_test import ensemble_table

    frozen = json.loads(path(FROZEN).read_text())
    p = V2Params(**frozen["rules"])
    cfg, clean, ds = _load()
    start, end = cfg["split"]["test_start"], cfg["data"]["snapshot_end"]
    ens = Ensemble.load(path(MODEL_FILES["test"]))
    table = ensemble_table(ens, ds["X"], start, end)
    mv, cv = model_version(MODEL_FILES["test"]), frozen["selection_file_sha256"]
    fx = clean["fx"]["close"]
    fx0, fxT = fx_at(fx, start), fx_at(fx, end, strict=False)
    cap = cfg["portfolio"]["initial_capital_usd"] * fx0

    if path(LEDGER).exists():
        raise SystemExit(f"{LEDGER} already exists; the v2 test is run only once.")
    led = Ledger(LEDGER, "v2_backtest", load_private_key(cfg))
    orch = simulate(cfg, ds, table, p, start, end, cap, ledger=led, mode="backtest",
                    model_version=mv, config_version=cv, run_label=f"v2 backtest {start}..{end}")
    m, days = orch_metrics(orch, cap, cfg), orch.frame()
    px = ds["prices"].loc[start:end]
    bh_eq, bh = buy_and_hold(px, cap, cfg)
    sma_eq, sma = sma_crossover(px, ds["all_prices"], cap, cfg)
    v1 = json.loads(path("reports/test_results.json").read_text())["agents"]
    info = {  # reported for honesty only, never used for any choice
        "doubled_costs": orch_metrics(simulate(cfg, ds, table, p, start, end, cap, cost_multiplier=2.0), cap, cfg),
        "same_rules_without_gru": orch_metrics(simulate(cfg, ds, table, V2Params(
            **{**p.to_dict(), "use_forecast": False}), start, end, cap), cap, cfg)}

    res = {"label": "v2 test year, run once with the frozen v2 rules",
           "disclosure": "v2 was designed after the v1 test result was known; not a fully independent test",
           "period": [start, end], "rules": p.to_dict(), "rules_label": p.label(),
           "frozen_at_utc": frozen["frozen_at_utc"], "initial_capital_krw": cap,
           "v2": m, "v2_fx": fx_breakdown(cap, m["final_value_krw"], fx0, fxT),
           "v1_frozen": v1, "buy_and_hold": bh, "sma_crossover": sma, "info_only": info,
           "decisions": {"signal": days["signal"].value_counts().to_dict(),
                         "risk_status": days["risk_status"].value_counts().to_dict()},
           "ledger": {"file": LEDGER, "n_blocks": len(led.blocks), "verify": verify_blocks(led.blocks, led.pk)},
           "run_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    path(RESULTS).write_text(json.dumps(res, indent=2, default=float))
    frozen["test_already_run"] = True
    path(FROZEN).write_text(json.dumps(frozen, indent=2))
    days.to_csv(path(f"{OUT}/test_days.csv"))
    v1_eq = pd.read_csv(path("reports/test_equity.csv"), index_col=0, parse_dates=True)["agents"]
    eq = pd.DataFrame({"v2": days["equity"].values, "v1_frozen": v1_eq.values,
                       "buy_and_hold": bh_eq.values, "sma_crossover": sma_eq.values},
                      index=pd.to_datetime(days.index))
    eq.to_csv(path(f"{OUT}/test_equity.csv"))
    _plot(eq, cap)
    write_views({**cfg, "blockchain": {**cfg["blockchain"], "ledgers": {"v2_backtest": LEDGER}}}, "v2_backtest")
    t = pd.DataFrame({"v2 (this system)": m, "v1 frozen": v1, "Buy and Hold": bh, "SMA 20/50": sma}).T
    print(t[["total_return", "net_profit_krw", "max_drawdown", "sharpe", "n_trades"]].to_string())


def _plot(eq: pd.DataFrame, cap: float) -> None:
    names = {"v2": "v2 (frozen rules)", "v1_frozen": "v1 frozen", "buy_and_hold": "Buy and Hold",
             "sma_crossover": "SMA 20/50"}
    style = {"v2": dict(color="tab:blue", lw=2.4), "v1_frozen": dict(color="grey", lw=1.2),
             "buy_and_hold": dict(color="tab:orange", lw=1.2), "sma_crossover": dict(color="tab:green", lw=1, ls="--")}
    fig, ax = plt.subplots(2, 1, figsize=(11, 7), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    ax[0].axhline(cap / 1e9, color="black", lw=0.6, ls=":")
    for c in eq:
        ax[0].plot(eq.index, eq[c] / 1e9, label=names[c], **style[c])
        ax[1].plot(eq.index, 100 * drawdown(eq[c]), **style[c])
    ax[0].set_ylabel("Portfolio value (billion KRW)")
    ax[0].set_title("Test year: v2 vs v1 and benchmarks (after all costs)")
    ax[0].legend()
    ax[1].set_ylabel("Drawdown (%)")
    fig.tight_layout()
    fig.savefig(path(f"{OUT}/test_equity_v2.png"), dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    {"validate": validate, "freeze": freeze, "test": test}.get(
        cmd, lambda: sys.exit(__doc__))()
