"""Optuna tuning on walk-forward VALIDATION folds only.

Objective: mean Spearman IC of out-of-sample predictions across the validation folds
(MedianPruner after each fold). Results: reports/tuning/<kind>_h<h>.json (resumable: an
existing result is skipped).

Run:  python -m src.models.tune --horizon 5 [--kinds lstm gru] [--threads 2]
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import optuna
import torch

from src.common import load_config, path
from src.features.build import build_dataset, load_clean
from src.models.walkforward import forecast_metrics, per_fold_metrics, wf_predict


def space(trial: optuna.Trial, kind: str) -> dict:
    if kind == "ridge":
        return {"alpha": trial.suggest_float("alpha", 0.1, 3000, log=True)}
    if kind == "gbm":
        return {"n_estimators": trial.suggest_int("n_estimators", 100, 600, step=50),
                "learning_rate": trial.suggest_float("learning_rate", 0.005, 0.05, log=True),
                "num_leaves": trial.suggest_int("num_leaves", 4, 31),
                "min_child_samples": trial.suggest_int("min_child_samples", 50, 400),
                "subsample": trial.suggest_float("subsample", 0.5, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0)}
    return {"window": trial.suggest_categorical("window", [10, 20, 40, 60]),
            "units": trial.suggest_categorical("units", [16, 32, 64]),
            "layers": trial.suggest_int("layers", 1, 2),
            "dropout": trial.suggest_float("dropout", 0.0, 0.5),
            "lr": trial.suggest_float("lr", 2e-4, 3e-3, log=True),
            "batch_size": trial.suggest_categorical("batch_size", [64, 128, 256]),
            "loss": trial.suggest_categorical("loss", ["mse", "huber"]),
            "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True)}


def tune(kind: str, horizon: int, cfg: dict, ds: dict, n_trials: int) -> dict:
    out_fp = path(f"reports/tuning/{kind}_h{horizon}.json")
    if out_fp.exists():
        return json.loads(out_fp.read_text())

    def objective(trial):
        hp = space(trial, kind)

        def cb(i, df):
            ic = per_fold_metrics(df)["IC"].mean()
            trial.report(ic, i)
            if trial.should_prune():
                raise optuna.TrialPruned()

        p = wf_predict(ds, kind, horizon, hp, cfg, seeds=(cfg["project"]["seed"],), callback=cb)
        fm = per_fold_metrics(p)
        trial.set_user_attr("ic_folds", fm["IC"].round(4).tolist())
        trial.set_user_attr("DA", forecast_metrics(p)["DA"])
        return float(fm["IC"].mean())

    t0 = time.time()
    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=cfg["project"]["seed"]),
                                pruner=optuna.pruners.MedianPruner(n_startup_trials=8, n_warmup_steps=0))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    best = study.best_trial
    res = {"kind": kind, "horizon": horizon, "best_params": best.params,
           "best_mean_IC": best.value, "best_ic_folds": best.user_attrs.get("ic_folds"),
           "best_DA": best.user_attrs.get("DA"), "n_trials": len(study.trials),
           "n_pruned": sum(t.state == optuna.trial.TrialState.PRUNED for t in study.trials),
           "seconds": round(time.time() - t0, 1)}
    study.trials_dataframe().to_csv(path(f"reports/tuning/{kind}_h{horizon}_trials.csv"), index=False)
    out_fp.write_text(json.dumps(res, indent=2))
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizon", type=int, required=True)
    ap.add_argument("--kinds", nargs="+", default=["ridge", "gbm", "lstm", "gru", "cnn", "cnn_lstm"])
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    cfg = load_config()
    ds = build_dataset(load_clean(cfg), cfg)
    for kind in a.kinds:
        n = 20 if kind in ("ridge", "gbm") else cfg["models"]["optuna_trials"]
        r = tune(kind, a.horizon, cfg, ds, n)
        print(f"{kind} h{a.horizon}: IC={r['best_mean_IC']:.4f} folds={r['best_ic_folds']} "
              f"DA={r['best_DA']:.3f} ({r['seconds']}s)", flush=True)


if __name__ == "__main__":
    main()
