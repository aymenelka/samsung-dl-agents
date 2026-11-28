"""Validation-only check: do the optional external inputs (KOSPI, SOX, FX) help?

For each exogenous set, compute walk-forward validation IC / DA for Ridge, GBM and a default
GRU at every horizon. Kept if the mean IC across models and horizons improves.
Writes reports/feature_check.json. Test data is never touched.
"""
from __future__ import annotations

import json

import numpy as np

from src.common import load_config, path
from src.features.build import build_dataset, load_clean
from src.models.walkforward import forecast_metrics, per_fold_metrics, wf_predict

SETS = {"none": [], "kospi": ["kospi"], "kospi+sox": ["kospi", "sox"], "all": ["kospi", "sox", "fx"]}


def main() -> None:
    cfg = load_config()
    clean = load_clean(cfg)
    res = {}
    for name, use in SETS.items():
        ds = build_dataset(clean, cfg, use_exog=use)
        # identical evaluation dates for every set (validation window only)
        rows = {}
        for h in cfg["targets"]["horizons"]:
            for kind in ["ridge", "gbm", "gru"]:
                p = wf_predict(ds, kind, h, None, cfg)
                fm = per_fold_metrics(p)
                rows[f"{kind}_h{h}"] = {"IC_mean_folds": float(fm["IC"].mean()),
                                        "DA": forecast_metrics(p)["DA"]}
        res[name] = {"detail": rows,
                     "mean_IC": float(np.mean([r["IC_mean_folds"] for r in rows.values()])),
                     "mean_DA": float(np.mean([r["DA"] for r in rows.values()])),
                     "first_feature_date": str(ds["X"].index.min().date())}
        print(name, round(res[name]["mean_IC"], 4), round(res[name]["mean_DA"], 4), flush=True)
    best = max(res, key=lambda k: res[k]["mean_IC"])
    res["selected"] = {"set": best, "use_exog": SETS[best],
                       "rule": "highest mean validation IC across ridge/gbm/gru and horizons 1/5/10"}
    with open(path("reports/feature_check.json"), "w") as f:
        json.dump(res, f, indent=2)
    print("selected:", best)


if __name__ == "__main__":
    main()
