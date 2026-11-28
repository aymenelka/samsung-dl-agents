"""Walk-forward evaluation: for each validation fold, fit on all purged data before the fold
and predict the fold. Forecast metrics: MAE, RMSE, directional accuracy, information coefficient.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.features.build import period_mask, train_mask
from src.models.forecasters import Forecaster


def folds(cfg: dict) -> list[tuple[str, str]]:
    return [tuple(f) for f in cfg["split"]["validation_folds"]]


def wf_predict(ds: dict, kind: str, horizon: int, hp: dict | None, cfg: dict,
               seeds=(0,), fold_list=None, callback=None) -> pd.DataFrame:
    """Out-of-sample predictions for every validation fold. `callback(fold_i, df_so_far)` may
    raise optuna.TrialPruned to stop early."""
    X, y = ds["X"], ds["y"][f"y_{horizon}"]
    out = []
    for i, (a, b) in enumerate(fold_list or folds(cfg)):
        tm = train_mask(ds, horizon, a)
        em = period_mask(ds, a, b).to_numpy()
        preds = []
        for s in seeds:
            m = Forecaster(kind, horizon, hp, seed=s, max_epochs=cfg["models"]["max_epochs"],
                           patience=cfg["models"]["patience"]).fit(X, y, tm)
            preds.append(m.predict(X, em))
        P = np.stack(preds)
        out.append(pd.DataFrame({"fold": i + 1, "y": y[em].to_numpy(), "pred": P.mean(0),
                                 "pred_std": P.std(0)}, index=X.index[em]))
        if callback is not None:
            callback(i, pd.concat(out))
    return pd.concat(out)


def forecast_metrics(df: pd.DataFrame) -> dict:
    d = df.dropna(subset=["y"])
    e = d["pred"] - d["y"]
    if np.allclose(d["pred"], 0):
        da = float((d["y"] > 0).mean())       # naive: "always invested" direction
        ic = 0.0
    else:
        da = float((np.sign(d["pred"]) == np.sign(d["y"])).mean())
        ic = float(spearmanr(d["pred"], d["y"]).statistic)
    return {"MAE": float(e.abs().mean()), "RMSE": float(np.sqrt((e ** 2).mean())),
            "DA": da, "IC": ic, "n": int(len(d))}


def per_fold_metrics(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({f: forecast_metrics(g) for f, g in df.groupby("fold")}).T
