"""Walk-forward VALIDATION predictions with the tuned hyper-parameters and a seed ensemble.

For each fold, every seed is trained on purged data before the fold, then predicts the 250
sessions before the fold ("warm-up", needed only to normalise the forecast into a z-score
with past predictions) and the fold itself. Output: reports/predictions/wf_<kind>_h<h>.csv

Run:  python -m src.models.predict_wf --horizon 10 [--kinds ...] [--threads 2]
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
import torch

from src.agents.agents import Z_WINDOW
from src.common import load_config, path
from src.features.build import build_dataset, load_clean, period_mask, train_mask
from src.models.forecasters import Forecaster

ALL_KINDS = ["naive", "ridge", "gbm", "lstm", "gru", "cnn", "cnn_lstm"]


def best_params(kind: str, h: int) -> dict | None:
    fp = path(f"reports/tuning/{kind}_h{h}.json")
    return json.loads(fp.read_text())["best_params"] if fp.exists() else None


def seeds_for(kind: str, cfg: dict) -> list[int]:
    return [0] if kind in ("naive", "ridge") else list(cfg["models"]["final_seeds"])


def wf_ensemble(ds: dict, kind: str, h: int, hp: dict | None, cfg: dict, seeds: list[int]) -> pd.DataFrame:
    X, y = ds["X"], ds["y"][f"y_{h}"]
    out = []
    for i, (a, b) in enumerate(cfg["split"]["validation_folds"]):
        tm = train_mask(ds, h, a)
        em = period_mask(ds, a, b).to_numpy()
        first = np.argmax(em)
        rows = em.copy()
        rows[max(0, first - Z_WINDOW):first] = True
        P = []
        for s in seeds:
            m = Forecaster(kind, h, hp, seed=s, max_epochs=cfg["models"]["max_epochs"],
                           patience=cfg["models"]["patience"]).fit(X, y, tm)
            P.append(m.predict(X, rows))
        P = np.stack(P)
        df = pd.DataFrame({"fold": i + 1, "is_eval": em[rows], "y": y[rows].to_numpy(),
                           "pred": P.mean(0), "pred_std": P.std(0)}, index=X.index[rows])
        for j, s in enumerate(seeds):
            df[f"seed_{s}"] = P[j]
        out.append(df)
    return pd.concat(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizon", type=int, required=True)
    ap.add_argument("--kinds", nargs="+", default=ALL_KINDS)
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    cfg = load_config()
    ds = build_dataset(load_clean(cfg), cfg)
    for kind in a.kinds:
        fp = path(f"reports/predictions/wf_{kind}_h{a.horizon}.csv")
        if fp.exists():
            continue
        hp = best_params(kind, a.horizon)
        if kind != "naive" and hp is None:
            print(f"skip {kind} h{a.horizon}: not tuned yet", flush=True)
            continue
        df = wf_ensemble(ds, kind, a.horizon, hp, cfg, seeds_for(kind, cfg))
        df.to_csv(fp)
        print(f"{kind} h{a.horizon} done", flush=True)


if __name__ == "__main__":
    main()
