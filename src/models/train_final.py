"""Train the frozen model (seed ensemble) for a given training boundary.

    python -m src.models.train_final --target test    # trained on data before the test (purged)
    python -m src.models.train_final --target live    # trained on everything available now

The live model is retrained by the live runner when it is older than `retrain_every_days`.
"""
from __future__ import annotations

import argparse
import hashlib
import json

import pandas as pd

from src.common import get_logger, load_config, path
from src.features.build import build_dataset, load_clean, train_mask
from src.models.forecasters import Ensemble, Forecaster

log = get_logger("train_final")
MODEL_FILES = {"test": "models/test_model.pkl", "live": "models/live_model.pkl"}


def model_version(fp) -> str:
    return hashlib.sha256(path(fp).read_bytes()).hexdigest()[:12]


def train_frozen(ds: dict, cfg: dict, boundary) -> Ensemble:
    fz = cfg["frozen"]
    h = fz["horizon"]
    tm = train_mask(ds, h, boundary)
    y = ds["y"][f"y_{h}"]
    members = [Forecaster(fz["model"], h, fz["hyperparameters"], seed=s,
                          max_epochs=cfg["models"]["max_epochs"], patience=cfg["models"]["patience"]
                          ).fit(ds["X"], y, tm) for s in fz["seeds"]]
    return Ensemble(members)


def train_and_save(target: str, cfg: dict | None = None, clean: dict | None = None) -> dict:
    cfg = cfg or load_config()
    if not cfg.get("frozen"):
        raise SystemExit("config.yaml has no frozen section: run `python -m src.freeze` first")
    clean = clean or load_clean(cfg)
    ds = build_dataset(clean, cfg)
    if target == "test":
        boundary = pd.Timestamp(cfg["split"]["test_start"])
    else:  # everything whose label is already known
        boundary = ds["all_prices"].index.max() + pd.Timedelta(days=1)
    ens = train_frozen(ds, cfg, boundary)
    fp = path(MODEL_FILES[target])
    ens.save(fp)
    meta = {"target": target, "model": ens.kind, "horizon": ens.horizon, "train_end": ens.train_end,
            "boundary": str(boundary.date()), "trained_at_data_end": str(ds["all_prices"].index.max().date()),
            "version": model_version(MODEL_FILES[target]), "seeds": cfg["frozen"]["seeds"]}
    path(MODEL_FILES[target].replace(".pkl", ".json")).write_text(json.dumps(meta, indent=2))
    log.info("saved %s model: %s", target, meta)
    return meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", choices=["test", "live"], required=True)
    train_and_save(ap.parse_args().target)
