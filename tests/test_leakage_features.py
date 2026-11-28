"""Leakage tests: changing FUTURE data must never change PAST features or train sets."""
import numpy as np
import pandas as pd
import pytest

from src.common import load_config
from src.features.build import build_dataset, load_clean, train_mask

CUT = pd.Timestamp("2020-06-15")


@pytest.fixture(scope="module")
def base():
    cfg = load_config()
    clean = load_clean(cfg)
    return cfg, clean, build_dataset(clean, cfg)


def _perturb(clean, cut, factor=3.0):
    """Multiply every price/volume strictly after `cut` (all series) by a big factor."""
    out = {}
    for k, df in clean.items():
        d = df.copy()
        m = d.index > cut
        num = d.select_dtypes("number").columns
        d.loc[m, num] = d.loc[m, num] * factor * (1 + np.random.default_rng(0).random((m.sum(), 1)))
        out[k] = d
    return out


def test_features_ignore_future_prices(base):
    cfg, clean, ds = base
    ds2 = build_dataset(_perturb(clean, CUT), cfg)
    a = ds["X"].loc[:CUT]
    b = ds2["X"].loc[:CUT]
    pd.testing.assert_frame_equal(a, b)


def test_us_and_fx_bar_of_same_day_not_used(base):
    """Changing only the ^SOX / KRW=X bar dated exactly CUT must not change features at CUT."""
    cfg, clean, ds = base
    c2 = {k: v.copy() for k, v in clean.items()}
    for k in ["sox", "fx"]:
        d = c2[k]
        day = d.index[d.index >= CUT][0]
        d.loc[day, "close"] *= 5
    ds2 = build_dataset(c2, cfg)
    cols = [c for c in ds["X"].columns if c.startswith(("sox", "fx"))]
    pd.testing.assert_series_equal(ds["X"].loc[CUT, cols], ds2["X"].loc[CUT, cols])


@pytest.mark.parametrize("h", [1, 5, 10])
def test_training_labels_end_before_boundary(base, h):
    cfg, _, ds = base
    for a, _b in cfg["split"]["validation_folds"] + [[cfg["split"]["test_start"], None]]:
        m = train_mask(ds, h, a)
        assert (ds["label_end"].loc[m, f"y_{h}"] < pd.Timestamp(a)).all()
        # the purge leaves a gap of at least h+1 sessions before the boundary
        n_between = ((ds["X"].index > ds["X"].index[m].max()) & (ds["X"].index < pd.Timestamp(a))).sum()
        assert n_between >= h + 1


def test_target_is_next_open_to_open(base):
    _, _, ds = base
    p = ds["all_prices"]
    t = ds["X"].index[1000]
    i = p.index.get_loc(t)
    expected = np.log(p["adj_open"].iloc[i + 2] / p["adj_open"].iloc[i + 1])
    assert ds["y"].loc[t, "y_1"] == pytest.approx(expected)
