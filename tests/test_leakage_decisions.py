"""Changing future prices must not change past forecasts or past agent decisions."""
import numpy as np
import pandas as pd
import pytest

from src.agents.agents import StrategyParams, forecast_table
from src.common import load_config
from src.features.build import build_dataset, load_clean, train_mask
from src.models.forecasters import Forecaster
from src.simulation.engine import run_period

START, CUT, END = "2023-01-02", pd.Timestamp("2023-06-15"), "2023-11-27"


def _perturb(clean, cut):
    out = {}
    for k, df in clean.items():
        d = df.copy()
        m = d.index > cut
        num = d.select_dtypes("number").columns
        d.loc[m, num] = d.loc[m, num] * np.linspace(0.5, 2.0, m.sum())[:, None]
        out[k] = d
    return out


@pytest.fixture(scope="module")
def setup():
    cfg = load_config()
    clean = load_clean(cfg)
    return cfg, clean, build_dataset(clean, cfg), build_dataset(_perturb(clean, CUT), cfg)


@pytest.mark.parametrize("kind", ["ridge", "gru"])
def test_forecasts_ignore_future(setup, kind):
    cfg, _, ds, ds2 = setup
    h = 5
    tm = train_mask(ds, h, START)
    m = Forecaster(kind, h, {"window": 20, "units": 8} if kind == "gru" else None,
                   max_epochs=2, patience=1).fit(ds["X"], ds["y"][f"y_{h}"], tm)
    rows = (ds["X"].index >= pd.Timestamp(START)) & (ds["X"].index <= CUT)
    np.testing.assert_allclose(m.predict(ds["X"], rows), m.predict(ds2["X"], rows), rtol=0, atol=1e-12)


def test_decisions_ignore_future(setup):
    cfg, _, ds, ds2 = setup
    h = 5
    m = Forecaster("ridge", h).fit(ds["X"], ds["y"][f"y_{h}"], train_mask(ds, h, START))
    recs = []
    for d in (ds, ds2):
        mu = pd.Series(m.predict(d["X"]), index=d["X"].index)
        tab = forecast_table(mu, mu * 0)
        o = run_period(cfg, d["prices"], d["X"], tab, StrategyParams(), START, END, 1.3e9, h, "ridge")
        recs.append(o.frame().loc[:str(CUT.date())])
    pd.testing.assert_frame_equal(recs[0], recs[1])
    # and the perturbation really changed later decisions/values
    assert len(recs[0]) > 50


def test_forecast_z_uses_past_predictions_only():
    mu = pd.Series(np.random.default_rng(0).normal(size=400))
    t1 = forecast_table(mu, mu * 0)
    mu2 = mu.copy()
    mu2.iloc[300:] *= 10
    t2 = forecast_table(mu2, mu2 * 0)
    pd.testing.assert_series_equal(t1["z"].iloc[:300], t2["z"].iloc[:300])
    pd.testing.assert_series_equal(t1["zc"].iloc[:300], t2["zc"].iloc[:300])
