"""Feature and target construction (past data only) and the purged chronological split.

Timing convention for a decision at the Seoul close of trading day t:
* Samsung and KOSPI features use bars up to and including day t (same exchange close).
* ^SOX (US) and KRW=X bars dated t are NOT complete at the Seoul close, so the most recent bar
  dated strictly before t is used (merge_asof with allow_exact_matches=False).
* Target for horizon h: log(adj_open[t+1+h] / adj_open[t+1]) - the open-to-open return of a
  position bought at the next open, exactly matching the execution rule. Its outcome is known
  only at the open of session t+1+h ("label end date").
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.common import load_config, path


def _rsi(close: pd.Series, n: int) -> pd.Series:
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def _asof(target_index: pd.DatetimeIndex, s: pd.Series, strict: bool) -> pd.Series:
    """Value of `s` at the latest date <= t (strict=False) or < t (strict=True)."""
    left = pd.DataFrame({"Date": target_index})
    right = s.rename("v").reset_index().rename(columns={s.index.name or "index": "Date"})
    right.columns = ["Date", "v"]
    m = pd.merge_asof(left, right.sort_values("Date"), on="Date",
                      allow_exact_matches=not strict, direction="backward")
    return pd.Series(m["v"].to_numpy(), index=target_index)


def samsung_features(px: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    fc = cfg["features"]
    c, h, l, v = px["adj_close"], px["adj_high"], px["adj_low"], px["volume"]
    lr = np.log(c).diff()
    f = pd.DataFrame(index=px.index)
    f["ret_1"] = lr
    f["ret_1_lag1"] = lr.shift(1)
    f["ret_1_lag2"] = lr.shift(2)
    for k in [k for k in fc["return_lags"] if k > 3]:
        f[f"ret_{k}"] = np.log(c / c.shift(k))
    for n in fc["sma_windows"]:
        f[f"sma_ratio_{n}"] = c / c.rolling(n).mean() - 1
    e1, e2 = (c.ewm(span=n, adjust=False, min_periods=n).mean() for n in fc["ema_windows"])
    f["ema_ratio"] = e1 / e2 - 1
    macd = e1 - e2
    f["macd_hist"] = (macd - macd.ewm(span=9, adjust=False, min_periods=9).mean()) / c
    f["rsi"] = _rsi(c, fc["rsi_window"]) / 100 - 0.5
    m, s = c.rolling(fc["bb_window"]).mean(), c.rolling(fc["bb_window"]).std()
    f["bb_pos"] = (c - m) / (2 * s)
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    f["atr_ratio"] = tr.rolling(fc["atr_window"]).mean() / c
    f["vol_20"] = lr.rolling(fc["vol_window"]).std()
    f["vol_ratio"] = f["vol_20"] / lr.rolling(60).std()
    f["volume_chg"] = np.log(v / v.rolling(20).mean())
    # SMA-200 slope over 20 days: used by the trend filter / downtrend protection
    sma200 = c.rolling(200).mean()
    f["sma200_slope"] = sma200 / sma200.shift(20) - 1
    return f


def exog_features(index: pd.DatetimeIndex, exog: dict[str, pd.DataFrame], use: list[str]) -> pd.DataFrame:
    f = pd.DataFrame(index=index)
    if "kospi" in use:
        k = exog["kospi"]["close"]
        kc = _asof(index, k, strict=False)          # same exchange, same close time
        f["kospi_ret_1"] = np.log(kc / _asof(index, k.shift(1), strict=False))
        f["kospi_ret_5"] = np.log(kc / _asof(index, k.shift(5), strict=False))
    if "sox" in use:
        s = exog["sox"]["close"]
        f["sox_ret_1"] = _asof(index, np.log(s).diff(), strict=True)   # US bar of t-1 or earlier
        f["sox_ret_5"] = _asof(index, np.log(s / s.shift(5)), strict=True)
    if "fx" in use:
        x = exog["fx"]["close"]
        f["fx_ret_5"] = _asof(index, np.log(x / x.shift(5)), strict=True)
    return f


def targets(px: pd.DataFrame, horizons: list[int]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Forward open-to-open log returns and the date each label becomes known."""
    o = np.log(px["adj_open"])
    dates = pd.Series(px.index, index=px.index)
    y, end = pd.DataFrame(index=px.index), pd.DataFrame(index=px.index)
    for hz in horizons:
        y[f"y_{hz}"] = o.shift(-(1 + hz)) - o.shift(-1)
        end[f"y_{hz}"] = dates.shift(-(1 + hz))
    return y, end


def build_dataset(clean: dict[str, pd.DataFrame], cfg: dict | None = None,
                  use_exog: list[str] | None = None) -> dict:
    cfg = cfg or load_config()
    px = clean["samsung"]
    use = cfg["features"]["use_exog"] if use_exog is None else use_exog
    feats = pd.concat([samsung_features(px, cfg), exog_features(px.index, clean, use)], axis=1)
    y, end = targets(px, cfg["targets"]["horizons"])
    valid = feats.notna().all(axis=1)
    feats = feats[valid]
    return {"X": feats, "y": y.loc[feats.index], "label_end": end.loc[feats.index],
            "prices": px.loc[feats.index], "all_prices": px}


# ---------------------------------------------------------------- chronological split
def train_mask(ds: dict, horizon: int, boundary: str | pd.Timestamp) -> pd.Series:
    """Rows usable for training a model applied from `boundary` on: the label's full outcome
    window must end strictly before the boundary (explicit purge, gap >= horizon + 1)."""
    b = pd.Timestamp(boundary)
    end = ds["label_end"][f"y_{horizon}"]
    return (ds["X"].index < b) & end.notna() & (end < b)


def period_mask(ds: dict, start, end=None) -> pd.Series:
    idx = ds["X"].index
    m = idx >= pd.Timestamp(start)
    if end is not None:
        m &= idx <= pd.Timestamp(end)
    return pd.Series(m, index=idx)


def split_summary(ds: dict, cfg: dict, horizon: int) -> pd.DataFrame:
    sp = cfg["split"]
    rows = []
    for i, (a, b) in enumerate(sp["validation_folds"]):
        tm = train_mask(ds, horizon, a)
        rows.append({"set": f"validation fold {i + 1}", "train_rows": int(tm.sum()),
                     "train_last_feature_date": ds["X"].index[tm].max().date(),
                     "eval_start": a, "eval_end": b,
                     "eval_rows": int(period_mask(ds, a, b).sum())})
    tm = train_mask(ds, horizon, sp["test_start"])
    rows.append({"set": "test", "train_rows": int(tm.sum()),
                 "train_last_feature_date": ds["X"].index[tm].max().date(),
                 "eval_start": sp["test_start"], "eval_end": cfg["data"]["snapshot_end"],
                 "eval_rows": int(period_mask(ds, sp["test_start"], cfg["data"]["snapshot_end"]).sum())})
    return pd.DataFrame(rows)


def load_clean(cfg: dict | None = None) -> dict[str, pd.DataFrame]:
    cfg = cfg or load_config()
    names = ["samsung", "fx", *cfg["data"]["exog_tickers"].keys()]
    return {n: pd.read_csv(path(f"{cfg['data']['processed_dir']}/{n}_clean.csv"),
                           index_col=0, parse_dates=True) for n in names}


def main() -> None:
    cfg = load_config()
    ds = build_dataset(load_clean(cfg), cfg)
    out = ds["X"].join(ds["y"]).join(ds["label_end"].add_suffix("_end"))
    out.to_csv(path(f"{cfg['data']['processed_dir']}/features_targets.csv"))
    sp = cfg["split"]
    labels = pd.Series("train", index=ds["X"].index)
    labels[ds["X"].index >= pd.Timestamp(sp["validation_start"])] = "validation"
    labels[ds["X"].index >= pd.Timestamp(sp["test_start"])] = "test"
    for name in ["train", "validation", "test"]:
        out[labels == name].to_csv(path(f"{cfg['data']['processed_dir']}/{name}_set.csv"))
    print(f"features: {ds['X'].shape[1]} columns, {len(ds['X'])} rows "
          f"{ds['X'].index.min().date()} -> {ds['X'].index.max().date()}")
    print(labels.value_counts().to_string())
    for h in cfg["targets"]["horizons"]:
        print(f"\nhorizon {h}:\n", split_summary(ds, cfg, h).to_string(index=False))


if __name__ == "__main__":
    main()
