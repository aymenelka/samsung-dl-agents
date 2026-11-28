"""Cleaning and quality checks for the raw Yahoo snapshot.

Price conventions (stated in the report):
* Yahoo `Open/High/Low/Close` for 005930.KS are already split-adjusted (the 50:1 split of
  2018-05-04 is reflected), but NOT dividend-adjusted -> used for EXECUTION.
* `Adj Close` is split- and dividend-adjusted. The factor Adj Close / Close is applied to
  Open/High/Low to build dividend-adjusted OHLC -> used for FEATURES and TARGETS.
* Dividends are not credited as cash in the simulations. This is applied identically to
  every strategy and benchmark (it slightly understates the return of strategies that hold
  the stock, Buy and Hold most of all).
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.common import get_logger, load_config, path

log = get_logger("clean")


def clean_ohlcv(raw: pd.DataFrame, outlier_abs_logret: float = 0.35, name: str = "",
                require_volume: bool = True) -> tuple[pd.DataFrame, dict]:
    df = raw.copy().sort_index()
    rep: dict = {"name": name, "raw_rows": int(len(df))}

    dup = df.index.duplicated(keep="last")
    rep["duplicates_removed"] = int(dup.sum())
    df = df[~dup]

    px = ["Open", "High", "Low", "Close"]
    na = df[px + ["Adj Close"]].isna().any(axis=1)
    rep["missing_price_rows_removed"] = int(na.sum())
    df = df[~na]

    nonpos = (df[px] <= 0).any(axis=1)
    rep["non_positive_rows_removed"] = int(nonpos.sum())
    df = df[~nonpos]

    if require_volume:
        # zero volume = market holiday row or trading suspension (e.g. 2018-04-30..05-03
        # before the 50:1 split); the price is a stale copy, not a real session
        zv = df["Volume"].fillna(0) <= 0
        rep["zero_volume_rows_removed"] = int(zv.sum())
        rep["zero_volume_dates_sample"] = [str(d.date()) for d in df.index[zv][:10]]
        df = df[~zv]

    # OHLC consistency: repair High/Low that do not bracket Open/Close (data-vendor rounding)
    hi_bad = df["High"] < df[["Open", "Close"]].max(axis=1)
    lo_bad = df["Low"] > df[["Open", "Close"]].min(axis=1)
    rep["ohlc_inconsistent_rows_repaired"] = int((hi_bad | lo_bad).sum())
    df.loc[hi_bad, "High"] = df.loc[hi_bad, ["Open", "Close"]].max(axis=1)
    df.loc[lo_bad, "Low"] = df.loc[lo_bad, ["Open", "Close"]].min(axis=1)

    # outliers: keep genuine large moves, drop isolated spikes that fully reverse next day
    lr = np.log(df["Adj Close"]).diff()
    big = lr.abs() > outlier_abs_logret
    spike = big & (lr.shift(-1).abs() > outlier_abs_logret) & (np.sign(lr) != np.sign(lr.shift(-1)))
    rep["large_moves_flagged"] = [f"{d.date()}:{v:+.3f}" for d, v in lr[big].items()]
    rep["reversing_spikes_removed"] = [str(d.date()) for d in df.index[spike]]
    df = df[~spike]

    rep["clean_rows"] = int(len(df))
    rep["first_date"] = str(df.index.min().date())
    rep["last_date"] = str(df.index.max().date())
    return df, rep


def check_split(df: pd.DataFrame) -> dict:
    """Verify the 2018-05-04 50:1 split is already reflected in Close (no 50x jump)."""
    win = df.loc["2018-04-20":"2018-05-20", "Close"]
    max_jump = float(np.exp(np.log(win).diff().abs().max())) if len(win) > 1 else float("nan")
    splits = df.loc[df["Stock Splits"].fillna(0) > 0, "Stock Splits"]
    return {"split_events": {str(d.date()): float(v) for d, v in splits.items()},
            "max_day_ratio_around_2018_split": round(max_jump, 4),
            "split_already_adjusted": bool(max_jump < 1.5)}


def build_samsung(raw: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, dict]:
    df, rep = clean_ohlcv(raw, cfg["data"]["outlier_abs_logret"], "samsung")
    rep["split_check"] = check_split(df)
    rep["dividend_events"] = int((df["Dividends"].fillna(0) > 0).sum())
    f = df["Adj Close"] / df["Close"]
    out = pd.DataFrame(index=df.index)
    # execution prices (split-adjusted, not dividend-adjusted)
    out["open"] = df["Open"]
    out["close"] = df["Close"]
    # feature/target prices (split + dividend adjusted)
    out["adj_open"] = df["Open"] * f
    out["adj_high"] = df["High"] * f
    out["adj_low"] = df["Low"] * f
    out["adj_close"] = df["Adj Close"]
    out["volume"] = df["Volume"].astype(float)
    out["dividend"] = df["Dividends"].fillna(0.0)
    return out, rep


def build_all(raw: dict[str, pd.DataFrame], cfg: dict | None = None) -> tuple[dict, dict]:
    cfg = cfg or load_config()
    reports = {}
    sam, reports["samsung"] = build_samsung(raw["samsung"], cfg)
    out = {"samsung": sam}
    for name in ["fx", *cfg["data"]["exog_tickers"].keys()]:
        # FX quotes have no meaningful volume; indices do
        c, reports[name] = clean_ohlcv(raw[name], 0.5, name, require_volume=False)
        out[name] = c[["Close"]].rename(columns={"Close": "close"})
    return out, reports


def main() -> None:
    from src.data.download import load_snapshot

    cfg = load_config()
    clean, reports = build_all(load_snapshot(cfg), cfg)
    for name, df in clean.items():
        df.to_csv(path(f"{cfg['data']['processed_dir']}/{name}_clean.csv"))
    with open(path("reports/data_quality.json"), "w") as f:
        json.dump(reports, f, indent=2)
    s = reports["samsung"]
    log.info("samsung: %d -> %d rows, zero-volume removed %d, spikes removed %s, split %s",
             s["raw_rows"], s["clean_rows"], s["zero_volume_rows_removed"],
             s["reversing_spikes_removed"], s["split_check"])


if __name__ == "__main__":
    main()
