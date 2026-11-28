"""Download raw daily data from Yahoo Finance and save reproducible CSV snapshots.

Run:  python -m src.data.download            (frozen research snapshot, up to config snapshot_end)
The live runner calls `fetch()` directly for fresh data and never overwrites the snapshot.
"""
from __future__ import annotations

import pandas as pd
import yfinance as yf

from src.common import get_logger, load_config, path

log = get_logger("download")
COLS = ["Open", "High", "Low", "Close", "Adj Close", "Volume", "Dividends", "Stock Splits"]


def fetch(ticker: str, start: str, end: str | None = None) -> pd.DataFrame:
    """Daily bars with auto_adjust=False. `end` is inclusive (yfinance's is exclusive)."""
    end_excl = (pd.Timestamp(end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d") if end else None
    df = yf.download(ticker, start=start, end=end_excl, auto_adjust=False, actions=True,
                     progress=False, threads=False)
    if df is None or df.empty:
        raise RuntimeError(f"No data returned for {ticker}")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.reindex(columns=COLS)
    df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
    df.index.name = "Date"
    return df


def snapshot(cfg: dict | None = None) -> dict[str, pd.DataFrame]:
    cfg = cfg or load_config()
    d = cfg["data"]
    tickers = {"samsung": d["ticker"], "fx": d["fx_ticker"], **d["exog_tickers"]}
    out = {}
    for name, tk in tickers.items():
        df = fetch(tk, d["start"], d["snapshot_end"])
        fp = path(f"{d['raw_dir']}/{name}_raw.csv")
        df.to_csv(fp)
        log.info("%s (%s): %d rows %s -> %s saved to %s", name, tk, len(df),
                 df.index.min().date(), df.index.max().date(), fp.name)
        out[name] = df
    return out


def load_snapshot(cfg: dict | None = None) -> dict[str, pd.DataFrame]:
    cfg = cfg or load_config()
    d = cfg["data"]
    names = ["samsung", "fx", *d["exog_tickers"].keys()]
    return {n: pd.read_csv(path(f"{d['raw_dir']}/{n}_raw.csv"), index_col=0, parse_dates=True)
            for n in names}


if __name__ == "__main__":
    snapshot()
