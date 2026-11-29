"""Simulation 2 - automated daily "live" paper trading (virtual money only).

    python live/run_daily.py            (scheduled by GitHub Actions after the Seoul close)

Each run: download fresh data -> check it -> for every NEW completed session (in order):
fill the previous pending order at that session's open, value the portfolio, make the new
decision (Forecast -> Strategy -> Risk) and write the blocks -> save state, history, views.

Safety:
* Idempotent: a session is processed only once (state.last_date + a ledger check), so running
  twice never duplicates a trade.
* Holidays / weekends / late data: no new completed session -> nothing is written.
* A partial bar (Seoul time before 15:45 on that day) is ignored.
* Missed days are processed in order and labelled "catch-up"; a decision is labelled "live"
  only if it is written before the next session's 09:00 KST open.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, time, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from src.agents.agents import ForecastAgent, StrategyParams  # noqa: E402
from src.blockchain.chain import Ledger, load_private_key  # noqa: E402
from src.blockchain.view import write_views  # noqa: E402
from src.common import ROOT, config_version, get_logger, load_config, path  # noqa: E402
from src.data.clean import build_all  # noqa: E402
from src.data.download import fetch  # noqa: E402
from src.features.build import build_dataset  # noqa: E402
from src.models.forecasters import Ensemble  # noqa: E402
from src.models.train_final import MODEL_FILES, model_version, train_and_save  # noqa: E402
from src.simulation.engine import Orchestrator  # noqa: E402
from src.simulation.run_test import ensemble_table  # noqa: E402
from src.v2.system import OrchestratorV2, load_frozen_v2  # noqa: E402

SEOUL = ZoneInfo("Asia/Seoul")
log = get_logger("live")


def download_fresh(cfg: dict) -> dict:
    d = cfg["data"]
    raw = {"samsung": fetch(d["ticker"], d["start"]), "fx": fetch(d["fx_ticker"], d["start"])}
    for name, tk in d["exog_tickers"].items():
        raw[name] = fetch(tk, d["start"])
    clean, _ = build_all(raw, cfg)
    return clean


def drop_partial_bar(clean: dict, now_seoul: datetime, cfg: dict) -> dict:
    hh, mm = map(int, cfg["live"]["min_seoul_time_for_final_bar"].split(":"))
    today = pd.Timestamp(now_seoul.date())
    if now_seoul.time() < time(hh, mm):
        s = clean["samsung"]
        clean = {**clean, "samsung": s[s.index < today]}
    return clean


def next_open(d: pd.Timestamp) -> datetime:
    n = d + timedelta(days=1)
    while n.weekday() >= 5:
        n += timedelta(days=1)
    return datetime.combine(n.date(), time(9, 0), SEOUL)


def run(cfg: dict | None = None, clean: dict | None = None, now: datetime | None = None,
        state_file: str | None = None, ledger_file: str | None = None, out_dir: str = "live",
        allow_retrain: bool = True) -> dict:
    cfg = cfg or load_config()
    fz = cfg["frozen"]
    now = (now or datetime.now(timezone.utc)).astimezone(SEOUL)
    state_fp = ROOT / (state_file or cfg["live"]["state_file"])
    ledger_fp = ledger_file or cfg["blockchain"]["ledgers"]["live"]
    out = ROOT / out_dir
    (out / "logs").mkdir(parents=True, exist_ok=True)
    run_log = {"run_at_seoul": now.isoformat(timespec="seconds"), "events": []}

    def note(msg):
        log.info(msg)
        run_log["events"].append(msg)

    clean = drop_partial_bar(clean if clean is not None else download_fresh(cfg), now, cfg)
    state = json.loads(state_fp.read_text()) if state_fp.exists() else None

    # ---- model (retrain once every 12 months, frozen rule) ----
    meta_fp = path(MODEL_FILES["live"].replace(".pkl", ".json"))
    meta = json.loads(meta_fp.read_text())
    data_end = clean["samsung"].index.max()
    if allow_retrain and (data_end - pd.Timestamp(meta["trained_at_data_end"])).days > fz["retrain_every_days"]:
        note(f"live model trained on data to {meta['trained_at_data_end']} is older than "
             f"{fz['retrain_every_days']} days: retraining (frozen rule)")
        meta = train_and_save("live", cfg, clean)
    ens = Ensemble.load(path(MODEL_FILES["live"]))
    mv = model_version(MODEL_FILES["live"])

    ds = build_dataset(clean, cfg)
    X, px = ds["X"], ds["prices"]
    last_done = pd.Timestamp(state["last_date"]) if state else None
    if last_done is not None and clean["samsung"].index.max() < last_done:
        raise RuntimeError("Fresh data ends before the last processed session - data problem, aborting")
    if state is None:
        new = X.index[-1:]   # the live portfolio starts with the latest completed session
        note(f"initialising a NEW live portfolio of {cfg['portfolio']['initial_capital_usd']:,} USD")
    else:
        new = X.index[X.index > last_done]
    latest_bar = clean["samsung"].index.max()
    if len(X) and latest_bar > X.index[-1]:
        note(f"session {latest_bar.date()} has incomplete inputs (late external data): will retry next run")

    ledger = Ledger(ledger_fp, "live", load_private_key(cfg))
    done_ids = {b["decision_id"] for b in ledger.blocks}
    if len(new) == 0:
        note(f"no new completed session since {last_done.date() if last_done is not None else '-'} "
             "(weekend, holiday or data not yet published): nothing to do")
    else:
        if state is None:
            fx = clean["fx"]["close"]
            fx0 = float(fx[fx.index < new[0]].iloc[-1])
            cap = cfg["portfolio"]["initial_capital_usd"] * fx0
            state = {"live_start": str(new[0].date()), "initial_capital_krw": cap, "fx_start": fx0}
        tab = ensemble_table(ens, X, new[0], new[-1])
        v2 = load_frozen_v2()          # v2 rules are used for live trading once v2 is frozen
        state.setdefault("system", "v2" if v2 else "v1")
        if state["system"] == "v2" and v2 is None:
            raise RuntimeError("live state was started with v2 but reports/v2/frozen_v2.json is missing")
        if state["system"] == "v2":
            fa = ForecastAgent(tab, fz["horizon"], fz["model"], mv, centered=True)
            orch = OrchestratorV2(cfg, v2, fa, mode="live", ledger=ledger, state=state.get("engine"),
                                  capital_krw=state["initial_capital_krw"], model_version=mv,
                                  config_version=config_version(cfg))
        else:
            fa = ForecastAgent(tab, fz["horizon"], fz["model"], mv,
                               centered=fz["strategy"].get("centered", False))
            orch = Orchestrator(cfg, StrategyParams(**fz["strategy"]), fa, "live", ledger,
                                state=state.get("engine"), capital_krw=state["initial_capital_krw"],
                                model_version=mv, config_version=config_version(cfg))
        feats = X.loc[new].to_dict("index")
        hist_fp = out / "history.csv"
        for t in new:
            did = f"LV-{t.date()}"
            if did in done_ids:
                raise RuntimeError(f"{did} already in the ledger but not in the state file - "
                                   "refusing to duplicate; inspect live/state.json")
            label = "live" if now < next_open(t) else "catch-up"
            rec = orch.process_day(t, float(px.at[t, "open"]), float(px.at[t, "close"]), feats[t], label)
            row = pd.DataFrame([{**rec.__dict__, "run_label": label, "model_version": mv}]).set_index("date")
            row.to_csv(hist_fp, mode="a", header=not hist_fp.exists())
            note(f"{label}: session {t.date()} close {rec.close:,.0f} -> signal {rec.signal}, risk "
                 f"{rec.risk_status} {rec.order_side} {rec.order_qty}; equity {rec.equity:,.0f} KRW"
                 + (f"; filled {rec.fill_side} {rec.fill_qty} @ {rec.fill_price:,.2f}" if rec.fill_qty else ""))
            # save after every session so an interruption can never cause a duplicate
            state["engine"] = orch.state()
            state["last_date"] = str(t.date())
            state["updated_at_seoul"] = now.isoformat(timespec="seconds")
            state_fp.parent.mkdir(parents=True, exist_ok=True)
            tmp = state_fp.with_suffix(".tmp")
            tmp.write_text(json.dumps(state, indent=2, default=float))
            tmp.replace(state_fp)

    status = write_views(cfg, "live") if ledger_file is None else None
    run_log["chain_ok"] = status["ok"] if status else None
    run_log["last_date"] = state["last_date"] if state else None
    stamp = now.strftime("%Y-%m-%dT%H%M")
    (out / "logs" / f"run_{stamp}.json").write_text(json.dumps(run_log, indent=2))
    (out / "status.json").write_text(json.dumps({**run_log, "model_version": mv,
                                                 "model_train_end": meta.get("train_end")}, indent=2))
    return run_log


if __name__ == "__main__":
    r = run()
    print(json.dumps(r, indent=1))
