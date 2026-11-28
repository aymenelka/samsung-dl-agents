"""REPLAY mode (demonstration only - never mixed with live results).

    python -m src.simulation.replay --sessions 20 --delay 0.5

Steps day by day through the most recent sessions of the frozen snapshot with the four agents,
printing every agent message and writing a SEPARATE replay ledger (ledger/replay_ledger.jsonl,
previous file archived). It uses the TEST model (trained only on data before the test period),
so the replayed days are out-of-sample. A fresh 1,000,000 USD portfolio is used.
"""
from __future__ import annotations

import argparse
import time as _time

from src.agents.agents import ForecastAgent, StrategyParams
from src.blockchain.chain import Ledger, load_private_key
from src.blockchain.view import write_views
from src.common import config_version, load_config, path
from src.features.build import build_dataset, load_clean
from src.models.forecasters import Ensemble
from src.models.train_final import MODEL_FILES, model_version
from src.simulation.engine import Orchestrator
from src.simulation.run_test import archive_ledger, ensemble_table
from src.simulation.select import fx_at


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sessions", type=int, default=20)
    ap.add_argument("--delay", type=float, default=0.0)
    a = ap.parse_args()
    cfg = load_config()
    fz = cfg["frozen"]
    clean = load_clean(cfg)
    ds = build_dataset(clean, cfg)
    days = ds["X"].index[ds["X"].index >= cfg["split"]["test_start"]][-a.sessions:]
    ens = Ensemble.load(path(MODEL_FILES["test"]))
    mv = model_version(MODEL_FILES["test"])
    tab = ensemble_table(ens, ds["X"], days[0], days[-1])
    archive_ledger(cfg["blockchain"]["ledgers"]["replay"])
    led = Ledger(cfg["blockchain"]["ledgers"]["replay"], "replay", load_private_key(cfg))
    cap = cfg["portfolio"]["initial_capital_usd"] * fx_at(clean["fx"]["close"], days[0])
    orch = Orchestrator(cfg, StrategyParams(**fz["strategy"]),
                        ForecastAgent(tab, fz["horizon"], fz["model"], mv,
                           centered=fz["strategy"].get("centered", False)), "replay", led,
                        capital_krw=cap, model_version=mv, config_version=config_version(cfg))
    feats = ds["X"].loc[days, ["sma_ratio_200", "sma200_slope", "sma_ratio_50", "vol_ratio"]].to_dict("index")
    print(f"=== REPLAY (demonstration, not live) of {len(days)} sessions {days[0].date()} -> {days[-1].date()} ===")
    for t in days:
        n0 = len(led.blocks)
        orch.process_day(t, float(ds["prices"].at[t, "open"]), float(ds["prices"].at[t, "close"]),
                         feats[t], "replay")
        print(f"\n--- session {t.date()} ---")
        for b in led.blocks[n0:]:
            print(f"  #{b['index']:>4} {b['agent_id']:<15} {b['action']:<22} {b['reason'][:150]}")
        _time.sleep(a.delay)
    st = write_views(cfg, "replay")
    rec = orch.records[-1]
    print(f"\nReplay finished: equity {rec.equity:,.0f} KRW (start {cap:,.0f}); "
          f"ledger {st['n_blocks']} blocks, valid={st['ok']}")


if __name__ == "__main__":
    main()
