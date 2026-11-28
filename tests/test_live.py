"""Live runner safety: running twice never duplicates a trade; holidays write nothing;
missed days are processed in order and labelled catch-up; partial bars are ignored."""
import json
from datetime import datetime

import pandas as pd
import pytest

from src.blockchain.chain import load_public_key, read_blocks, verify_blocks
from src.common import ROOT, load_config, path
from src.features.build import load_clean

import os

_HAS_KEY = bool(os.environ.get("LEDGER_PRIVATE_KEY")) or (ROOT / "keys/ledger_private.pem").exists()
pytestmark = pytest.mark.skipif(not path("models/live_model.pkl").exists() or not load_config().get("frozen")
                                or not _HAS_KEY,
                                reason="needs the frozen config, the live model and the signing key")

SEOUL = "Asia/Seoul"


def _cut(clean, last):
    return {k: v[v.index <= pd.Timestamp(last)] for k, v in clean.items()}


@pytest.fixture
def env(tmp_path):
    from live import run_daily

    cfg = load_config()
    clean = load_clean(cfg)
    rel = tmp_path.relative_to(ROOT) if tmp_path.is_relative_to(ROOT) else None
    st = tmp_path / "state.json"
    lg = tmp_path / "ledger.jsonl"

    def go(last_date, now):
        return run_daily.run(cfg, _cut(clean, last_date), pd.Timestamp(now, tz=SEOUL).to_pydatetime(),
                             state_file=str(st), ledger_file=str(lg), out_dir=str(tmp_path / "out"),
                             allow_retrain=False)
    return cfg, go, st, lg


def test_run_twice_no_duplicates(env):
    cfg, go, st, lg = env
    go("2026-11-20", "2026-11-20 18:00")
    n1 = len(read_blocks(lg))
    go("2026-11-20", "2026-11-20 19:00")            # same data, second run
    assert len(read_blocks(lg)) == n1 == 3          # Forecast + Strategy + Risk of the first decision
    go("2026-11-23", "2026-11-23 18:00")            # next session: execution + 3 decision blocks
    blocks = read_blocks(lg)
    assert len(blocks) == 7
    assert verify_blocks(blocks, load_public_key(cfg))["ok"]
    ids = [(b["decision_id"], b["agent_id"]) for b in blocks]
    assert len(ids) == len(set(ids))


def test_holiday_and_partial_bar(env):
    cfg, go, st, lg = env
    go("2026-11-20", "2026-11-20 18:00")
    n = len(read_blocks(lg))
    r = go("2026-11-20", "2026-11-21 18:00")         # Saturday: no new session
    assert len(read_blocks(lg)) == n and "nothing to do" in r["events"][-1]
    r = go("2026-11-23", "2026-11-23 11:00")         # intraday: today's bar is partial -> ignored
    assert len(read_blocks(lg)) == n


def test_missed_days_are_catch_up(env):
    cfg, go, st, lg = env
    go("2026-11-17", "2026-11-17 18:00")
    go("2026-11-20", "2026-11-20 18:00")            # 18, 19 missed, 20 on time
    labels = {b["decision_id"]: b["run_label"] for b in read_blocks(lg) if b["agent_id"] == "ForecastAgent"}
    assert labels["LV-2026-11-18"] == "catch-up" and labels["LV-2026-11-19"] == "catch-up"
    assert labels["LV-2026-11-20"] == "live"
    s = json.loads(st.read_text())
    assert s["last_date"] == "2026-11-20"
