"""Freeze every choice made on train + validation into config.yaml, BEFORE the test is run.

    python -m src.freeze

Writes `frozen:` in config.yaml (model, horizon, hyper-parameters, strategy, risk rules,
seeds, retrain rule), appends an entry to reports/freeze_log.jsonl and refuses to run again
once the test has been run (reports/test_results.json exists), so the test stays independent.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from datetime import datetime, timezone

from src.common import ROOT, load_config, path, write_frozen_section


def file_sha(rel: str) -> str:
    return hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()[:16]


def git_head() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--after-test-change", default=None,
                    help="REQUIRED reason if re-freezing after the test was run (makes the test non-independent)")
    a = ap.parse_args()
    if path("reports/test_results.json").exists() and not a.after_test_change:
        raise SystemExit("The test has already been run. Re-freezing would break test independence. "
                         "Use --after-test-change '<reason>' and report it.")
    cfg = load_config()
    sel = json.loads(path("reports/selection.json").read_text())
    hp = json.loads(path(f"reports/tuning/{sel['model']}_h{sel['horizon']}.json").read_text())["best_params"]
    frozen = {
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit_at_freeze": git_head(),
        "selection_file_sha256": file_sha("reports/selection.json"),
        "raw_snapshot_sha256": file_sha("data/raw/samsung_raw.csv"),
        "model": sel["model"],
        "horizon": sel["horizon"],
        "hyperparameters": hp,
        "seeds": cfg["models"]["final_seeds"],
        "features": "all columns of src.features.build (use_exog=%s)" % cfg["features"]["use_exog"],
        "strategy": sel["strategy_params"],
        "strategy_label": sel["strategy_label"],
        "risk": cfg["risk"],
        "retrain_rule": sel["retrain_rule"],
        "retrain_every_days": 365,
        "after_test_change": a.after_test_change,
    }
    write_frozen_section(frozen)
    with open(path("reports/freeze_log.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps(frozen) + "\n")
    print(json.dumps(frozen, indent=1))


if __name__ == "__main__":
    main()
