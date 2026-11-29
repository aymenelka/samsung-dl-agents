# Samsung Electronics (005930.KS) — simulated investment with Deep Learning, four autonomous agents and a shared blockchain

Deep Learning GSTR S3 project: *Design and development of an intelligent simulated investment
system based on Deep Learning, autonomous agents and a shared blockchain.*

**Everything is virtual.** There is no broker connection, no real order and no real money.
Simulated profits do not guarantee future profits.

Asset change from the original statement: **Samsung Electronics (005930.KS, daily, Yahoo
Finance)** replaces gold (XAU/USD, Kaggle). The reasons are given in the report and the notebook.

## Version 2: the system in use now (short version)

**Result on the test year (2025-11-28 → 2026-11-27), after all costs, starting from 1,000,000 USD:**

| | Return (KRW) | Max drawdown | Sharpe |
|---|---|---|---|
| **v2 (used now)** | **+52.4 %** | 49.7 % | 1.00 |
| v1 (first frozen version) | −5.8 % | 17.9 % | −0.61 |
| Buy and Hold | +72.4 % | 52.9 % | 1.07 |
| SMA crossover 20/50 | +94.6 % | 47.0 % | 1.35 |

v2 uses the **same GRU model** as v1. Only the decision rules are new, and they're kept simple:
1. Price above its 200-day average → invested (95 %). If the GRU forecasts a fall (z < −1.5) → 50 %.
2. Price below its 200-day average → cash. If the GRU forecasts a strong rise (z > +1.5) → 50 %.
3. Trailing stop: sell if the close falls 15 % below the highest close since buying, then wait 5 sessions.

The rules were chosen among 24 rule sets on the 3 validation years only (profitable in all 3:
+15.7 %, +7.6 %, +71.8 %), frozen in `reports/v2/frozen_v2.json`, and the test year was then run once.
The same rules without the GRU made +45.8 % on the test year, so the GRU added about 6.7 points.
**Honest limits:** v2 was designed after the v1 result was known, so its test year is not a fully
independent test. Live paper trading (which now uses v2) is the clean check. v2 still trails
Buy and Hold and the SMA crossover in this boom year. The trailing stop fired several times but
re-entered while the price stayed above its 200-day average, so the drawdown reached 49.7 %.

```bash
python -m src.v2.run validate   # 24 rule sets on the validation years  -> reports/v2/validation_summary.csv
python -m src.v2.run freeze     # lock the chosen rules (refuses to run twice)
python -m src.v2.run test       # test year once -> reports/v2/test_results.json, ledger/v2_backtest_ledger.jsonl
python verify_chain.py --ledger ledger/v2_backtest_ledger.jsonl
```
Code: `src/v2/system.py` (about 150 lines; it plugs two new agents into the unchanged v1 pipeline).
The v1 live portfolio (1 session, no trade) is archived in `live/archive_v1/` and `ledger/archive/`.

## Repository layout

| Path | Content |
|---|---|
| `config.yaml` | every setting, plus the `frozen:` section written by the freeze step |
| `data/raw/` | raw Yahoo snapshots (`auto_adjust=False`), up to `snapshot_end` |
| `data/processed/` | cleaned prices, features and targets, and the train / validation / test CSVs |
| `src/data/` | download and cleaning |
| `src/features/` | past-only features, targets, purged chronological split |
| `src/models/` | Ridge / GBM / LSTM / GRU / 1D-CNN (TCN) / CNN-LSTM, Optuna tuning, walk-forward |
| `src/agents/` | Forecast, Strategy, Risk and Execution agents and their messages |
| `src/simulation/` | orchestrator, portfolio, benchmarks, selection, last-year test, replay |
| `src/blockchain/` | signed SHA-256 chain, keys, readable views |
| `live/run_daily.py` | the daily live paper-trading cycle |
| `ledger/` | `backtest_ledger.jsonl`, `live_ledger.jsonl`, `replay_ledger.jsonl` and their `*_ledger_view.html/.csv` |
| `verify_chain.py` | one-command integrity check (also `--tamper-demo`) |
| `dashboard/app.py` | Streamlit dashboard |
| `notebooks/samsung_project.ipynb` | the executed project notebook |
| `reports/` | report, demo script, requirement checklist, results JSON/CSV, figures |
| `tests/` | leakage, ledger tamper, risk-rule, cost and "run twice" tests |
| `.github/workflows/` | `live_daily.yml` (schedule) and `tests.yml` |

## Install

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      Linux/macOS: source .venv/bin/activate
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```
Tested with Python 3.14 on Windows 11 (CPU only).

## Run

Checking the work (fast, uses the saved models and results):
```bash
python verify_chain.py                 # integrity of every ledger
python verify_chain.py --tamper-demo   # shows that a modified block is detected
python -m pytest -q                    # all tests
streamlit run dashboard/app.py         # dashboard
jupyter nbconvert --to notebook --execute notebooks/samsung_project.ipynb   # RETRAIN=False by default
python -m src.simulation.replay --sessions 20 --delay 0.5   # day-by-day replay for the demo
```

Full pipeline from scratch (this is the order it was run in; tuning takes a few hours on a laptop CPU):
```bash
python -m src.data.download            # raw snapshot
python -m src.data.clean               # cleaning + reports/data_quality.json
python -m src.features.build           # features, targets, split CSVs
python -m src.models.feature_check     # keep the external inputs only if validation improves
python -m src.models.tune --horizon 1  # Optuna, validation folds only (also 5 and 10)
python -m src.models.predict_wf --horizon 1   # seed-ensemble walk-forward predictions (also 5 and 10)
python -m src.simulation.select        # choose ONE model + strategy on validation
python -m src.freeze                   # write the choices into config.yaml (frozen)
python -m src.models.train_final --target test
python -m src.models.train_final --target live
python -m src.simulation.run_test      # last-year simulation (run once) + backtest ledger
python live/run_daily.py               # one live cycle (normally run by GitHub Actions)
```

## Signing key

```bash
python -m src.blockchain.keys
```
This creates `keys/ledger_private.pem` (git-ignored, never commit it) and `keys/ledger_public.pem`
(committed, so anyone can verify signatures).

## GitHub setup (manual steps)

1. **Create the repository.** On github.com: *New repository*. Give it a name (for example
   `samsung-dl-agents`) and choose **Private**. Do not add a README.
2. **Push the code** from this folder:
   ```bash
   git remote add origin https://github.com/<your-user>/samsung-dl-agents.git
   git branch -M main
   git push -u origin main
   ```
3. **Add the signing key as a secret.** *Settings → Secrets and variables → Actions → New repository
   secret*. Name: `LEDGER_PRIVATE_KEY`. Value: the full text of `keys/ledger_private.pem`, including the
   `-----BEGIN/END PRIVATE KEY-----` lines.
4. **Allow the workflow to commit.** *Settings → Actions → General → Workflow permissions →
   "Read and write permissions"* → Save. Also check that *Actions permissions* allows actions.
5. **Start the live process.** *Actions* tab → enable workflows if asked → **live-daily** → *Run workflow*
   (the first manual run). After that it runs automatically on weekdays at 07:45 UTC (16:45 KST) with
   a retry at 10:30 UTC. Every run commits `live/`, `ledger/` and the new ledger head hash, so the Git
   history is a public time-stamped anchor of the chain.
   Note: GitHub pauses scheduled workflows after 60 days without repository activity. The daily
   commits count as activity, but if a pause happens, re-enable the workflow in the Actions tab.
6. **Invite the professor (read access).** *Settings → Collaborators → Add people* → the
   professor's GitHub username or e-mail. For a private repository, collaborators get write access by
   default. If read-only access is needed, put the repository in an organisation and give the
   professor the **Read** role (*Organisation → Repository → Manage access → Role: Read*).
7. The professor clones the repository and runs `pip install -r requirements.txt` then
   `python verify_chain.py`. They can also open `ledger/live_ledger_view.html` and
   `ledger/backtest_ledger_view.html` in a browser.

## Honesty notes
- All choices were made on train and validation data, then frozen (`config.yaml` → `frozen`,
  `reports/freeze_log.jsonl`) **before** the test was run once.
- The blockchain proves the decisions were not modified afterwards. It does not prove that the
  forecasts are accurate or that the strategy is profitable.
- See `reports/report.md` for results, limits and the requirement checklist.

## Results at a glance
See `reports/report.md` (generated from the result files) and `reports/checklist.md`.
In short: the frozen GRU-based system was profitable on all 3 validation folds, but **lost 5.83 % (KRW)
on the independent last-year test**, while Buy and Hold gained 72 %. The causes and proposed fixes are
in the report. Traceability and automation work as specified and are covered by tests.
