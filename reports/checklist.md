# Requirement checklist

Status: ✅ done and executed · ⚠️ done with a stated caveat · ⏳ requires a manual step from the owner

| # | Requirement | Status | Where |
|---|---|---|---|
| 1 | Everything in English | ✅ | all code, notebook, report, dashboard, ledger |
| 2 | Asset changed to Samsung 005930.KS (Yahoo, `yfinance`), justified | ✅ | notebook §2, `reports/report.md` §1 |
| 3 | All settings in one `config.yaml` | ✅ | `config.yaml` |
| 4 | 1,000,000 USD converted to KRW at the start; results in KRW and USD; FX effect separate | ✅ | `src/simulation/metrics.py::fx_breakdown`, `reports/test_results.json` (`*_fx`), notebook §14 |
| 5 | Long-only, no leverage, no shorting, whole shares | ✅ | `src/simulation/portfolio.py`, `tests/test_agents.py` |
| 6 | Decide after the close of t, execute at the open of t+1 | ✅ | `src/simulation/engine.py` |
| 7 | Costs: 0.015 %/side commission, 0.20 % sell tax (2026, checked), 0.05 %/side slippage, the same for all | ✅ | `config.yaml: costs`, `src/simulation/portfolio.py`, `src/simulation/benchmarks.py` |
| 8 | Fixed seeds | ✅ | `src/common.py::set_seed`, `config.yaml: project.seed, models.final_seeds` |
| 9 | Plain Python modules, no servers or cloud beyond GitHub | ✅ | repository layout |
| 10 | Longest history from 2000, `auto_adjust=False`, raw CSV snapshot | ✅ | `src/data/download.py`, `data/raw/` |
| 11 | Optional KOSPI, KRW=X, ^SOX, aligned to the Seoul close (US/FX at t−1), kept only if validation improves | ✅ | `src/features/build.py`, `src/models/feature_check.py`, `reports/feature_check.json`, `tests/test_leakage_features.py` |
| 12 | Cleaning: duplicates, missing, zero-volume/holidays, outliers, 2018 split, adjusted vs execution prices, dividends stated | ✅ | `src/data/clean.py`, `reports/data_quality.json`, notebook §5 |
| 13 | EDA: price, volume, returns, volatility, distribution, autocorrelation, drawdowns | ✅ | notebook §5 |
| 14 | Compact feature set | ✅ | `src/features/build.py`, notebook §6 |
| 15 | Test = last 12 months; validation = 2–3 years walk-forward; training earlier; gap ≥ horizon | ✅ | `config.yaml: split`, `src/features/build.py::train_mask` (purge), notebook §7 |
| 16 | Scalers fitted on training data only; past-only indicators | ✅ | `src/models/forecasters.py::Scaler`, tests |
| 17 | All choices on train/validation, frozen in config, freeze logged, then test | ✅ | `src/freeze.py`, `config.yaml: frozen`, `reports/freeze_log.jsonl`, git commits FREEZE → TEST RUN |
| 18 | Automated tests that fail on future-data use | ✅ | `tests/test_leakage_features.py`, `tests/test_leakage_decisions.py` |
| 19 | Target = future return at h = 1, 5, 10; horizon chosen on validation | ✅ | `src/features/build.py::targets`, `src/simulation/select.py` |
| 20 | Baselines: naive, Ridge, gradient boosting | ✅ | `src/models/forecasters.py` |
| 21 | DL: LSTM and GRU | ✅ | `src/models/nets.py` |
| 22 | DL extra: 1D-CNN/TCN and CNN-LSTM | ✅ | `src/models/nets.py` (`CNNNet` = dilated causal TCN, `CNNLSTMNet`) |
| 23 | Optuna on walk-forward validation (window, layers, units, dropout, lr, batch, loss), early stopping, 30–50 trials | ✅ | `src/models/tune.py` (30 trials per DL model per horizon), `reports/tuning/` |
| 24 | MAE, RMSE, directional accuracy, simulated net profit per model; several seeds for finalists | ✅ | `reports/model_comparison.csv` (5-seed ensembles, per-seed IC/DA), notebook §9 |
| 25 | Uncertainty (seed ensemble) | ✅ | `src/models/forecasters.py::Ensemble` → `ForecastMessage.uncertainty` |
| 26 | Final model is DL (LSTM/GRU unless another is clearly better); be honest about baselines | ✅ | GRU h5; rule in `src/simulation/select.py`; notebook §9–10 notes that Ridge is also profitable on validation |
| 27 | Strategies: threshold, vol-scaled sizing, hybrid with trend filter | ✅ | `src/agents/agents.py::StrategyAgent` |
| 28 | Downtrend protection (past data, hysteresis, chosen on validation, compared with/without) | ✅ | `StrategyAgent._trend`; `reports/selection.json` (with/without); test info in `reports/test_results.json` |
| 29 | Benchmarks: Buy and Hold, SMA crossover | ✅ | `src/simulation/benchmarks.py` |
| 30 | ONE model+strategy pair: positive profit, drawdown limit (20 % proposed), best Sharpe, stable across folds; used for backtest, replay and live | ✅ | `src/simulation/select.py`, `config.yaml: frozen` |
| 31 | Four agents as separate classes with clear messages, called in order | ✅ | `src/agents/agents.py`, `src/agents/messages.py` |
| 32 | Risk agent: cash, size, max exposure, stop-loss, max drawdown, reasons, resume rule | ✅ | `RiskAgent`, `tests/test_agents.py` |
| 33 | Orchestrator; the same agent code for backtest, replay, live | ✅ | `src/simulation/engine.py::Orchestrator` |
| 34 | One block per agent action every day incl. HOLD and rejections; `decision_id`; plain-English `reason` | ✅ | `src/blockchain/chain.py`, `ledger/*.jsonl` |
| 35 | Readable view generated from the chain (date, ID, agent, action, reason, qty, price, value, block, short hash, filters, integrity status) | ✅ | `src/blockchain/view.py` → `ledger/*_ledger_view.html/.csv`; dashboard "Ledger" tab |
| 36 | SHA-256 linked blocks, validation before acceptance, JSON lines | ✅ | `Ledger.validate_new`, `tests/test_blockchain.py` |
| 37 | Block fields: UTC + Seoul time, agent, forecast, signal, action, qty, price, costs, portfolio before/after, model/config version, IDs, hashes | ✅ | `Ledger.append_event` |
| 38 | Ed25519 signatures; private key outside the repo; public key committed | ✅ | `src/blockchain/keys.py`, `.gitignore`, `keys/ledger_public.pem` |
| 39 | `verify_chain.py` one-command check + tamper demo | ✅ | `verify_chain.py --tamper-demo` |
| 40 | GitHub repo with read access for the professor; git history/latest hash as external anchor | ⏳ | README "GitHub setup" (manual steps); workflow commits `ledger/*_LATEST_HASH.txt` |
| 41 | Separate backtest and live ledgers | ✅ | `ledger/backtest_ledger.jsonl`, `ledger/live_ledger.jsonl`, `ledger/replay_ledger.jsonl` |
| 42 | Limits of the chain explained | ✅ | notebook §13, report §6, ledger HTML header |
| 43 | Simulation 1: last year, day by day, four agents, costs, ledger; scheduled retraining only if chosen on validation | ✅ | `src/simulation/run_test.py`; retrain rule = yearly → none inside the test year |
| 44 | `run_daily.py`: download, check, fill the pending order at the open, value, decide, write, update the dashboard data | ✅ | `live/run_daily.py` |
| 45 | GitHub Actions on weekdays after 15:30 KST with a delay | ⏳ | `.github/workflows/live_daily.yml` (runs once the repo and secret are set up) |
| 46 | Safe to run twice; holidays, missing/late data, missed days; catch-up labelled | ✅ | `tests/test_live.py` |
| 47 | Live starts now with a new 1,000,000 USD portfolio, no end date; persisted state and logs | ✅ | `live/state.json`, `live/history.csv`, `live/logs/` (first decision for session 2026-11-27) |
| 48 | Clearly labelled replay mode, never mixed with live | ✅ | `src/simulation/replay.py`, `ledger/replay_ledger.jsonl` |
| 49 | Exact manual GitHub steps | ✅ | `README.md` |
| 50 | Indicators: net profit, total/annual return, max DD, Sharpe (rf stated), trades, win rate, costs, MAE, RMSE; one table with both benchmarks; equity and drawdown charts; doubled-cost sensitivity | ✅ | `reports/test_results.json`, `reports/test_comparison.csv`, `reports/figures/test_equity_drawdown.png`, notebook §14/16 |
| 51 | Positive net profit objective, honestly reported | ⚠️ | Positive on all 3 validation folds; **negative on the independent test year (−5.83 % in KRW)**; reported with causes and proposed fixes (notebook §14, §17; report §7, §9) |
| 52 | Dashboard (Streamlit) with separate backtest and live tabs | ✅ | `dashboard/app.py` |
| 53 | Notebook `samsung_project.ipynb`, all sections, executed, `RETRAIN=False` | ✅ | `notebooks/samsung_project.ipynb` (built by `notebooks/build_notebook.py`) |
| 54 | Report, README, 10-minute demo script | ✅ | `reports/report.md`, `README.md`, `reports/demo_script.md` |
| 55 | Clean install + notebook top to bottom without errors; tests pass | ✅ | verified on a fresh `git clone` + new venv from `requirements.txt` (Python 3.14, Windows): ledgers valid, notebook 0 errors, 23 tests passed + 3 live tests skipped (they need the private signing key); with the key, all 26 pass |
