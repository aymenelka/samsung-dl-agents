# 10-minute demonstration script

Preparation, before the demo: activate `.venv`, open a terminal in the project root, and open
`notebooks/samsung_project.ipynb` (already executed) plus a browser tab for the dashboard.

| Time | What to show | Command / file | What to say |
|---|---|---|---|
| 0:00–1:00 | Problem and asset | Notebook sections 1–3 | "How can DL forecasts drive a multi-agent investment system whose decisions are all traceable? Samsung instead of gold, because a live process needs daily data. Everything is virtual." |
| 1:00–2:00 | Architecture | `reports/figures/architecture.png` | Data → frozen GRU ensemble → Forecast, Strategy, Risk, Execution agents → signed ledger. The same code runs backtest, replay and live. |
| 2:00–3:30 | No look-ahead, honest protocol | Notebook section 7; `python -m pytest -q tests/test_leakage_features.py tests/test_leakage_decisions.py` | Purged walk-forward split; US/FX data shifted by one day; tests show future prices cannot change past decisions. Every choice was frozen before the single test run (`git log --oneline`: FREEZE before TEST RUN). |
| 3:30–4:30 | Models and selection | Notebook sections 9–10 | Daily returns are mostly noise (MAE ≈ zero forecast); the signal is in the ranking (IC), and is stronger at 5–10 days. GRU h5 selected by a fixed rule; downtrend protection halved the worst validation drawdown. |
| 4:30–6:00 | Agents live, day by day | `python -m src.simulation.replay --sessions 8 --delay 1` | Read out one session: forecast → signal and reason → risk decision and rule → fill at the next open with costs. Point out a HOLD day and a rejected order: they are recorded too. |
| 6:00–7:30 | Blockchain integrity | `python verify_chain.py` then `python verify_chain.py --tamper-demo`; open `ledger/backtest_ledger_view.html` and filter Agent = RiskAgent, Action = REJECTED | Signed SHA-256 chain, one block per agent action. Changing one quantity is detected, even when the attacker recomputes the hash (the signature and the next link fail). Limit: it proves integrity, not profitability. |
| 7:30–9:00 | Last-year result, honestly | `streamlit run dashboard/app.py` → "Backtest (last year)" tab | The frozen system LOST 5.8 % in KRW while Buy and Hold gained 72 % in a boom-and-crash year. Show why on the chart: mostly in cash, one trade closed by the drawdown stop. In USD +3 %, but only because of the won. Nothing was re-tuned on the test. |
| 9:00–10:00 | Live automation | Dashboard "Live" tab; `.github/workflows/live_daily.yml`; `python live/run_daily.py` run twice | Weekday schedule after the Seoul close, a separate live ledger, catch-up labels, and a second run that does nothing (no duplicate trades). Close with the limits and the proposed improvements. |

Backup if there is no network: everything above except `live/run_daily.py` works offline from the
saved snapshot, models and ledgers.
