# Report — Intelligent simulated investment with Deep Learning, autonomous agents and a shared blockchain

**Asset:** Samsung Electronics (005930.KS), daily, Yahoo Finance. **Everything is virtual.**
*Every number in this report comes from the result files written by executed code.*

## 1. Problem and objectives
How can we design an intelligent multi-agent system that uses Deep Learning forecasts to maximise the
profit of a simulated portfolio, while keeping every decision traceable and verifiable?
Objectives: (O1) a positive net profit from 1,000,000 USD with limited risk; (O2) a clear,
verifiable blockchain ledger of every decision and the agent that made it; (O3) an automated daily
live process; (O4) honest evaluation without look-ahead or tuning on the test.

**Asset change.** Samsung replaces gold (XAU/USD, Kaggle) because a daily live process needs a
source that updates every day (Yahoo), because it has a long and liquid history (from 2000), because
it has meaningful related inputs (KOSPI, the US semiconductor index SOX, KRW/USD), and because the
USD capital traded in KRW lets us separate the trading result from the exchange-rate effect.

## 2. Architecture
Yahoo data → cleaning and past-only features → frozen DL model (5-seed ensemble) → **ForecastAgent →
StrategyAgent → RiskAgent → ExecutionAgent** (a small orchestrator calls them after each Seoul close)
→ a signed blockchain ledger (one block per agent action) → readable views (HTML/CSV, Streamlit) and
`verify_chain.py`. The same agent code serves the backtest, the replay and the live mode. See
`reports/figures/architecture.png`.

## 3. Data and experimental protocol
* **Data:** 6597 clean daily sessions from 2000-01-04 to 2026-11-27 (raw snapshot saved). 127 zero-volume holiday/suspension rows were removed. The 2018 50:1 split is already adjusted in Yahoo's Open/Close (checked). Adjusted prices are used for features and targets, split-adjusted Open/Close for execution, and dividends are not credited (the same for every strategy).
* **Timing:** decide after the close of *t*, execute at the open of *t+1*. KOSPI uses day *t*; SOX and KRW=X use the last bar dated **before** *t* (not yet available at the Seoul close).
* **Features:** 23 past-only features (lagged returns, SMA/EMA ratios, RSI, MACD, Bollinger position, ATR, volatility, volume change, external returns). The external inputs were kept because they raised the mean validation IC from 0.028 to 0.048.
* **Target:** forward open-to-open log return over *h* = 1, 5 or 10 sessions; the horizon was chosen on validation.
* **Split:** test = 2025-11-28 → 2026-11-27 (last 12 months); validation = 3 yearly walk-forward folds from 2022-11-28; training = everything earlier. **Purging:** a training label is used only if its full outcome window ends before the fold/test start (a gap of at least *h*+1 sessions). Scalers are fitted on training rows only.
* **Tuning:** Optuna, 30 trials per DL model (20 per baseline) for each horizon, early stopping, objective = mean validation Spearman IC.
* **Costs:** commission 0.015 %/side, sell tax 0.20 % (KOSPI 2026: 0.05 % transaction tax + 0.15 % rural special tax), slippage 0.05 %/side, applied to every strategy and benchmark. Net profit = V_T − V_0 (costs are inside V_T, never subtracted twice).
* **Leakage tests:** changing future prices does not change past features, forecasts or decisions; US/FX bars of day *t* are not used; every training label ends before its boundary.

## 4. Models (walk-forward validation, 3 folds)
|                  |    MAE |   RMSE |     DA |      IC |   seed_IC_std |   best-strategy profit, 3 folds (M KRW) |   mean_sharpe |   worst_max_dd |
|:-----------------|-------:|-------:|-------:|--------:|--------------:|----------------------------------------:|--------------:|---------------:|
| ('naive', 1)     | 0.014  | 0.0195 | 0.5041 |  0      |        0      |                                       0 |        0      |        -0      |
| ('naive', 5)     | 0.0309 | 0.0402 | 0.5301 |  0      |        0      |                                       0 |        0      |        -0      |
| ('naive', 10)    | 0.0439 | 0.057  | 0.5396 |  0      |        0      |                                       0 |        0      |        -0      |
| ('ridge', 1)     | 0.0141 | 0.0194 | 0.5109 | -0.0048 |        0      |                                     766 |        1.0175 |         0.0963 |
| ('ridge', 5)     | 0.0311 | 0.0401 | 0.541  |  0.073  |        0      |                                     922 |        1.3069 |         0.1161 |
| ('ridge', 10)    | 0.0431 | 0.0558 | 0.5724 |  0.1405 |        0      |                                    1108 |        1.517  |         0.1027 |
| ('gbm', 1)       | 0.0145 | 0.0197 | 0.5287 |  0.0359 |        0.0099 |                                    1083 |        1.3553 |         0.1152 |
| ('gbm', 5)       | 0.0309 | 0.04   | 0.541  |  0.0349 |        0.0031 |                                    1088 |        1.1896 |         0.1049 |
| ('gbm', 10)      | 0.0444 | 0.0569 | 0.5314 |  0.027  |        0.0135 |                                    1289 |        1.5162 |         0.1306 |
| ('lstm', 1)      | 0.014  | 0.0194 | 0.5273 |  0.0431 |        0.013  |                                    1045 |        1.3958 |         0.1388 |
| ('lstm', 5)      | 0.0307 | 0.0399 | 0.5383 |  0.1482 |        0.0395 |                                     926 |        1.7867 |         0.1609 |
| ('lstm', 10)     | 0.0435 | 0.0563 | 0.5396 |  0.1826 |        0.1276 |                                    1159 |        1.2406 |         0.1781 |
| ('gru', 1)       | 0.014  | 0.0194 | 0.5219 |  0.0411 |        0.028  |                                    1201 |        1.5253 |         0.1324 |
| ('gru', 5)       | 0.0305 | 0.0396 | 0.5724 |  0.1511 |        0.0268 |                                    1291 |        1.8061 |         0.0808 |
| ('gru', 10)      | 0.043  | 0.0555 | 0.5492 |  0.2005 |        0.0706 |                                     650 |        1.398  |         0.0793 |
| ('cnn', 1)       | 0.0142 | 0.0194 | 0.5164 |  0.0472 |        0.0098 |                                    1092 |        1.0605 |         0.1753 |
| ('cnn', 5)       | 0.0309 | 0.04   | 0.5765 |  0.1224 |        0.0215 |                                    1108 |        1.9845 |         0.0799 |
| ('cnn', 10)      | 0.0431 | 0.0558 | 0.5779 |  0.1667 |        0.0527 |                                    1244 |        1.4879 |         0.1027 |
| ('cnn_lstm', 1)  | 0.014  | 0.0194 | 0.5191 |  0.0087 |        0.0099 |                                     675 |        1.2481 |         0.0795 |
| ('cnn_lstm', 5)  | 0.0307 | 0.04   | 0.5628 |  0.1717 |        0.0428 |                                     743 |        1.5866 |         0.0441 |
| ('cnn_lstm', 10) | 0.0434 | 0.0556 | 0.5847 |  0.1623 |        0.0764 |                                    1077 |        1.77   |         0.1027 |

MAE/RMSE are almost equal to the zero forecast for every model: daily returns are mostly noise. The
useful signal is in the ranking (IC), which is clearly weaker at 1 day than at 5–10 days. At 5 and 10
days the four DL families reach similar ICs and beat Ridge and GBM on IC. However, Ridge is also
profitable on validation once combined with the same strategy and risk rules, so the strategy and the
risk rules contribute a large part of the validation result.

## 5. Strategy selection (validation only) and freeze
5,670 (model, horizon, strategy) combinations were simulated with the full agent pipeline:
threshold, volatility-scaled sizing and a hybrid with a trend filter, each with and without
**downtrend protection** (price below the 200-day average → no new positions, close or cut the
holding; hysteresis band to exit). Rule: Deep Learning only; profit in at least 2/3 folds and in
total; worst-fold drawdown ≤ 20%; best (mean − 0.5·std) fold Sharpe; LSTM/GRU preferred unless another DL model is better by more than one standard error.
best other DL pair (cnn h5, score 1.642) is not clearly better: margin 0.19 <= one standard error 0.40.

**Selected and frozen:** **GRU**, horizon **5** sessions, hyper-parameters `{'window': 20, 'units': 16, 'layers': 2, 'dropout': 0.47325115073984025, 'lr': 0.0024488818124863724, 'batch_size': 128, 'loss': 'mse', 'weight_decay': 1.3429650755949847e-06}`,
5-seed ensemble, strategy `thr(b1.0,s-0.5)+DT(band0.0,level,close)`: buy when the forecast strength z > 1.0,
sell when z < -0.5, downtrend protection on (exit to cash). Retraining: once every 12 months.
Frozen at 2026-11-28T17:53:38+00:00 (commit after `f017915`), before the test was run.

Validation, selected pair, per fold:

|   fold |   net profit (M KRW) |   total_return |   max_drawdown |   sharpe |   n_trades |   B&H return |
|-------:|---------------------:|---------------:|---------------:|---------:|-----------:|-------------:|
|      1 |                409.8 |          0.311 |          0.07  |    1.594 |         13 |        0.178 |
|      2 |                269.4 |          0.209 |          0.081 |    1.065 |         12 |       -0.212 |
|      3 |                611.3 |          0.438 |          0.052 |    2.759 |          4 |        0.847 |

Total validation profit 1.29 bn KRW, worst drawdown 8.08%, mean Sharpe 1.81.
Without downtrend protection: worst drawdown 15.34%, mean Sharpe 1.30.

## 6. Agents, risk rules and blockchain
* **ForecastAgent:** predicted 5-day return, uncertainty (std across the 5 seeds), and strength z (forecast / std of its own past 250 forecasts).
* **StrategyAgent:** BUY/SELL/HOLD with fixed rules, trend state with hysteresis, and a plain-English reason.
* **RiskAgent:** 15 % portfolio drawdown stop (resume after ≥ 10 sessions in cash and no downtrend, with the peak reset), 8 % stop-loss from entry with a 5-session cooldown, 95 % maximum exposure, a cash check with a gap buffer, and a 5 % minimum trade size. It approves, reduces or rejects, and records the rule.
* **ExecutionAgent:** fills at the next open with slippage, commission and tax, updates the portfolio, and writes the blocks.
* **Ledger:** one block per agent action per day (HOLD days and rejected orders included), linked by `decision_id`. Each block has SHA-256 links, an Ed25519 signature, timestamps in UTC and Seoul, the forecast, signal, action, quantity, price, costs, portfolio before/after, model/config versions and a reason. Backtest, replay and live ledgers are separate. Current status: backtest: 975 blocks, valid, replay: 79 blocks, valid, live: 3 blocks, valid. `verify_chain.py --tamper-demo` shows that a modified block (even one re-hashed) is detected.
* **Limit:** the chain proves the records were not changed afterwards and who signed them; it does not prove that the forecasts are accurate or profitable. The Git history (the ledger head hash is committed after every run) is the external time anchor.

## 7. Results — Simulation 1, the last year (frozen system, run once)
Period 2025-11-28 → 2026-11-27 (244 sessions), starting capital 1,000,000 USD = 1,470,589,966 KRW.

|                               | Agents (frozen)   | Buy and Hold   | SMA crossover 20/50   |
|:------------------------------|:------------------|:---------------|:----------------------|
| Final value (KRW)             | 1,384,916,449     | 2,535,732,015  | 2,862,471,213         |
| Net profit (KRW)              | -85,673,517       | 1,065,142,050  | 1,391,881,247         |
| Total return                  | -5.83%            | 72.43%         | 94.65%                |
| Annualised return             | -6.01%            | 75.54%         | 98.95%                |
| Max drawdown                  | 17.86%            | 52.91%         | 46.98%                |
| Sharpe (rf 2.5 %)             | -0.61             | 1.07           | 1.35                  |
| Fills                         | 2                 | 1              | 4                     |
| Win rate                      | 0.00%             | n/a            | 50.00%                |
| Costs paid (KRW)              | 4,372,017         | 955,350        | 20,086,853            |
| Net profit with doubled costs | -6.12%            | 72.32%         | 93.37%                |

USD view (trading result vs exchange-rate effect):

|                                |      Agents |   Buy and Hold |   SMA crossover |
|:-------------------------------|------------:|---------------:|----------------:|
| start_value_usd                | 1,000,000.0 |    1,000,000.0 |     1,000,000.0 |
| final_value_usd                | 1,030,804.2 |    1,887,365.3 |     2,130,559.9 |
| net_profit_usd                 |    30,804.2 |      887,365.3 |     1,130,559.9 |
| trading_result_usd_at_start_fx |   -58,257.9 |      724,295.7 |       946,478.1 |
| fx_effect_usd                  |    89,062.2 |      163,069.6 |       184,081.8 |
| fx_start_krw_per_usd           |     1,470.6 |        1,470.6 |         1,470.6 |
| fx_end_krw_per_usd             |     1,343.5 |        1,343.5 |         1,343.5 |

Forecasts on the test: IC 0.141, directional accuracy 46.22% (always-up: 60.08%), MAE 0.0782, RMSE 0.0973.

**The frozen system lost 5.83% in KRW on the test year** (-85,673,517 KRW), while Buy and Hold
gained 72.43% and the SMA crossover 94.65%. The year was an extreme boom and crash (Buy and Hold peaked at
+249%, then had a 52.91% drawdown). In USD the portfolio ended at 1,030,804 USD (+30,804 USD),
but only because of the won's appreciation (FX effect +89,062 USD; trading result -58,258 USD).

**Why:** (1) the forecasts' level was biased downward (directional accuracy below always-up), so
the strength z rarely crossed the buy level and the portfolio was in cash 93.39% of the time,
missing the boom; (2) its only position (bought mid-September) fell sharply in October. A single
large down day pushed the portfolio drawdown past the 15 % stop, and the 8 % stop-loss (measured from
the entry price) had not fired, so the position was closed at a loss. Downtrend protection made no
difference (the result is identical without it). Nothing was changed after the test, so it remains an
independent test.

*Changes made after the test run (disclosed):* a bug in saving `reports/test_equity.csv` left the agents' equity column empty (an index-alignment error), so the agents' line was missing from the chart. The column was rebuilt from the saved day-by-day records (`reports/test_days.csv`) and the code was fixed. No decision, metric or ledger block changed, and no setting was modified.

## 8. Simulation 2 — live paper trading
`live/run_daily.py`, scheduled by GitHub Actions on weekdays at 16:45 KST with a retry at 19:30 KST.
It is idempotent (tested), handles holidays, partial bars and late data, labels missed days as
**catch-up**, saves its state after every session, and retrains the model when it is more than 365 days
old. Live started with a new 1,000,000 USD portfolio (1,342,969,971 KRW) on session 2026-11-27; last
processed session: 2026-11-27. Success for live mode is defined as running unattended and recording
every decision correctly; no profit is expected or guaranteed.

## 9. Limits
One asset and one test year (very dependent on the market regime); a weak signal; a risk of
over-fitting the validation through the choice of 1 among 5,670 combinations on only 3 folds; a defensive
design that misses strong rallies; simplified execution (fills at the open with fixed slippage, no
market impact or price-limit handling, dividends not credited, 2026 tax applied to all years); Yahoo
availability; a single-signer private blockchain.

**Proposed improvements (not validated, not applied to the test):** a base "trend participation"
position when the price is above its 200-day average; the centred forecast strength or more frequent
recalibration against the level bias; a trailing stop instead of an entry-based stop; more validation
folds and a selection penalty for the number of combinations tried. Each must be chosen on
train/validation data and evaluated on a *new* test period (for example the live period).

## 10. Conclusion
The system answers the problem statement on the engineering side: Deep Learning forecasts drive four
autonomous agents, and every decision is traceable in a signed, verifiable ledger (O2 achieved) and
produced by an automated, tested daily process (O3 built and tested). The profit objective (O1) was
met on validation but **not on the independent test year**, which is reported honestly (O4). The main
lesson is that turning a weak forecasting signal into robust decisions across market regimes is
harder than building the network itself.
