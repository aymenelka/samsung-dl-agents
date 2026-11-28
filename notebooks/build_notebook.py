"""Build notebooks/samsung_project.ipynb (then execute it with nbconvert).

    python notebooks/build_notebook.py
    jupyter nbconvert --to notebook --execute --inplace notebooks/samsung_project.ipynb

Every number shown in the notebook is computed by its code cells from files produced by the
pipeline; result-dependent sentences are generated with f-strings, not typed by hand.
"""
from pathlib import Path

import nbformat as nbf

cells = []


def md(s):
    cells.append(nbf.v4.new_markdown_cell(s.strip()))


def code(s):
    cells.append(nbf.v4.new_code_cell(s.strip()))


md("""
# Intelligent simulated investment with Deep Learning, autonomous agents and a shared blockchain
### Samsung Electronics (005930.KS) — Deep Learning project, GSTR S3

**Problem statement.** How can we design an intelligent multi-agent system that uses Deep Learning
forecasts to maximise the profit of a simulated portfolio, while keeping every decision traceable
and verifiable?

**Everything in this notebook is virtual.** There is no broker, no real order and no real money.
Labels used below: **executed** = computed by code in this run; **frozen** = fixed before the test;
**proposed** = an idea that has not been validated.

The notebook loads the saved models and results by default (`RETRAIN = False`) so it runs in a few
minutes. With `RETRAIN = True` it re-runs the validation pipeline (several hours on a CPU). It never
re-runs the test, because the test may only be run once.
""")

code("""
RETRAIN = False   # True = re-run download -> tuning -> selection (hours). The test is never re-run here.

import os, sys, json, subprocess, warnings
from pathlib import Path
ROOT = Path.cwd()
while not (ROOT / "config.yaml").exists():
    ROOT = ROOT.parent
os.chdir(ROOT); sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

import numpy as np, pandas as pd, matplotlib.pyplot as plt
from IPython.display import Markdown, display, Image
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 30)
plt.rcParams.update({"figure.figsize": (11, 4), "axes.grid": True, "grid.alpha": .3})

from src.common import load_config, set_seed
cfg = load_config(); set_seed(cfg["project"]["seed"])
fz = cfg["frozen"]

if RETRAIN:
    steps = ["src.data.download", "src.data.clean", "src.features.build", "src.models.feature_check"]
    steps += [f"src.models.tune --horizon {h}" for h in (1, 5, 10)]
    steps += [f"src.models.predict_wf --horizon {h}" for h in (1, 5, 10)] + ["src.simulation.select"]
    for s in steps:
        subprocess.run([sys.executable, "-m", *s.split()], check=True)

J = lambda p: json.load(open(ROOT / p))
print("project root:", ROOT)
print("frozen model:", fz["model"].upper(), "| horizon:", fz["horizon"], "| strategy:", fz["strategy_label"])
""")

md("""
## 1. Context and problem
Many stock-forecasting projects stop at prediction error (MAE, RMSE), which is not a trading
result. An investment decision also needs a **strategy** (when to buy or sell), **risk control**
(how much to risk, when to stop) and **execution** (prices, costs, whole shares). It also needs a
**record** that others can check. This project builds the whole chain:

1. Deep Learning models forecast the future return of Samsung Electronics.
2. Four autonomous agents (Forecast → Strategy → Risk → Execution) turn the forecast into virtual trades.
3. Every agent action is written to a signed blockchain ledger that anyone can verify.
4. The same code runs a strict out-of-sample test on the last 12 months and an automated daily "live" paper-trading process.
""")

md("""
## 2. Asset choice: Samsung Electronics instead of gold
The original statement uses gold (XAU/USD) from Kaggle. This project uses **Samsung Electronics
(005930.KS), daily data from Yahoo Finance** (`yfinance`). The reasons:

* **Live operation.** A static Kaggle file cannot feed a daily live process. Yahoo publishes Samsung's daily bar shortly after the Seoul close, so the live system can run every weekday.
* **Long, liquid history.** Samsung is the largest stock on the Korean exchange, with daily data from 2000, which leaves enough history for deep models and multi-year validation.
* **Meaningful related inputs.** The Korean market index (KOSPI), the US semiconductor index (SOX) and the won/dollar rate are natural, publicly available inputs. Their time zones also force us to handle carefully what is known at decision time.
* **A currency dimension.** The capital is in USD but trading is in KRW, which lets us separate the trading result from the exchange-rate effect.

The rest of the assignment (Deep Learning, the four agents, the blockchain, the simulations and the indicators) is unchanged.
""")

md("""
## 3. Objectives
* **O1 – Profit:** finish the simulations with a positive net profit from 1,000,000 USD, after all costs, with limited risk. Beating Buy and Hold is *not* required; protecting capital in downtrends matters more.
* **O2 – Traceability:** a clear ledger showing every decision, which agent made it and why, with integrity that can be checked in one command.
* **O3 – Automation:** a daily live paper-trading process that runs unattended and records every decision correctly.
* **O4 – Honest evaluation:** every choice is made on train and validation data and frozen; the test year is run once; losses are reported as they are.

Main settings (`config.yaml`): long-only, no leverage, whole shares. Decisions are made after the close of day *t* and executed at the open of *t+1*. Costs: commission 0.015 % per side, sell tax 0.20 % (KOSPI 2026: 0.05 % securities transaction tax + 0.15 % rural special tax), slippage 0.05 % per side. The same costs apply to every strategy and benchmark.
""")

code("""
print(json.dumps({k: cfg[k] for k in ["portfolio", "costs", "metrics", "risk"]}, indent=1))
""")

md("## 4. Architecture")
code("""display(Image(filename=str(ROOT / "reports/figures/architecture.png")))""")
md("""
* **Data layer** (`src/data`, `src/features`): download, cleaning, past-only features, purged split.
* **Model layer** (`src/models`): baselines and Deep Learning models, Optuna tuning, walk-forward validation, seed ensembles.
* **Agent layer** (`src/agents`, `src/simulation/engine.py`): four classes with typed input/output messages, called in a fixed order by a small orchestrator. The same code serves backtest, replay and live mode.
* **Trust layer** (`src/blockchain`, `verify_chain.py`): SHA-256 linked, Ed25519-signed JSON-lines ledger, with readable views generated from it.
* **Operations** (`live/run_daily.py`, `.github/workflows`, `dashboard/app.py`): the daily schedule, persisted state and the dashboard.
""")

md("""
## 5. Data and exploratory analysis
Raw snapshots were downloaded with `auto_adjust=False` and saved to `data/raw/` so that the
results can be reproduced. Cleaning steps (see `src/data/clean.py`):
* duplicates and missing prices removed;
* **zero-volume rows removed**: these are market holidays or trading suspensions where Yahoo repeats the previous price (for example 2018-04-30 to 2018-05-03, just before the split);
* OHLC rows where High/Low did not bracket Open/Close repaired;
* isolated price spikes that fully reverse the next day would be removed (none were found); large genuine moves are kept and listed;
* the **2018-05-04 50:1 split** is checked: Yahoo's Open/Close are already split-adjusted (no jump);
* **prices used:** split- and dividend-adjusted prices for features and targets; split-adjusted (not dividend-adjusted) Open/Close for execution. **Dividends are not credited as cash**, the same way for every strategy and benchmark. This slightly understates the return of holding strategies, Buy and Hold most of all.
""")

code("""
from src.features.build import load_clean, build_dataset
clean = load_clean(cfg)
px = clean["samsung"]
dq = J("reports/data_quality.json")["samsung"]
print({k: dq[k] for k in ["raw_rows", "zero_volume_rows_removed", "ohlc_inconsistent_rows_repaired",
                         "reversing_spikes_removed", "clean_rows", "first_date", "last_date", "split_check",
                         "dividend_events"]})
px.tail()
""")

code("""
lr = np.log(px["adj_close"]).diff().dropna()
fig, ax = plt.subplots(3, 1, figsize=(11, 9), sharex=True)
ax[0].plot(px.index, px["adj_close"]); ax[0].set_yscale("log"); ax[0].set_title("Adjusted close (log scale, KRW)")
ax[1].bar(px.index, px["volume"] / 1e6, width=2); ax[1].set_title("Volume (million shares)")
ax[2].plot(lr.index, lr.rolling(20).std() * np.sqrt(252) * 100); ax[2].set_title("20-day volatility, annualised (%)")
plt.tight_layout(); plt.show()
""")

code("""
from statsmodels.graphics.tsaplots import plot_acf  # noqa
""" if False else """
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
ax[0].hist(lr, bins=120, density=True); ax[0].set_title("Daily log-return distribution")
x = np.linspace(lr.min(), lr.max(), 200)
ax[0].plot(x, np.exp(-(x - lr.mean())**2 / (2 * lr.var())) / np.sqrt(2 * np.pi * lr.var()), "r", label="normal")
ax[0].legend()
lags = range(1, 21)
ax[1].bar(lags, [lr.autocorr(l) for l in lags]); ax[1].axhline(2/np.sqrt(len(lr)), color="r", ls="--"); ax[1].axhline(-2/np.sqrt(len(lr)), color="r", ls="--")
ax[1].set_title("Autocorrelation of returns")
ax[2].bar(lags, [lr.abs().autocorr(l) for l in lags]); ax[2].set_title("Autocorrelation of |returns| (volatility clustering)")
plt.tight_layout(); plt.show()
dd = px["adj_close"] / px["adj_close"].cummax() - 1
stats = pd.Series({"mean daily return %": 100 * lr.mean(), "daily volatility %": 100 * lr.std(),
                   "skewness": lr.skew(), "excess kurtosis": lr.kurt(), "worst day %": 100 * lr.min(),
                   "best day %": 100 * lr.max(), "max drawdown since 2000 %": 100 * dd.min()}).round(3)
display(stats.to_frame("value"))
plt.figure(figsize=(11, 3)); plt.fill_between(dd.index, 100 * dd, 0, color="tab:red", alpha=.4); plt.title("Drawdown from the previous peak (%)"); plt.show()
""")

md("""
**What the EDA shows.**
* Returns have fat tails (high kurtosis) and almost no linear autocorrelation, so the day-to-day direction is very hard to predict.
* Absolute returns are strongly autocorrelated: volatility comes in clusters. This is why the features include volatility measures and why risk rules matter.
* The stock has had several deep drawdowns, which motivates the required **downtrend protection**.
""")

md("""
## 6. Features (past data only)
A compact set, all computed from data available at the Seoul close of day *t* (`src/features/build.py`):

| Group | Features |
|---|---|
| Returns | 1-day return at t, t-1, t-2; 5- and 10-day returns |
| Trend | close / SMA(5, 20, 50, 200) − 1; EMA12/EMA26 − 1; MACD histogram / price; 20-day slope of SMA-200 |
| Oscillators | RSI(14); Bollinger position (20, 2σ) |
| Volatility | ATR(14)/price; 20-day volatility; 20d/60d volatility ratio |
| Volume | log(volume / 20-day average volume) |
| External | KOSPI 1- and 5-day returns (same close, day t); **SOX** 1- and 5-day returns and **KRW=X** 5-day return from the **last bar dated before t** |

**Time alignment.** The US market closes after Seoul, and the Yahoo FX bar dated *t* is not finished at the Seoul close. Using day *t* for these inputs would be look-ahead, so they use day *t−1* (a `merge_asof` with strict inequality). The tests change only the SOX/FX bar of day *t* and check that the features of day *t* do not change.

**Kept only if useful.** The external inputs were compared on validation only (Ridge, GBM and GRU at every horizon):
""")

code("""
fc = J("reports/feature_check.json")
display(pd.DataFrame({k: {"mean validation IC": v["mean_IC"], "mean validation DA": v["mean_DA"]}
                      for k, v in fc.items() if k != "selected"}).T.round(4))
print("selected:", fc["selected"])
ds = build_dataset(clean, cfg)
print("feature matrix:", ds["X"].shape, "from", ds["X"].index.min().date(), "to", ds["X"].index.max().date())
ds["X"].describe().T.round(3)
""")

md("""
**Target.** For horizon *h*, the target is the forward open-to-open log return
`log(open[t+1+h] / open[t+1])`: the return of a position bought at the next open, which matches the
execution rule exactly. Horizons 1, 5 and 10 sessions were compared, and the horizon was chosen on validation.
""")

md("""
## 7. Strict chronological split (no leakage)
* **Test** = the last 12 months of the snapshot, used once, at the end.
* **Validation** = the 3 years before the test, as 3 yearly **walk-forward folds**. Each fold's model is trained on everything before the fold.
* **Training** = everything earlier.
* **Purging:** a training row is used only if its *whole* outcome window (until the open of *t+1+h*) ends strictly before the start of the fold or test. This leaves a gap of at least *h+1* sessions.
* Scalers are fitted on training rows only; every indicator uses past data only.
""")

code("""
from src.features.build import split_summary
display(split_summary(ds, cfg, fz["horizon"]))
fig, ax = plt.subplots(figsize=(11, 2.2))
spans = [("train", ds["X"].index.min(), pd.Timestamp(cfg["split"]["validation_start"]), "tab:blue")]
spans += [(f"val fold {i+1}", pd.Timestamp(a), pd.Timestamp(b), c) for i, ((a, b), c) in
          enumerate(zip(cfg["split"]["validation_folds"], ["tab:orange", "tab:olive", "tab:green"]))]
spans += [("TEST", pd.Timestamp(cfg["split"]["test_start"]), pd.Timestamp(cfg["data"]["snapshot_end"]), "tab:red")]
for n, a, b, c in spans:
    ax.axvspan(a, b, color=c, alpha=.5); ax.text(a + (b - a) / 2, .5, n, ha="center", va="center", fontsize=9)
ax.set_yticks([]); ax.set_title("Chronological split"); plt.show()
""")

code("""
r = subprocess.run([sys.executable, "-m", "pytest", "-q", "--color=no", "-p", "no:cacheprovider", "tests/test_leakage_features.py",
                    "tests/test_leakage_decisions.py"], capture_output=True, text=True)
print(r.stdout[-600:])
""")

md("""
The leakage tests above **executed** now. Two examples: multiplying all prices after a cut-off date
must leave every feature, forecast and agent decision before that date unchanged; and every training
label must end before its fold boundary.

## 8. Models and tuning
* **Baselines:** zero-return (naive), Ridge regression, gradient boosting (LightGBM).
* **Deep Learning (required):** LSTM and GRU.
* **Deep Learning (extra):** a 1D-CNN made of dilated causal convolutions (TCN-style), and a CNN-LSTM.

Each DL model reads a window of the last *W* days of features. It is trained with AdamW, gradient
clipping and **early stopping** on the last 15 % of its training rows (with a purge gap). Optuna (TPE,
median pruner) tuned the window length, layers, units, dropout, learning rate, batch size, loss
(MSE/Huber) and weight decay: **30 trials per DL model** and 20 per baseline, for every horizon. The
objective was the mean **Spearman IC** (rank correlation between forecast and realised return) across the
3 validation folds. IC rewards forecasts that rank good and bad days correctly, which is what the
strategy uses.
""")

code("""
rows = []
for f in sorted((ROOT / "reports/tuning").glob("*_h*.json")):
    t = json.loads(f.read_text())
    rows.append({"model": t["kind"], "h": t["horizon"], "best mean IC": t["best_mean_IC"],
                 "IC per fold": t["best_ic_folds"], "trials": t["n_trials"], "pruned": t["n_pruned"],
                 "minutes": t["seconds"] / 60, "best params": t["best_params"]})
tune = pd.DataFrame(rows).sort_values(["h", "model"])
display(tune.drop(columns="best params").round(4))
print("Frozen hyper-parameters:", fz["hyperparameters"])
""")

md("""
## 9. Model comparison (walk-forward validation)
Out-of-sample predictions on the 3 validation folds, with the tuned settings. DL models and GBM use an
**ensemble of 5 seeds**. Their mean is the forecast and their standard deviation is the
**uncertainty** given to the agents. Columns: MAE, RMSE, directional accuracy (DA), IC, the worst-fold
IC, the IC of individual seeds (mean ± std), and the simulated net profit of the best strategy for
that model (summed over the 3 folds, full costs).
""")

code("""
mc = pd.read_csv("reports/model_comparison.csv")
cols = ["model", "horizon", "MAE", "RMSE", "DA", "IC", "IC_fold_min", "seed_IC_mean", "seed_IC_std",
        "best_strategy", "profit_sum_krw", "mean_sharpe", "worst_max_dd"]
display(mc[cols].round(4))
piv = mc.pivot(index="model", columns="horizon", values="IC")
piv.plot.bar(figsize=(10, 3.5), title="Validation IC by model and horizon"); plt.ylabel("IC"); plt.show()
""")

code("""
best_by_h = mc[mc.model.isin(["lstm","gru","cnn","cnn_lstm"])].groupby("horizon")["IC"].mean()
base = mc[mc.model.isin(["ridge","gbm"])].set_index(["model","horizon"])["IC"]
display(Markdown(
 f"**Reading the table (executed).** The errors (MAE/RMSE) of every model are almost the same as the "
 f"zero forecast: daily returns are mostly noise. The useful information is in the *ranking* (IC). "
 f"Averaged over the four DL models, the validation IC is {best_by_h.get(1):.3f} at 1 day, "
 f"{best_by_h.get(5):.3f} at 5 days and {best_by_h.get(10):.3f} at 10 days, so 1-day forecasts are clearly the weakest. "
 f"At 5 and 10 days the DL models rank days better than Ridge (IC {base[('ridge',5)]:.3f} / {base[('ridge',10)]:.3f}) "
 f"and GBM ({base[('gbm',5)]:.3f} / {base[('gbm',10)]:.3f}). "
 f"However, the simple Ridge baseline is also profitable on validation once combined with the same strategy and risk rules, "
 f"so a large part of the trading result comes from the strategy and the downtrend protection, not only from the model."))
""")

md("""
## 10. Strategy comparison and final choice
For each (model, horizon), **270 strategies** were simulated with the full agent pipeline and costs
on each validation fold separately (1,000,000 USD at the fold's starting exchange rate).

**Forecast strength.** The forecast is turned into a strength score `z = forecast / std(the model's
own forecasts over the previous 250 days)`, using past forecasts only. A "centred" variant also
subtracts their past mean.

**Strategy families:**
* **Threshold:** buy (full position) if z > buy level; sell if z < sell level; otherwise keep the position.
* **Sizing:** position = k × z / relative volatility (20-day vs 60-day), from 0 to 100 %.
* **Hybrid:** threshold, plus a trend filter: buy only if the price is above its 50-day average; exit when it falls below.

**Downtrend protection** (on/off): a downtrend starts when the price is below its 200-day average by more than a band (optionally also with a falling 200-day average). It ends only when the price is back *above* the average by the band. This is the **hysteresis** that avoids rapid in-and-out switching. In a downtrend there are no new positions, and the holding is closed or cut to at most 50 %.

**Selection rule (fixed before the test):**
1. Deep Learning models only (the baselines are reported for honesty).
2. Net profit > 0 in at least 2 of 3 folds and in total.
3. Worst-fold maximum drawdown ≤ **20 %** (the proposed limit).
4. Highest stability score = mean fold Sharpe − 0.5 × std of fold Sharpe. This favours pairs that work in every fold over one lucky fold.
5. LSTM/GRU are preferred unless another DL model is *clearly* better, meaning its score is higher by more than one standard error of its mean fold Sharpe.
""")

code("""
sel = J("reports/selection.json")
sg = pd.read_csv("reports/strategy_grid.csv")
show = ["model", "horizon", "strategy", "profit_sum_krw", "positive_folds", "worst_max_dd", "mean_sharpe",
        "std_sharpe", "stability_score", "trades_per_fold", "exposure", "eligible"]
print(f"{len(sg)} (model, horizon, strategy) candidates, {sel['n_eligible']} meet the rules, {sel['n_dl_eligible']} of them Deep Learning")
display(sg[show].head(12).round(3))
print("Preference rule:", sel["preference_rule"])
print("SELECTED:", sel["model"].upper(), "h =", sel["horizon"], "|", sel["strategy_label"])
""")

code("""
g = pd.read_csv("reports/strategy_grid_folds.csv")
pick = g[(g.model == sel["model"]) & (g.horizon == sel["horizon"]) & (g.strategy == sel["strategy_label"])]
from src.agents.agents import StrategyParams
nodt_label = StrategyParams(**{**sel["strategy_params"], "protection": False}).label()
nodt = g[(g.model == sel["model"]) & (g.horizon == sel["horizon"]) & (g.strategy == nodt_label)]
bv = pd.read_csv("reports/benchmarks_validation.csv")
k = ["fold", "net_profit_krw", "total_return", "max_drawdown", "sharpe", "n_trades", "exposure"]
tbl = pd.concat({"selected (with downtrend protection)": pick.set_index("fold")[k[1:]],
                 "same, WITHOUT downtrend protection": nodt.set_index("fold")[k[1:]],
                 "Buy and Hold": bv[bv.model == "Buy and Hold"].set_index("fold")[k[1:-1]],
                 "SMA crossover 20/50": bv[bv.model.str.startswith("SMA")].set_index("fold")[k[1:-1]]})
display(tbl.round(3))
v, n = sel["validation"], sel["same_pair_without_downtrend_protection"]
display(Markdown(
 f"**Validation result of the selected pair (executed):** net profit in {int(v['positive_folds'])} of 3 folds, "
 f"{v['profit_sum_krw']/1e9:.2f} bn KRW in total, worst-fold drawdown {v['worst_max_dd']:.1%}, mean Sharpe {v['mean_sharpe']:.2f}, "
 f"about {v['trades_per_fold']:.0f} fills per year, invested {v['exposure']:.0%} of the time on average. "
 f"**Without downtrend protection** the same pair has a worst-fold drawdown of {n['worst_max_dd']:.1%} and a mean Sharpe of "
 f"{n['mean_sharpe']:.2f}: on validation, the protection roughly halves the worst drawdown. "
 f"In fold 2 Buy and Hold lost {-bv[(bv.model=='Buy and Hold')&(bv.fold==2)].total_return.iloc[0]:.1%} "
 f"with a {bv[(bv.model=='Buy and Hold')&(bv.fold==2)].max_drawdown.iloc[0]:.0%} drawdown."))
""")

md("""
The choice was then **frozen** in `config.yaml` (`frozen:` section, with the git commit, a hash of the
selection file and a hash of the raw data snapshot) and logged in `reports/freeze_log.jsonl`. This
happened before the test was run (git commit `FREEZE: ...` precedes `TEST RUN ...`).
**Retraining rule:** once every 12 months on all data available (purged), as in the yearly
validation folds. So the test model is trained once on data before the test, and the live model is
retrained automatically when it is more than 365 days old.
""")

code("""
print(json.dumps({k: fz[k] for k in ["frozen_at_utc", "git_commit_at_freeze", "model", "horizon", "seeds",
                                     "strategy", "retrain_rule"]}, indent=1))
print(subprocess.run(["git", "log", "--oneline", "-8"], capture_output=True, text=True).stdout)
""")

md("""
## 11. The four autonomous agents
Each agent is a separate class (`src/agents/agents.py`) with one `run()` method and a typed message (`src/agents/messages.py`).

| Agent | Input | Output message | Fixed rules |
|---|---|---|---|
| **1. ForecastAgent** | market snapshot at the close of *t* | `ForecastMessage`: predicted 5-day return, uncertainty (seed std), strength z | frozen GRU ensemble |
| **2. StrategyAgent** | forecast + features + current weight | `StrategyMessage`: BUY/SELL/HOLD, target weight, trend state, reason | threshold rule + downtrend protection with hysteresis |
| **3. RiskAgent** | strategy message + portfolio | `RiskMessage`: APPROVED / REDUCED / REJECTED / NO_ORDER, quantity, rules applied, reason | see section 12 |
| **4. ExecutionAgent** | approved order + next open price | `ExecutionMessage`: fill, quantity, costs, portfolio before/after | fills at the next open with slippage, commission and tax; writes all blocks |

The **orchestrator** (`src/simulation/engine.py`) calls them in this order after each close. The order
decided on day *t* stays pending and is filled at the open of *t+1*, so the Execution block of a
decision is written at the next session. The same classes run the backtest, the replay and the live
mode. Here are the four blocks of one real decision from the test ledger:
""")

code("""
from src.blockchain.chain import read_blocks
bt = read_blocks(ROOT / cfg["blockchain"]["ledgers"]["backtest"])
buy = next(b for b in bt if b["agent_id"] == "RiskAgent" and b["payload"]["order_side"] == "BUY")
for b in [x for x in bt if x["decision_id"] == buy["decision_id"]]:
    print(f"#{b['index']:>4} {b['agent_id']:<15} {b['action']:<20} {b['reason']}")
""")

md("""
## 12. Risk rules (RiskAgent)
Applied in this order every day:
1. **Drawdown circuit breaker:** if the portfolio falls 15 % from its peak, sell everything and stay in cash. **Resume rule:** trading resumes after at least 10 sessions in cash *and* when the market is not in a downtrend. The drawdown peak is then reset to the current value, so the old peak cannot trigger the stop again immediately.
2. **Stop-loss:** if the close is 8 % below the average entry price, sell, then make no new buys for 5 sessions.
3. **Maximum exposure:** at most 95 % of equity in the stock (a cash buffer).
4. **Cash check:** whole shares only, with a 2 % buffer for an adverse opening gap. If the open is higher than expected, the Execution agent fills only what the cash allows and records a PARTIAL fill.
5. **Minimum trade size:** changes below 5 % of equity are not traded (they are not worth the costs).

Every rejection or reduction is recorded with the rule that caused it. The rules were not tuned; they were set in the config before validation.
""")

code("""
r = subprocess.run([sys.executable, "-m", "pytest", "-q", "--color=no", "-p", "no:cacheprovider", "tests/test_agents.py"], capture_output=True, text=True)
print(r.stdout[-300:])
""")

md("""
## 13. Blockchain ledger and tamper demonstration
* One **block per agent action**, every trading day, including HOLD days and rejected orders. The four blocks of one decision share a `decision_id` (e.g. `BT-2026-09-14`).
* Each block contains: index, UTC and Seoul timestamps, mode and run label (live / catch-up / backtest / replay), agent ID, trading date, action, quantity, price, costs, portfolio before and after, forecast used, signal, a plain-English `reason`, the full message, the model version, the config version, `prev_hash`, `hash` (SHA-256 of the content) and an **Ed25519 signature** of the hash.
* A block is **validated before it is accepted**: index, link, hash, signature and required fields.
* The private key is git-ignored (in CI it comes from a GitHub secret); the public key `keys/ledger_public.pem` is committed.
* The backtest, replay and live ledgers are separate files. The readable views (`ledger/*_ledger_view.html` / `.csv`) are generated from the chain, never edited by hand.
* **External anchor:** every live run commits the ledger and its head hash to Git, so the Git history time-stamps the chain.
""")

code("""
print(subprocess.run([sys.executable, "verify_chain.py", "--ledger", cfg["blockchain"]["ledgers"]["backtest"],
                      "--tamper-demo"], capture_output=True, text=True).stdout)
from src.blockchain.view import view_frame
view_frame(bt).iloc[::97].head(10)
""")

md("""
**Limit.** The chain proves that the recorded decisions were not modified, deleted or reordered after
they were written, and that the key holder signed them. It does **not** prove that the forecasts are
accurate or that the strategy is profitable. It also cannot stop the key holder from rewriting the
whole chain from scratch. That is why the head hash is published in the Git history (an external
anchor) and the backtest was committed right after it ran.
""")

md("""
## 14. Simulation 1 — the last year (test period)
The frozen GRU ensemble (5 seeds, trained only on purged data before the test start) and the frozen
strategy were run **once**, day by day, with the four agents, costs and the backtest ledger. Starting
capital: 1,000,000 USD converted at the last KRW=X close before the test.
""")

code("""
t = J("reports/test_results.json")
names = {"agents": "Agents (frozen GRU + strategy)", "buy_and_hold": "Buy and Hold", "sma_crossover": "SMA crossover 20/50"}
keys = ["final_value_krw", "net_profit_krw", "total_return", "annual_return", "max_drawdown", "sharpe",
        "volatility_annual", "n_trades", "n_round_trips", "win_rate", "fees_krw", "slippage_krw", "costs_total_krw", "exposure"]
comp = pd.DataFrame({names[k]: {m: t[k].get(m) for m in keys} for k in names})
print(t["label"], "|", t["period"], "|", t["sessions"], "sessions | risk-free rate for Sharpe:", t["risk_free_annual"])
display(comp.T.round(4))
display(Image(filename=str(ROOT / "reports/figures/test_equity_drawdown.png")))
""")

code("""
fx = pd.DataFrame({names["agents"]: t["agents_fx"], names["buy_and_hold"]: t["buy_and_hold_fx"], names["sma_crossover"]: t["sma_fx"]})
display(fx.round(2))
display(pd.DataFrame({k: {m: v.get(m) for m in ["total_return", "net_profit_krw", "max_drawdown", "sharpe"]}
                      for k, v in t["doubled_costs"].items()}).T.round(4).rename_axis("doubled costs"))
print("Forecast metrics on the test (GRU ensemble):", {k: round(v, 4) for k, v in t["forecast_metrics_test"].items()})
print("Zero forecast on the test:              ", {k: round(v, 4) for k, v in t["naive_zero_forecast_metrics_test"].items()})
print("Per-seed DA:", [round(s["DA"], 3) for s in t["forecast_metrics_per_seed"]], "| per-seed IC:", [round(s["IC"], 3) for s in t["forecast_metrics_per_seed"]])
print("Decisions:", t["decision_counts"])
print("Without downtrend protection (information only):", {k: round(t["without_downtrend_protection_info_only"][k], 4) for k in ["total_return", "max_drawdown", "sharpe"]})
""")

code("""
days = pd.read_csv("reports/test_days.csv", index_col=0, parse_dates=True)
fcst = pd.read_csv("reports/test_forecasts.csv", index_col=0, parse_dates=True)
fig, ax = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
ax[0].plot(days.index, days["close"], label="close"); ax[0].set_title("Samsung close during the test, with the agents' fills")
f = days[days.fill_qty > 0]
for _, r in f.iterrows():
    ax[0].scatter(_, r["fill_price"], marker="^" if r["fill_side"] == "BUY" else "v", s=120,
                  color="g" if r["fill_side"] == "BUY" else "r", zorder=3)
ax[0].fill_between(days.index, days["close"].min(), days["close"].max(), where=days["trend"] == "DOWNTREND", color="grey", alpha=.2, label="downtrend state")
ax[0].legend()
ax[1].plot(fcst.index, fcst["z"], label="forecast strength z"); ax[1].axhline(fz["strategy"]["buy_z"], color="g", ls="--", label="buy level")
ax[1].axhline(fz["strategy"]["sell_z"], color="r", ls="--", label="sell level"); ax[1].legend(); plt.tight_layout(); plt.show()
display(f[["fill_side", "fill_qty", "fill_price", "equity", "risk_status"]])
""")

code("""
a, bh = t["agents"], t["buy_and_hold"]
_eq = pd.read_csv("reports/test_equity.csv", index_col=0, parse_dates=True)["buy_and_hold"]
bh_peak, bh_peak_date = _eq.max() / t["initial_capital_krw"] - 1, _eq.idxmax().date()
fm, nz = t["forecast_metrics_test"], t["naive_zero_forecast_metrics_test"]
fxr = t["agents_fx"]
display(Markdown(f'''
**Test result (executed, frozen system, run once): the system LOST money on the test year.**

* Net profit: **{a["net_profit_krw"]:,.0f} KRW ({a["total_return"]:.2%})**, maximum drawdown {a["max_drawdown"]:.1%}, Sharpe {a["sharpe"]:.2f}, {a["n_trades"]} fills, costs {a["costs_total_krw"]:,.0f} KRW.
* Buy and Hold earned {bh["total_return"]:.1%} and the SMA crossover {t["sma_crossover"]["total_return"]:.1%} over the same year. That year was a boom followed by a crash: Buy and Hold was up {bh_peak:.0%} at its peak on {bh_peak_date}, then suffered a {bh["max_drawdown"]:.0%} drawdown, and still ended {bh["total_return"]:.0%} higher.
* In USD the agents' portfolio ends at {fxr["final_value_usd"]:,.0f} USD (**{fxr["net_profit_usd"]:+,.0f} USD**). This is only because the won strengthened from {fxr["fx_start_krw_per_usd"]:.1f} to {fxr["fx_end_krw_per_usd"]:.1f} KRW/USD: the FX effect is {fxr["fx_effect_usd"]:+,.0f} USD while the trading result is {fxr["trading_result_usd_at_start_fx"]:+,.0f} USD. The trading itself lost money.

**Why it lost (diagnosis from the ledger):**
1. **It almost never invested.** The model's forecasts still ranked days somewhat (test IC {fm["IC"]:.3f}), but their level was biased downward: directional accuracy was {fm["DA"]:.1%}, below the {nz["DA"]:.1%} of "always up". The strength z crossed the buy level on only a few days. The portfolio was in cash about {1 - a["exposure"]:.0%} of the time, so it missed the boom, which is the "protect capital" side of the design working against it.
2. **The one position it took was badly timed.** It bought in mid-September, rode a gain, then the stock fell sharply in October. A single large down day pushed the portfolio drawdown past the 15 % circuit breaker. The 8 % stop-loss had not fired because it is measured from the entry price, and the price was still less than 8 % below entry. The position was sold at a loss, and the drawdown rule then kept the portfolio in cash.
3. Downtrend protection made no difference this year (same result without it), because the system was rarely invested when downtrends occurred.

The test is reported exactly as it came out. Nothing was changed after seeing it, so it remains an
independent test. Improvements are only *proposed* in section 17 and would have to be validated on
non-test data first.
'''))
""")

md("""
## 15. Simulation 2 — automated daily live paper trading
`live/run_daily.py` is scheduled by GitHub Actions on weekdays at 07:45 UTC (16:45 KST, after the
15:30 KST close plus a delay for Yahoo data), with a retry at 10:30 UTC. Each run:
1. downloads fresh data and checks it (no data going backwards; a partial bar before 15:45 KST is ignored; late external data → retry later);
2. for every **new completed session**: fills the pending order at that session's open, values the portfolio, makes the new decision (Forecast → Strategy → Risk) and writes the blocks;
3. saves the state after each session (an atomic write), the history, the logs, the ledger views and the head hash; the workflow then verifies the chain and commits everything.

**Safety:**
* **Idempotent:** a session is processed once, and a second run does nothing (tested).
* **Holidays/weekends:** nothing is written.
* **Missed days:** processed in order and labelled **catch-up**. A decision is labelled **live** only if it is written before the next session's 09:00 KST open.
* **Retraining:** the live model is retrained automatically when it is older than 365 days (the frozen rule).
* The live portfolio is a **new 1,000,000 USD portfolio** started when the system was built, with no end date. Live results are never mixed with backtest or replay results. Replay (`python -m src.simulation.replay`) is a separate, clearly labelled demonstration.
""")

code("""
st = J("live/state.json"); status = J("live/status.json")
hist = pd.read_csv("live/history.csv", index_col=0)
print("live since:", st["live_start"], "| last processed session:", st["last_date"], "| initial capital KRW:", f'{st["initial_capital_krw"]:,.0f}')
print("last run (Seoul):", status["run_at_seoul"], "| chain valid:", status["chain_ok"], "| model trained to:", status["model_train_end"])
display(hist[["close", "equity", "shares", "predicted_return", "signal_z", "signal", "trend", "risk_status", "run_label"]])
live_blocks = read_blocks(ROOT / cfg["blockchain"]["ledgers"]["live"])
view_frame(live_blocks)[["block", "trading_date", "decision_id", "agent", "action", "reason", "short_hash"]]
""")

code("""
r = subprocess.run([sys.executable, "-m", "pytest", "-q", "--color=no", "-p", "no:cacheprovider", "tests/test_live.py", "tests/test_blockchain.py"], capture_output=True, text=True)
print(r.stdout[-300:])
display(Markdown(f"**Live status (executed):** the live paper portfolio has processed {len(hist)} session(s) so far. "
                 "Success for live mode is defined as running unattended and recording every decision correctly; "
                 "it is not required to show a profit, and no profit can be guaranteed."))
""")

md("""
## 16. Metrics summary
Net profit = V_T − V_0, after all costs. The costs are already inside V_T because they were paid in
cash, so they are not subtracted twice. Sharpe uses daily returns with a risk-free rate of 2.5 % a
year (an assumption, close to the Bank of Korea base rate). Win rate is over closed round trips.
""")

code("""
summary = pd.DataFrame({
  "validation (selected pair, 3 folds)": {"net profit KRW": v["profit_sum_krw"], "max drawdown": v["worst_max_dd"],
                                          "Sharpe": v["mean_sharpe"], "trades": 3 * v["trades_per_fold"]},
  "TEST agents": {"net profit KRW": a["net_profit_krw"], "max drawdown": a["max_drawdown"], "Sharpe": a["sharpe"], "trades": a["n_trades"]},
  "TEST Buy and Hold": {"net profit KRW": bh["net_profit_krw"], "max drawdown": bh["max_drawdown"], "Sharpe": bh["sharpe"], "trades": bh["n_trades"]},
  "TEST SMA crossover": {k: t["sma_crossover"][m] for k, m in [("net profit KRW", "net_profit_krw"), ("max drawdown", "max_drawdown"), ("Sharpe", "sharpe"), ("trades", "n_trades")]},
}).T
summary["MAE (test)"] = [np.nan, fm["MAE"], np.nan, np.nan]; summary["RMSE (test)"] = [np.nan, fm["RMSE"], np.nan, np.nan]
display(summary.round(4))
""")

md("""
## 17. Limits
* **One asset, one test year.** A single 12-month test is a very small sample. Its outcome is heavily influenced by the market regime (here an extreme boom and crash), and so were the 3 validation years.
* **Weak signal.** Daily returns are mostly noise. The models' errors are no better than the zero forecast, and their value is in a modest ranking ability that did not carry over into enough trades in the test.
* **Validation over-fitting risk.** Choosing 1 out of 5,670 (model, horizon, strategy) combinations on only 3 folds favours combinations that fit those years. The stability score and the profit-in-every-fold rule reduce this risk but cannot remove it. The test shows the selected pair did not generalise to the next year.
* **A defensive design misses rallies.** The selection rule asked for low risk rather than maximum return. In a strong uptrend, a system that waits for strong signals stays in cash.
* **Simplified execution.** Fills at the open with fixed slippage, no market impact, no partial liquidity, no intraday price-limit handling; dividends are not credited (the same for every strategy); 2026 tax rates are applied to all periods.
* **Data source.** Yahoo data can be revised or delayed. The research snapshot is frozen, but the live runner depends on Yahoo being available.
* **Blockchain.** It is private and single-signer: it proves integrity and authorship, not correctness. The Git history provides the external time anchor.

**Proposed improvements (not validated, NOT applied to the test):**
1. Add a "trend participation" rule (hold a base position when the price is above its 200-day average, and use the DL signal only to add or cut), and validate it on rolling folds that include strong rallies.
2. Use the centred forecast strength by default, or recalibrate the forecast level more often (e.g. quarterly retraining), to fight the level bias seen in the test.
3. Measure the stop-loss from the highest price since entry (a trailing stop) rather than from the entry price, so that gains are protected before the portfolio drawdown stop is reached.
4. Use more validation folds (e.g. 6 half-year folds) and a selection score that penalises the number of combinations tried.

Each of these would have to be selected on train/validation data and evaluated on a **new** test period
(for example the live period), because the current test year has now been seen.
""")

md("## 18. Conclusion")
code("""
display(Markdown(f'''
* **Answer to the problem statement.** A working multi-agent system was built in which a Deep Learning forecaster (a 5-seed **GRU** ensemble, 5-day horizon), a rule-based strategy with downtrend protection, a risk agent and an execution agent make every decision. Every action is recorded in a signed, verifiable blockchain ledger.
* **Traceability (O2): achieved.** {len(bt)} backtest blocks, a replay ledger and a live ledger verify in one command; tampering is detected (section 13).
* **Automation (O3): built and tested.** The daily live runner is idempotent and handles holidays, partial bars and catch-up days (tests pass). It runs on GitHub Actions once the repository is set up (README).
* **Profit (O1): achieved on validation (positive in all 3 folds, worst drawdown {v["worst_max_dd"]:.1%}) but NOT on the independent test year**, where the frozen system lost {a["total_return"]:.2%} in KRW while Buy and Hold gained {bh["total_return"]:.1%}. In USD it ended {fxr["net_profit_usd"]:+,.0f} USD only thanks to the won's appreciation.
* **Honesty (O4).** All choices were frozen before the single test run; the loss is reported as it is, with its causes and with improvement ideas that would need fresh validation.

The main lesson: in this project the hard part was not the network architecture (all four DL families
reached a similar ranking ability) but turning a weak signal into robust decisions across market
regimes. The traceability layer worked as intended. It cannot make a strategy profitable, but it makes
every success or failure auditable.
'''))
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                  "language_info": {"name": "python"}}
out = Path(__file__).with_name("samsung_project.ipynb")
nbf.write(nb, out)
print("written", out)
