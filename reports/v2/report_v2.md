# Version 2 — simpler rules, same Deep Learning model

## 1. Why a v2
The frozen v1 system lost **5.83 %** (KRW) on the test year while Buy and Hold gained 72.4 %.
The v1 report (section 7) gives the causes: the GRU forecast level was biased downward, so v1 stayed
**in cash 93 % of the time**, and its only position was closed by the 15 % portfolio drawdown stop.
The v1 report had already proposed the fixes (section 9): a trend-participation position above the
200-day average, a centred forecast strength, and a trailing stop. v2 puts these fixes into practice.

## 2. What changed (and what did not)
Unchanged: data, features, the frozen GRU ensemble (5 seeds, h = 5), ForecastAgent, ExecutionAgent,
costs, next-open execution, and the signed blockchain.
New (`src/v2/system.py`):

| Agent | v2 rule |
|---|---|
| StrategyAgent | Price above its 200-day average → invested; GRU strength z < −1.5 → only 50 %. Price below the average → cash; z > +1.5 → 50 %. z is centred (today's forecast compared with its last 250 forecasts). |
| RiskAgent | Trailing stop 15 % below the highest close since entry, then 5 sessions without new buys; max 95 % of equity in the stock; whole shares; cash check. |

## 3. Selection on the validation years only
24 rule sets: trend window {50, 200} × trailing stop {none, 10 %, 15 %} × GRU strength cut {0.5, 1.0, 1.5},
plus 6 trend-only sets kept for comparison. The rule is the same as v1's: the set must use the GRU, be
profitable in at least 2 of the 3 years and in total, have a worst drawdown ≤ 20 %, and the highest
stability score (mean Sharpe − 0.5 × std) wins. 5 of the 24 sets passed. Full table: `validation_summary.csv`.

| Validation | Year 1 | Year 2 | Year 3 | Worst DD | Mean Sharpe |
|---|---|---|---|---|---|
| **v2 chosen: SMA200 + GRU z1.5 + trail 15 %** | +15.7 % | +7.6 % | +71.8 % | 17.9 % | 1.13 |
| same rules without the GRU | +15.2 % | +0.4 % | +66.5 % | 17.8 % | 0.98 |
| Buy and Hold | +17.8 % | −21.2 % | +84.7 % | 43.2 % | 0.69 |
| SMA crossover 20/50 | −5.7 % | −6.3 % | +57.8 % | 21.3 % | 0.30 |

**Tie-break (disclosed):** the 15 % trailing stop never fired in validation, so the version with the
stop and the version without it had identical scores. We kept the stop by a manual decision because the
v1 report had proposed it as a risk control. We made this decision knowing that the test year ended with a crash.

The rules were frozen at 2026-11-29T17:00:57 UTC (`frozen_v2.json`, with the SHA-256 of `selection.json`)
before the test year was run.

## 4. Test year (run once)
| 2025-11-28 → 2026-11-27 | Return (KRW) | Net profit | Max DD | Sharpe | Fills |
|---|---|---|---|---|---|
| **v2** | **+52.4 %** | +771 M KRW | 49.7 % | 1.00 | 35 |
| v1 frozen | −5.8 % | −86 M KRW | 17.9 % | −0.61 | 2 |
| Buy and Hold | +72.4 % | +1,065 M KRW | 52.9 % | 1.07 | 1 |
| SMA crossover 20/50 | +94.6 % | +1,392 M KRW | 47.0 % | 1.35 | 4 |

* In USD: 1,000,000 → 1,668,421 USD. The trading result is +524,269 USD and the FX effect is +144,153 USD.
* With costs doubled, v2 still makes +46.8 %.
* The same rules without the GRU make +45.8 %, so the GRU signal added about 6.7 points.
* All 975 blocks of `ledger/v2_backtest_ledger.jsonl` verify (hash, link, Ed25519 signature).

## 5. Honest limits
* **Not a fully independent test.** v2 was designed after the v1 test result was known. The live
  paper-trading period, which uses v2 from 2026-11-27, is the clean out-of-sample check.
* v2 is profitable but still **below Buy and Hold and the SMA crossover** in this boom-and-crash year.
* **The drawdown reached 49.7 %.** The trailing stop fired 6 times (twice in March, once in June, twice in July and once in
  October 2026; see the RiskAgent blocks with rule `TRAILING_STOP`), but the strategy bought again after each 5-session wait while the price was still above its 200-day
  average, and then lost again. A fix, for example "re-enter only at a new high" or a longer wait, would have to be chosen on
  validation data and tested on new data, not on this year.
* One asset, one test year, and a weak forecast signal. The conclusions are limited.
