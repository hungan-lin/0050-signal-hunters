# v2: Official TWSE data, a true hold-out test, and best-of-many correction

This folder is a **follow-up study** that extends the competition version in the repository root. The root version is the one that won 2nd place and is left unchanged. v2 addresses the weaknesses we found when reviewing our own work.

## What changed and why

| Weakness in v1 | Fix in v2 |
|---|---|
| The free data source (Yahoo) missed 17 real trading days and had 3 wrong closing prices | All data rebuilt from official **TWSE STOCK_DAY** records (2010-01 to 2026-09). All 27 ex-dividend events were checked against official prices. |
| No truly untouched test data | A **hold-out period** (414 days, 2025-01-02 to 2026-09-23) was downloaded only *after* the design was frozen, then run once under two protocols. |
| Picking the best of 12 configurations inflates results | **Hansen's SPA test** for data snooping |
| Parameters were estimated only once | **Monthly expanding-window re-estimation** |
| Bootstrap block length was fixed | **Block-length sensitivity** test, plus Politis–White automatic selection |
| Results assumed execution at the next day's close only | Added an **execution at the next day's open** scenario, which is how most retail investors actually trade |

## Results

| | Evaluation period (733 days, 2021-12 to 2024-12) | Hold-out (414 days, 2025-01 to 2026-09) |
|---|---|---|
| Best direction accuracy | 54.0% (ARIMAX, all features) | ~51–52%, no configuration significant |
| Hansen SPA p-value (12 models) | 0.59 | 0.84 |
| Buy & hold, net | +52.7% | +137.7% |
| Timing strategies | All lose to buy & hold | All lose to buy & hold, by a wide margin |

**Conclusion.** The small edge in the evaluation period does not survive data-snooping correction, and it disappears on genuinely unseen data. The v1 conclusion holds, and on stronger evidence: popular technical indicators give no exploitable edge on 0050.

![Hold-out equity curves](figures/fig5_12_holdout_equity.png)

## Why this matters

This is the part of the project I'm proudest of: **auditing my own award-winning result and stress-testing it**, instead of stopping at the first answer that looked good.

## Layout

```
src/       pipeline (official TWSE fetch, data build, models, hold-out, SPA, extra analyses, 14 unit tests)
results/   main metrics, hold-out metrics, SPA summary, TWSE full-check summary
figures/   includes hold-out accuracy and equity curves
```

Run with `bash src/run_pipeline.sh` (Python 3.10; see `src/requirements.txt`). All 14 unit tests pass.
