# 0050 Signal Hunters

**Do technical indicators predict tomorrow's direction of Taiwan's largest ETF? After costs, no.**

Undergraduate capstone, Department of Electronic Engineering, Chung Yuan Christian University
🏆 **2nd place**, CYCU Electronic Engineering capstone competition (2026, Fall)
📌 Entry, 2026 College of Electrical Engineering & Computer Science capstone competition (原力覺醒)

Team: **Hung-An Lin**, Kuang-Yi Hsu · Advisor: Prof. 鄭立德

👉 **[Interactive demo](https://hungan-lin.github.io/0050-signal-hunters/)**: an 8-page interactive walkthrough with a live backtest (change fees, slippage and execution timing, and the returns recompute).

---

## TL;DR for non-quants

| Question | Answer |
|---|---|
| Can SMA / EMA / RSI / MACD / Bollinger signals predict 0050's next-day direction? | Not reliably. Accuracy ranged from 49.0% to 53.1%, and every 95% CI included 50%. |
| Does adding indicators help the models? | Not significantly. The effect ranged from −1.6 to +4.1 pp and was not consistent across model families (Holm-adjusted p ≥ 0.999). |
| Can you make money trading on the signals? | No. After fees, tax and slippage, **buy-and-hold returned +49.2%**, and all 7 timing strategies lost money (−6.4% to −65.2%). |
| So what? | For retail investors, frequent trading on popular indicators destroys value. Low-cost, long-term index holding wins. The results are consistent with weak-form market efficiency. |

![Equity curves](figures/fig5_6_equity.png)

## Why this project

Indicator-based trading rules are widely promoted to Taiwanese retail investors, but they are rarely tested out of sample with proper statistics. We wanted a clear answer that holds up under scrutiny, including when the answer is "it doesn't work".

## What I did

**1. Data you can trust.** We pulled 0050 daily data from 2010 to 2024 and cross-checked it against the TWSE trading calendar and official closing prices. That check surfaced three silent errors in the free data source:
- a fake 75% price crash in 2014, caused by mixed pre- and post-split prices (0050 did not actually split until June 2025);
- inconsistent volume units (shares vs. lots);
- 7 typhoon closures recorded as trading days.

After the fixes, prices were re-adjusted for 23 dividend events. The final sample has **3,644 valid observations**.

![Data anomaly](figures/fig_data_anomaly.png)

**2. A fair experiment.**
- **Four-group feature ablation**, applied identically to every model:
  - G0: price only
  - G1: returns and volatility
  - G2: six technical indicators
  - G3: all 19 features

  G2 vs. G0 isolates the value of the indicators.
- **Three model families:** ARIMA/ARIMAX (order chosen by AIC), L2 logistic regression, and LSTM (5-seed majority vote). Baselines are always-up, momentum and random walk.
- **Walk-forward evaluation** on the same 729 out-of-sample days (2021-12-28 to 2024-12-30). Each forecast uses only data available up to that day, and scalers are fit on the training set only.
- Standard indicator settings with no parameter tuning, to avoid data snooping.

**3. Statistics that don't fool you.** We used:
- block bootstrap (2,000 resamples) for confidence intervals;
- Diebold–Mariano (Newey–West), McNemar and Clark–West tests;
- Holm correction for multiple comparisons;
- TOST equivalence tests (±2 pp).

As a sanity check, feeding the true labels in as predictions gives exactly 100% accuracy, which confirms there is no date misalignment.

**4. Real-world backtest.** The rule is to hold when the model predicts up and stay in cash otherwise. The backtest includes the 0.1425% commission, 0.1% ETF transaction tax and slippage, and executes at the next day's close (the realistic case). We also benchmarked each model against 1,000 random strategies with the same holding days and number of trades.

## Key results

![Directional accuracy](figures/fig5_2_da_bar.png)

| Model (out-of-sample, 729 days) | Accuracy | Net return after costs |
|---|---|---|
| Buy & Hold | – | **+49.2%** |
| ARIMAX + indicators (best) | 53.1% (CI 49.8–56.4%) | −43.6% |
| LSTM, all features | 52.3% | −6.4% |
| Always predict "up" | 51.7% | – |

Six of the timing strategies were profitable *before* costs. However, they traded 130–352 times in three years, and transaction costs turned every one of them into a loss.

## What this project shows about how I work

- **Framing a business question:** "Is this retail strategy worth anything?" became a falsifiable experiment.
- **Data due diligence:** I caught errors that would have silently invalidated every downstream number.
- **Honest communication of a negative result:** "Not significant" is not the same as "proven useless". With 729 samples, the CI half-width (~3.6 pp) exceeds the ±2 pp equivalence bound, and the conclusions are scoped accordingly.
- **Translating analysis into a decision:** the outcome is a concrete recommendation for retail investors, not just a table of p-values.
- **Communicating to non-specialists:** I presented to a judging panel and built an interactive demo for non-technical audiences.

## v2 follow-up: does the result survive tougher tests?

The [`v2-official-data/`](v2-official-data/) folder rebuilds everything on official TWSE data. It adds a hold-out period that stayed untouched until the design was frozen (2025-01 to 2026-09) and Hansen's SPA test for best-of-many selection. **The conclusion holds:** no configuration is significant on the hold-out, and buy-and-hold returned +137.7% while every timing strategy fell far behind.

## Repository layout

```
src/        research pipeline (data build, features, ARIMA/ARIMAX, LSTM, evaluation, backtest, unit tests)
results/    main metrics, statistical tests, backtest tables
figures/    all figures used in the report
docs/       interactive demo (GitHub Pages)
v2-official-data/  follow-up study: official TWSE data, hold-out test, SPA
```

## Reproduce

```bash
pip install -r src/requirements.txt
cd src
python download_data.py      # 0050.TW daily data via yfinance
python data_build.py         # TWSE calendar/price checks and dividend adjustment
python run_all.py prep && python run_all.py wf && python run_all.py lstm \
  && python run_all.py assemble && python run_all.py backtest
python tests_unit.py         # 15 unit tests (alignment, no look-ahead, etc.)
```

Python 3.10 · numpy · pandas · statsmodels · scikit-learn · TensorFlow

## Limitations & next steps

- The study covers a single ETF and a single evaluation window, and 729 days cannot detect 1–2 pp edges.
- Features are price and volume only, with no macro variables.
- Next steps: extend to 0056 and 006208, add rates and FX, and apply Hansen's SPA test for best-of-many selection bias.

---

### 中文摘要

本專題檢驗六類常見技術指標（SMA、EMA、RSI、MACD、布林通道、成交量變化率）能否提升元大台灣 50（0050）的隔日漲跌預測。研究以 2010–2024 年經證交所資料核對修正的 3,644 筆日資料，對 ARIMA/ARIMAX、邏輯斯迴歸與 LSTM 做四組特徵消融，並在同一段 729 日樣本外期間逐日預測。

結果如下：
- 預測準確率介於 49.0%–53.1%，Holm 校正後無顯著差異。
- 扣除手續費、證交稅與滑價後，買進持有報酬 +49.2%，勝過全部 7 種擇時策略。

整體結果與弱式效率市場假說相符。本專題獲中原大學電子系專題競賽**第二名**。

*This project is for research and education only and is not investment advice.*
