# -*- coding: utf-8 -*-
"""extra_analyses.py — 審查意見追加分析（v8）
輸出 results/extra_*.csv / extra_summary.json：
 (1) ARIMA(0,1,0) 之 AIC／BIC；ARIMA(1,1,0) 係數；ARIMA 與反向動量之逐日一致率
 (2) Pesaran–Timmermann 方向預測檢定（Holm 校正）
 (3) DM 檢定 L=0 敏感度
 (4) 報酬之樣本外 R²（相對零報酬與訓練期平均報酬）
 (5) 主情境（t 日收盤／盤後定價）完整回測：毛／淨／損益平衡／Sharpe／MDD／逐年；兩情境之成本網格
 (6) 隨機擇時基準：部位序列循環平移之毛報酬虛無分布
 (7) 預測上漲日與預測下跌日之次日平均報酬差
 (8) LSTM 門檻敏感度（門檻＝訓練期上漲比例）
 (9) ARIMAX 替代設定：報酬方程式直接納入指標水準（ARIMA(1,0,0)+常數，於 logret）
 (10) 中位數填補筆數
"""
import os, json, pickle, warnings
import numpy as np, pandas as pd
from scipy import stats
from config import (RESULTS_DIR, CKPT_DIR, COMMISSION_RATE, TAX_RATE_SELL, SLIPPAGE_RATE,
                    RF_ANNUAL, COMMISSION_GRID, SLIPPAGE_GRID)
from backtest import run_backtest, buy_and_hold, bt_metrics, yearly_returns_chained, break_even_cost
from evaluation import holm_correction
from features import FEATURE_COLS, exog_cols_for
warnings.filterwarnings("ignore")
R = lambda f: os.path.join(RESULTS_DIR, f)
pr = pickle.load(open(os.path.join(CKPT_DIR, "prep.pkl"), "rb"))
d, n_train, N = pr["d"], pr["n_train"], pr["N"]
logp = pr["logp"]
test = d.iloc[n_train:].reset_index(drop=True)
P = pd.read_csv(R("predictions.csv"), parse_dates=["date"])
y = P["y_true"].values.astype(int); T = len(y)
S = {}

# (1) ARIMA(0,1,0) & coefficients & anti-momentum
from statsmodels.tsa.arima.model import ARIMA
f010 = ARIMA(logp[:n_train], order=(0, 1, 0)).fit()
f110 = ARIMA(logp[:n_train], order=(1, 1, 0)).fit()
S["arima010"] = {"aic": float(f010.aic), "bic": float(f010.bic), "llf": float(f010.llf)}
S["arima110"] = {"aic": float(f110.aic), "bic": float(f110.bic), "llf": float(f110.llf),
                 "params": {k: float(v) for k, v in zip(f110.model.param_names, f110.params)},
                 "pvalues": {k: float(v) for k, v in zip(f110.model.param_names, f110.pvalues)},
                 "trend": str(f110.model.trend)}
S["arima_vs_antimomentum_agree"] = float(np.mean(P["pred_ARIMA"].values == 1 - P["pred_Momentum"].values))

# (2) Pesaran–Timmermann
def pt_test(y, p):
    n = len(y); Py = y.mean(); Px = p.mean(); Pa = np.mean(y == p)
    Ps = Py * Px + (1 - Py) * (1 - Px)
    vP = Ps * (1 - Ps) / n
    vPs = ((2*Py-1)**2*Px*(1-Px))/n + ((2*Px-1)**2*Py*(1-Py))/n + 4*Py*Px*(1-Py)*(1-Px)/n**2
    den = vP - vPs
    if den <= 0 or Px in (0, 1):
        return Pa, Px, Ps, np.nan, np.nan
    st = (Pa - Ps) / np.sqrt(den)
    return Pa, Px, Ps, float(st), float(stats.norm.sf(st))
PT_MODELS = ["Momentum", "ARIMA", "ARIMAX·ind", "ARIMAX·all", "Logit·all", "LSTM·price", "LSTM·all"]
rows = []
for m in PT_MODELS:
    Pa, Px, Ps, st, p = pt_test(y, P[f"pred_{m}"].values)
    rows.append({"model": m, "DA": Pa, "pred_up": Px, "P_star": Ps, "PT": st, "p_one": p})
pt = pd.DataFrame(rows)
adj = holm_correction(dict(zip(pt["model"], pt["p_one"])))
pt["p_holm"] = pt["model"].map(adj)
pt.to_csv(R("extra_pt_tests.csv"), index=False)

# (3) DM L=0
def dm_L(y, p1, p2, L):
    e1 = (y != p1).astype(float); e2 = (y != p2).astype(float); dd = e1 - e2
    Tn = len(dd); dc = dd - dd.mean(); s = np.mean(dc*dc)
    for k in range(1, L + 1):
        s += 2 * (1 - k/(L+1)) * np.mean(dc[k:]*dc[:-k])
    dm = dd.mean() / np.sqrt(s / Tn) * np.sqrt((Tn - 1) / Tn)
    return float(dm), float(2 * stats.t.sf(abs(dm), Tn - 1))
pairs = [("ARIMA", "ARIMAX·ind"), ("ARIMA", "ARIMAX·all"), ("LSTM·price", "LSTM·ind"),
         ("LSTM·price", "LSTM·all"), ("ARIMAX·all", "LSTM·all"), ("Logit·all", "LSTM·all")]
rows = []
for a, b in pairs:
    dm0, p0 = dm_L(y, P[f"pred_{a}"].values, P[f"pred_{b}"].values, 0)
    dm13, p13 = dm_L(y, P[f"pred_{a}"].values, P[f"pred_{b}"].values, 13)
    rows.append({"pair": f"{a} vs {b}", "DM_L0": dm0, "p_L0": p0, "DM_L13": dm13, "p_L13": p13})
dmL = pd.DataFrame(rows); adj = holm_correction(dict(zip(dmL["pair"], dmL["p_L0"])))
dmL["p_L0_holm"] = dmL["pair"].map(adj); dmL.to_csv(R("extra_dm_lag0.csv"), index=False)

# (4) OOS R² of returns
cur = logp[n_train:N]
rows = []
hist_mean = float(np.mean(np.diff(logp[:n_train])))
for tag, nm in [("arima_G0", "ARIMA"), ("ax_G1_aux", "ARIMAX·aux"), ("ax_G2_ind", "ARIMAX·ind"), ("ax_G3_all", "ARIMAX·all")]:
    st = pickle.load(open(os.path.join(CKPT_DIR, f"wf_{tag}.pkl"), "rb"))
    v = ~np.isnan(st["y_target"])
    r = (st["y_target"] - cur)[v]; rh = (st["yhat"] - cur)[v]
    rows.append({"model": nm, "R2_vs_zero": 1 - np.sum((r-rh)**2)/np.sum(r**2),
                 "R2_vs_histmean": 1 - np.sum((r-rh)**2)/np.sum((r-hist_mean)**2)})
pd.DataFrame(rows).to_csv(R("extra_oos_r2.csv"), index=False)
S["hist_mean_logret"] = hist_mean

# (5) backtests both timings, full metrics + cost grid
px = pd.Series(test["adj_close"].values, index=pd.DatetimeIndex(test["date"]))
buy_c = COMMISSION_RATE + SLIPPAGE_RATE; sell_c = COMMISSION_RATE + TAX_RATE_SELL + SLIPPAGE_RATE
STRATS = {"Buy & Hold": None, "ARIMA": "pred_ARIMA", "ARIMAX·ind": "pred_ARIMAX·ind",
          "ARIMAX·all": "pred_ARIMAX·all", "Logit·all": "pred_Logit·all",
          "LSTM·price": "pred_LSTM·price", "LSTM·all": "pred_LSTM·all", "Momentum": "pred_Momentum"}
def run(col, b, s, lag):
    return buy_and_hold(px, b, s) if col is None else run_backtest(P[col].values, px, b, s, lag=lag)
rows = []; curves = {}
for lag in (0, 1):
    eqs, dds, yr = {}, {}, {}
    for nm, col in STRATS.items():
        bt = run(col, buy_c, sell_c, lag); btg = run(col, 0, 0, lag)
        m = bt_metrics(bt, nm, RF_ANNUAL); mg = bt_metrics(btg, nm, RF_ANNUAL)
        m.update({"lag": lag, "gross": float(btg["equity"].iloc[-1] - 1), "gross_sharpe": mg["Sharpe"],
                  "gross_mdd": mg["最大回撤"],
                  "break_even": break_even_cost(btg["equity"].iloc[-1], bt["n_oneway"]),
                  "exposure": float(np.mean(bt["pos"]))})
        rows.append(m); eqs[nm] = bt["equity"]; dds[nm] = bt["equity"]/bt["equity"].cummax()-1
        yr[nm] = yearly_returns_chained(bt)
    curves[lag] = (eqs, dds, yr)
    tag = "main" if lag == 0 else "delayed"
    pd.DataFrame(eqs).to_csv(R(f"extra_equity_{tag}.csv")); pd.DataFrame(dds).to_csv(R(f"extra_drawdown_{tag}.csv"))
    pd.DataFrame(yr).to_csv(R(f"extra_yearly_{tag}.csv"))
btx = pd.DataFrame(rows); btx.to_csv(R("extra_backtest_both.csv"), index=False)
rows = []
for lag in (0, 1):
    for com in COMMISSION_GRID:
        for slp in SLIPPAGE_GRID:
            b, s = com + slp, com + TAX_RATE_SELL + slp
            for nm, col in STRATS.items():
                rows.append({"lag": lag, "commission": com, "slippage": slp, "策略": nm,
                             "net": float(run(col, b, s, lag)["equity"].iloc[-1] - 1)})
pd.DataFrame(rows).to_csv(R("extra_cost_grid.csv"), index=False)

# (6) random timing null: circular shifts of the position vector (same exposure & switches)
rows = []
ret = px.values[2:] / px.values[1:-1] - 1
for lag in (0, 1):
    for nm, col in STRATS.items():
        if col is None: continue
        pos = run(col, 0, 0, lag)["pos"]
        actual = np.prod(1 + ret * pos) - 1
        sims = np.array([np.prod(1 + ret * np.roll(pos, k)) - 1 for k in range(1, len(pos))])
        rows.append({"lag": lag, "策略": nm, "gross": actual, "null_mean": sims.mean(),
                     "null_p95": np.percentile(sims, 95), "p_emp": float(np.mean(sims >= actual)),
                     "exposure": pos.mean()})
pd.DataFrame(rows).to_csv(R("extra_random_timing.csv"), index=False)

# (7) next-day return when predicted up vs down (aligned t→t+1)
r_next = np.r_[px.values[1:] / px.values[:-1] - 1, np.nan]
rows = []
for m in PT_MODELS:
    p = P[f"pred_{m}"].values; v = ~np.isnan(r_next)
    a, b = r_next[v & (p == 1)], r_next[v & (p == 0)]
    t, pv = stats.ttest_ind(a, b, equal_var=False)
    rows.append({"model": m, "mean_up": a.mean(), "mean_down": b.mean(), "diff": a.mean()-b.mean(),
                 "t": float(t), "p": float(pv),
                 "mean_abs_correct": np.mean(np.abs(r_next[v & (p == y)])),
                 "mean_abs_wrong": np.mean(np.abs(r_next[v & (p != y)]))})
pd.DataFrame(rows).to_csv(R("extra_updown_returns.csv"), index=False)

# (8) LSTM threshold sensitivity
thr = float(d["y"].iloc[:n_train].mean()); rows = []
_LG = {"LSTM·price": "G0_price", "LSTM·aux": "G1_aux", "LSTM·ind": "G2_ind", "LSTM·all": "G3_all"}
for m in ["LSTM·price", "LSTM·aux", "LSTM·ind", "LSTM·all"]:
    pb = P[f"proba_{m}"].values
    runs = [json.load(open(R(f"lstm_{_LG[m]}_seed{s}.json")))["proba"] for s in (42, 123, 2024, 7, 555)]
    for th in (0.5, thr):
        # 與主結果一致：各種子先以門檻二值化，再取五種子多數決
        votes = np.sum([(np.array(r) >= th).astype(int) for r in runs], axis=0)
        p = (votes * 2 >= len(runs)).astype(int)
        Pa, Px, Ps, st, pv = pt_test(y, p)
        rows.append({"model": m, "threshold": th, "DA": Pa, "pred_up": Px, "PT": st, "p_one": pv,
                     "proba_min": pb.min(), "proba_q05": np.quantile(pb, .05),
                     "proba_q95": np.quantile(pb, .95), "proba_max": pb.max()})
pd.DataFrame(rows).to_csv(R("extra_lstm_threshold.csv"), index=False)

# (9) ARIMAX alternative: returns equation with indicator levels
lr = d["logret"].values.astype(float)
Xall = pr["Xall"]; ci = pr["col_idx"]
rows = []
for g in ["G0_price", "G2_ind", "G3_all"]:
    cols = exog_cols_for(g)
    X = None if not cols else Xall[:, [ci[c] for c in cols]].astype(float)
    # r_{t} = c + beta' X_{t-1} + AR(1) error ; X lagged by one day
    Xlag = None if X is None else np.vstack([np.zeros((1, X.shape[1])), X[:-1]])
    ytr = lr[1:n_train]; Xtr = None if X is None else Xlag[1:n_train]
    fit = ARIMA(ytr, order=(1, 0, 0), exog=Xtr, trend="c").fit()
    preds = []
    for k in range(T):
        t = n_train + k
        fit = fit.append([lr[t]], refit=False, exog=None if X is None else Xlag[t:t+1])
        f = float(fit.forecast(1, exog=None if X is None else X[t:t+1])[0])
        preds.append(int(f > 0))
    preds = np.array(preds)
    Pa, Px, Ps, st, pv = pt_test(y, preds)
    rows.append({"group": g, "DA": Pa, "pred_up": Px, "PT": st, "p_one": pv})
    P[f"pred_ALT_{g}"] = preds
pd.DataFrame(rows).to_csv(R("extra_arimax_levels.csv"), index=False)
P[["date"] + [c for c in P.columns if c.startswith("pred_ALT_")]].to_csv(R("extra_arimax_levels_preds.csv"), index=False)

# (10) imputer count
raw_na = d[FEATURE_COLS].iloc[:n_train].isna().sum().sum()
S["imputer_na_train"] = int(raw_na); S["imputer_na_all"] = int(d[FEATURE_COLS].isna().sum().sum())
S["train_up_ratio"] = thr
n = T; se = np.sqrt(0.25/n)
S["power"] = {"ci90_halfwidth": 1.645*se, "ci95_halfwidth": 1.96*se, "mde_80": (1.959964+0.841621)*se,
              "n_needed_tost_feasible": (1.645*0.5/0.02)**2, "n_needed_tost_power80": ((1.645+1.2816)*0.5/0.02)**2}
json.dump(S, open(R("extra_summary.json"), "w"), indent=1, ensure_ascii=False, default=float)
print("EXTRA_DONE")
