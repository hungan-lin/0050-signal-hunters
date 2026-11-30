# -*- coding: utf-8 -*-
"""ext_eval.py — 評估期（2021-12-28～2024-12-30）之補充分析
 (1) 區塊 bootstrap 區塊長度敏感度（1/5/10/20/30 日）與 Politis–White 自動區塊長度
 (2) Hansen（2005）SPA 檢定：全部模型配置對「永遠上漲」之方向損失；全部擇時策略對買進持有之淨報酬
 (3) LSTM 門檻敏感度（與主結果一致之「逐種子二值化後多數決」）
 (4) Brier 技巧分數改以訓練期上漲比例（事前可得）為基準
 (5) 擴張視窗逐月重估（ARIMA／ARIMAX／Logit）
輸出：results/ext_*.csv、results/ext_eval_summary.json
"""
import os, json, pickle, warnings
import numpy as np, pandas as pd
from config import RESULTS_DIR, CKPT_DIR, BOOT_B, BOOT_SEED, COMMISSION_RATE, TAX_RATE_SELL, SLIPPAGE_RATE
from evaluation import block_bootstrap_ci_fast
from ext_common import pt_test, majority, exog, arima_path
from features import exog_cols_for
warnings.filterwarnings("ignore")
R = lambda f: os.path.join(RESULTS_DIR, f)
P = pd.read_csv(R("predictions.csv"), parse_dates=["date"])
y = P["y_true"].values.astype(int)
pr = pickle.load(open(os.path.join(CKPT_DIR, "prep.pkl"), "rb"))
d, n_train, N = pr["d"], pr["n_train"], pr["N"]
S = {}
MAIN = ["AlwaysUp", "Momentum", "ARIMA", "ARIMAX·ind", "ARIMAX·all", "Logit·all", "LSTM·price", "LSTM·all"]

# (1) block length
from arch.bootstrap import optimal_block_length
rows = []
for m in MAIN:
    p = P[f"pred_{m}"].values
    hit = (p == y).astype(float)
    obl = optimal_block_length(hit - hit.mean())
    bpw = float(obl["circular"].iloc[0]) if np.isfinite(obl["circular"].iloc[0]) else np.nan
    r = {"model": m, "DA": hit.mean(), "PW_block": bpw}
    for b in (1, 5, 10, 20, 30):
        lo, hi = block_bootstrap_ci_fast(y, p, ["DA"], B=BOOT_B, block=b, seed=BOOT_SEED)["DA"]
        r[f"lo_{b}"] = lo; r[f"hi_{b}"] = hi
    rows.append(r)
pd.DataFrame(rows).to_csv(R("ext_block_sensitivity.csv"), index=False)

# (2) SPA
from arch.bootstrap import SPA
models = [c[5:] for c in P.columns if c.startswith("pred_") and c[5:] not in ("AlwaysUp", "Random")]
L = pd.DataFrame({m: (P[f"pred_{m}"].values != y).astype(float) for m in models})
bench = (1 != y).astype(float)
spa = SPA(bench, L.values, block_size=10, reps=10000, bootstrap="stationary", seed=BOOT_SEED)
spa.compute()
S["spa_direction"] = {"models": models, "n_models": len(models),
                      "p_lower": float(spa.pvalues["lower"]), "p_consistent": float(spa.pvalues["consistent"]),
                      "p_upper": float(spa.pvalues["upper"]),
                      "best_model": models[int(np.argmin(L.mean().values))],
                      "best_DA": float(1 - L.mean().min())}
eq = pd.read_csv(R("extra_equity_main.csv"), index_col=0)
rets = eq.pct_change().dropna()
strat = [c for c in rets.columns if c != "Buy & Hold"]
spa2 = SPA(-rets["Buy & Hold"].values, -rets[strat].values, block_size=10, reps=10000,
           bootstrap="stationary", seed=BOOT_SEED)
spa2.compute()
S["spa_backtest_main_net"] = {"strategies": strat, "p_consistent": float(spa2.pvalues["consistent"]),
                             "p_upper": float(spa2.pvalues["upper"])}
eqd = pd.read_csv(R("extra_equity_delayed.csv"), index_col=0).pct_change().dropna()
spa3 = SPA(-eqd["Buy & Hold"].values, -eqd[strat].values, block_size=10, reps=10000,
           bootstrap="stationary", seed=BOOT_SEED)
spa3.compute()
S["spa_backtest_delayed_net"] = {"p_consistent": float(spa3.pvalues["consistent"]),
                                "p_upper": float(spa3.pvalues["upper"])}

# (3) LSTM threshold, majority vote of per-seed thresholded predictions
thr = float(d["y"].iloc[:n_train].mean())
rows = []
for g, nm in [("G0_price", "LSTM·price"), ("G1_aux", "LSTM·aux"), ("G2_ind", "LSTM·ind"), ("G3_all", "LSTM·all")]:
    runs = [json.load(open(R(f"lstm_{g}_seed{s}.json"))) for s in (42, 123, 2024, 7, 555)]
    for th in (0.5, thr):
        p = majority([(np.array(r["proba"]) >= th).astype(int) for r in runs])
        Pa, Px, Ps, st, pv = pt_test(y, p)
        rows.append({"model": nm, "threshold": th, "DA": Pa, "pred_up": Px, "PT": st, "p_one": pv})
pd.DataFrame(rows).to_csv(R("ext_lstm_threshold_vote.csv"), index=False)

# (4) Brier skill vs training climatology
rows = []
for c in [c for c in P.columns if c.startswith("proba_")]:
    pb = P[c].values
    b = np.mean((pb - y) ** 2); b_tr = np.mean((thr - y) ** 2); b_te = np.mean((y.mean() - y) ** 2)
    rows.append({"model": c[6:], "Brier": b, "Brier_ref_train": b_tr, "BSS_train": 1 - b / b_tr,
                 "Brier_ref_test": b_te, "BSS_test": 1 - b / b_te})
pd.DataFrame(rows).to_csv(R("ext_brier.csv"), index=False)

# (5) expanding-window monthly re-estimation
from sklearn.linear_model import LogisticRegression
from statsmodels.tsa.arima.model import ARIMA
X = pr["Xall"]; logp = pr["logp"]; yy = d["y"].values
dates = d["date"]
months = dates.iloc[n_train:].dt.to_period("M")
first_idx = [n_train + i for i, (a, b) in enumerate(zip(months, months.shift(1))) if a != b]
first_idx = sorted(set([n_train] + first_idx))
bounds = first_idx + [N]
out = {"date": dates.iloc[n_train:].values, "y_true": y}
conv_log = {}
for g, nm in [("G1_aux", "Logit·aux"), ("G2_ind", "Logit·ind"), ("G3_all", "Logit·all")]:
    Xg = exog(X, g); pred = np.empty(N - n_train, int)
    for a, b in zip(bounds[:-1], bounds[1:]):
        # 決策日 a 收盤時，標籤 y_s（s ≤ a−1）均已實現，故以前 a 筆估計
        clf = LogisticRegression(penalty="l2", C=1.0, max_iter=2000).fit(Xg[:a], yy[:a])
        pred[a - n_train:b - n_train] = clf.predict(Xg[a:b])
    out[f"pred_{nm}"] = pred
for g, nm in [("G0_price", "ARIMA"), ("G2_ind", "ARIMAX·ind"), ("G3_all", "ARIMAX·all")]:
    Xg = exog(X, g); Xlag = None if Xg is None else np.vstack([Xg[:1], Xg[:-1]])
    pred = np.empty(N - n_train, int); nconv = 0
    for a, b in zip(bounds[:-1], bounds[1:]):
        fit = ARIMA(logp[:a], order=(1, 1, 0), exog=None if Xg is None else Xlag[:a]).fit()
        nconv += int(bool(fit.mle_retvals.get("converged", True)))
        for t in range(a, b):
            fit = fit.append([logp[t]], refit=False, exog=None if Xg is None else Xlag[t:t + 1])
            f = float(fit.forecast(1, exog=None if Xg is None else Xg[t:t + 1])[0])
            pred[t - n_train] = int(f > logp[t])
    out[f"pred_{nm}"] = pred; conv_log[nm] = f"{nconv}/{len(bounds) - 1}"
ro = pd.DataFrame(out); ro.to_csv(R("ext_reestimation_preds.csv"), index=False)
rows = []
for c in [c for c in ro.columns if c.startswith("pred_")]:
    Pa, Px, Ps, st, pv = pt_test(y, ro[c].values)
    rows.append({"model": c[5:], "DA_reest": Pa, "DA_fixed": float(np.mean(P[c].values == y)),
                 "pred_up": Px, "PT": st, "p_one": pv, "converged": conv_log.get(c[5:], "")})
pd.DataFrame(rows).to_csv(R("ext_reestimation.csv"), index=False)
S["n_refits"] = len(bounds) - 1
json.dump(S, open(R("ext_eval_summary.json"), "w"), indent=1, ensure_ascii=False)
print(json.dumps(S, ensure_ascii=False, indent=1)[:2000])
print(pd.read_csv(R("ext_reestimation.csv")).to_string())
print(pd.read_csv(R("ext_lstm_threshold_vote.csv")).to_string())
print(pd.read_csv(R("ext_block_sensitivity.csv")).round(3).to_string())
