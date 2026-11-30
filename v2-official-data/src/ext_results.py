# -*- coding: utf-8 -*-
"""ext_results.py — 保留期評估與開盤成交情境之彙整
 (1) 協定 A 之評估期預測與原研究逐日一致性（程式正確性驗證）
 (2) 評估期 t+1 開盤成交回測
 (3) 保留期（協定 A／B）：分類指標、區塊 bootstrap CI、PT、SPA、DM；三種成交時點之含成本回測、隨機擇時
輸出：results/ext_*.csv、results/holdout_summary.json
"""
import os, json
import numpy as np, pandas as pd
from config import RESULTS_DIR, DATA_DIR, BOOT_B, BOOT_SEED, COMMISSION_RATE, TAX_RATE_SELL, SLIPPAGE_RATE
from evaluation import block_bootstrap_ci_fast, classification_metrics, dm_test_hac, holm_correction
from ext_common import pt_test, run_positions, eq_metrics, break_even, HOLDOUT_START
from arch.bootstrap import SPA
R = lambda f: os.path.join(RESULTS_DIR, f)
BUY = COMMISSION_RATE + SLIPPAGE_RATE; SELL = COMMISSION_RATE + TAX_RATE_SELL + SLIPPAGE_RATE
ext = pd.read_csv(os.path.join(DATA_DIR, "0050_daily_2010_2026_ext.csv"), parse_dates=["date"]).set_index("date")
MODELS = ["Momentum", "ARIMA", "ARIMAX·aux", "ARIMAX·ind", "ARIMAX·all", "Logit·aux", "Logit·ind", "Logit·all",
          "LSTM·price", "LSTM·aux", "LSTM·ind", "LSTM·all"]
STRATS = ["ARIMA", "ARIMAX·ind", "ARIMAX·all", "Logit·all", "LSTM·price", "LSTM·all", "Momentum"]
OUT = {}


def backtests(P, tag):
    """P: DataFrame(date, pred_*)；回傳三種成交時點之回測表與隨機擇時表。"""
    dates = pd.DatetimeIndex(P["date"]); T = len(P)
    pc = ext.loc[dates, "adj_close"].values; po = ext.loc[dates, "adj_open"].values
    rows, rrows, curves = [], [], {}
    for scen in ("close_t", "open_t1", "close_t1"):
        if scen == "open_t1":
            px = po[1:T]; posf = lambda s: s[0:T - 2]; idx = dates[1:T]
        elif scen == "close_t":
            px = pc[1:T]; posf = lambda s: s[1:T - 1]; idx = dates[1:T]
        else:
            px = pc[1:T]; posf = lambda s: s[0:T - 2]; idx = dates[1:T]
        ret = px[1:] / px[:-1] - 1
        eqs = {}
        for nm in ["Buy & Hold"] + STRATS:
            pos = np.ones(len(px) - 1, int) if nm == "Buy & Hold" else posf(P[f"pred_{nm}"].values.astype(int))
            eq, n = run_positions(pos, px, BUY, SELL); eqg, _ = run_positions(pos, px, 0, 0)
            m = eq_metrics(eq, n); m.update({"scenario": scen, "strategy": nm, "gross": float(eqg[-1] - 1),
                                             "break_even": break_even(eqg[-1], n), "exposure": float(pos.mean())})
            rows.append(m); eqs[nm] = pd.Series(eq, index=idx)
            if nm != "Buy & Hold":
                act = np.prod(1 + ret * pos) - 1
                sims = np.array([np.prod(1 + ret * np.roll(pos, k)) - 1 for k in range(1, len(pos))])
                rrows.append({"scenario": scen, "strategy": nm, "gross": act, "null_mean": sims.mean(),
                              "p_emp": float(np.mean(sims >= act))})
        curves[scen] = pd.DataFrame(eqs)
        curves[scen].to_csv(R(f"ext_equity_{tag}_{scen}.csv"))
    bt = pd.DataFrame(rows); rt = pd.DataFrame(rrows)
    for scen in rt["scenario"].unique():
        m = rt["scenario"] == scen
        adj = holm_correction(dict(zip(rt.loc[m, "strategy"], rt.loc[m, "p_emp"])))
        rt.loc[m, "p_holm"] = rt.loc[m, "strategy"].map(adj)
    bt.to_csv(R(f"ext_backtest_{tag}.csv"), index=False); rt.to_csv(R(f"ext_random_{tag}.csv"), index=False)
    return bt, rt


# (1) 協定 A 驗證
A = pd.read_csv(R("holdout_preds_A.csv"), parse_dates=["date"])
P0 = pd.read_csv(R("predictions.csv"), parse_dates=["date"])
Aev = A[A["date"] <= "2024-12-30"].reset_index(drop=True)
assert len(Aev) == len(P0) and (Aev["date"].values == P0["date"].values).all()
agree = {m: float(np.mean(Aev[f"pred_{m}"].values == P0[f"pred_{m}"].values)) for m in MODELS}
prob_diff = {m: float(np.max(np.abs(Aev[f"proba_{m}"].values - P0[f"proba_{m}"].values)))
             for m in ["Logit·all", "LSTM·price", "LSTM·all"]}
OUT["protocolA_eval_agreement"] = agree; OUT["protocolA_eval_max_proba_diff"] = prob_diff
print("agreement", agree); print("proba diff", prob_diff)

# (2) 評估期開盤成交（使用原研究預測）
bt_ev, rt_ev = backtests(P0, "eval")

# (3) 保留期
for proto in ("A", "B"):
    H = pd.read_csv(R(f"holdout_preds_{proto}.csv"), parse_dates=["date"])
    H = H[H["date"] >= HOLDOUT_START].reset_index(drop=True)
    y = H["y_true"].values.astype(int); T = len(y)
    rows = []
    for m in ["AlwaysUp"] + MODELS:
        p = H[f"pred_{m}"].values.astype(int)
        cm = classification_metrics(y, p, m)
        lo, hi = block_bootstrap_ci_fast(y, p, ["DA"], B=BOOT_B, block=20, seed=BOOT_SEED)["DA"]
        Pa, Px, Ps, st, pv = pt_test(y, p)
        rows.append({"model": m, "DA": cm["DA"], "lo": lo, "hi": hi, "MCC": cm["MCC"], "BAcc": cm["BAcc"],
                     "pred_up": Px, "P_star": Ps, "PT": st, "p_one": pv})
    met = pd.DataFrame(rows)
    sub = met[met["model"].isin(MODELS) & met["p_one"].notna()]
    adj = holm_correction(dict(zip(sub["model"], sub["p_one"])))
    met["p_holm"] = met["model"].map(adj)
    met.to_csv(R(f"ext_holdout_metrics_{proto}.csv"), index=False)
    L = np.column_stack([(H[f"pred_{m}"].values != y).astype(float) for m in MODELS])
    spa = SPA((1 != y).astype(float), L, block_size=10, reps=10000, bootstrap="stationary", seed=BOOT_SEED)
    spa.compute()
    dms = {}
    for a, b in [("ARIMA", "ARIMAX·ind"), ("ARIMA", "ARIMAX·all"), ("LSTM·price", "LSTM·ind"), ("LSTM·price", "LSTM·all")]:
        dm, p, Lg = dm_test_hac(y, H[f"pred_{a}"].values, H[f"pred_{b}"].values)
        dms[f"{a} vs {b}"] = {"DM": dm, "p": p}
    bt, rt = backtests(H, f"holdout_{proto}")
    OUT[f"holdout_{proto}"] = {
        "n": T, "start": str(H["date"].iloc[0].date()), "end": str(H["date"].iloc[-1].date()),
        "up_ratio": float(y.mean()), "spa_p_consistent": float(spa.pvalues["consistent"]),
        "spa_p_lower": float(spa.pvalues["lower"]), "dm": dms,
        "mde80": float((1.959964 + 0.841621) * np.sqrt(0.25 / T))}
    print(proto, OUT[f"holdout_{proto}"])
    print(met.round(3).to_string())
    print(bt[["scenario", "strategy", "net", "gross", "Sharpe", "MDD", "n_oneway"]].round(3).to_string())
    print(rt.round(3).to_string())
print(bt_ev[["scenario", "strategy", "net", "gross", "Sharpe", "MDD", "n_oneway"]].round(3).to_string())
print(rt_ev.round(3).to_string())
json.dump(OUT, open(R("holdout_summary.json"), "w"), indent=1, ensure_ascii=False)
