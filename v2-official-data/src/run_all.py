# -*- coding: utf-8 -*-
"""run_all.py — 實驗協調器（分步執行，支援斷點續跑）— 修訂版 v6

相對於 v5 之重大修正（依教授審查報告）：
  • P0-1 資料日曆：由 data_build.py 刪 7 休市日、修 2024-01-15，樣本 3651→3644。
  • 走動式對齊：修正 ARIMA/ARIMAX 決策日與標籤之 off-by-one（oracle DA 由 0.51→1.0）。
  • P0-3 四組特徵消融：G0 價格基準／G1 輔助報酬／G2 六類指標／G3 輔助+指標，
    ARIMA(X)、Logit、LSTM 三家族一致分組。
  • P1-2 簡單基準：新增 L2 邏輯斯迴歸（各組）與多數類別／動量／隨機。
  • P0-4 LSTM 定態化：輸入改為標準化對數報酬（logret）＋各組特徵，網路縮小（LSTM-16）。
  • P1-3/5 統計：Clark–West（巢狀連續預測）、等效檢定（TOST，±2pp）、ROC-AUC/Brier。

用法：python run_all.py <step>   step ∈ {prep, wf, lstm, assemble, backtest}
"""
import os, sys, json, pickle, warnings
import numpy as np
import pandas as pd

from config import (FROZEN_CSV, RESULTS_DIR, CKPT_DIR, TRAIN_RATIO, LOOKBACK,
                    LSTM_SEEDS, EPOCHS, BATCH_SIZE, ARIMAX_ORDERS)
from features import (build_dataset, FEATURE_COLS, FEATURE_GROUPS, GROUP_LABEL,
                      exog_cols_for, lstm_cols_for)

PREP_PKL = os.path.join(CKPT_DIR, "prep.pkl")
GROUPS = ["G0_price", "G1_aux", "G2_ind", "G3_all"]


# ───────────────────────── step: prep ─────────────────────────────
def step_prep():
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler
    from models_arima import adf_report, select_order_aic, vif_table, residual_diagnostics
    from statsmodels.tsa.arima.model import ARIMA
    from statsmodels.tsa.stattools import adfuller
    from numpy.linalg import cond

    d, stats = build_dataset(FROZEN_CSV)
    N = len(d); n_train = int(N * TRAIN_RATIO)
    train = d.iloc[:n_train]

    # 全 19 特徵標準化（scaler 僅以訓練集 fit）
    imp = SimpleImputer(strategy="median").fit(train[FEATURE_COLS])
    sc  = StandardScaler().fit(imp.transform(train[FEATURE_COLS]))
    Xall = sc.transform(imp.transform(d[FEATURE_COLS])).astype(np.float32)   # (N,19)
    col_idx = {c: i for i, c in enumerate(FEATURE_COLS)}

    # 定態價格動態通道 logret（標準化）
    lr = d["logret"].fillna(0.0).values.reshape(-1, 1)
    sc_lr = StandardScaler().fit(lr[:n_train])
    logret_s = sc_lr.transform(lr).astype(np.float32)                        # (N,1)

    logp = np.log(d["adj_close"].values)

    # ── 診斷 ──
    diag = {"adf": [adf_report(logp[:n_train], "log_adj_close (train)"),
                    adf_report(np.diff(logp[:n_train]), "diff log_adj_close (train)"),
                    adf_report(d["logret"].fillna(0).values[:n_train], "logret (train)")]}
    exog_adf = []
    for c in FEATURE_COLS:
        try:
            p = adfuller(train[c].dropna(), autolag="AIC")[1]
        except Exception:
            p = None
        exog_adf.append({"feature": c, "adf_p": None if p is None else float(p)})
    diag["exog_adf"] = exog_adf
    vif = vif_table(train[FEATURE_COLS]); vif.to_csv(os.path.join(RESULTS_DIR, "vif_table.csv"), index=False)
    diag["vif_max"] = float(vif["VIF"].replace([np.inf], np.nan).max())

    # 各組 ARIMAX/Logit 設計矩陣之條件數（P1-9 共線性診斷）
    cond_rows = []
    for g in GROUPS:
        cols = exog_cols_for(g)
        if cols:
            M = Xall[:n_train][:, [col_idx[c] for c in cols]]
            cn = float(cond(np.column_stack([np.ones(len(M)), M])))
        else:
            cn = 1.0
        cond_rows.append({"group": g, "label": GROUP_LABEL[g],
                          "n_exog": len(cols), "cond_number": cn})
    pd.DataFrame(cond_rows).to_csv(os.path.join(RESULTS_DIR, "collinearity_by_group.csv"), index=False)

    # ARIMA 階數選擇（AIC，多小數位）
    best, aic_rows = select_order_aic(logp[:n_train], d=1)
    aic_df = pd.DataFrame(aic_rows)
    aic_df.to_csv(os.path.join(RESULTS_DIR, "arima_order_search.csv"), index=False, float_format="%.4f")
    diag["arima_order_aic"] = str(best)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit0 = ARIMA(logp[:n_train], order=best).fit()
    diag["arima_train_resid"] = residual_diagnostics(fit0)
    diag["arima_train_aic"] = float(fit0.aic); diag["arima_train_bic"] = float(fit0.bic)
    with open(os.path.join(RESULTS_DIR, "arima_train_summary.txt"), "w") as f:
        f.write(str(fit0.summary()))

    meta = {"sample_stats": stats, "n": N, "n_train": n_train, "n_test": N - n_train,
            "train_start": str(d["date"].iloc[0].date()),
            "train_end": str(d["date"].iloc[n_train - 1].date()),
            "test_start": str(d["date"].iloc[n_train].date()),
            "test_end": str(d["date"].iloc[-1].date()),
            "class_balance_train": float(d["y"].iloc[:n_train].mean()),
            "class_balance_test": float(d["y"].iloc[n_train:].mean()),
            "features": FEATURE_COLS, "n_features": len(FEATURE_COLS),
            "groups": {g: {"label": GROUP_LABEL[g], "exog": exog_cols_for(g),
                           "lstm": lstm_cols_for(g)} for g in GROUPS},
            "lookback": LOOKBACK, "arima_order": list(best)}
    json.dump({**meta, **diag}, open(os.path.join(RESULTS_DIR, "prep_meta.json"), "w"),
              indent=2, ensure_ascii=False, default=str)

    pickle.dump({"d": d, "N": N, "n_train": n_train, "logp": logp,
                 "Xall": Xall, "col_idx": col_idx, "logret_s": logret_s,
                 "best_order": best}, open(PREP_PKL, "wb"))
    print(json.dumps({k: meta[k] for k in
                      ("n", "n_train", "n_test", "test_start", "test_end", "arima_order")},
                     ensure_ascii=False))


def _load_prep():
    return pickle.load(open(PREP_PKL, "rb"))


def _group_exog(pr, group):
    cols = exog_cols_for(group)
    if not cols:
        return None
    idx = [pr["col_idx"][c] for c in cols]
    return pr["Xall"][:, idx]


def _group_lstm_input(pr, group):
    cols = lstm_cols_for(group)
    idx = [pr["col_idx"][c] for c in cols]
    feat = pr["Xall"][:, idx] if idx else np.empty((pr["N"], 0), np.float32)
    return np.hstack([pr["logret_s"], feat]).astype(np.float32)   # 價格動態通道 + 組特徵


# ───────────────────────── step: wf ───────────────────────────────
def step_wf():
    from models_arima import walk_forward
    pr = _load_prep()
    logp, n_train = pr["logp"], pr["n_train"]
    order = tuple(pr["best_order"])
    jobs = [("arima_G0", order, None)]                                   # 純 ARIMA
    for g in ["G1_aux", "G2_ind", "G3_all"]:
        jobs.append((f"ax_{g}", order, _group_exog(pr, g)))             # ARIMAX 各組
    # G3 階數敏感性
    for o in ARIMAX_ORDERS:
        jobs.append((f"ax_G3_all_{o[0]}{o[1]}{o[2]}", o, _group_exog(pr, "G3_all")))
    all_done = True
    for tag, o, exog in jobs:
        st = walk_forward(tag, logp, n_train, o, X_exog=exog, chunk_sec=25)
        if st is None:
            all_done = False
            break
    print("WF_ALL_DONE" if all_done else "WF_MORE")


# ───────────────────────── step: lstm ─────────────────────────────
def step_lstm():
    from model_lstm import train_resumable
    pr = _load_prep()
    d, n_train, N = pr["d"], pr["n_train"], pr["N"]
    y = d["y"].values.astype(np.float32)
    y_train, y_test = y[:n_train], y[n_train:]
    for g in GROUPS:
        Xg = _group_lstm_input(pr, g)                      # (N, 1+k)
        Xtr = Xg[:n_train]
        Xte_ext = np.vstack([Xg[n_train - (LOOKBACK - 1):n_train], Xg[n_train:]])
        for seed in LSTM_SEEDS:
            out = os.path.join(RESULTS_DIR, f"lstm_{g}_seed{seed}.json")
            if os.path.exists(out):
                continue
            train_resumable(g, seed, Xtr, y_train, Xte_ext, y_test, LOOKBACK,
                            EPOCHS, BATCH_SIZE, RESULTS_DIR, CKPT_DIR, time_budget=600)
    print("LSTM_ALL_DONE" if all(
        os.path.exists(os.path.join(RESULTS_DIR, f"lstm_{g}_seed{s}.json"))
        for g in GROUPS for s in LSTM_SEEDS) else "LSTM_MORE")


def _majority_vote(preds_list):
    s = np.sum(preds_list, axis=0)
    return (s * 2 >= len(preds_list)).astype(int)


# ───────────────────────── step: assemble ─────────────────────────
def step_assemble():
    from evaluation import (classification_metrics, dm_test_hac, mcnemar_test,
                            block_bootstrap_ci_fast, holm_correction,
                            proba_metrics, equivalence_da)
    from models_arima import clark_west
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import f1_score
    from config import BOOT_B, BLOCK_LEN, BOOT_SEED

    pr = _load_prep()
    d, n_train, N = pr["d"], pr["n_train"], pr["N"]
    test = d.iloc[n_train:].reset_index(drop=True)
    y = test["y"].values.astype(int); dates = test["date"]; T = len(y)
    y_train = d["y"].values[:n_train].astype(int)

    preds, proba, contin = {}, {}, {}     # contin: 連續 log 價預測（ARIMA 家族）
    # ── 非模型基準 ──
    preds["AlwaysUp"] = np.ones(T, int)
    preds["Momentum"] = (test["ret_1"].values >= 0).astype(int)
    rng = np.random.default_rng(42)
    preds["Random"] = (rng.random(T) < d["y"].iloc[:n_train].mean()).astype(int)

    # ── ARIMA / ARIMAX（走動式）──
    ck = lambda t: os.path.join(CKPT_DIR, f"wf_{t}.pkl")
    def _load_wf(tag):
        return pickle.load(open(ck(tag), "rb"))
    wf_meta = {}
    st = _load_wf("arima_G0"); preds["ARIMA"] = st["preds"]; contin["ARIMA"] = st
    wf_meta["ARIMA"] = {"order": str(st["order"]), "converged": st["converged"]}
    ax_name = {"G1_aux": "ARIMAX·aux", "G2_ind": "ARIMAX·ind", "G3_all": "ARIMAX·all"}
    for g, nm in ax_name.items():
        st = _load_wf(f"ax_{g}"); preds[nm] = st["preds"]; contin[nm] = st
        wf_meta[nm] = {"order": str(st["order"]), "converged": st["converged"]}
    # 階數敏感性（G3）
    sens_rows = []
    for f in sorted(os.listdir(CKPT_DIR)):
        if f.startswith("wf_ax_G3_all_") and f.endswith(".pkl"):
            s = _load_wf(f[3:-4])
            m = classification_metrics(y, s["preds"], f[3:-4]); m["order"] = str(s["order"])
            m["converged"] = s["converged"]; sens_rows.append(m)
    pd.DataFrame(sens_rows).to_csv(os.path.join(RESULTS_DIR, "arimax_sensitivity.csv"), index=False)

    # ── Logit（L2）各組：直接方向分類基準（P1-2）──
    logit_name = {"G1_aux": "Logit·aux", "G2_ind": "Logit·ind", "G3_all": "Logit·all"}
    for g, nm in logit_name.items():
        cols = exog_cols_for(g); idx = [pr["col_idx"][c] for c in cols]
        Xtr, Xte = pr["Xall"][:n_train][:, idx], pr["Xall"][n_train:][:, idx]
        clf = LogisticRegression(penalty="l2", C=1.0, max_iter=2000)
        clf.fit(Xtr, y_train)
        preds[nm] = clf.predict(Xte).astype(int)
        proba[nm] = clf.predict_proba(Xte)[:, 1]

    # ── LSTM 各組（多種子多數決；平均機率）──
    lstm_seed_metrics = []
    lstm_name = {"G0_price": "LSTM·price", "G1_aux": "LSTM·aux",
                 "G2_ind": "LSTM·ind", "G3_all": "LSTM·all"}
    for g, nm in lstm_name.items():
        runs = [json.load(open(os.path.join(RESULTS_DIR, f)))
                for f in sorted(os.listdir(RESULTS_DIR))
                if f.startswith(f"lstm_{g}_seed") and f.endswith(".json")]
        assert runs, f"no lstm runs for {g}"
        pl = [np.array(r["pred"]) for r in runs]
        preds[nm] = _majority_vote(pl)
        proba[nm] = np.mean([r["proba"] for r in runs], axis=0)
        for r in runs:
            m = classification_metrics(y, r["pred"], f"{nm}-s{r['seed']}")
            m["seed"] = r["seed"]; m["model_group"] = nm
            m["n_epochs"] = r["n_epochs_ran"]; m["best_epoch"] = r.get("best_epoch")
            m.update(proba_metrics(y, r["proba"], nm))
            lstm_seed_metrics.append(m)
    pd.DataFrame(lstm_seed_metrics).to_csv(
        os.path.join(RESULTS_DIR, "lstm_per_seed_metrics.csv"), index=False)

    # ── predictions.csv ──
    out = pd.DataFrame({"date": dates, "y_true": y})
    for k, v in preds.items():
        assert len(v) == T, f"{k} len {len(v)} != {T}"
        out[f"pred_{k}"] = v
    for k, v in proba.items():
        out[f"proba_{k}"] = v
    out.to_csv(os.path.join(RESULTS_DIR, "predictions.csv"), index=False)

    # ── 主指標 + macro-F1 + 區塊 bootstrap CI ──
    rows = []
    for k, p in preds.items():
        m = classification_metrics(y, p, k)
        m["macroF1"] = f1_score(y, p, average="macro", zero_division=0)
        rows.append(m)
    met = pd.DataFrame(rows)
    cis = []
    for k, p in preds.items():
        cc = block_bootstrap_ci_fast(y, p, ["DA", "BAcc", "MCC"], B=BOOT_B,
                                     block=BLOCK_LEN, seed=BOOT_SEED)
        row = {"model": k}
        for stat, (lo, hi) in cc.items():
            row[f"{stat}_ci_lo"] = lo; row[f"{stat}_ci_hi"] = hi
        cis.append(row)
    met = met.merge(pd.DataFrame(cis), on="model", how="left")
    met.to_csv(os.path.join(RESULTS_DIR, "metrics_main.csv"), index=False)

    # ── 機率預測指標（Logit + LSTM）──
    prob_rows = [proba_metrics(y, proba[k], k) for k in proba]
    pd.DataFrame(prob_rows).to_csv(os.path.join(RESULTS_DIR, "proba_metrics.csv"), index=False)

    # ── 四組消融表（家族 × 組別 → DA / MCC）──
    abl = []
    fam_map = {
        "ARIMA(X)": {"G0_price": "ARIMA", "G1_aux": "ARIMAX·aux",
                     "G2_ind": "ARIMAX·ind", "G3_all": "ARIMAX·all"},
        "Logit":    {"G0_price": "AlwaysUp", "G1_aux": "Logit·aux",
                     "G2_ind": "Logit·ind", "G3_all": "Logit·all"},
        "LSTM":     {"G0_price": "LSTM·price", "G1_aux": "LSTM·aux",
                     "G2_ind": "LSTM·ind", "G3_all": "LSTM·all"},
    }
    M = met.set_index("model")
    for fam, gm in fam_map.items():
        row = {"family": fam}
        for g, nm in gm.items():
            row[f"{g}_DA"] = float(M.loc[nm, "DA"])
            row[f"{g}_MCC"] = float(M.loc[nm, "MCC"])
        row["dDA_G2_G0"] = row["G2_ind_DA"] - row["G0_price_DA"]
        row["dDA_G3_G0"] = row["G3_all_DA"] - row["G0_price_DA"]
        abl.append(row)
    pd.DataFrame(abl).to_csv(os.path.join(RESULTS_DIR, "ablation_table.csv"), index=False)

    # ── DM + McNemar（成對）+ Holm ──
    pairs = [("ARIMA", "ARIMAX·ind"), ("ARIMA", "ARIMAX·all"),
             ("LSTM·price", "LSTM·ind"), ("LSTM·price", "LSTM·all"),
             ("ARIMAX·all", "LSTM·all"), ("Logit·all", "LSTM·all")]
    base_pairs = [(m, b) for m in ["ARIMA", "ARIMAX·all", "Logit·all", "LSTM·all"]
                  for b in ["AlwaysUp", "Momentum"]]
    dm_rows = []
    for a, b in pairs + base_pairs:
        dm, p, L = dm_test_hac(y, preds[a], preds[b])
        chi2, pm, n01, n10 = mcnemar_test(y, preds[a], preds[b])
        dm_rows.append({"pair": f"{a} vs {b}", "DM_HAC": dm, "DM_p": p, "NW_lag": L,
                        "McNemar_chi2": chi2, "McNemar_p": pm, "n01": n01, "n10": n10,
                        "family": "model" if (a, b) in pairs else "baseline"})
    dmdf = pd.DataFrame(dm_rows)
    for fam in ["model", "baseline"]:
        sub = dmdf[dmdf["family"] == fam]
        adj = holm_correction({r["pair"]: r["DM_p"] for _, r in sub.iterrows()
                               if np.isfinite(r["DM_p"])})
        dmdf.loc[dmdf["family"] == fam, "DM_p_holm"] = \
            dmdf.loc[dmdf["family"] == fam, "pair"].map(adj)
    dmdf.to_csv(os.path.join(RESULTS_DIR, "tests_dm_mcnemar.csv"), index=False)

    # ── Clark–West（巢狀連續預測：ARIMA ⊂ ARIMAX）──
    cw_rows = []
    tgt = contin["ARIMA"]["y_target"]; valid = ~np.isnan(tgt)
    for large in ["ARIMAX·ind", "ARIMAX·all"]:
        cw, pcw, L = clark_west(tgt[valid], contin["ARIMA"]["yhat"][valid],
                                contin[large]["yhat"][valid])
        cw_rows.append({"nested": f"ARIMA in {large}", "CW": cw, "CW_p_onesided": pcw, "lag": L})
    pd.DataFrame(cw_rows).to_csv(os.path.join(RESULTS_DIR, "tests_clark_west.csv"), index=False)

    # ── 等效檢定（TOST，±2pp）──
    eq_rows = []
    for k in ["ARIMA", "ARIMAX·ind", "ARIMAX·all", "Logit·all", "LSTM·price", "LSTM·all"]:
        e = equivalence_da(y, preds[k], margin=0.02, ref=0.5,
                           B=BOOT_B, block=BLOCK_LEN, seed=BOOT_SEED)
        e["model"] = k; eq_rows.append(e)
    pd.DataFrame(eq_rows).to_csv(os.path.join(RESULTS_DIR, "equivalence_tests.csv"), index=False)

    # ── MSE / Brier（分量綱清楚分離）──
    mse_rows = []
    for k in ["ARIMA", "ARIMAX·ind", "ARIMAX·all"]:
        yh = contin[k]["yhat"][valid]; tt = tgt[valid]
        mse_rows.append({"model": k, "type": "log-price MSE (連續)",
                         "value": float(np.mean((yh - tt) ** 2))})
    cur = pr["logp"][n_train:N]
    rw = cur[:-1]
    mse_rows.append({"model": "RandomWalk", "type": "log-price MSE (連續)",
                     "value": float(np.mean((rw - tgt[valid]) ** 2))})
    for k in proba:
        mse_rows.append({"model": k, "type": "Brier (機率)",
                         "value": float(np.mean((proba[k] - y) ** 2))})
    pd.DataFrame(mse_rows).to_csv(os.path.join(RESULTS_DIR, "mse_summary.csv"), index=False)

    json.dump(wf_meta, open(os.path.join(RESULTS_DIR, "wf_meta.json"), "w"),
              indent=2, ensure_ascii=False)
    print(met[["model", "DA", "BAcc", "MCC", "macroF1"]].to_string(index=False))
    print("\nASSEMBLE_DONE")


# ───────────────────────── step: backtest ─────────────────────────
def step_backtest():
    from backtest import (run_backtest, buy_and_hold, bt_metrics,
                          yearly_returns_chained, break_even_cost)
    from config import (COMMISSION_RATE, TAX_RATE_SELL, SLIPPAGE_RATE, RF_ANNUAL,
                        COMMISSION_GRID, SLIPPAGE_GRID)
    pr = _load_prep()
    d, n_train = pr["d"], pr["n_train"]
    test = d.iloc[n_train:].reset_index(drop=True)
    px = pd.Series(test["adj_close"].values, index=pd.DatetimeIndex(test["date"]))
    pdf = pd.read_csv(os.path.join(RESULTS_DIR, "predictions.csv"), parse_dates=["date"])
    buy_c  = COMMISSION_RATE + SLIPPAGE_RATE
    sell_c = COMMISSION_RATE + TAX_RATE_SELL + SLIPPAGE_RATE

    strategies = {"Buy & Hold": None, "ARIMA": "pred_ARIMA",
                  "ARIMAX·ind": "pred_ARIMAX·ind", "ARIMAX·all": "pred_ARIMAX·all",
                  "Logit·all": "pred_Logit·all",
                  "LSTM·price": "pred_LSTM·price", "LSTM·all": "pred_LSTM·all",
                  "Momentum": "pred_Momentum"}
    rows, eqs, dds, yr = [], {}, {}, {}
    for lag in (1, 0):
        for name, col in strategies.items():
            bt = (buy_and_hold(px, buy_c, sell_c) if col is None else
                  run_backtest(pdf[col].values, px, buy_c, sell_c, lag=lag))
            m = bt_metrics(bt, name, rf_annual=RF_ANNUAL)
            btg = (buy_and_hold(px, 0, 0) if col is None else
                   run_backtest(pdf[col].values, px, 0, 0, lag=lag))
            m["毛累積報酬"] = float(btg["equity"].iloc[-1] - 1)
            m["成本拖累"] = m["毛累積報酬"] - m["累積報酬"]
            m["損益平衡單邊成本"] = break_even_cost(btg["equity"].iloc[-1], bt["n_oneway"])
            m["空手日比例"] = (0.0 if col is None else float(1 - np.mean(pdf[col].values)))
            m["執行"] = "T+1收盤(可執行)" if lag == 1 else "T收盤(理想化上界)"
            rows.append(m)
            if lag == 1:
                eqs[name] = bt["equity"]; yr[name] = yearly_returns_chained(bt)
                peak = bt["equity"].cummax(); dds[name] = bt["equity"] / peak - 1
    btdf = pd.DataFrame(rows)
    btdf.to_csv(os.path.join(RESULTS_DIR, "backtest_main.csv"), index=False)
    pd.DataFrame(eqs).to_csv(os.path.join(RESULTS_DIR, "equity_curves.csv"))
    pd.DataFrame(dds).to_csv(os.path.join(RESULTS_DIR, "drawdown_curves.csv"))
    pd.DataFrame(yr).to_csv(os.path.join(RESULTS_DIR, "yearly_returns.csv"))

    # 成本敏感性
    sens = []
    for com in COMMISSION_GRID:
        for slp in SLIPPAGE_GRID:
            b, s = com + slp, com + TAX_RATE_SELL + slp
            for name, col in strategies.items():
                bt = (buy_and_hold(px, b, s) if col is None else
                      run_backtest(pdf[col].values, px, b, s, lag=1))
                m = bt_metrics(bt, name, rf_annual=RF_ANNUAL)
                m["commission"] = com; m["slippage"] = slp
                sens.append(m)
    pd.DataFrame(sens).to_csv(os.path.join(RESULTS_DIR, "backtest_cost_sensitivity.csv"), index=False)
    print(btdf[btdf["執行"].str.startswith("T+1")][
        ["策略", "累積報酬", "毛累積報酬", "成本拖累", "損益平衡單邊成本",
         "單邊成交數", "空手日比例"]].to_string(index=False))
    print("\nBACKTEST_DONE")


if __name__ == "__main__":
    step = sys.argv[1]
    {"prep": step_prep, "wf": step_wf, "lstm": step_lstm,
     "assemble": step_assemble, "backtest": step_backtest}[step]()
