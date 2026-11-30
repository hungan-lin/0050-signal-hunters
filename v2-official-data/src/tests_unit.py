# -*- coding: utf-8 -*-
"""tests_unit.py — 關鍵邏輯單元測試（日期對齊、資料外洩、成本、平倉、指標數）"""
import os, json, pickle
import numpy as np
import pandas as pd
from config import RESULTS_DIR, CKPT_DIR, FROZEN_CSV
from features import build_dataset, FEATURE_COLS, add_features

PASS = []


def check(name, cond):
    PASS.append((name, bool(cond)))
    print(("PASS" if cond else "FAIL"), name)


def test_feature_count():
    check("特徵數 = 19 且無重複", len(FEATURE_COLS) == 19 == len(set(FEATURE_COLS)))


def test_label_alignment():
    d, _ = build_dataset(FROZEN_CSV)
    c = d["adj_close"].values
    y = d["y"].values
    ok = all(y[t] == int(c[t + 1] > c[t]) for t in range(0, len(d) - 1, 37))
    check("標籤 y_t = 1(P_{t+1} > P_t) 逐點抽驗", ok)


def test_no_lookahead_features():
    """特徵僅用 t 日及以前：截斷未來資料後重算，t 日特徵值不變。"""
    raw = pd.read_csv(FROZEN_CSV, parse_dates=["date"])
    full = add_features(raw)
    t = 1500
    trunc = add_features(raw.iloc[: t + 1])
    a = full.iloc[t][FEATURE_COLS].astype(float).values
    b = trunc.iloc[t][FEATURE_COLS].astype(float).values
    check("特徵無前視（截斷重算一致）", np.allclose(a, b, rtol=1e-10, equal_nan=True))


def test_common_index():
    pr = pickle.load(open(os.path.join(CKPT_DIR, "prep.pkl"), "rb"))
    d, n_train = pr["d"], pr["n_train"]
    T = len(d) - n_train
    p = pd.read_csv(os.path.join(RESULTS_DIR, "predictions.csv"), parse_dates=["date"])
    check("predictions.csv 長度 = 測試集長度", len(p) == T)
    check("predictions.csv 日期 = 測試集日期",
          (p["date"].values == d["date"].iloc[n_train:].values).all())
    pred_cols = [c for c in p.columns if c.startswith("pred_")]
    check("全部模型與基準線共用同一日期索引（無缺值）",
          p[pred_cols].notna().all().all())
    check("y_true 與資料集標籤一致",
          (p["y_true"].values == d["y"].iloc[n_train:].values).all())


def test_arima_alignment():
    """ARIMA 一步預測：決策日 t=n_train 併入當日收盤後預測 t+1，方向須與保存之第一筆預測一致。"""
    from statsmodels.tsa.arima.model import ARIMA
    import warnings
    pr = pickle.load(open(os.path.join(CKPT_DIR, "prep.pkl"), "rb"))
    logp, n = pr["logp"], pr["n_train"]
    st = pickle.load(open(os.path.join(CKPT_DIR, "wf_arima_G0.pkl"), "rb"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = ARIMA(logp[:n], order=tuple(pr["best_order"])).fit().append([logp[n]], refit=False)
    f0 = float(fit.forecast(1)[0])
    check("ARIMA 第一筆預測可由訓練集＋決策日收盤重現", st["preds"][0] == int(f0 > logp[n]))


def test_arimax_no_leakage():
    """ARIMAX：解釋 P_t 之外生為 X_{t-1}；預測 P_{t+1} 使用 X_t（決策日已知），重現第一筆預測。"""
    from statsmodels.tsa.arima.model import ARIMA
    from run_all import _group_exog
    import warnings
    pr = pickle.load(open(os.path.join(CKPT_DIR, "prep.pkl"), "rb"))
    logp, n = pr["logp"], pr["n_train"]
    X = _group_exog(pr, "G2_ind").astype(float)
    Xlag = np.vstack([X[:1], X[:-1]])
    st = pickle.load(open(os.path.join(CKPT_DIR, "wf_ax_G2_ind.pkl"), "rb"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = ARIMA(logp[:n], order=tuple(pr["best_order"]), exog=Xlag[:n]).fit()
        fit = fit.append([logp[n]], refit=False, exog=Xlag[n:n + 1])
    f0 = float(fit.forecast(1, exog=X[n:n + 1])[0])
    check("ARIMAX 外生變數落後一期且第一筆預測可重現",
          np.allclose(Xlag[1:], X[:-1]) and abs(f0 - st["yhat"][0]) < 1e-8)


def test_lstm_sequence():
    from model_lstm import make_sequences
    X = np.arange(50, dtype=float).reshape(-1, 1)
    y = np.arange(50, dtype=float)
    Xs, ys, idx = make_sequences(X, y, lookback=5)
    check("LSTM 序列含 t 日（X[t-L+1..t] → y_t）",
          Xs[0][-1, 0] == 4 and ys[0] == 4 and idx[0] == 4 and len(Xs) == 46)


def test_backtest_costs():
    from backtest import run_backtest, buy_and_hold
    px = pd.Series([100.0, 100.0, 110.0, 110.0, 121.0], index=pd.date_range("2024-01-01", periods=5))
    bt = buy_and_hold(px, 0.01, 0.02)          # 窗口自第 2 日起：100→110→110→121
    expect = (1 - 0.01) * (121 / 100) * (1 - 0.02)
    check("乘法成本與期末平倉（買進持有）", np.isclose(bt["equity"].iloc[-1], expect) and bt["n_oneway"] == 2)
    bt0 = run_backtest(np.zeros(5, dtype=int), px, 0.01, 0.02, lag=0)
    check("全空手策略權益恆為 1 且無交易", np.allclose(bt0["equity"].values, 1.0) and bt0["n_oneway"] == 0)
    bt2 = run_backtest(np.array([0, 1, 0, 1, 0]), px, 0.0, 0.0, lag=0)
    check("單邊成交次數計算正確", bt2["n_oneway"] == 4)


def test_execution_lag():
    """lag=0：t 日訊號承接 t→t+1 報酬；lag=1：延遲一日。"""
    from backtest import run_backtest
    px = pd.Series([100.0, 100.0, 100.0, 150.0], index=pd.date_range("2024-01-01", periods=4))
    sig = np.array([0, 1, 1, 0])     # 索引 2 之訊號看多 → lag=0 承接索引 2→3 之 +50%
    e0 = run_backtest(sig, px, 0.0, 0.0, lag=0)["equity"].iloc[-1]
    sig1 = np.array([0, 1, 0, 0])    # 索引 1 之訊號 → lag=1 於索引 2 收盤進場，承接索引 2→3
    e1 = run_backtest(sig1, px, 0.0, 0.0, lag=1)["equity"].iloc[-1]
    check("成交時點 lag=0／lag=1 之報酬區間正確", np.isclose(e0, 1.5) and np.isclose(e1, 1.5))


if __name__ == "__main__":
    for fn in [test_feature_count, test_label_alignment, test_no_lookahead_features,
               test_common_index, test_arima_alignment, test_arimax_no_leakage,
               test_lstm_sequence, test_backtest_costs, test_execution_lag]:
        fn()
    n_fail = sum(1 for _, ok in PASS if not ok)
    json.dump([{"test": n, "pass": ok} for n, ok in PASS],
              open(os.path.join(RESULTS_DIR, "unit_tests.json"), "w"),
              indent=2, ensure_ascii=False)
    print(f"\n{len(PASS) - n_fail}/{len(PASS)} tests passed")
    raise SystemExit(1 if n_fail else 0)
