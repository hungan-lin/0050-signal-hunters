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
    """ARIMA 走動式：第 k 筆預測必須「只用測試集第 k 日以前的價格」。
    重新以子樣本擬合並預測第一筆，方向須與保存之預測一致。"""
    from statsmodels.tsa.arima.model import ARIMA
    import warnings
    pr = pickle.load(open(os.path.join(CKPT_DIR, "prep.pkl"), "rb"))
    logp, n_train = pr["logp"], pr["n_train"]
    st = pickle.load(open(os.path.join(CKPT_DIR, "wf_arima_best.pkl"), "rb"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = ARIMA(logp[:n_train], order=tuple(pr["best_order"])).fit()
    f0 = float(fit.forecast(1)[0])
    check("ARIMA 首筆預測可重現且僅用訓練資料",
          st["preds"][0] == int(f0 > logp[n_train - 1]))


def test_arimax_no_leakage():
    """exog_lag[t] 必須等於 X[t-1]（預測 t+1 只用 t 日指標）。"""
    pr = pickle.load(open(os.path.join(CKPT_DIR, "prep.pkl"), "rb"))
    X_all = np.vstack([pr["Xax_train"], pr["Xax_test"]]).astype(float)
    ex = pr["exog_lag"]
    check("ARIMAX 外生變數已落後一期（無前視）",
          np.allclose(ex[1:], X_all[:-1]) and np.allclose(ex[0], X_all[0]))


def test_lstm_sequence():
    from model_lstm import make_sequences
    X = np.arange(50, dtype=float).reshape(-1, 1)
    y = np.arange(50, dtype=float)
    Xs, ys, idx = make_sequences(X, y, lookback=5)
    check("LSTM 序列含 t 日（X[t-L+1..t] → y_t）",
          Xs[0][-1, 0] == 4 and ys[0] == 4 and idx[0] == 4 and len(Xs) == 46)


def test_backtest_costs():
    from backtest import run_backtest, buy_and_hold
    px = pd.Series([100.0, 100.0, 110.0, 110.0, 121.0],
                   index=pd.date_range("2024-01-01", periods=5))
    # 全程持有：lag=1 → 於第2天(i=1)收盤買進，期末平倉
    bt = buy_and_hold(px, buy_cost=0.01, sell_cost=0.02)
    expect = (1 - 0.01) * (110 / 100) * (121 / 110) * (1 - 0.02)
    check("乘法成本 + 期末強制平倉（B&H）", np.isclose(bt["equity"].iloc[-1], expect))
    check("B&H 買賣各一次", bt["n_buy"] == 1 and bt["n_sell"] == 1)
    # 訊號全 0：永不進場
    bt0 = run_backtest(np.zeros(5, dtype=int), px, 0.01, 0.02, lag=1)
    check("全空手策略權益恆為 1", np.allclose(bt0["equity"].values, 1.0))
    # 單邊/來回計數
    sig = np.array([1, 0, 1, 0, 0])
    bt2 = run_backtest(sig, px, 0.0, 0.0, lag=1)
    check("交易次數分類正確（買/賣/單邊/來回）",
          bt2["n_buy"] == 2 and bt2["n_sell"] == 2
          and bt2["n_oneway"] == 4 and bt2["n_roundtrip"] == 2)


def test_execution_lag():
    """lag=1：第 i 日收盤執行 i-1 日訊號 → 部位承接 i+1 日報酬。"""
    from backtest import run_backtest
    px = pd.Series([100.0, 100.0, 100.0, 150.0],
                   index=pd.date_range("2024-01-01", periods=4))
    sig = np.array([0, 1, 0, 0])   # 第2日(索引1)收盤後看多
    bt = run_backtest(sig, px, 0.0, 0.0, lag=1)
    # 索引1訊號 → 第3日(索引2)收盤買進 → 吃到第4日 +50% → 期末平倉
    check("執行延遲 lag=1 邏輯正確", np.isclose(bt["equity"].iloc[-1], 1.5))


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
