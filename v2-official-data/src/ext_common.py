# -*- coding: utf-8 -*-
"""ext_common.py — 延伸分析共用工具（保留期、開盤成交、SPA 等）"""
import os, json, warnings
import numpy as np, pandas as pd
from scipy import stats
from config import DATA_DIR, RESULTS_DIR, CKPT_DIR, LOOKBACK
from features import add_features, FEATURE_COLS, exog_cols_for, lstm_cols_for

warnings.filterwarnings("ignore")
EXT_CSV = os.path.join(DATA_DIR, "0050_daily_2010_2026_ext.csv")
GROUPS = ["G0_price", "G1_aux", "G2_ind", "G3_all"]
HOLDOUT_START = pd.Timestamp("2025-01-02")
_meta = json.load(open(os.path.join(RESULTS_DIR, "prep_meta.json")))
N_TRAIN, N_MAIN = _meta["n_train"], _meta["n"]   # 訓練集筆數；主研究全部有效樣本筆數


def build_ext():
    raw = pd.read_csv(EXT_CSV, parse_dates=["date"])
    d = add_features(raw[["date", "close", "adj_close", "volume"]])
    d["adj_open"] = raw["adj_open"].values
    d = d.dropna(subset=FEATURE_COLS)
    d = d.dropna(subset=["y"]).reset_index(drop=True)
    d["y"] = d["y"].astype(int)
    return d


def standardize(d, n_fit):
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler
    tr = d.iloc[:n_fit]
    imp = SimpleImputer(strategy="median").fit(tr[FEATURE_COLS])
    sc = StandardScaler().fit(imp.transform(tr[FEATURE_COLS]))
    X = sc.transform(imp.transform(d[FEATURE_COLS])).astype(np.float32)
    lr = d["logret"].fillna(0.0).values.reshape(-1, 1)
    sl = StandardScaler().fit(lr[:n_fit])
    return X, sl.transform(lr).astype(np.float32)


CI = {c: i for i, c in enumerate(FEATURE_COLS)}


def exog(X, g):
    cols = exog_cols_for(g)
    return None if not cols else X[:, [CI[c] for c in cols]].astype(float)


def lstm_input(X, lrs, g):
    idx = [CI[c] for c in lstm_cols_for(g)]
    feat = X[:, idx] if idx else np.empty((len(X), 0), np.float32)
    return np.hstack([lrs, feat]).astype(np.float32)


def arima_path(logp, n_fit, start, order, X=None):
    """以前 n_fit 筆估計參數（固定），自決策日 start 起逐日更新狀態做一步預測，直到最後一筆。
    回傳 (preds, yhat, converged)，長度 = N − start。"""
    from statsmodels.tsa.arima.model import ARIMA
    Xlag = None if X is None else np.vstack([X[:1], X[:-1]])
    fit = ARIMA(logp[:n_fit], order=order, exog=None if X is None else Xlag[:n_fit]).fit()
    conv = bool(fit.mle_retvals.get("converged", True))
    if start > n_fit:   # 先將 n_fit..start-1 之觀測併入狀態
        fit = fit.append(logp[n_fit:start], refit=False,
                         exog=None if X is None else Xlag[n_fit:start])
    yh = []
    for t in range(start, len(logp)):
        fit = fit.append([logp[t]], refit=False, exog=None if X is None else Xlag[t:t + 1])
        yh.append(float(fit.forecast(1, exog=None if X is None else X[t:t + 1])[0]))
    yh = np.array(yh)
    return (yh > logp[start:]).astype(int), yh, conv


def seq(X, lookback=LOOKBACK):
    return np.stack([X[i - lookback + 1:i + 1] for i in range(lookback - 1, len(X))]).astype(np.float32)


def majority(pl):
    s = np.sum(pl, axis=0)
    return (s * 2 >= len(pl)).astype(int)


def pt_test(y, p):
    y = np.asarray(y, float); p = np.asarray(p, float)
    n = len(y); Py = y.mean(); Px = p.mean(); Pa = np.mean(y == p)
    Ps = Py * Px + (1 - Py) * (1 - Px)
    vP = Ps * (1 - Ps) / n
    vPs = ((2*Py-1)**2*Px*(1-Px))/n + ((2*Px-1)**2*Py*(1-Py))/n + 4*Py*Px*(1-Py)*(1-Px)/n**2
    den = vP - vPs
    if den <= 0 or Px in (0, 1):
        return Pa, Px, Ps, np.nan, np.nan
    st = (Pa - Ps) / np.sqrt(den)
    return Pa, Px, Ps, float(st), float(stats.norm.sf(st))


def run_positions(pos, px, buy_c, sell_c):
    """pos[k] 為區間 px[k]→px[k+1] 之部位；成交於區間起點價格。回傳 (equity, n_oneway)。"""
    p = np.asarray(px, float); T = len(p)
    eq = np.empty(T); e = 1.0; prev = 0; n = 0; eq[0] = e
    for t in range(T - 1):
        if pos[t] != prev:
            e *= (1 - buy_c) if pos[t] == 1 else (1 - sell_c); n += 1; prev = pos[t]
        if pos[t] == 1:
            e *= p[t + 1] / p[t]
        eq[t + 1] = e
    if prev == 1:
        e *= (1 - sell_c); n += 1; eq[-1] = e
    return eq, n


def eq_metrics(eq, n, rf=0.01):
    eq = pd.Series(eq); r = eq.pct_change().dropna()
    tot = float(eq.iloc[-1] - 1); T = len(eq) - 1
    ex = r - rf / 252
    return {"net": tot, "CAGR": (1 + tot) ** (252 / T) - 1,
            "Sharpe": float(ex.mean() / ex.std(ddof=1) * np.sqrt(252)) if ex.std() > 0 else np.nan,
            "MDD": float((eq / eq.cummax() - 1).min()), "n_oneway": n}


def break_even(G, n):
    return 0.0 if (n <= 0 or G <= 1) else 1 - G ** (-1.0 / n)
