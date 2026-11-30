# -*- coding: utf-8 -*-
"""models_arima.py — ARIMA / ARIMAX 走動式預測（可斷點續跑）

方法定義（如實揭露）：
  • 內生變數：log(adj_close)。
  • 走動式預測（walk-forward）：以訓練集估計參數一次，測試期逐日以
    Kalman filter `append(refit=False)` 更新狀態後做 1 步預測，
    「不重新估計參數」。此設計與論文文字一致揭露。
  • 方向判定：ŷ_{t+1} = 1( E[logP_{t+1}|F_t] > logP_t )。
  • ARIMAX：外生變數為「t 日已知」之 19 個技術指標（供預測 t+1 時使用），
    即 exog_{t+1} := X_t（落後一期，無前視偏誤）。
    ARIMA 與 ARIMAX 使用相同階數以隔離技術指標之邊際貢獻；
    另對 (1,1,1)、(2,1,2)、(3,1,3) 及 AIC 選出階數做敏感性分析。
  • 收斂警告不被忽略：每次估計檢查 mle_retvals['converged']，
    未收斂之組合會記錄並於報告中揭露。
"""
import os, json, pickle, warnings
import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller, acf, pacf
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.stats.outliers_influence import variance_inflation_factor
from config import CKPT_DIR, RESULTS_DIR


def adf_report(x, name):
    stat, p, usedlag, nobs, crit, _ = adfuller(x, autolag="AIC")
    return {"series": name, "adf_stat": float(stat), "p_value": float(p),
            "used_lag": int(usedlag), "n_obs": int(nobs),
            "crit_1pct": float(crit["1%"]), "crit_5pct": float(crit["5%"])}


def select_order_aic(y_train, d=1, max_p=3, max_q=3):
    """AIC 格點搜尋（p,q ≤ 3；d 由 ADF 檢定決定）。回傳 (order, aic表, 收斂紀錄)。"""
    rows, best, best_aic = [], None, np.inf
    for p in range(max_p + 1):
        for q in range(max_q + 1):
            if p == 0 and q == 0:
                continue
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    res = ARIMA(y_train, order=(p, d, q)).fit()
                conv = bool(res.mle_retvals.get("converged", True))
                rows.append({"order": f"({p},{d},{q})", "aic": float(res.aic),
                             "bic": float(res.bic), "converged": conv})
                if conv and res.aic < best_aic:
                    best, best_aic = (p, d, q), res.aic
            except Exception as e:
                rows.append({"order": f"({p},{d},{q})", "aic": None,
                             "bic": None, "converged": False, "error": str(e)[:80]})
    return best, rows


def residual_diagnostics(res):
    resid = res.resid[max(10, res.model.order[0] + res.model.order[2]):]
    lb = acorr_ljungbox(resid, lags=[10, 20], return_df=True)
    return {"ljungbox_lag10_p": float(lb["lb_pvalue"].iloc[0]),
            "ljungbox_lag20_p": float(lb["lb_pvalue"].iloc[1]),
            "resid_mean": float(np.mean(resid)), "resid_std": float(np.std(resid))}


def _ckpt_path(tag):
    return os.path.join(CKPT_DIR, f"wf_{tag}.pkl")


def walk_forward(tag, y_all, n_train, order, X_exog=None, chunk_sec=30):
    """走動式 1 步預測（可斷點續跑），採「決策日 t 用截至 t 日收盤資訊，預測 t→t+1」之
    嚴格對齊約定，使 preds[k] 對應測試決策日 t=n_train+k，與標籤 y[t]（=1(P_{t+1}>P_t)）
    逐一對齊（已以 oracle 單元測試驗證：完美預測之 DA=1.0）。

    參數：
      y_all : 全體 log 價格 (np.array，長度 N)。
      n_train : 訓練筆數；決策日 t = n_train … N−1，共 T_test = N − n_train 個。
      X_exog : ARIMAX 之「未落後」標準化外生特徵 (N, k)；None 則為純 ARIMA。
               線性設計約定：解釋 P_τ 之外生為 X_{τ−1}（落後一期）；
               預測 P_{t+1} 使用 exog = X_t（決策日 t 已知），無前視偏誤。
    回傳 None（未完成，需再呼叫）或 dict(preds, yhat, y_target, converged, order)。
      yhat[k]     = 對 log P_{t+1} 之點預測（t=n_train+k）。
      y_target[k] = 實際 log P_{t+1}（k < T_test−1 有值；末位 = NaN，無 t+2 價）。
    """
    import time
    t0 = time.time()
    N = len(y_all)
    T_test = N - n_train
    Xlag = None
    if X_exog is not None:
        Xlag = np.vstack([X_exog[:1], X_exog[:-1]]).astype(float)   # Xlag[τ] = X[τ−1]
    ck = _ckpt_path(tag)
    if os.path.exists(ck):
        state = pickle.load(open(ck, "rb"))
        if state.get("done"):
            return state
        fit, k, yhat = state["fit"], state["k"], state["yhat"]
        conv = state["converged"]
    else:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = ARIMA(y_all[:n_train], order=order,
                        exog=None if Xlag is None else Xlag[:n_train]).fit()
        conv = bool(fit.mle_retvals.get("converged", True))
        k, yhat = 0, []
    while k < T_test:
        t = n_train + k                      # 決策日
        # 併入決策日 t 之實際收盤（資訊更新至 t）；解釋 P_t 之外生為 X_{t−1}=Xlag[t]
        fit = fit.append([y_all[t]], refit=False,
                         exog=None if Xlag is None else Xlag[t:t + 1])
        # 預測 P_{t+1}；外生為 X_t（決策日 t 已知）
        exog_fc = None if X_exog is None else X_exog[t:t + 1]
        f = float(fit.forecast(steps=1, exog=exog_fc)[0])
        yhat.append(f)
        k += 1
        if time.time() - t0 > chunk_sec and k < T_test:
            pickle.dump({"fit": fit, "k": k, "yhat": yhat, "converged": conv,
                         "done": False}, open(ck, "wb"))
            print(f"[{tag}] checkpoint at {k}/{T_test}")
            return None
    yhat = np.array(yhat)
    # 決策日 t 之當日 log 價（P_t）：t = n_train … N−1
    cur = y_all[n_train:N]
    preds = (yhat > cur).astype(int)         # 預測 P_{t+1} > P_t → 看漲（對齊 y[t]）
    y_target = np.full(T_test, np.nan)
    y_target[:-1] = y_all[n_train + 1:N]     # 實際 log P_{t+1}
    state = {"done": True, "preds": preds, "yhat": yhat, "y_target": y_target,
             "converged": conv, "order": order}
    pickle.dump(state, open(ck, "wb"))
    print(f"[{tag}] done ({T_test} preds, converged={conv})")
    return state


def clark_west(y_true, f_small, f_large):
    """Clark–West（2007）巢狀模型預測精度檢定（適用 ARIMA ⊂ ARIMAX）。
    檢定大模型（f_large，含外生指標）是否較小的巢狀模型（f_small）有更佳之
    樣本外均方預測誤差。定義：
      f_t = (y_t − f_small_t)^2 − [(y_t − f_large_t)^2 − (f_small_t − f_large_t)^2]
    對 f_t 之均值做 HAC（Newey-West）t 檢定；單尾 H1: 大模型較佳（CW>0）。
    回傳 (CW 統計量, 單尾 p 值, lag)。
    """
    y = np.asarray(y_true, float); fs = np.asarray(f_small, float); fl = np.asarray(f_large, float)
    ft = (y - fs) ** 2 - ((y - fl) ** 2 - (fs - fl) ** 2)
    T = len(ft); fbar = ft.mean()
    L = int(np.floor(1.5 * T ** (1 / 3)))
    fc = ft - fbar
    s = np.mean(fc * fc)
    for k in range(1, L + 1):
        s += 2 * (1 - k / (L + 1)) * np.mean(fc[k:] * fc[:-k])
    if s <= 1e-18:
        return np.nan, np.nan, L
    cw = fbar / np.sqrt(s / T)
    from scipy import stats as _st
    p = float(_st.norm.sf(cw))          # 單尾（大模型較佳）
    return float(cw), p, L


def vif_table(X: pd.DataFrame) -> pd.DataFrame:
    Xc = (X - X.mean()) / X.std(ddof=0)
    Xc = Xc.assign(_const=1.0)
    rows = []
    for i, c in enumerate(X.columns):
        rows.append({"feature": c,
                     "VIF": float(variance_inflation_factor(Xc.values, i))})
    return pd.DataFrame(rows)
