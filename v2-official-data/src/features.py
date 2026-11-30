# -*- coding: utf-8 -*-
"""features.py — 特徵工程與標籤（19 個技術指標特徵，全部僅用 t 日及以前資訊）

價格口徑：全部特徵與標籤均以「調整後收盤價 adj_close」計算（反映股利再投資）。
為確保定態性與跨期可比性，價格水準類指標一律轉為相對變數（比值或除以價格）。

特徵清單（19 個，與論文表 3-1 一一對應）：
  趨勢 (5)：ma5_rel, ma10_rel, ma20_rel, ema12_rel, ema26_rel
            = adj_close / MA(或EMA) − 1
  動能 (4)：macd_n, macd_signal_n, macd_hist_n（均除以 adj_close）, rsi_14
  布林通道 (4)：bb_upper_rel, bb_lower_rel（相對價差）, bb_width_n, bb_pct
  報酬與波動 (3)：ret_1, ret_5, vol_10
  成交量 (3)：vol_ratio_5, vol_ratio_20, vol_chg_1

標籤：y_t = 1( adj_close_{t+1} > adj_close_t )，即「用 t 日及以前資訊預測 t+1 日方向」。
最後一列（無 t+1 價格）刪除。
"""
import numpy as np
import pandas as pd

FEATURE_COLS = [
    "ma5_rel", "ma10_rel", "ma20_rel", "ema12_rel", "ema26_rel",
    "macd_n", "macd_signal_n", "macd_hist_n", "rsi_14",
    "bb_upper_rel", "bb_lower_rel", "bb_width_n", "bb_pct",
    "ret_1", "ret_5", "vol_10",
    "vol_ratio_5", "vol_ratio_20", "vol_chg_1",
]


# ── P0-3 四組消融特徵定義 ─────────────────────────────────────────
# 為乾淨歸因「技術指標的邊際效果」，將 19 個特徵分為兩類：
#   （A）六類「純技術指標」（研究問題一的處理組，共 16 欄）
INDICATOR_COLS = [
    "ma5_rel", "ma10_rel", "ma20_rel", "ema12_rel", "ema26_rel",   # SMA/EMA 趨勢
    "macd_n", "macd_signal_n", "macd_hist_n",                      # MACD 動能
    "rsi_14",                                                       # RSI 動能
    "bb_upper_rel", "bb_lower_rel", "bb_width_n", "bb_pct",         # 布林通道
    "vol_ratio_5", "vol_ratio_20", "vol_chg_1",                    # 成交量
]
#   （B）輔助報酬／波動特徵（屬「價格動態」而非技術指標，共 3 欄）
AUX_RET_COLS = ["ret_1", "ret_5", "vol_10"]

# 四組消融（G0→G3），三種模型家族（ARIMA/ARIMAX、Logit、LSTM）共用同一分組：
#   G0 價格基準：無外生特徵（僅價格/報酬動態）
#   G1 輔助報酬特徵：ret_1, ret_5, vol_10
#   G2 六類技術指標：16 欄純指標  ← 研究問題一「指標邊際效果」的乾淨處理組
#   G3 輔助＋指標：全部 19 欄（＝舊版 ARIMAX 之污染處理組）
FEATURE_GROUPS = {
    "G0_price": [],
    "G1_aux":   AUX_RET_COLS,
    "G2_ind":   INDICATOR_COLS,
    "G3_all":   AUX_RET_COLS + INDICATOR_COLS,
}
GROUP_LABEL = {"G0_price": "價格基準", "G1_aux": "輔助報酬特徵",
               "G2_ind": "六類技術指標", "G3_all": "輔助＋指標"}

# 完全共線之衍生特徵（迴歸係數不可識別）：
#   macd_hist_n = macd_n − macd_signal_n；bb_width_n = bb_upper_rel − bb_lower_rel
# ARIMAX / Logit 之線性設計於「含這些欄位的組別」中一律排除之（LSTM 為非線性，保留完整欄位）。
COLLINEAR_DROP = ("macd_hist_n", "bb_width_n")


def exog_cols_for(group_key: str):
    """回傳某組別供『線性模型（ARIMAX/Logit）』使用之外生欄位（去除完全共線欄）。"""
    return [c for c in FEATURE_GROUPS[group_key] if c not in COLLINEAR_DROP]


def lstm_cols_for(group_key: str):
    """回傳某組別供 LSTM 使用之欄位（保留完整欄位；價格動態通道另加 logret）。"""
    return list(FEATURE_GROUPS[group_key])


# 向後相容：舊 ARIMAX 主結果 = G3（全部 19 欄，去共線）
ARIMAX_EXOG_COLS = exog_cols_for("G3_all")


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    c = d["adj_close"].astype(float)

    ma5, ma10, ma20 = (c.rolling(w, min_periods=w).mean() for w in (5, 10, 20))
    d["ma5_rel"]  = c / ma5 - 1
    d["ma10_rel"] = c / ma10 - 1
    d["ma20_rel"] = c / ma20 - 1

    ema12 = c.ewm(span=12, adjust=False).mean()
    ema26 = c.ewm(span=26, adjust=False).mean()
    d["ema12_rel"] = c / ema12 - 1
    d["ema26_rel"] = c / ema26 - 1

    macd = ema12 - ema26
    sig  = macd.ewm(span=9, adjust=False).mean()
    d["macd_n"]        = macd / c
    d["macd_signal_n"] = sig / c
    d["macd_hist_n"]   = (macd - sig) / c

    delta = c.diff()
    gain  = delta.where(delta > 0, 0.0).rolling(14, min_periods=14).mean()
    loss  = (-delta).where(delta < 0, 0.0).rolling(14, min_periods=14).mean()
    d["rsi_14"] = 100 - 100 / (1 + gain / (loss + 1e-12))

    std20 = c.rolling(20, min_periods=20).std()
    upper, lower = ma20 + 2 * std20, ma20 - 2 * std20
    d["bb_upper_rel"] = upper / c - 1
    d["bb_lower_rel"] = lower / c - 1
    d["bb_width_n"]   = (upper - lower) / c
    d["bb_pct"]       = (c - lower) / (upper - lower + 1e-12)

    d["ret_1"]  = c.pct_change(1)
    d["ret_5"]  = c.pct_change(5)
    d["vol_10"] = d["ret_1"].rolling(10, min_periods=10).std()

    # 定態價格動態通道（P0-4）：對數報酬 logret_t = logP_t − logP_{t-1}（t 日可知）
    # LSTM 以此取代舊版「標準化對數價格水準」，避免非定態外推與尺度漂移。
    d["logret"] = np.log(c) - np.log(c.shift(1))

    v = d["volume"].astype(float)
    d["vol_ratio_5"]  = v / v.rolling(5,  min_periods=5).mean() - 1
    d["vol_ratio_20"] = v / v.rolling(20, min_periods=20).mean() - 1
    d["vol_chg_1"]    = np.log(v) - np.log(v.shift(1))

    # 標籤：t 日資訊 → 預測 t+1 方向；最後一列無 t+1 價格 → NaN（將被刪除）
    nxt = c.shift(-1)
    d["y"] = np.where(nxt.notna(), (nxt > c).astype(float), np.nan)
    return d


def build_dataset(frozen_csv: str):
    """回傳清洗後 DataFrame（含 date, adj_close, close, 19 特徵, y），
    以及樣本數統計 dict。"""
    raw = pd.read_csv(frozen_csv, parse_dates=["date"])
    n_raw = len(raw)
    d = add_features(raw)
    n_warmup = int(d[FEATURE_COLS].isna().any(axis=1).sum())      # 暖機期
    d = d.dropna(subset=FEATURE_COLS)
    n_tail = int(d["y"].isna().sum())                             # 標籤尾端
    d = d.dropna(subset=["y"]).reset_index(drop=True)
    d["y"] = d["y"].astype(int)
    stats = {"n_raw": n_raw, "n_warmup_dropped": n_warmup,
             "n_label_tail_dropped": n_tail, "n_final": len(d)}
    return d, stats
