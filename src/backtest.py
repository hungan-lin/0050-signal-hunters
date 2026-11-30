# -*- coding: utf-8 -*-
"""backtest.py — 含成本回測（乘法權益曲線、期末強制平倉、雙執行時點）

時間順序定義（以調整後收盤價計算之總報酬口徑）：
  • 訊號 s_t：於 t 日收盤後，僅用 t 日及以前資訊產生（= 模型對 t→t+1 方向之預測）。
  • 主要（可執行）版本 lag=1：最快於 t+1 日收盤以市價單成交
    → 部位自 t+1 收盤起持有，承接 t+2 日報酬。
  • 理想化版本 lag=0：假設可於 t 日收盤同價成交（文獻常用之上界，僅供對照）。
  • 成本為乘法扣除：買進 equity×(1−買進成本)、賣出 equity×(1−賣出成本)。
  • Buy & Hold：期初買進、期末賣出，同樣扣除成本。
  • 測試期末所有仍持有部位強制平倉（計入賣出成本）。
"""
import numpy as np
import pandas as pd


def run_backtest(signals: np.ndarray, adj_close: pd.Series,
                 buy_cost: float, sell_cost: float, lag: int = 1):
    """
    signals: 與 adj_close 同長度之 0/1 陣列，signals[i] 於第 i 日收盤後產生。
    adj_close: 測試期調整後收盤價（index 為日期）。
    回傳 dict：equity（每日權益，含現金日）、daily_ret、trades 統計。
    """
    px = adj_close.values.astype(float)
    n = len(px)
    equity = np.ones(n)
    pos = 0
    n_buy = n_sell = 0
    eq = 1.0
    for i in range(1, n):
        # 部位在第 i 日的市場報酬（前一日收盤→當日收盤）
        r = px[i] / px[i - 1] - 1
        if pos == 1:
            eq *= (1 + r)
        # 收盤時依「lag 日前產生之訊號」調整部位（在第 i 日收盤執行）
        j = i - lag                     # 使用 j 日收盤後產生之訊號
        if j >= 0:
            target = int(signals[j])
            if target != pos:
                if target == 1:
                    eq *= (1 - buy_cost);  n_buy += 1
                else:
                    eq *= (1 - sell_cost); n_sell += 1
                pos = target
        equity[i] = eq
    # 期末強制平倉
    if pos == 1:
        eq *= (1 - sell_cost); n_sell += 1
        equity[-1] = eq
    daily_ret = pd.Series(equity, index=adj_close.index).pct_change().fillna(0.0)
    return {"equity": pd.Series(equity, index=adj_close.index),
            "daily_ret": daily_ret,
            "n_buy": n_buy, "n_sell": n_sell,
            "n_oneway": n_buy + n_sell,
            "n_roundtrip": min(n_buy, n_sell)}


def buy_and_hold(adj_close: pd.Series, buy_cost: float, sell_cost: float):
    sig = np.ones(len(adj_close), dtype=int)
    # B&H 於期初第一個可執行日買進：用 lag=1 與策略一致
    return run_backtest(sig, adj_close, buy_cost, sell_cost, lag=1)


def bt_metrics(bt: dict, label: str, rf_annual: float = 0.01, ann: int = 252):
    eq = bt["equity"].values
    ret = bt["daily_ret"].values
    n = len(ret)
    cum = eq[-1] - 1
    years = n / ann
    cagr = (eq[-1]) ** (1 / years) - 1 if eq[-1] > 0 else -1.0
    rf_d = (1 + rf_annual) ** (1 / ann) - 1
    ex = ret - rf_d
    sharpe = ex.mean() / (ret.std(ddof=1) + 1e-12) * np.sqrt(ann)
    peak = np.maximum.accumulate(eq)
    mdd = float(np.min(eq / peak - 1))
    turnover = bt["n_oneway"] / years
    return {"策略": label, "累積報酬": cum, "CAGR": cagr, "Sharpe": sharpe,
            "最大回撤": mdd, "買進次數": bt["n_buy"], "賣出次數": bt["n_sell"],
            "單邊成交數": bt["n_oneway"], "完整來回次數": bt["n_roundtrip"],
            "年均單邊換手": turnover}


def yearly_returns(bt: dict) -> pd.Series:
    eq = bt["equity"]
    y = eq.groupby(eq.index.year).agg(lambda s: s.iloc[-1] / s.iloc[0] - 1)
    return y


def yearly_returns_chained(bt: dict) -> pd.Series:
    """逐年報酬（可複利回全期）：年報酬 = 年末權益 / 前一年末權益 − 1，
    首年基準 = 期初權益 1.0。由電望鏡性質，各年報酬連乘 = 全期累積報酬，
    修正舊版 yearly_returns 因忽略跨年邊界日報酬而無法對帳（表 5-6↔5-5）之問題。
    """
    eq = bt["equity"]
    year_end = eq.groupby(eq.index.year).last()
    prev = year_end.shift(1)
    prev.iloc[0] = 1.0
    return year_end / prev - 1.0


def break_even_cost(gross_final_equity: float, n_oneway: int) -> float:
    """損益平衡單邊成本 c*：使毛權益乘數 G 之淨值歸零（G·(1−c)^n = 1）。
    回傳 c* = 1 − G^(−1/n)。G≤1（毛報酬已為負）或無交易時回傳 0。
    可與實際假設之單邊成本比較，回答『成本降到多少策略才不虧』。
    """
    if n_oneway <= 0 or gross_final_equity <= 1.0:
        return 0.0
    return float(1.0 - gross_final_equity ** (-1.0 / n_oneway))
