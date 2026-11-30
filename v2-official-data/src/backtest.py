# -*- coding: utf-8 -*-
"""backtest.py — 含成本回測（乘法扣除）
（原壓縮檔未附此檔；依論文第 4.5 節之定義重建，並以論文表 5-5／5-7 之數值逐一對帳驗證。）
部位規則：pos 為各持有區間 (t→t+1) 之部位，窗口自評估期第 2 日起。
  lag=0：持有 signal[t]（t 日收盤／盤後定價成交）
  lag=1：持有 signal[t−1]（延遲一日，t+1 收盤成交）
成交於區間起點之收盤價；期末若仍持有則賣出平倉。成本以百分比乘法自權益扣除。
"""
import numpy as np
import pandas as pd


def _run(pos, px, buy_c, sell_c):
    p = np.asarray(px, float); T = len(p)
    eq = np.empty(T); e = 1.0; prev = 0; n = 0
    eq[0] = e
    for t in range(T - 1):
        if pos[t] != prev:
            e *= (1 - buy_c) if pos[t] == 1 else (1 - sell_c); n += 1; prev = pos[t]
        if pos[t] == 1:
            e *= p[t + 1] / p[t]
        eq[t + 1] = e
    if prev == 1:
        e *= (1 - sell_c); n += 1; eq[-1] = e
    return eq, n


def run_backtest(signal, px, buy_c, sell_c, lag=1):
    """回測窗口自評估期第 2 日（索引 1）起算，使兩種成交時點與買進持有使用相同之報酬區間。
    lag=0：區間 (t→t+1) 持有 signal[t]；lag=1：持有 signal[t−1]。"""
    s = np.asarray(signal, int); T = len(s)
    if lag == 0:
        pos = s[1:T - 1]
    else:
        pos = s[0:T - 2]
    pxw = px.iloc[1:]
    eq, n = _run(pos, pxw, buy_c, sell_c)
    return {"equity": pd.Series(eq, index=pxw.index), "n_oneway": n, "pos": pos}


def buy_and_hold(px, buy_c, sell_c):
    pxw = px.iloc[1:]
    pos = np.ones(len(pxw) - 1, int)
    eq, n = _run(pos, pxw, buy_c, sell_c)
    return {"equity": pd.Series(eq, index=pxw.index), "n_oneway": n, "pos": pos}


def bt_metrics(bt, name, rf_annual=0.01):
    eq = bt["equity"]; r = eq.pct_change().dropna()
    tot = float(eq.iloc[-1] - 1); n = len(eq) - 1
    cagr = (1 + tot) ** (252 / n) - 1
    ex = r - rf_annual / 252
    sharpe = float(ex.mean() / ex.std(ddof=1) * np.sqrt(252)) if ex.std() > 0 else np.nan
    mdd = float((eq / eq.cummax() - 1).min())
    return {"策略": name, "累積報酬": tot, "CAGR": cagr, "Sharpe": sharpe,
            "最大回撤": mdd, "單邊成交數": bt["n_oneway"]}


def yearly_returns_chained(bt):
    eq = bt["equity"]; out = {}; prev = 1.0
    for y, g in eq.groupby(eq.index.year):
        out[y] = g.iloc[-1] / prev - 1; prev = g.iloc[-1]
    return pd.Series(out)


def break_even_cost(G, n):
    if n <= 0 or G <= 1:
        return 0.0
    return 1 - G ** (-1.0 / n)
