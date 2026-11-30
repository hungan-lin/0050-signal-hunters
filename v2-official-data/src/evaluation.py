# -*- coding: utf-8 -*-
"""evaluation.py — 分類評估、統計檢定（DM-HAC / McNemar / 區塊 bootstrap / Holm）"""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             matthews_corrcoef, precision_score, recall_score,
                             f1_score, confusion_matrix)


def classification_metrics(y, p, name):
    y = np.asarray(y).astype(int); p = np.asarray(p).astype(int)
    cm = confusion_matrix(y, p, labels=[0, 1])
    return {
        "model": name,
        "n": len(y),
        "DA": accuracy_score(y, p),
        "BAcc": balanced_accuracy_score(y, p),
        "MCC": matthews_corrcoef(y, p),
        "Precision": precision_score(y, p, zero_division=0),
        "Recall": recall_score(y, p, zero_division=0),
        "F1": f1_score(y, p, zero_division=0),
        "TN": int(cm[0, 0]), "FP": int(cm[0, 1]),
        "FN": int(cm[1, 0]), "TP": int(cm[1, 1]),
    }


# ── Diebold–Mariano（HAC / Newey-West 長期變異數 + Harvey 小樣本修正）──
def dm_test_hac(y, p1, p2, h: int = 1):
    """0/1 損失之 DM 檢定。
    d_t = loss1_t − loss2_t；var 用 Newey-West（Bartlett 核，lag = 1.5*T^(1/3)）。
    對 1 步預測 h=1，理論上 d_t 可能仍有序列相關（模型狀態延續），故仍用 HAC。
    回傳 (DM*, p 值, lag)。DM* 為 Harvey-Leybourne-Newbold 小樣本修正後統計量。
    """
    y = np.asarray(y); e1 = (y != np.asarray(p1)).astype(float)
    e2 = (y != np.asarray(p2)).astype(float)
    d = e1 - e2
    T = len(d)
    dbar = d.mean()
    L = int(np.floor(1.5 * T ** (1 / 3)))
    dc = d - dbar
    g0 = np.mean(dc * dc)
    s = g0
    for k in range(1, L + 1):
        gk = np.mean(dc[k:] * dc[:-k])
        s += 2 * (1 - k / (L + 1)) * gk
    if s <= 1e-12:
        return np.nan, np.nan, L
    dm = dbar / np.sqrt(s / T)
    # Harvey et al. (1997) 修正
    corr = np.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
    dm_star = dm * corr
    p = 2 * stats.t.sf(abs(dm_star), df=T - 1)
    return float(dm_star), float(p), L


def mcnemar_test(y, p1, p2):
    """McNemar 檢定（連續性校正卡方；n01/n10 小時用精確二項）。"""
    y = np.asarray(y)
    c1 = (np.asarray(p1) == y); c2 = (np.asarray(p2) == y)
    n01 = int(np.sum(~c1 & c2)); n10 = int(np.sum(c1 & ~c2))
    n = n01 + n10
    if n == 0:
        return np.nan, np.nan, n01, n10
    if n < 25:
        p = min(1.0, 2 * stats.binom.cdf(min(n01, n10), n, 0.5))
        return np.nan, float(p), n01, n10
    chi2 = (abs(n01 - n10) - 1) ** 2 / n
    return float(chi2), float(stats.chi2.sf(chi2, 1)), n01, n10


# ── 循環區塊 bootstrap ───────────────────────────────────────────
def _cbb_indices(T, block, rng):
    idx = []
    while len(idx) < T:
        s = rng.integers(0, T)
        idx.extend(((s + np.arange(block)) % T).tolist())
    return np.array(idx[:T])


def _stats_from_counts(tp, tn, fp, fn, stat):
    if stat == "DA":
        return (tp + tn) / (tp + tn + fp + fn)
    if stat == "BAcc":
        r1 = tp / np.maximum(tp + fn, 1e-12)
        r0 = tn / np.maximum(tn + fp, 1e-12)
        return 0.5 * (r1 + r0)
    if stat == "MCC":
        num = tp * tn - fp * fn
        den = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
        return np.where(den > 0, num / np.maximum(den, 1e-12), 0.0)
    raise ValueError(stat)


def block_bootstrap_ci_fast(y, p, stats_wanted, B=2000, block=20, seed=1, alpha=0.05):
    """向量化循環區塊 bootstrap；回傳 {stat: (lo, hi)}。"""
    y = np.asarray(y).astype(np.int8); p = np.asarray(p).astype(np.int8)
    rng = np.random.default_rng(seed)
    T = len(y)
    n_blocks = int(np.ceil(T / block))
    starts = rng.integers(0, T, size=(B, n_blocks))
    offs = np.arange(block)
    idx = (starts[:, :, None] + offs[None, None, :]).reshape(B, -1)[:, :T] % T
    Y = y[idx]; P = p[idx]
    tp = ((Y == 1) & (P == 1)).sum(axis=1).astype(float)
    tn = ((Y == 0) & (P == 0)).sum(axis=1).astype(float)
    fp = ((Y == 0) & (P == 1)).sum(axis=1).astype(float)
    fn = ((Y == 1) & (P == 0)).sum(axis=1).astype(float)
    out = {}
    for s in stats_wanted:
        vals = _stats_from_counts(tp, tn, fp, fn, s)
        lo, hi = np.percentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
        out[s] = (float(lo), float(hi))
    return out


def block_bootstrap_ci(y, p, stat_fn, B=2000, block=20, seed=1, alpha=0.05):
    """對 (y, p) 成對序列做循環區塊 bootstrap，回傳統計量之 CI 與分布。"""
    y = np.asarray(y); p = np.asarray(p)
    rng = np.random.default_rng(seed)
    T = len(y)
    vals = np.empty(B)
    for b in range(B):
        idx = _cbb_indices(T, block, rng)
        vals[b] = stat_fn(y[idx], p[idx])
    lo, hi = np.percentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi), vals


def block_bootstrap_diff_ci(y, p1, p2, stat_fn, B=2000, block=20, seed=1, alpha=0.05):
    """兩模型統計量差之區塊 bootstrap CI（成對重抽）。"""
    y = np.asarray(y); p1 = np.asarray(p1); p2 = np.asarray(p2)
    rng = np.random.default_rng(seed)
    T = len(y)
    vals = np.empty(B)
    for b in range(B):
        idx = _cbb_indices(T, block, rng)
        vals[b] = stat_fn(y[idx], p1[idx]) - stat_fn(y[idx], p2[idx])
    lo, hi = np.percentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


# ── 機率預測評估：ROC-AUC / Brier / Brier skill ─────────────────
def proba_metrics(y, proba, name):
    """回傳 ROC-AUC、Brier 分數與 Brier skill（相對於恆猜測試期上漲率之基準）。"""
    from sklearn.metrics import roc_auc_score, brier_score_loss
    y = np.asarray(y).astype(int); proba = np.asarray(proba, dtype=float)
    base = y.mean()
    brier = float(brier_score_loss(y, proba))
    brier_base = float(np.mean((y - base) ** 2))
    try:
        auc = float(roc_auc_score(y, proba))
    except Exception:
        auc = np.nan
    return {"model": name, "ROC_AUC": auc, "Brier": brier,
            "Brier_base": brier_base,
            "Brier_skill": float(1 - brier / brier_base) if brier_base > 0 else np.nan}


# ── 等效檢定（P1-5）：方向命中率是否等效於隨機水準 0.5 ──────────────
def equivalence_da(y, p, margin=0.02, ref=0.5, B=2000, block=20, seed=1):
    """以區塊 bootstrap 之 90% CI 做雙單尾等效檢定（TOST）。
    若 DA 之 90% CI 完全落在 [ref−margin, ref+margin] 內 → 可宣稱『與隨機水準等效』。
    另回報最小可偵測效果 MDE（Wilson 95% 半寬），供判斷樣本是否足以排除 margin 大小之優勢。
    """
    y = np.asarray(y).astype(int); p = np.asarray(p).astype(int)
    T = len(y)
    da = float((y == p).mean())
    lo, hi = block_bootstrap_ci(y, p, lambda a, b: (a == b).mean(),
                                B=B, block=block, seed=seed, alpha=0.10)[:2]
    within = (lo >= ref - margin) and (hi <= ref + margin)
    # Wilson 95% 半寬（獨立近似）與常態 MDE
    z = 1.959963985
    mde_wilson = float(z * np.sqrt(da * (1 - da) / T))
    return {"DA": da, "ci90_lo": lo, "ci90_hi": hi, "margin": margin,
            "equivalent_to_random": bool(within), "MDE_halfwidth": mde_wilson,
            "sample_can_exclude_margin": bool(mde_wilson < margin)}


def holm_correction(pvals: dict) -> dict:
    """Holm-Bonferroni 逐步修正。輸入 {name: p}，回傳 {name: p_adj}。"""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    adj, running = {}, 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        adj[k] = running
    return adj
