# -*- coding: utf-8 -*-
"""figures.py — 由最終結果檔直接產生全部論文圖表（無任何手動數值）"""
import os, json, pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from config import RESULTS_DIR, FIG_DIR, CKPT_DIR, FROZEN_CSV

plt.rcParams.update({"figure.dpi": 150, "axes.grid": True, "grid.alpha": 0.3,
                     "font.size": 10, "font.family": "serif",
                     "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "axes.unicode_minus": False})
MODELS = ["AlwaysUp", "Momentum", "ARIMA", "ARIMAX·ind", "ARIMAX·all",
          "Logit·all", "LSTM·price", "LSTM·all"]
CONF_MODELS = ["ARIMA", "ARIMAX·ind", "LSTM·price", "LSTM·all"]
YEAR_MODELS = ["ARIMA", "ARIMAX·all", "Logit·all", "LSTM·price", "LSTM·all", "Momentum"]
COLORS = {"AlwaysUp": "grey", "Momentum": "tan", "ARIMA": "steelblue",
          "ARIMAX·ind": "darkorange", "ARIMAX·all": "chocolate",
          "Logit·all": "purple", "LSTM·price": "green", "LSTM·all": "crimson",
          "Buy & Hold": "black"}
NLABEL = {"AlwaysUp": "Always-Up", "Momentum": "Momentum", "ARIMA": "ARIMA (G0)",
          "ARIMAX·ind": "ARIMAX (G2)", "ARIMAX·all": "ARIMAX (G3)",
          "Logit·all": "Logit (G3)", "LSTM·price": "LSTM (G0)", "LSTM·all": "LSTM (G3)",
          "Buy & Hold": "Buy & Hold"}
def _lab(m):
    return NLABEL.get(m, m)


def fig_price():
    d = pd.read_csv(FROZEN_CSV, parse_dates=["date"])
    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.plot(d["date"], d["close"], lw=0.8, label="Close (unadjusted, TWSE-validated)")
    ax.plot(d["date"], d["adj_close"], lw=0.8, label="Adjusted Close (dividend-adjusted)")
    try:
        pr = pickle.load(open(os.path.join(CKPT_DIR, "prep.pkl"), "rb"))
        split_date = pd.to_datetime(pr["d"]["date"].iloc[pr["n_train"]])
    except Exception:
        _meta = json.load(open(os.path.join(RESULTS_DIR, "prep_meta.json")))
        split_date = pd.to_datetime(_meta["test_start"])
    ax.axvline(split_date, color="red", ls="--", lw=1, label=f"Train/Eval split ({split_date.date()})")
    ax.set_ylabel("Price (TWD)"); ax.legend(fontsize=9)
    ax.set_title("0050 ETF Price, 2010-01-04 ~ 2024-12-31")
    plt.tight_layout(); plt.savefig(os.path.join(FIG_DIR, "fig5_1_price.png")); plt.close()


def fig_da_bar():
    m = pd.read_csv(os.path.join(RESULTS_DIR, "metrics_main.csv")).set_index("model")
    m = m.loc[MODELS]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    x = np.arange(len(m))
    da = m["DA"].values
    err = np.vstack([da - m["DA_ci_lo"].values, m["DA_ci_hi"].values - da])
    bars = ax.bar(x, da, color=[COLORS[i] for i in m.index], alpha=0.85,
                  yerr=err, capsize=4, error_kw={"lw": 1})
    ax.axhline(0.5, color="black", ls="--", lw=1.2, label="50%")
    up = m.loc["AlwaysUp", "DA"]
    ax.axhline(up, color="grey", ls=":", lw=1.2, label=f"Always-Up ({up:.1%})")
    ax.set_xticks(x); ax.set_xticklabels([_lab(i) for i in m.index], fontsize=8, rotation=20)
    ax.set_ylim(0.42, 0.62); ax.set_ylabel("Directional Accuracy")
    ax.set_title("Directional Accuracy with 95% block-bootstrap CI (evaluation set, n=729)")
    for b, v in zip(bars, da):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.002, f"{v:.4f}",
                ha="center", va="bottom", fontsize=8)
    ax.legend(fontsize=9)
    plt.tight_layout(); plt.savefig(os.path.join(FIG_DIR, "fig5_2_da_bar.png")); plt.close()


def fig_confusion():
    m = pd.read_csv(os.path.join(RESULTS_DIR, "metrics_main.csv")).set_index("model")
    models = CONF_MODELS
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.4))
    for ax, name in zip(axes, models):
        r = m.loc[name]
        cm = np.array([[r["TN"], r["FP"]], [r["FN"], r["TP"]]], dtype=int)
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=cm.max())
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                        color="black" if cm[i, j] < cm.max() * 0.6 else "white")
        ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
        ax.set_xticklabels(["Pred 0", "Pred 1"]); ax.set_yticklabels(["True 0", "True 1"])
        ax.set_title(_lab(name), fontsize=10); ax.grid(False)
    fig.suptitle("Confusion Matrices (evaluation set, n=729)", y=1.02)
    plt.tight_layout(); plt.savefig(os.path.join(FIG_DIR, "fig5_3_confusion.png"),
                                    bbox_inches="tight"); plt.close()


def fig_yearly_da():
    p = pd.read_csv(os.path.join(RESULTS_DIR, "predictions.csv"), parse_dates=["date"])
    p["year"] = p["date"].dt.year
    fig, ax = plt.subplots(figsize=(9, 4.2))
    years = [yy for yy in sorted(p["year"].unique()) if (p["year"] == yy).sum() >= 20]
    w = 0.13
    for k, mname in enumerate(YEAR_MODELS):
        accs = [np.mean(p.loc[p["year"] == yy, f"pred_{mname}"] ==
                        p.loc[p["year"] == yy, "y_true"]) for yy in years]
        ax.bar(np.arange(len(years)) + (k - 2.5) * w, accs, width=w,
               label=_lab(mname), color=COLORS[mname], alpha=0.85)
    ax.axhline(0.5, color="black", ls="--", lw=1)
    counts = [int((p["year"] == yy).sum()) for yy in years]
    ax.set_xticks(np.arange(len(years)))
    ax.set_xticklabels([f"{yy}\n(n={c})" for yy, c in zip(years, counts)])
    ax.set_ylim(0.35, 0.65); ax.set_ylabel("DA"); ax.legend(fontsize=8, ncol=3)
    ax.set_title("Directional Accuracy by Year (evaluation set, full years 2022–2024)")
    plt.tight_layout(); plt.savefig(os.path.join(FIG_DIR, "fig5_4_yearly_da.png")); plt.close()


def fig_pred_dist():
    p = pd.read_csv(os.path.join(RESULTS_DIR, "predictions.csv"))
    fig, ax = plt.subplots(figsize=(8.5, 4))
    ups = [p[f"pred_{mn}"].mean() for mn in MODELS]
    actual = p["y_true"].mean()
    x = np.arange(len(MODELS))
    ax.bar(x, ups, color=[COLORS[i] for i in MODELS], alpha=0.85)
    ax.axhline(actual, color="black", ls="--", lw=1.2,
               label=f"Actual up-day ratio ({actual:.1%})")
    for xi, v in zip(x, ups):
        ax.text(xi, v + 0.01, f"{v:.1%}", ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels([_lab(i) for i in MODELS], fontsize=8, rotation=20)
    ax.set_ylim(0, 1.1); ax.set_ylabel("Share of 'Up' predictions"); ax.legend(fontsize=9)
    ax.set_title("Long/Short Prediction Distribution (evaluation set)")
    plt.tight_layout(); plt.savefig(os.path.join(FIG_DIR, "fig5_5_pred_dist.png")); plt.close()


def fig_rolling_da():
    p = pd.read_csv(os.path.join(RESULTS_DIR, "predictions.csv"), parse_dates=["date"])
    W = 60
    fig, ax = plt.subplots(figsize=(10, 4.2))
    # P1-6：若真實命中率 = 50%，60 日視窗之抽樣分布（Binomial(60,0.5)/60）之 5%–95% 帶
    from scipy import stats as _st
    lo = _st.binom.ppf(0.05, W, 0.5) / W
    hi = _st.binom.ppf(0.95, W, 0.5) / W
    ax.axhspan(lo, hi, color="grey", alpha=0.18,
               label=f"Sampling band if true DA=50% (5–95%, W={W})")
    for mn in CONF_MODELS:
        correct = (p[f"pred_{mn}"] == p["y_true"]).astype(float)
        roll = correct.rolling(W).mean()
        ax.plot(p["date"], roll, lw=1, label=_lab(mn), color=COLORS[mn])
    ax.axhline(0.5, color="black", ls="--", lw=1)
    ax.set_ylabel(f"{W}-day rolling DA"); ax.legend(fontsize=8, ncol=2)
    ax.set_title("60-Day Rolling Directional Accuracy with sampling band (evaluation set)")
    plt.tight_layout(); plt.savefig(os.path.join(FIG_DIR, "fig5_9_rolling_da.png")); plt.close()


def fig_equity_drawdown():
    eq = pd.read_csv(os.path.join(RESULTS_DIR, "extra_equity_main.csv"),
                     index_col=0, parse_dates=True)
    dd = pd.read_csv(os.path.join(RESULTS_DIR, "extra_drawdown_main.csv"),
                     index_col=0, parse_dates=True)
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for c in eq.columns:
        ax.plot(eq.index, eq[c] - 1, lw=1.4 if c == "Buy & Hold" else 1,
                ls="--" if c == "Buy & Hold" else "-",
                label=_lab(c), color=COLORS.get(c, None))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_ylabel("Cumulative Return"); ax.legend(fontsize=9, ncol=2)
    ax.set_title("Equity Curves, day-t close execution (after-hours fixed-price session), net of costs")
    plt.tight_layout(); plt.savefig(os.path.join(FIG_DIR, "fig5_6_equity.png")); plt.close()

    fig, ax = plt.subplots(figsize=(10, 3.8))
    for c in dd.columns:
        ax.plot(dd.index, dd[c], lw=1.4 if c == "Buy & Hold" else 1,
                ls="--" if c == "Buy & Hold" else "-",
                label=_lab(c), color=COLORS.get(c, None))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_ylabel("Drawdown"); ax.legend(fontsize=9, ncol=2)
    ax.set_title("Drawdown Curves, day-t close execution, net of costs")
    plt.tight_layout(); plt.savefig(os.path.join(FIG_DIR, "fig5_7_drawdown.png")); plt.close()


def fig_lstm_proba():
    p = pd.read_csv(os.path.join(RESULTS_DIR, "predictions.csv"))
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, (col, name) in zip(axes, [("proba_LSTM·price", "LSTM (G0: log-return only)"),
                                      ("proba_LSTM·all", "LSTM (G3: log-return + all features)")]):
        ax.hist(p[col], bins=40, color="green" if "G0" in name else "crimson",
                alpha=0.8)
        ax.axvline(0.5, color="black", ls="--", lw=1)
        ax.set_xlim(0, 1); ax.set_xlabel("Predicted P(up)"); ax.set_title(name, fontsize=10)
    axes[0].set_ylabel("Frequency")
    fig.suptitle("LSTM Output Probability Distribution (mean over 5 seeds, evaluation set)", y=1.02)
    plt.tight_layout(); plt.savefig(os.path.join(FIG_DIR, "fig5_8_lstm_proba.png"),
                                    bbox_inches="tight"); plt.close()


def fig_lstm_loss():
    """附錄：LSTM 逐種子訓練／驗證損失曲線。"""
    import glob
    groups = [("G0_price", "G0"), ("G1_aux", "G1"), ("G2_ind", "G2"), ("G3_all", "G3")]
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.5), sharey=True)
    for ax, (g, lab) in zip(axes.ravel(), groups):
        for f in sorted(glob.glob(os.path.join(RESULTS_DIR, f"lstm_{g}_seed*.json"))):
            r = json.load(open(f)); h = r["history"]
            ep = np.arange(1, len(h["loss"]) + 1)
            l, = ax.plot(ep, h["loss"], lw=1, label=f"seed {r['seed']} train")
            ax.plot(ep, h["val_loss"], lw=1, ls="--", color=l.get_color())
        ax.axhline(np.log(2), color="black", lw=0.8, ls=":")
        ax.set_title(f"LSTM ({lab})", fontsize=10); ax.set_xlabel("Epoch")
    axes[0, 0].set_ylabel("Binary cross-entropy"); axes[1, 0].set_ylabel("Binary cross-entropy")
    axes[0, 0].legend(fontsize=6, ncol=2)
    fig.suptitle("LSTM training (solid) and validation (dashed) loss; dotted line = ln 2", y=1.0)
    plt.tight_layout(); plt.savefig(os.path.join(FIG_DIR, "figA_lstm_loss.png"), bbox_inches="tight"); plt.close()


def fig_random_timing():
    r = pd.read_csv(os.path.join(RESULTS_DIR, "extra_random_timing.csv"))
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, lag, ttl in [(axes[0], 0, "Day-t close (main)"), (axes[1], 1, "t+1 close (delayed)")]:
        s = r[r["lag"] == lag].reset_index(drop=True)
        x = np.arange(len(s))
        ax.bar(x - 0.2, s["gross"], width=0.4, label="Strategy gross return", color="steelblue")
        ax.bar(x + 0.2, s["null_mean"], width=0.4, label="Random-timing mean", color="lightgrey")
        ax.scatter(x + 0.2, s["null_p95"], marker="_", s=200, color="black", label="Random-timing 95th pct")
        ax.set_xticks(x); ax.set_xticklabels([_lab(m) for m in s["策略"]], fontsize=7, rotation=30)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
        ax.set_title(ttl, fontsize=10)
    axes[0].legend(fontsize=7); axes[0].set_ylabel("Gross cumulative return")
    plt.tight_layout(); plt.savefig(os.path.join(FIG_DIR, "fig5_10_random_timing.png")); plt.close()


def fig_bollinger():
    d = pd.read_csv(FROZEN_CSV, parse_dates=["date"]).set_index("date")
    s = d["adj_close"]["2024-01-01":"2024-12-31"]
    ma = s.rolling(20).mean(); sd = s.rolling(20).std()
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(s.index, s, lw=1, label="Adj Close", color="steelblue")
    ax.plot(ma.index, ma, lw=1, label="MA20 (middle band)", color="darkorange")
    ax.plot(ma.index, ma + 2 * sd, lw=0.8, ls="--", color="grey", label="±2σ bands")
    ax.plot(ma.index, ma - 2 * sd, lw=0.8, ls="--", color="grey")
    ax.fill_between(ma.index, ma - 2 * sd, ma + 2 * sd, alpha=0.12, color="grey")
    ax.set_title("Bollinger Bands on 0050 (2024, generated from final dataset)")
    ax.set_ylabel("Price (TWD)"); ax.legend(fontsize=9)
    plt.tight_layout(); plt.savefig(os.path.join(FIG_DIR, "fig3_2_bollinger.png")); plt.close()


def fig_vif():
    v = pd.read_csv(os.path.join(RESULTS_DIR, "vif_table.csv")).sort_values("VIF")
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(v["feature"], v["VIF"], color="steelblue", alpha=0.85)
    ax.axvline(10, color="red", ls="--", lw=1, label="VIF = 10")
    ax.set_xlabel("VIF"); ax.set_title("Variance Inflation Factors of 19 features (train set)")
    ax.set_xscale("log"); ax.legend()
    plt.tight_layout(); plt.savefig(os.path.join(FIG_DIR, "figA_vif.png")); plt.close()


def fig_holdout():
    """保留期：兩協定之 DA 與 95% CI；協定 A 主要情境之淨權益曲線。"""
    ms = ["AlwaysUp", "Momentum", "ARIMA", "ARIMAX·ind", "ARIMAX·all", "Logit·all", "LSTM·price", "LSTM·all"]
    fig, ax = plt.subplots(figsize=(10, 4.2))
    w = 0.38
    for j, (p, col) in enumerate([("A", "steelblue"), ("B", "darkorange")]):
        m = pd.read_csv(os.path.join(RESULTS_DIR, f"ext_holdout_metrics_{p}.csv")).set_index("model").loc[ms]
        x = np.arange(len(ms)) + (j - 0.5) * w
        ax.bar(x, m["DA"], w, color=col, alpha=0.8, label=f"Protocol {p}",
               yerr=[m["DA"] - m["lo"], m["hi"] - m["DA"]], capsize=3)
    up = pd.read_csv(os.path.join(RESULTS_DIR, "ext_holdout_metrics_A.csv")).set_index("model").loc["AlwaysUp", "DA"]
    ax.axhline(0.5, color="k", lw=0.8, ls=":"); ax.axhline(up, color="grey", lw=0.8, ls="--", label="Up-day ratio")
    ax.set_xticks(np.arange(len(ms))); ax.set_xticklabels([_lab(m) for m in ms], rotation=20, fontsize=9)
    ax.set_ylim(0.40, 0.66); ax.set_ylabel("Directional Accuracy"); ax.legend(fontsize=9, ncol=3)
    ax.set_title("Hold-out period: DA with 95% block-bootstrap CI")
    plt.tight_layout(); plt.savefig(os.path.join(FIG_DIR, "fig5_11_holdout_da.png")); plt.close()

    eq = pd.read_csv(os.path.join(RESULTS_DIR, "ext_equity_holdout_A_close_t.csv"), index_col=0, parse_dates=True)
    fig, ax = plt.subplots(figsize=(10, 4.2))
    for c in eq.columns:
        ax.plot(eq.index, eq[c] - 1, lw=1.4 if c == "Buy & Hold" else 1, ls="--" if c == "Buy & Hold" else "-",
                label=_lab(c), color=COLORS.get(c, None))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_ylabel("Cumulative Return"); ax.legend(fontsize=9, ncol=2)
    ax.set_title("Hold-out equity curves, Protocol A, day-t close execution, net of costs")
    plt.tight_layout(); plt.savefig(os.path.join(FIG_DIR, "fig5_12_holdout_equity.png")); plt.close()


if __name__ == "__main__":
    for f in [fig_price, fig_da_bar, fig_confusion, fig_yearly_da, fig_pred_dist,
              fig_rolling_da, fig_equity_drawdown, fig_lstm_proba, fig_bollinger,
              fig_vif, fig_lstm_loss, fig_random_timing, fig_holdout]:
        f()
        print("ok", f.__name__)
