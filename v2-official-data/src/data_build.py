# -*- coding: utf-8 -*-
"""data_build.py — 資料修復、驗證與凍結

原始 CSV（Yahoo Finance 匯出）存在三類缺陷：
  (1) 2014-01-02 起之 close/adjclose 被以 2025 年 6 月 0050 四比一分割之
      調整因子（÷4）處理，而 2010–2013 未調整 → 造成 -75% 假跳空。
  (2) volume 欄為「張（1,000股）」與「股」逐列混雜；2014 起另被 ×4。
  (3) 8 個交易日 volume = 0。

修復原則：
  • close/adjclose：2014-01-02（含）以後 ×4，還原為未分割之實際市價。
  • volume：2014-01-02 起先 ÷4；全期間凡 volume < 500,000 視為「張」×1000。
    （0050 全期間日成交量以股計最少 > 1,000,000，以張計最多 < 100,000，
     兩群無重疊，門檻 500,000 可完全分離。）
  • volume = 0 之交易日以前一日成交量遞補（僅影響成交量衍生特徵）。
  • 調整後收盤價（adj_close）依 TWSE 除息事件獨立重建：
      factor_t = Π_{ex>t} (1 - div_ex / close_{ex-1})
    並與 Yahoo adjclose（修復 ×4 後）逐日比對驗證。
  • 與 TWSE 官方 API 檢核點（10 筆，含價量）逐筆核對。

輸出：
  data/0050_daily_2010_2024_final.csv（凍結資料）
  results/data_build_report.json（含 SHA256、驗證結果）
  figures/fig_data_anomaly.png（修復前後對照）
"""
import os, json, hashlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
# 圖內英文與數字統一為 Times New Roman（與正文規格一致；於無此字型之環境自動回落至
# 度量相容之 Liberation Serif／DejaVu Serif）
plt.rcParams.update({"font.family": "serif",
                     "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "axes.unicode_minus": False})
from config import (RAW_CSV, FROZEN_CSV, DIV_JSON, TWSE_JSON,
                    RESULTS_DIR, FIG_DIR)

SPLIT_BREAK = pd.Timestamp("2014-01-02")   # 缺陷斷點（非真實分割日）
SPLIT_FACTOR = 4.0
LOTS_THRESHOLD = 500_000

# ── P0-1 資料日曆修正 ─────────────────────────────────────────────
# 原始 CSV 有 8 個零成交量日。經以臺灣證券交易所交易日曆核對，其中 7 日為
# 颱風／災變休市日（證交所當日無任何成交資料），原始檔誤植為「零量交易日」
# 並沿用前一日價格，屬不存在之交易日，一律「刪除」（不得補量、亦不得作為相鄰
# 交易日）。第 8 日 2024-01-15 為正常交易日，Yahoo 誤植為零量並沿用前一日價格，
# 依 TWSE STOCK_DAY 官方盤後資料更正。
TRADING_HOLIDAYS = pd.to_datetime([
    "2012-08-02",  # 蘇拉颱風休市
    "2014-07-23",  # 麥德姆颱風休市
    "2015-07-10",  # 昌鴻颱風休市
    "2015-09-29",  # 杜鵑颱風休市
    "2016-07-08",  # 尼伯特颱風休市
    "2016-09-27",  # 梅姬颱風休市（第一日）
    "2016-09-28",  # 梅姬颱風休市（第二日）
])
# TWSE 官方盤後（113/01/15）：開 133.30 高 133.55 低 132.65 收 133.00 量 12,566,534 股
OFFICIAL_FIX = {
    pd.Timestamp("2024-01-15"): {"close": 133.00, "volume": 12_566_534},
}


def load_raw() -> pd.DataFrame:
    df = pd.read_csv(RAW_CSV, parse_dates=["date"]).sort_values("date")
    df = df.reset_index(drop=True)
    assert df["date"].duplicated().sum() == 0, "重複日期"
    return df


def repair(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    post = d["date"] >= SPLIT_BREAK
    # (1) 價格：還原 ×4
    d.loc[post, "close"]    = d.loc[post, "close"]    * SPLIT_FACTOR
    d.loc[post, "adjclose"] = d.loc[post, "adjclose"] * SPLIT_FACTOR
    # (2) 成交量：2014+ ÷4，再統一「張→股」
    d.loc[post, "volume"] = d.loc[post, "volume"] / SPLIT_FACTOR
    lots = d["volume"] < LOTS_THRESHOLD
    d.loc[lots & (d["volume"] > 0), "volume"] *= 1000
    # (3) 零成交量以前值遞補
    d["volume"] = d["volume"].replace(0, np.nan).ffill()
    d["volume"] = d["volume"].round().astype("int64")
    return d


def build_adjclose(d: pd.DataFrame) -> pd.DataFrame:
    """依 TWSE 除息事件重建調整後收盤價（含股息再投資）。"""
    div = json.load(open(DIV_JSON))["events"]
    d = d.set_index("date").copy()
    factor = pd.Series(1.0, index=d.index)
    for ev in div:
        ex = pd.Timestamp(ev["date"])
        if ex <= d.index[0] or ex > d.index[-1]:
            continue
        prev_close = d["close"][d.index < ex].iloc[-1]
        f = 1.0 - ev["dividend"] / prev_close
        factor[d.index < ex] *= f
    d["adj_close"] = d["close"] * factor
    # 與 Yahoo adjclose（修復後）比對
    ratio = d["adjclose"] / d["adj_close"]
    d.attrs["yahoo_adj_max_reldiff"] = float((ratio / ratio.iloc[-1] - 1).abs().max())
    return d.reset_index()


def validate(d: pd.DataFrame) -> dict:
    rep = {}
    s = d.set_index("date")
    # 極端報酬
    r = s["close"].pct_change().dropna()
    rep["max_abs_daily_return_close"] = float(r.abs().max())
    rep["n_returns_gt_10pct"] = int((r.abs() > 0.10).sum())
    ra = s["adj_close"].pct_change().dropna()
    rep["max_abs_daily_return_adj"] = float(ra.abs().max())
    # 日期
    rep["n_rows"] = len(d)
    rep["date_min"] = str(d["date"].min().date())
    rep["date_max"] = str(d["date"].max().date())
    rep["n_duplicate_dates"] = int(d["date"].duplicated().sum())
    bd = pd.bdate_range(d["date"].min(), d["date"].max())
    missing_bd = bd.difference(pd.DatetimeIndex(d["date"]))
    rep["n_weekday_gaps(holidays)"] = int(len(missing_bd))
    rep["n_zero_volume_after_fix"] = int((s["volume"] <= 0).sum())
    # TWSE 檢核點
    ck = json.load(open(TWSE_JSON))["checkpoints"]
    price_ok, vol_ok, details = 0, 0, []
    for c in ck:
        row = s.loc[pd.Timestamp(c["date"])]
        dp = abs(row["close"] - c["close"]) / c["close"]
        dv = abs(row["volume"] - c["volume"]) / c["volume"]
        price_ok += dp < 1e-3
        vol_ok += dv < 0.02          # 張→股補整誤差（零股）允許 2%
        details.append({"date": c["date"], "close_reldiff": round(float(dp), 6),
                        "vol_reldiff": round(float(dv), 6)})
    rep["twse_checkpoints_price_ok"] = f"{price_ok}/{len(ck)}"
    rep["twse_checkpoints_volume_ok"] = f"{vol_ok}/{len(ck)}"
    rep["twse_checkpoint_details"] = details
    rep["yahoo_adj_max_reldiff"] = d.attrs.get("yahoo_adj_max_reldiff")
    return rep


def plot_anomaly(raw: pd.DataFrame, fixed: pd.DataFrame):
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    axes[0].plot(raw["date"], raw["close"], lw=0.8, color="crimson")
    axes[0].set_title("Before repair: raw CSV close (spurious -75% break at 2014-01-02)")
    axes[0].set_ylabel("Price (TWD)")
    axes[1].plot(fixed["date"], fixed["close"], lw=0.8, color="steelblue", label="close (unadjusted)")
    axes[1].plot(fixed["date"], fixed["adj_close"], lw=0.8, color="darkorange", label="adj_close (dividend-adjusted)")
    axes[1].set_title("After repair: consistent price basis, validated against TWSE")
    axes[1].set_ylabel("Price (TWD)")
    axes[1].legend()
    for ax in axes:
        ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig_data_anomaly.png"), dpi=150)
    plt.close()


def main():
    raw = load_raw()
    n_raw0 = len(raw)
    # P0-1(a) 刪除 7 個颱風／災變休市日（原始檔誤植為零量交易日）
    raw = raw[~raw["date"].isin(TRADING_HOLIDAYS)].reset_index(drop=True)
    n_removed = n_raw0 - len(raw)
    d = repair(raw)
    # P0-1(b) 2024-01-15 正常交易日：以 TWSE 官方值更正（覆蓋前值遞補）
    for ts, fix in OFFICIAL_FIX.items():
        m = d["date"] == ts
        for k, v in fix.items():
            d.loc[m, k] = v
    d["volume"] = d["volume"].round().astype("int64")
    d = build_adjclose(d)
    rep = validate(d)
    rep["n_holiday_rows_removed"] = int(n_removed)
    rep["removed_holidays"] = [str(x.date()) for x in TRADING_HOLIDAYS]
    rep["official_fix_2024_01_15"] = OFFICIAL_FIX[pd.Timestamp("2024-01-15")]
    d = d[["date", "close", "adj_close", "volume"]]
    d.to_csv(FROZEN_CSV, index=False)
    rep["frozen_sha256"] = hashlib.sha256(open(FROZEN_CSV, "rb").read()).hexdigest()
    rep["frozen_file"] = os.path.basename(FROZEN_CSV)
    json.dump(rep, open(os.path.join(RESULTS_DIR, "data_build_report.json"), "w"),
              indent=2, ensure_ascii=False)
    plot_anomaly(raw, d)
    print(json.dumps({k: v for k, v in rep.items() if k != "twse_checkpoint_details"},
                     indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
