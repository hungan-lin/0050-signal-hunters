# -*- coding: utf-8 -*-
"""ext_data.py — Yahoo Finance（經人工修正）資料與證交所 STOCK_DAY 官方資料之 2010–2024 全期逐日比對。
（研究資料本身由 data_build_official.py 以官方資料建立；本檔僅做比對，不寫出研究資料。）

保留期處理原則：
  • 0050 於 2025-06-18 起以一拆四分割後之價格交易；分割日（含）以後之開盤／收盤價 ×4、
    成交量 ÷4，統一為分割前口徑，使價格序列與 2010–2024 凍結資料連續。
  • 調整後收盤價以「總報酬前推」延伸：adj_t = adj_{t−1} × (close_t + div_t) / close_{t−1}，
    div_t 為除息日之現金股利（分割後股利 ×4）。2024-12-31 以前之 adj_close 與凍結檔完全相同。
  • 除息資料取自 FinMind TaiwanStockDividendResult（原始來源為證交所 TWT49U）。
輸出：results/twse_fullcheck.csv、results/twse_fullcheck_summary.json、
      data/0050_daily_2010_2026_ext.csv（date, open, close, adj_close, adj_open, volume, src）
"""
import os, json, glob
import numpy as np, pandas as pd
from config import DATA_DIR, RESULTS_DIR, FROZEN_CSV

SPLIT = pd.Timestamp("2025-06-18")


def load_twse():
    rows = []
    for fp in sorted(glob.glob(os.path.join(DATA_DIR, "twse_raw", "*.json"))):
        j = json.load(open(fp))
        for r in j.get("data", []):
            y, m, dd = r[0].strip().split("/")
            num = lambda s: float(s.replace(",", "")) if s.strip() not in ("--", "") else np.nan
            rows.append({"date": pd.Timestamp(int(y) + 1911, int(m), int(dd)),
                         "t_volume": num(r[1]), "t_open": num(r[3]), "t_high": num(r[4]),
                         "t_low": num(r[5]), "t_close": num(r[6])})
    return pd.DataFrame(rows).drop_duplicates("date").set_index("date").sort_index()


def main():
    tw = load_twse()
    fz = pd.read_csv(os.path.join(DATA_DIR, "0050_daily_2010_2024_yahoo_repaired.csv"), parse_dates=["date"]).set_index("date")

    # ── (1) 2010–2024 全期核對 ──
    tw24 = tw.loc[:"2024-12-31"]
    m = fz.join(tw24, how="outer")
    m["close_absdiff"] = (m["close"] - m["t_close"]).abs()
    m["vol_reldiff"] = (m["volume"] - m["t_volume"]).abs() / m["t_volume"]
    m.to_csv(os.path.join(RESULTS_DIR, "twse_fullcheck.csv"))
    both = m.dropna(subset=["close", "t_close"])
    summ = {
        "n_frozen": int(fz.shape[0]), "n_twse": int(tw24.shape[0]),
        "only_in_frozen": [str(x.date()) for x in m.index[m["t_close"].isna() & m["close"].notna()]],
        "only_in_twse": [str(x.date()) for x in m.index[m["close"].isna() & m["t_close"].notna()]],
        "n_matched": int(len(both)),
        "close_exact_share": float((both["close_absdiff"] < 0.005).mean()),
        "close_max_absdiff": float(both["close_absdiff"].max()),
        "close_mismatch_dates": [str(x.date()) for x in both.index[both["close_absdiff"] >= 0.005]][:30],
        "vol_rel_median": float(both["vol_reldiff"].median()),
        "vol_rel_p95": float(both["vol_reldiff"].quantile(.95)),
        "vol_rel_gt2pct": int((both["vol_reldiff"] > 0.02).sum()),
        "vol_rel_gt5pct": int((both["vol_reldiff"] > 0.05).sum()),
        "vol_rel_gt2pct_by_year": {int(k): int(v) for k, v in
                                   (both["vol_reldiff"] > 0.02).groupby(both.index.year).sum().items()},
    }
    # 若以官方成交量取代，對成交量特徵之影響（相關係數）
    json.dump(summ, open(os.path.join(RESULTS_DIR, "twse_fullcheck_summary.json"), "w"),
              indent=1, ensure_ascii=False)
    print(json.dumps({k: v for k, v in summ.items() if k != "close_mismatch_dates"}, ensure_ascii=False))



if __name__ == "__main__":
    main()
