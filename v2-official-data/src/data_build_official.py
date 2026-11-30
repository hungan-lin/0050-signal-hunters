# -*- coding: utf-8 -*-
"""data_build_official.py — 以證交所 STOCK_DAY 官方日成交資訊建立 0050 研究資料（2010–2026）

步驟：
  1. 讀取 data/twse_raw/*.json（twse_fetch.py 逐月下載之官方原始回應，未經任何修改）。
  2. 價格口徑：2025-06-18（含）以後為一拆四分割後價格，開／收盤價 ×4、成交股數 ÷4，統一為分割前口徑。
  3. 調整後收盤價：依除息事件以回溯調整法重建
        factor_t = Π_{ex > t} (1 − div_ex / close_{ex−1})，adj_close_t = close_t × factor_t
     並以官方收盤價驗證每一事件之「除息前收盤價」與除息參考價。
  4. 輸出：
       data/0050_daily_2010_2024_final.csv   研究主資料（2010-01-04～2024-12-31）
       data/0050_daily_2010_2026_ext.csv     含保留期（至最新交易日）
       results/data_build_report.json        資料品質報告
"""
import os, json, glob
import numpy as np, pandas as pd
from config import DATA_DIR, RESULTS_DIR, DIV_JSON

SPLIT = pd.Timestamp("2025-06-18")


def load_twse():
    rows = []
    for fp in sorted(glob.glob(os.path.join(DATA_DIR, "twse_raw", "*.json"))):
        for r in json.load(open(fp)).get("data", []):
            y, m, dd = r[0].strip().split("/")
            num = lambda s: float(s.replace(",", ""))
            rows.append({"date": pd.Timestamp(int(y) + 1911, int(m), int(dd)), "volume": num(r[1]),
                         "open": num(r[3]), "high": num(r[4]), "low": num(r[5]), "close": num(r[6])})
    d = pd.DataFrame(rows).drop_duplicates("date").sort_values("date").reset_index(drop=True)
    post = d["date"] >= SPLIT
    for c in ["open", "high", "low", "close"]:
        d.loc[post, c] = d.loc[post, c] * 4
    d.loc[post, "volume"] = d.loc[post, "volume"] / 4
    return d


def load_dividends():
    ev = [{"date": pd.Timestamp(e["date"]), "div": float(e["dividend"]), "before": float(e["before_price"])}
          for e in json.load(open(DIV_JSON))["events"]]
    fm = json.load(open(os.path.join(DATA_DIR, "finmind_div_2024_2026.json")))["data"]
    for r in fm:
        dt = pd.Timestamp(r["date"])
        if dt > pd.Timestamp("2024-12-31"):
            k = 4.0 if dt >= SPLIT else 1.0          # 分割後之股利與價格換算回分割前口徑
            ev.append({"date": dt, "div": float(r["stock_and_cache_dividend"]) * k,
                       "before": float(r["before_price"]) * k})
    return sorted(ev, key=lambda e: e["date"])


def main():
    d = load_twse()
    ev = load_dividends()
    idx = {dt: i for i, dt in enumerate(d["date"])}
    factor = np.ones(len(d)); checks = []
    for e in ev:
        i = idx[e["date"]]
        prev_close = float(d.loc[i - 1, "close"])
        checks.append({"ex_date": str(e["date"].date()), "dividend_pre_split_basis": e["div"],
                       "before_price_source": e["before"], "twse_prev_close": prev_close,
                       "match": abs(prev_close - e["before"]) < 1e-6})
        factor[:i] *= 1.0 - e["div"] / prev_close
    d["adj_close"] = d["close"] * factor
    d["adj_open"] = d["open"] * factor
    d["date"] = d["date"].dt.strftime("%Y-%m-%d")
    main_ = d[d["date"] <= "2024-12-31"].reset_index(drop=True)
    main_[["date", "close", "adj_close", "volume", "open", "adj_open"]].to_csv(
        os.path.join(DATA_DIR, "0050_daily_2010_2024_final.csv"), index=False)
    d[["date", "close", "adj_close", "volume", "open", "adj_open"]].to_csv(
        os.path.join(DATA_DIR, "0050_daily_2010_2026_ext.csv"), index=False)
    r = main_["close"].pct_change().abs()
    ra = main_["adj_close"].pct_change().abs()
    dts = pd.to_datetime(main_["date"])
    rep = {"source": "TWSE STOCK_DAY (official), monthly JSON 2010-01 to 2026-09",
           "n_rows": int(len(main_)), "date_min": main_["date"].iloc[0], "date_max": main_["date"].iloc[-1],
           "n_rows_ext": int(len(d)), "ext_last": d["date"].iloc[-1],
           "n_duplicate_dates": int(dts.duplicated().sum()),
           "n_saturday_sessions": int((dts.dt.dayofweek == 5).sum()),
           "n_zero_volume": int((main_["volume"] <= 0).sum()),
           "max_abs_daily_return_close": float(r.max()), "max_abs_daily_return_adj": float(ra.max()),
           "max_abs_ret_date": main_["date"].iloc[int(ra.idxmax())],
           "n_returns_gt_10pct": int((ra > 0.10).sum()),
           "dividend_events_used": len(ev), "dividend_checks": checks,
           "dividend_checks_all_match": bool(all(c["match"] for c in checks))}
    json.dump(rep, open(os.path.join(RESULTS_DIR, "data_build_report.json"), "w"), indent=1, ensure_ascii=False)
    print(json.dumps({k: v for k, v in rep.items() if k != "dividend_checks"}, ensure_ascii=False, indent=1))
    print([c for c in checks if not c["match"]])


if __name__ == "__main__":
    main()
