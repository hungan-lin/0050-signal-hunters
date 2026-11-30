# -*- coding: utf-8 -*-
"""download_data.py — 獨立資料下載／更新程式（不在實驗流程中執行）

實驗程式一律讀取凍結檔 data/0050_daily_2010_2024_final.csv，
只有此腳本會連網。重新下載時：
  • yfinance 之 end 參數為「排他」→ 取到 2024-12-31 需 end="2025-01-01"。
  • 下載後與 TWSE 官方檢核點（code/twse_checkpoints.json）逐筆核對。
  • 記錄下載日期、來源、版本與 SHA256 至 data/download_log.json。
"""
import os, sys, json, hashlib, datetime
import pandas as pd
from config import DATA_DIR, TWSE_JSON

START = "2010-01-01"
END_EXCLUSIVE = "2025-01-01"        # 含 2024-12-31


def main():
    import yfinance as yf
    df = yf.download("0050.TW", start=START, end=END_EXCLUSIVE,
                     progress=False, auto_adjust=False)
    if df.empty:
        sys.exit("下載失敗")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    out = df.reset_index()[["Date", "Close", "Adj Close", "Volume"]]
    out.columns = ["date", "close", "adjclose", "volume"]
    path = os.path.join(DATA_DIR, f"0050_download_{datetime.date.today()}.csv")
    out.to_csv(path, index=False)
    # TWSE 檢核
    ck = json.load(open(TWSE_JSON))["checkpoints"]
    s = out.set_index("date")
    bad = []
    for c in ck:
        try:
            row = s.loc[c["date"]]
            if abs(row["close"] - c["close"]) / c["close"] > 1e-3:
                bad.append(c["date"])
        except KeyError:
            bad.append(c["date"] + "(missing)")
    log = {"downloaded": str(datetime.datetime.now()), "source": "yfinance 0050.TW",
           "start": START, "end_exclusive": END_EXCLUSIVE, "rows": len(out),
           "sha256": hashlib.sha256(open(path, "rb").read()).hexdigest(),
           "twse_checkpoint_failures": bad, "yfinance_version": yf.__version__}
    logf = os.path.join(DATA_DIR, "download_log.json")
    logs = json.load(open(logf)) if os.path.exists(logf) else []
    logs.append(log)
    json.dump(logs, open(logf, "w"), indent=2, ensure_ascii=False)
    print(json.dumps(log, indent=2, ensure_ascii=False))
    if bad:
        print("警告：下列 TWSE 檢核點不符，請檢查分割調整口徑！", bad)


if __name__ == "__main__":
    main()
