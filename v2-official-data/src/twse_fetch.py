# -*- coding: utf-8 -*-
"""twse_fetch.py — 逐月下載證交所 STOCK_DAY（0050）官方日成交資訊並快取（需連網）"""
import os, sys, time, json, requests
from config import DATA_DIR
OUT = os.path.join(DATA_DIR, "twse_raw"); os.makedirs(OUT, exist_ok=True)
import pandas as pd
start, end = sys.argv[1], sys.argv[2]
for ym in pd.period_range(start, end, freq="M"):
    fp = os.path.join(OUT, f"{ym.year}{ym.month:02d}.json")
    if os.path.exists(fp):
        continue
    url = f"https://www.twse.com.tw/rwd/zh/afterTrading/STOCK_DAY?date={ym.year}{ym.month:02d}01&stockNo=0050&response=json"
    for k in range(4):
        try:
            j = requests.get(url, timeout=20, headers={"User-Agent": "Mozilla/5.0"}).json()
            if j.get("stat") == "OK" or "data" in j:
                json.dump(j, open(fp, "w"), ensure_ascii=False); print(ym, len(j.get("data", []))); break
            print(ym, "stat", j.get("stat")); time.sleep(10)
        except Exception as e:
            print(ym, "err", e); time.sleep(15)
    time.sleep(3.5)
