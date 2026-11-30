# -*- coding: utf-8 -*-
"""ext_diag.py — ARIMAX（G3）延遲執行擇時之來源診斷：持有／空手日之報酬與波動、剔除 2025 年 4 月之影響"""
import os, json, numpy as np, pandas as pd
from config import RESULTS_DIR, DATA_DIR
from ext_common import HOLDOUT_START
R = lambda f: os.path.join(RESULTS_DIR, f)
ext = pd.read_csv(os.path.join(DATA_DIR, "0050_daily_2010_2026_ext.csv"), parse_dates=["date"]).set_index("date")
out = {}
for tag, P in [("eval", pd.read_csv(R("predictions.csv"), parse_dates=["date"])),
               ("holdA", pd.read_csv(R("holdout_preds_A.csv"), parse_dates=["date"]).query("date >= @HOLDOUT_START").reset_index(drop=True))]:
    d = pd.DatetimeIndex(P["date"]); T = len(P)
    pc = ext.loc[d, "adj_close"].values; px = pc[1:T]; ret = px[1:] / px[:-1] - 1
    lr = np.log(ext["adj_close"]).diff(); vol20 = lr.rolling(20).std().loc[d].values[1:T - 1]   # 進場時點已知之 20 日波動
    res = {}
    for m in ["ARIMAX·all", "ARIMAX·ind", "LSTM·all"]:
        for lag, posf in [(0, lambda s: s[1:T - 1]), (1, lambda s: s[0:T - 2])]:
            pos = posf(P[f"pred_{m}"].values.astype(int))
            r_in, r_out = ret[pos == 1], ret[pos == 0]
            v_in, v_out = vol20[pos == 1], vol20[pos == 0]
            dates = d[1:T - 1]
            keep = ~((dates >= "2025-04-01") & (dates <= "2025-04-30"))
            act = np.prod(1 + ret[keep] * pos[keep]) - 1
            sims = np.array([np.prod(1 + ret[keep] * np.roll(pos, k)[keep]) - 1 for k in range(1, len(pos))])
            res[f"{m}|lag{lag}"] = {"mean_in": r_in.mean(), "mean_out": r_out.mean(), "sd_in": r_in.std(), "sd_out": r_out.std(),
                                   "vol20_in": np.nanmean(v_in), "vol20_out": np.nanmean(v_out),
                                   "corr_pos_vol20": float(np.corrcoef(pos, np.nan_to_num(v_in.mean() if False else vol20))[0, 1]),
                                   "p_emp_excl_apr2025": float(np.mean(sims >= act)) if tag == "holdA" else None}
    out[tag] = res
json.dump(out, open(R("ext_diag.json"), "w"), indent=1, default=float)
for k, v in out.items():
    print(k); print(pd.DataFrame(v).T.round(4).to_string())
