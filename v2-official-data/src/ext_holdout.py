# -*- coding: utf-8 -*-
"""ext_holdout.py — 2025-01-02 起之一次性保留期預測（兩種事前固定之協定）

協定 A（凍結模型）：全部模型沿用原研究之訓練期（2010-01-29～2021-12-27）估計結果，
    參數、權重、標準化統計量一律不更動；ARIMA/ARIMAX 僅以卡爾曼濾波器逐日更新狀態。
    本協定之評估期預測（2021-12-28～2024-12-30）須與原研究結果逐日一致，作為程式正確性之驗證。
協定 B（延伸訓練）：以相同規格、相同種子，將訓練資料延伸至 2024-12-30（原訓練＋評估期）
    重新估計一次，再對保留期做一步預測；ARIMA 階數固定為 (1,1,0)，不重新選模。
用法：python ext_holdout.py A | B
輸出：results/holdout_preds_{A,B}.csv
"""
import os, sys, json, time
import numpy as np, pandas as pd
from config import RESULTS_DIR, CKPT_DIR, LOOKBACK, LSTM_SEEDS, EPOCHS, BATCH_SIZE
from ext_common import (build_ext, standardize, exog, lstm_input, arima_path, seq, majority,
                        GROUPS, HOLDOUT_START, N_TRAIN, N_MAIN)

proto = sys.argv[1]
d = build_ext()
N = len(d)
h0 = int(np.searchsorted(d["date"].values, np.datetime64(HOLDOUT_START)))
assert d["date"].iloc[N_MAIN - 1] == pd.Timestamp("2024-12-30"), d["date"].iloc[N_MAIN - 1]
n_fit = N_TRAIN if proto == "A" else N_MAIN
start = N_TRAIN if proto == "A" else h0          # A：自原評估期起預測（供驗證）
X, lrs = standardize(d, n_fit)
logp = np.log(d["adj_close"].values)
y = d["y"].values
out = pd.DataFrame({"date": d["date"].iloc[start:].values, "y_true": y[start:]})
out["pred_AlwaysUp"] = 1
out["pred_Momentum"] = (d["ret_1"].values[start:] >= 0).astype(int)
meta = {"protocol": proto, "n_fit": n_fit, "start": str(d['date'].iloc[start].date()),
        "holdout_start_idx": h0, "N": N, "last_decision_day": str(d['date'].iloc[-1].date())}

# ARIMA / ARIMAX（階數 (1,1,0)）
t0 = time.time()
for g, nm in [("G0_price", "ARIMA"), ("G1_aux", "ARIMAX·aux"), ("G2_ind", "ARIMAX·ind"), ("G3_all", "ARIMAX·all")]:
    p, yh, conv = arima_path(logp, n_fit, start, (1, 1, 0), exog(X, g))
    out[f"pred_{nm}"] = p; out[f"yhat_{nm}"] = yh; meta[f"conv_{nm}"] = conv
out["logp"] = logp[start:]
print("arima done", round(time.time() - t0))

# Logit
from sklearn.linear_model import LogisticRegression
for g, nm in [("G1_aux", "Logit·aux"), ("G2_ind", "Logit·ind"), ("G3_all", "Logit·all")]:
    Xg = exog(X, g)
    clf = LogisticRegression(penalty="l2", C=1.0, max_iter=2000).fit(Xg[:n_fit], y[:n_fit])
    out[f"pred_{nm}"] = clf.predict(Xg[start:]).astype(int)
    out[f"proba_{nm}"] = clf.predict_proba(Xg[start:])[:, 1]

# LSTM
from model_lstm import build_model, set_seeds
import tensorflow as tf
lname = {"G0_price": "LSTM·price", "G1_aux": "LSTM·aux", "G2_ind": "LSTM·ind", "G3_all": "LSTM·all"}
seed_rows = []
for g in GROUPS:
    Xg = lstm_input(X, lrs, g)
    Xs_all = seq(Xg)                                   # 對應決策日 LOOKBACK-1 … N-1
    Xte = Xs_all[start - (LOOKBACK - 1):]
    preds, probs = [], []
    for s in LSTM_SEEDS:
        if proto == "A":
            set_seeds(s)
            m = build_model(Xte.shape[1:], s)
            m.load_weights(os.path.join(CKPT_DIR, f"lstm_{g}_seed{s}.best.weights.h5"))
            hist = None
        else:
            set_seeds(s)
            Xtr = Xs_all[:n_fit - (LOOKBACK - 1)]; ytr = y[LOOKBACK - 1:n_fit].astype(np.float32)
            v = int(len(Xtr) * 0.9)
            m = build_model(Xtr.shape[1:], s)
            hist = {"loss": [], "val_loss": []}; best = np.inf; bw = None
            for ep in range(EPOCHS):
                h = m.fit(Xtr[:v], ytr[:v], validation_data=(Xtr[v:], ytr[v:]), epochs=1,
                          batch_size=BATCH_SIZE, shuffle=False, verbose=0)
                hist["loss"].append(float(h.history["loss"][0])); vl = float(h.history["val_loss"][0])
                hist["val_loss"].append(vl)
                if vl <= best:
                    best = vl; bw = m.get_weights()
                e = len(hist["val_loss"]); bi = int(np.argmin(hist["val_loss"]))
                if e > 5 and e - 1 - bi >= 5:
                    break
            m.set_weights(bw)
        pb = m.predict(Xte, verbose=0).reshape(-1)
        probs.append(pb); preds.append((pb >= 0.5).astype(int))
        seed_rows.append({"group": g, "seed": s, "n_epochs": None if hist is None else len(hist["loss"]),
                          "best_epoch": None if hist is None else int(np.argmin(hist["val_loss"])) + 1,
                          "proba": pb.tolist()})
        tf.keras.backend.clear_session()
        print(g, s, "ok", round(time.time() - t0))
    out[f"pred_{lname[g]}"] = majority(preds)
    out[f"proba_{lname[g]}"] = np.mean(probs, axis=0)
    for s, pb in zip(LSTM_SEEDS, probs):
        out[f"seedproba_{lname[g]}_{s}"] = pb
out.to_csv(os.path.join(RESULTS_DIR, f"holdout_preds_{proto}.csv"), index=False)
json.dump(meta, open(os.path.join(RESULTS_DIR, f"holdout_meta_{proto}.json"), "w"), indent=1, ensure_ascii=False)
print("DONE", meta)
