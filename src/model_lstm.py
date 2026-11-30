# -*- coding: utf-8 -*-
"""model_lstm.py — LSTM 兩版本公平對照（可斷點續跑、多隨機種子）

公平對照設計：
  • LSTM(Close Only)：輸入 = 1 維（adj_close 之對數價格，訓練集標準化）。
  • LSTM(Close+Indicators)：輸入 = 1 維對數價格 + 19 個技術指標 = 20 維。
    兩版本除輸入特徵外，架構、lookback、訓練流程、資料期間、評估區間完全相同。
  • 序列定義：X_seq(t) = 特徵列 [t-LOOKBACK+1, …, t]（含 t 日），預測 y_t（t→t+1 方向）。
  • 測試集序列以「訓練集尾端 LOOKBACK−1 日 + 測試集」銜接，
    故測試集每一日都有預測，共同評估區間 = 全測試集。
  • 標準化：Imputer/Scaler 僅以訓練集 fit。
  • 隨機性：每種子設定 PYTHONHASHSEED / numpy / tensorflow 種子並啟用
    deterministic ops；共 5 個種子，回報平均±標準差與逐種子結果。
"""
import os, json, random
import numpy as np


def set_seeds(seed):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    import tensorflow as tf
    tf.random.set_seed(seed)
    try:
        tf.config.experimental.enable_op_determinism()
    except Exception:
        pass


def make_sequences(X, y, lookback):
    """X_seq[i] = X[i-lookback+1 … i]（含第 i 列），y_seq[i] = y[i]。"""
    Xs, ys, idx = [], [], []
    for i in range(lookback - 1, len(X)):
        Xs.append(X[i - lookback + 1: i + 1])
        ys.append(y[i])
        idx.append(i)
    return np.array(Xs, dtype=np.float32), np.array(ys, dtype=np.float32), np.array(idx)


def build_model(input_shape, seed, units=16, dense=8):
    """右尺寸 LSTM（P1-8）：單層 LSTM(units) + Dense(dense)。
    以 units=16 計，參數量約 1.6–2.5k（視輸入維度），與訓練序列 ~2,900 相稱，
    大幅降低容量／樣本失衡（舊版雙層 64→32→16 約 3 萬參數）。
    """
    import tensorflow as tf
    from tensorflow.keras import layers, models
    init = tf.keras.initializers.GlorotUniform(seed=seed)
    m = models.Sequential([
        layers.Input(shape=input_shape),
        layers.LSTM(units, kernel_initializer=init),
        layers.Dropout(0.2, seed=seed),
        layers.Dense(dense, activation="relu", kernel_initializer=init),
        layers.Dense(1, activation="sigmoid", kernel_initializer=init),
    ])
    m.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    return m


def train_resumable(tag, seed, X_train, y_train, X_test_ext, y_test, lookback,
                    max_epochs, batch_size, out_dir, ckpt_dir,
                    patience=5, time_budget=28):
    """可斷點續跑之訓練：每次呼叫訓練若干 epoch（時間預算內），
    以檔案保存權重與 history；達 early-stopping 條件或 max_epochs 即完成，
    完成時以「驗證 loss 最佳之權重」對測試集輸出機率。
    回傳 dict 或 None（未完成，需再呼叫）。
    """
    import time, json as _json
    import tensorflow as tf
    t0 = time.time()
    set_seeds(seed)
    Xtr, ytr, _ = make_sequences(X_train, y_train, lookback)
    n = len(Xtr); v = int(n * 0.9)
    Xte, yte, _ = make_sequences(
        X_test_ext, np.concatenate([np.zeros(lookback - 1), y_test]), lookback)
    assert len(yte) == len(y_test), f"test seq misaligned: {len(yte)} vs {len(y_test)}"

    base = os.path.join(ckpt_dir, f"lstm_{tag}_seed{seed}")
    wpath, bpath, hpath = base + ".weights.h5", base + ".best.weights.h5", base + ".hist.json"
    model = build_model(Xtr.shape[1:], seed)
    hist = {"loss": [], "accuracy": [], "val_loss": [], "val_accuracy": []}
    if os.path.exists(hpath):
        hist = _json.load(open(hpath))
        model.load_weights(wpath)

    def _finished():
        e = len(hist["val_loss"])
        if e >= max_epochs:
            return True
        if e > patience:
            best = int(np.argmin(hist["val_loss"]))
            if e - 1 - best >= patience:
                return True
        return False

    while not _finished() and time.time() - t0 < time_budget:
        h = model.fit(Xtr[:v], ytr[:v], validation_data=(Xtr[v:], ytr[v:]),
                      epochs=1, batch_size=batch_size, shuffle=False, verbose=0)
        for k in hist:
            hist[k].append(float(h.history[k][0]))
        # 若本 epoch 為 val_loss 新低，另存最佳權重
        if hist["val_loss"][-1] <= min(hist["val_loss"]):
            model.save_weights(bpath)
        model.save_weights(wpath)
        _json.dump(hist, open(hpath, "w"))

    if not _finished():
        print(f"[LSTM {tag} seed{seed}] epoch {len(hist['loss'])}/{max_epochs} (checkpointed)")
        return None
    model.load_weights(bpath)          # 還原驗證 loss 最佳權重
    proba = model.predict(Xte, verbose=0).reshape(-1)
    res = {"tag": tag, "seed": seed,
           "proba": [float(p) for p in proba],
           "pred": [int(p >= 0.5) for p in proba],
           "history": hist,
           "best_epoch": int(np.argmin(hist["val_loss"])) + 1,
           "n_epochs_ran": len(hist["loss"])}
    _json.dump(res, open(os.path.join(out_dir, f"lstm_{tag}_seed{seed}.json"), "w"))
    print(f"[LSTM {tag} seed{seed}] DONE epochs={res['n_epochs_ran']} best={res['best_epoch']}")
    return res
