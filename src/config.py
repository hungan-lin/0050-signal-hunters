# -*- coding: utf-8 -*-
"""config.py — 全域設定（完整版 v5）
所有路徑一律相對於本檔案所在資料夾，無任何硬編碼絕對路徑。
"""
import os

CODE_DIR    = os.path.dirname(os.path.abspath(__file__))
BASE_DIR    = os.path.dirname(CODE_DIR)                 # 最終修正版/
DATA_DIR    = os.path.join(BASE_DIR, "data")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
FIG_DIR     = os.path.join(BASE_DIR, "figures")
LOG_DIR     = os.path.join(BASE_DIR, "logs")
CKPT_DIR    = os.path.join(BASE_DIR, "checkpoints")
for _d in (DATA_DIR, RESULTS_DIR, FIG_DIR, LOG_DIR, CKPT_DIR):
    os.makedirs(_d, exist_ok=True)

# ── 資料 ──────────────────────────────────────────────────────────
RAW_CSV     = os.path.join(DATA_DIR, "0050_daily_2010_2024_raw.csv")     # 原始（含缺陷）
FROZEN_CSV  = os.path.join(DATA_DIR, "0050_daily_2010_2024_final.csv")   # 凍結最終資料
DIV_JSON    = os.path.join(CODE_DIR, "dividends_0050.json")
TWSE_JSON   = os.path.join(CODE_DIR, "twse_checkpoints.json")

START_DATE  = "2010-01-04"
END_DATE    = "2024-12-31"   # 含當日（下載器需以 end=2025-01-01 呼叫 yfinance）

# ── 實驗設計 ──────────────────────────────────────────────────────
TRAIN_RATIO = 0.8
LOOKBACK    = 30
LSTM_SEEDS  = [42, 123, 2024, 7, 555]
EPOCHS      = 30
BATCH_SIZE  = 32
ARIMAX_ORDERS = [(1, 1, 1), (2, 1, 2), (3, 1, 3)]   # 敏感性分析階數（另加 AIC 選出者）

# ── 交易成本（乘法扣除）───────────────────────────────────────────
COMMISSION_RATE = 0.001425   # 券商公告牌告上限 0.1425%
TAX_RATE_SELL   = 0.001      # ETF 證交稅 0.1%（僅賣出）
SLIPPAGE_RATE   = 0.001      # 滑價假設 0.1%
RF_ANNUAL       = 0.01       # Sharpe 無風險利率（年化 1%，近似台銀一年期定存）

# 成本敏感性分析格點
COMMISSION_GRID = [0.001425, 0.000855, 0.0004]   # 牌告 / 6折 / 2.8折
SLIPPAGE_GRID   = [0.0, 0.0005, 0.001]

# 統計檢定
BOOT_B     = 2000     # 區塊 bootstrap 次數
BLOCK_LEN  = 20       # 區塊長度（約一個月交易日）
BOOT_SEED  = 20240501
