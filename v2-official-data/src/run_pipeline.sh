#!/bin/bash
# 完整重現流程（於 code/ 目錄執行；需連網者為 twse_fetch.py）
set -e
PY=${PY:-python}
$PY twse_fetch.py 2010-01 2026-09
$PY data_build_official.py
$PY ext_data.py
$PY run_all.py prep
until $PY run_all.py wf | grep -q WF_ALL_DONE; do :; done
until $PY run_all.py lstm | grep -q LSTM_ALL_DONE; do :; done
$PY run_all.py assemble
$PY run_all.py backtest
until $PY wf010.py | grep -q DONE010; do :; done
$PY r010.py
$PY extra_analyses.py
$PY tests_unit.py
$PY ext_eval.py
$PY ext_holdout.py A
$PY ext_holdout.py B
$PY ext_results.py
$PY ext_diag.py
$PY figures.py
$PY build_docx.py pass1   # 以 Word 或 LibreOffice 轉出 PDF 後：
# $PY build_docx.py parse && $PY build_docx.py pass2
