#!/usr/bin/env bash
# Precompute dashboard tables: streams, fold-consistent replay, raw source lines.
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8 PYTHONWARNINGS=ignore HF_HUB_OFFLINE=1 TMP=E:/BOASH/.tmp TEMP=E:/BOASH/.tmp
PY=../.venv/Scripts/python.exe
LOG=../data/day2/ui_chain.log
{
  $PY -m lp2.uidata streams thunderbird &&
  $PY -m lp2.uidata folds bgl &&
  $PY -m lp2.uidata folds thunderbird &&
  $PY -m lp2.uidata rawlines bgl &&
  $PY -m lp2.uidata rawlines thunderbird &&
  echo "UI CHAIN DONE"
} >> "$LOG" 2>&1
