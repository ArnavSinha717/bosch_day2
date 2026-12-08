#!/usr/bin/env bash
# Thunderbird after ingest: semantic -> bins -> features. Logs in data/day2/tb_chain.log
set -e
cd "$(dirname "$0")/.."
export TMP=E:/BOASH/.tmp TEMP=E:/BOASH/.tmp PYTHONWARNINGS=ignore HF_HUB_OFFLINE=1
PY=../.venv/Scripts/python.exe
$PY -m lp2.semantic thunderbird
$PY -m lp2.bins thunderbird
$PY -m lp2.features thunderbird
echo CHAIN_DONE
