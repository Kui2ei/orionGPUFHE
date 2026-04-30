#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="/home/bfz/PRNG_COMPARE/PNP"
EXAMPLES_DIR="$ROOT_DIR/Orion-GPUFHE/examples"
PYTHON_BIN="$ROOT_DIR/.venv/bin/python"

cd "$EXAMPLES_DIR"

# Stage-1 sweep with AUTO_LOAD_KEYS comparison and expanded ranges.
export SWEEP_MODE="grid"
export SWEEP_LOGN_LIST="13,14,15,16,17,18"
export SWEEP_DNUM_LIST="1,2,3"
export SWEEP_LOG_BS_SLOTS_LIST="12,13,14,15,16"
export SWEEP_LEVEL_BUDGET_PAIRS="3,3;4,4;5,5;6,6;7,7;8,8"
export SWEEP_ENCODE_BS_FFT_LIST="0,1"
export SWEEP_AUTO_LOAD_KEYS_LIST="0,1"
export SWEEP_ROT_LIST_LIMIT_LIST="10,20,30,60,100"
export SWEEP_MAX_CASES="128"
export SWEEP_CASE_TIMEOUT_S="${SWEEP_CASE_TIMEOUT_S:-7200}"

# Resume from the latest summary by default; only unfinished/failed cases will run.
if [[ -z "${SWEEP_RESUME_SUMMARY:-}" ]]; then
	latest_summary="$(ls -1t sweep_outputs/memory_sweep_summary_*.csv 2>/dev/null | head -n 1 || true)"
	if [[ -n "$latest_summary" ]]; then
		export SWEEP_RESUME_SUMMARY="$latest_summary"
		echo "[RUN] auto resume summary: $SWEEP_RESUME_SUMMARY"
	fi
fi

echo "[RUN] SWEEP_CASE_TIMEOUT_S=$SWEEP_CASE_TIMEOUT_S"

"$PYTHON_BIN" sweep_memory_cuda_grid.py
