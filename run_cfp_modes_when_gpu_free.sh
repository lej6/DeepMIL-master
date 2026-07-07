#!/usr/bin/env bash
set -Eeuo pipefail

cd "$(dirname "$0")"

GPU_ID="${GPU_ID:-auto}"
MAX_USED_MB="${MAX_USED_MB:-1000}"
CHECK_INTERVAL="${CHECK_INTERVAL:-60}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
PYTHONUNBUFFERED="${PYTHONUNBUFFERED:-1}"
MAX_EPOCH="${MAX_EPOCH:-30}"
MODES="${MODES:-1 2 3 4 5}"
LOG_ROOT="${LOG_ROOT:-logs/cfp_modes_$(date +%Y%m%d_%H%M%S)}"
DRY_RUN="${DRY_RUN:-0}"

mkdir -p "$LOG_ROOT"

read -r -a MODE_LIST <<< "$MODES"

gpu_used_mb() {
    local gpu="$1"
    nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits \
        | awk -F',' -v target="$gpu" '$1 + 0 == target {gsub(/ /, "", $2); print $2; exit}'
}

choose_free_gpu() {
    local line idx used

    if [[ "$GPU_ID" != "auto" ]]; then
        used="$(gpu_used_mb "$GPU_ID")"
        if [[ -n "$used" && "$used" -le "$MAX_USED_MB" ]]; then
            echo "$GPU_ID"
            return 0
        fi
        return 1
    fi

    while IFS=',' read -r idx used; do
        idx="${idx// /}"
        used="${used// /}"
        if [[ "$used" -le "$MAX_USED_MB" ]]; then
            echo "$idx"
            return 0
        fi
    done < <(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits)

    return 1
}

wait_for_gpu() {
    local gpu
    while true; do
        if gpu="$(choose_free_gpu)"; then
            echo "$gpu"
            return 0
        fi

        echo "[$(date '+%F %T')] No GPU under ${MAX_USED_MB}MiB used; waiting ${CHECK_INTERVAL}s..." \
            | tee -a "$LOG_ROOT/wait.log" >&2
        nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader,nounits \
            | tee -a "$LOG_ROOT/wait.log" >&2
        sleep "$CHECK_INTERVAL"
    done
}

run_mode() {
    local mode="$1"
    local gpu="$2"
    local stamp model_name log_file
    shift 2

    stamp="$(date +%Y%m%d_%H%M%S)"
    model_name="deepmil_cfp_exp${mode}_${stamp}"
    log_file="$LOG_ROOT/exp${mode}_${stamp}.log"

    local cmd=(
        "$PYTHON_BIN" main.py
        --feat-extractor i3d
        --feature-size 2048
        --rgb-list list/ucf-i3d.list
        --test-rgb-list list/ucf-i3d-test.list
        --gt list/gt-ucf.npy
        --gpus "$gpu"
        --max-epoch "$MAX_EPOCH"
        --exp-mode "$mode"
        --model-name "$model_name"
    )

    cmd+=("$@")

    {
        echo "[$(date '+%F %T')] Starting exp-mode ${mode} on GPU ${gpu}"
        echo "Log: $log_file"
        printf 'Command:'
        printf ' %q' "${cmd[@]}"
        echo
    } | tee -a "$LOG_ROOT/runner.log"

    if [[ "$DRY_RUN" == "1" ]]; then
        return 0
    fi

    PYTHONUNBUFFERED="$PYTHONUNBUFFERED" "${cmd[@]}" 2>&1 | tee "$log_file"
    local status="${PIPESTATUS[0]}"
    echo "[$(date '+%F %T')] exp-mode ${mode} exited with ${status}" | tee -a "$LOG_ROOT/runner.log"
    return "$status"
}

{
    echo "Run directory: $LOG_ROOT"
    echo "Modes: ${MODE_LIST[*]}"
    echo "GPU_ID: $GPU_ID"
    echo "MAX_USED_MB: $MAX_USED_MB"
    echo "CHECK_INTERVAL: $CHECK_INTERVAL"
    echo "PYTHON_BIN: $PYTHON_BIN"
    echo "MAX_EPOCH: $MAX_EPOCH"
    echo "Extra args: $*"
} | tee "$LOG_ROOT/runner.log"

for mode in "${MODE_LIST[@]}"; do
    gpu="$(wait_for_gpu)"
    run_mode "$mode" "$gpu" "$@"
done

echo "[$(date '+%F %T')] All requested modes finished." | tee -a "$LOG_ROOT/runner.log"
