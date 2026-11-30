#!/usr/bin/env bash
# One independent device-level DC OP training job per selected circuit.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$HERE/../.." && pwd)"
CIRCUITS=(two_stage_folded_opamp)
MODELS=(op_device_baseline op_device_lasd_v7 op_device_lasd_v9)
SEEDS=(17 29 43)
CONFIG="$HERE/configs/default.json"
RAW_ROOT="$PROJECT_ROOT/runs/raw/full_data"
DATA_CACHE="$HERE/data_cache"
DEVICE="${DEVICE:-cuda}"
# Set a previous result directory to continue its saved models/seeds/configuration.
RESUME_RUN="${RESUME_RUN:-}"
# dataset.max_samples_per_circuit controls the total before train/val/test split.
SLURM_ACCOUNT="${SLURM_ACCOUNT:-b_phzhwu}"
SLURM_PARTITION="${SLURM_PARTITION:-ex01A800}"
SLURM_CPUS="${SLURM_CPUS:-8}"
SLURM_GPUS="${SLURM_GPUS:-1}"
SLURM_MEM="${SLURM_MEM:-80G}"
SLURM_TIME="${SLURM_TIME:-10-00:00:00}"
export JEPA_CONDA_HOME="${JEPA_CONDA_HOME:-/share/software/anaconda3}"
export JEPA_CONDA_ENV="${JEPA_CONDA_ENV-newbase}"
# --dry-run creates nothing; --local runs inside the current allocation.
args=(--mode single --circuits "${CIRCUITS[@]}" --models "${MODELS[@]}" --seeds "${SEEDS[@]}"
    --config "$CONFIG" --raw-root "$RAW_ROOT" --data-cache "$DATA_CACHE" --device "$DEVICE"
    --account "$SLURM_ACCOUNT" --partition "$SLURM_PARTITION" --cpus "$SLURM_CPUS"
    --gpus "$SLURM_GPUS" --mem "$SLURM_MEM" --time "$SLURM_TIME")
if [[ -n "$RESUME_RUN" ]]; then args+=(--resume-run "$RESUME_RUN"); fi
cd "$PROJECT_ROOT"
exec "${JEPA_SUBMIT_PYTHON:-python3}" "$HERE/launch.py" "${args[@]}" "$@"
