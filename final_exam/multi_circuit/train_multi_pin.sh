#!/usr/bin/env bash
# Edit settings here. A model is trained jointly on ALL selected circuits.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$HERE/../.." && pwd)"
CIRCUITS=(two_stage_folded_opamp Opamp1)
MODELS=(
    mlp_pin
    xgboost_pin
    gat_pin
    deepgen_supervised_pin
    deepgen_op_pretrained_pin
    gtn_pin
    zerosim_supervised_pin
    accformer_pin
    # multi_accformer_pin           # ACCFormer with LayerNorm at the original BatchNorm positions
    # accformer_pin_v2
    # accformer_pin_v3
    # accformer_pin_v4
    # multi_accformer_pin_v2
    # multi_accformer_pin_v3
    # multi_accformer_pin_v4
    # multi_deepgen_supervised_pin  # DeepGEN with LayerNorm at the original BatchNorm positions
    device_op_cascade_pin
    # width_decoder_pin
    # lasd_graph_layer_headwise_detach_pin
    # lasd_graph_layer_headwise_detach_pin_v1
    # lasd_graph_layer_headwise_detach_pin_v2
    # lasd_graph_layer_headwise_detach_pin_v3
    # lasd_graph_layer_headwise_detach_pin_v4
    # lasd_graph_layer_headwise_detach_pin_v5
    # lasd_graph_layer_headwise_detach_pin_v6
    # lasd_graph_layer_headwise_detach_pin_v7
    # lasd_graph_layer_headwise_detach_pin_v8
    # lasd_graph_layer_headwise_detach_pin_v9
    # lasd_graph_layer_headwise_detach_pin_v10
    # lasd_graph_layer_headwise_detach_pin_v11
    # lasd_graph_layer_headwise_detach_pin_v_12
    # lasd_graph_layer_headwise_detach_pin_v_13
    # lasd_graph_layer_headwise_detach_pin_v14a
    # lasd_graph_layer_headwise_detach_pin_v14b
    # lasd_graph_layer_headwise_detach_pin_v15
)
SEARCH_SEED=11
SEEDS=(17 29 43 59 71)
MODE="all"                           # all / search / train
FIXED_CONFIG=0                       # train only: bypass HPO with model JSONs
CAMPAIGN=""                          # Resume path: results_pin/multi_..._pin; saved settings win
CONFIG_DIR="$HERE/configs_pin"       # models/<name>.json + search_spaces/<name>.json
PROTOCOL="$CONFIG_DIR/protocol_pin.json"  # sampling count/seed, split, normalization
RAW_ROOT="$PROJECT_ROOT/runs/raw/full_data"
DEVICE="cuda"
MAX_CONCURRENT=2                     # GPU jobs, each executes one model's trials/seeds serially
STORAGE_MODE="lean"                  # lean (recommended) / full; saved campaign policy wins on resume
DATA_CACHE_DIR="$HERE/cache_pin/data" # Same-dataset campaigns share compressed data via hardlinks
# Optional node-local scratch for temporary XGBoost tables (must fit one train+val table).
# export JEPA_XGBOOST_TMPDIR="/path/to/node-local/scratch"
SLURM_ACCOUNT="${SLURM_ACCOUNT:-b_phzhwu}"
SLURM_PARTITION="${SLURM_PARTITION:-ex01A800}"
SLURM_CPUS="${SLURM_CPUS:-8}"
SLURM_MEM="${SLURM_MEM:-80G}"
SLURM_TIME="${SLURM_TIME:-10-00:00:00}"
export JEPA_CONDA_ENV="${JEPA_CONDA_ENV-newbase}"
export JEPA_CONDA_HOME="${JEPA_CONDA_HOME:-/share/software/anaconda3}"
# Submission planning uses stdlib only. Compute jobs activate the environment above.
PYTHON="${JEPA_SUBMIT_PYTHON:-python3}"
args=(--circuits "${CIRCUITS[@]}" --models "${MODELS[@]}" --seeds "${SEEDS[@]}"
    --search-seed "$SEARCH_SEED" --mode "$MODE" --config-dir "$CONFIG_DIR" --protocol "$PROTOCOL"
    --raw-root "$RAW_ROOT" --device "$DEVICE" --max-concurrent "$MAX_CONCURRENT"
    --storage-mode "$STORAGE_MODE" --data-cache-dir "$DATA_CACHE_DIR"
    --account "$SLURM_ACCOUNT" --partition "$SLURM_PARTITION" --cpus "$SLURM_CPUS"
    --mem "$SLURM_MEM" --time "$SLURM_TIME")
if [[ -n "$CAMPAIGN" ]]; then args+=(--campaign "$CAMPAIGN"); fi
if (( FIXED_CONFIG )); then args+=(--fixed-config); fi
cd "$PROJECT_ROOT"
exec "$PYTHON" "$HERE/launch_pin.py" "${args[@]}" "$@"
