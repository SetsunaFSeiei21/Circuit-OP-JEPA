#!/usr/bin/env bash
# Absolute snapshot path survives Slurm spool copies.
set -euo pipefail
export CIRCUIT_JEPA_ROOT="$1" JEPA_PROJECT_ROOT="$1"
export JEPA_CONDA_HOME="$2" JEPA_CONDA_ENV="$3" JEPA_CODE_COMMIT="$4"
export PYTHONUNBUFFERED=1 PYTHONFAULTHANDLER=1
shift 4
exec bash "$CIRCUIT_JEPA_ROOT/scripts/run/slurm_run.sh" "${JEPA_PYTHON:-python}" -u \
    -m final_exam.single_circuit_search.worker_pin "$@"
