#!/usr/bin/env bash
# The submitted controller and original training snapshot are both absolute paths.
set -euo pipefail
export CIRCUIT_JEPA_ROOT="$1" JEPA_PROJECT_ROOT="$1"
export JEPA_CONDA_HOME="$2" JEPA_CONDA_ENV="$3" JEPA_CODE_COMMIT="$4"
export PYTHONUNBUFFERED=1 PYTHONFAULTHANDLER=1
REPAIR_WORKER="$5"
shift 5
exec bash "$CIRCUIT_JEPA_ROOT/scripts/run/slurm_run.sh" "${JEPA_PYTHON:-python}" -u \
    "$REPAIR_WORKER" "$@"
