#!/usr/bin/env bash
# Absolute source/run paths survive Slurm copying this script to its spool.
set -euo pipefail
(( $# == 6 )) || { echo 'Usage: run.sh SOURCE RUN CONDA_HOME CONDA_ENV PYTHON fresh|resume' >&2; exit 2; }
JEPA_SOURCE_ROOT="$1"
JEPA_RUN_ROOT="$2"
export JEPA_CONDA_HOME="$3" JEPA_CONDA_ENV="$4"
JEPA_RUN_PYTHON="$5"
JEPA_RUN_POLICY="$6"
[[ -f "$JEPA_SOURCE_ROOT/final_exam/op_test/launch.py" ]] || { echo 'Missing submitted source snapshot' >&2; exit 1; }
export CIRCUIT_JEPA_ROOT="$JEPA_SOURCE_ROOT" JEPA_PROJECT_ROOT="$JEPA_SOURCE_ROOT"
export PYTHONUNBUFFERED=1
args=(--execute-run "$JEPA_RUN_ROOT")
case "$JEPA_RUN_POLICY" in
    fresh) ;;
    resume) args+=(--resume) ;;
    *) echo 'Policy must be fresh or resume' >&2; exit 2 ;;
esac
exec bash "$JEPA_SOURCE_ROOT/scripts/run/slurm_run.sh" "$JEPA_RUN_PYTHON" -u \
    "$JEPA_SOURCE_ROOT/final_exam/op_test/launch.py" "${args[@]}"
