#!/usr/bin/env bash
# Pin-graph LASD entry from the single_circuit task directory.
# Edit settings in ../single_circuit_pin/train_lasd_moe_pin.sh.
# Results and logs retain that launcher's single_circuit_pin locations.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec bash "$HERE/../single_circuit_pin/train_lasd_moe_pin.sh" "$@"
