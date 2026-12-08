#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec "${JEPA_SUBMIT_PYTHON:-python3}" "$HERE/../common/repair_campaign_pin.py" --kind single "$@"
