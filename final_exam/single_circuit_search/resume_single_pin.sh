#!/usr/bin/env bash
# Resume a saved parent campaign; --time and --mem (or their env vars) are required.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${JEPA_SUBMIT_PYTHON:-python3}"
exec "$PYTHON" "$HERE/../common/resume_campaign_pin.py" --kind single "$@"
