#!/usr/bin/env bash
set -euo pipefail
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ $# -ne 1 ]]; then
  echo "Usage: $0 results/<suite-or-run>" >&2
  exit 2
fi
set +u
source /opt/ros/lyrical/setup.bash
source "$repo_root/install/setup.bash"
set -u
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/localization-matplotlib}"
mkdir -p "$MPLCONFIGDIR"
exec python3 "$repo_root/experiments/evaluation/reevaluate.py" "$1"
