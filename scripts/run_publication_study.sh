#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "usage: $0 OUTPUT_ROOT [publication_study.py options...]" >&2
  exit 2
fi

study_output=$1
shift
repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
if [[ ! -r /opt/ros/lyrical/setup.bash || ! -r "$repo_root/install/setup.bash" ]]; then
  echo "ROS Lyrical and a built workspace are required; run ./scripts/workspace.bash build" >&2
  exit 1
fi
set +u
source /opt/ros/lyrical/setup.bash
source "$repo_root/install/setup.bash"
set -u
export ROS_LOG_DIR="${ROS_LOG_DIR:-$repo_root/log/ros}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/localization-publication-matplotlib}"
mkdir -p "$ROS_LOG_DIR" "$MPLCONFIGDIR"
exec python3 "$repo_root/src/tools/evaluation/publication_study.py" "$study_output" "$@"
