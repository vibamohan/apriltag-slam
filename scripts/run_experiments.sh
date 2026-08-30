#!/usr/bin/env bash
set -euo pipefail
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ ! -r /opt/ros/lyrical/setup.bash ]]; then
  echo "ROS 2 Lyrical is required. Run ./scripts/setup_ubuntu.bash." >&2
  exit 1
fi
if [[ ! -r "$repo_root/install/setup.bash" ]]; then
  echo "Build the workspace first with ./scripts/workspace.bash build." >&2
  exit 1
fi
set +u
source /opt/ros/lyrical/setup.bash
source "$repo_root/install/setup.bash"
set -u
export ROS_LOG_DIR="${ROS_LOG_DIR:-$repo_root/log/ros}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/localization-matplotlib}"
mkdir -p "$ROS_LOG_DIR" "$MPLCONFIGDIR"
exec python3 "$repo_root/experiments/runners/harness.py" "$@"
