#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"
export ROS_LOG_DIR="${ROS_LOG_DIR:-$repo_root/log/ros}"
mkdir -p "$ROS_LOG_DIR"
if [[ ! -r /opt/ros/lyrical/setup.bash ]]; then
  echo "ROS 2 Lyrical is not installed. Run ./scripts/setup_ubuntu.bash first." >&2
  exit 1
fi
# ROS environment hooks are not guaranteed to be compatible with nounset.
set +u
source /opt/ros/lyrical/setup.bash
set -u

case "${1:-}" in
  deps) rosdep install --from-paths src --ignore-src --rosdistro lyrical -r -y ;;
  build)
    rosdep install --from-paths src --ignore-src --rosdistro lyrical -r -y
    colcon build --symlink-install --cmake-args -DCMAKE_BUILD_TYPE=RelWithDebInfo
    ;;
  test)
    set +u
    source install/setup.bash
    set -u
    colcon test
    colcon test-result --verbose
    ;;
  sim)
    source install/setup.bash
    ros2 launch robot_bringup simulation.launch.py world:=static_world rviz:=true headless:=false
    ;;
  sim-headless)
    source install/setup.bash
    ros2 launch robot_bringup simulation.launch.py world:=static_world rviz:=false headless:=true
    ;;
  *) echo "Usage: $0 {deps|build|test|sim|sim-headless}" >&2; exit 2 ;;
esac
