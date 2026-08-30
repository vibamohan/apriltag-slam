#!/usr/bin/env bash
set -euo pipefail

if [[ ! -r /etc/os-release ]]; then
  echo "This setup script requires Ubuntu 26.04." >&2
  exit 1
fi
. /etc/os-release
if [[ "${ID:-}" != "ubuntu" || "${VERSION_CODENAME:-}" != "resolute" ]]; then
  echo "Expected Ubuntu 26.04 (resolute); found ${PRETTY_NAME:-unknown}." >&2
  exit 1
fi

sudo apt-get update
sudo apt-get install -y locales software-properties-common curl
sudo locale-gen en_US en_US.UTF-8
sudo update-locale LC_ALL=en_US.UTF-8 LANG=en_US.UTF-8
sudo add-apt-repository -y universe

ros_source_version="$(curl -fsSL https://api.github.com/repos/ros-infrastructure/ros-apt-source/releases/latest | sed -n 's/.*"tag_name": "\([^"]*\)".*/\1/p')"
if [[ -z "$ros_source_version" ]]; then
  echo "Could not determine ros-apt-source version." >&2
  exit 1
fi
curl -fL -o /tmp/ros2-apt-source.deb "https://github.com/ros-infrastructure/ros-apt-source/releases/download/${ros_source_version}/ros2-apt-source_${ros_source_version}.resolute_all.deb"
sudo dpkg -i /tmp/ros2-apt-source.deb
sudo apt-get update
sudo apt-get install -y \
  ros-lyrical-desktop ros-lyrical-ros-gz \
  ros-lyrical-robot-localization ros-lyrical-apriltag-ros \
  ros-lyrical-launch-testing-ament-cmake ros-dev-tools \
  python3-pytest python3-yaml python3-numpy python3-scipy \
  python3-pandas python3-matplotlib

sudo rosdep init 2>/dev/null || true
rosdep update --rosdistro lyrical
if ! grep -Fq '/opt/ros/lyrical/setup.bash' "$HOME/.bashrc"; then
  printf '\nsource /opt/ros/lyrical/setup.bash\n' >> "$HOME/.bashrc"
fi
echo "ROS 2 Lyrical setup complete. Open a new terminal, then run ./scripts/workspace.bash build."
