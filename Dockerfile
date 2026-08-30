FROM ros:lyrical-ros-base-resolute
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
    ros-lyrical-desktop ros-lyrical-ros-gz ros-lyrical-robot-localization \
    ros-lyrical-apriltag-ros ros-lyrical-launch-testing-ament-cmake \
    ros-dev-tools python3-pytest python3-yaml python3-numpy python3-scipy \
    python3-pandas python3-matplotlib git && rm -rf /var/lib/apt/lists/*
RUN echo 'source /opt/ros/lyrical/setup.bash' >> /root/.bashrc
WORKDIR /workspace
CMD ["bash"]
