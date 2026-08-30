# Platform simulation

This package runs the research platform in Gazebo with ROS 2 Lyrical. It
provides the worlds, AprilTag models, deterministic robot trajectory, sensor
normalization, controlled failure injection, and simulator ground truth used by
the localization and landmark-repair experiments.

## Prerequisites

The supported environment is Ubuntu 26.04 with ROS 2 Lyrical. Install the
repository dependencies and build the workspace from the repository root:

```bash
./scripts/setup_ubuntu.bash
./scripts/workspace.bash build
```

For every new terminal, source ROS and the workspace:

```bash
source /opt/ros/lyrical/setup.bash
source install/setup.bash
```

## Start the platform

Launch the default world with Gazebo and RViz:

```bash
ros2 launch robot_bringup simulation.launch.py \
  world:=static_world \
  headless:=false \
  rviz:=true
```

The repository shortcut runs the same interactive configuration:

```bash
./scripts/workspace.bash sim
```

For software rendering, CI, or a machine without a display, use headless mode:

```bash
./scripts/workspace.bash sim-headless
```

or:

```bash
ros2 launch robot_bringup simulation.launch.py \
  world:=static_world \
  headless:=true \
  rviz:=false
```

Stop the simulation with `Ctrl-C`. The launch system shuts down Gazebo, the ROS
nodes, and bridges together.

## Available worlds

Pass one of these names through the `world` launch argument:

| World | Purpose |
| --- | --- |
| `static_world` | Small baseline environment for development and smoke tests. |
| `noisy_camera_world` | Baseline geometry with less favorable camera conditions. |
| `corridor_world` | Long, constrained geometry with tags on opposing walls. |
| `cluttered_office_world` | Occlusion, varied ranges, and less uniform viewpoints. |
| `open_room_world` | Asymmetric final-evaluation geometry. |

Example:

```bash
ros2 launch robot_bringup simulation.launch.py \
  world:=corridor_world headless:=true rviz:=false
```

World definitions live in [`worlds/`](worlds/). The AprilTag models in
[`models/`](models/) use unique Tag36h11 IDs `0` through `5`.

## Move the robot

The robot accepts differential-drive velocity commands on `/cmd_vel`.

Drive forward manually:

```bash
ros2 topic pub /cmd_vel geometry_msgs/msg/Twist \
  "{linear: {x: 0.3}, angular: {z: 0.0}}" -r 10
```

Turn in place:

```bash
ros2 topic pub /cmd_vel geometry_msgs/msg/Twist \
  "{linear: {x: 0.0}, angular: {z: 0.4}}" -r 10
```

Stop publishing with `Ctrl-C`, then publish one zero command if necessary:

```bash
ros2 topic pub /cmd_vel geometry_msgs/msg/Twist \
  "{linear: {x: 0.0}, angular: {z: 0.0}}" --once
```

For deterministic repeated observations, enable the configured trajectory:

```bash
ros2 launch robot_bringup simulation.launch.py \
  world:=static_world \
  drive_trajectory:=true \
  headless:=true rviz:=false
```

The velocity segments and durations are defined in
[`config/trajectory_baseline.yaml`](config/trajectory_baseline.yaml). The
trajectory begins with a settling period so Gazebo, sensors, TF, and AprilTag
detection can initialize before movement.

## Controlled scenario events

`scenario_controller` applies deterministic events using Gazebo entity-command
services. Event time is simulation time, not wall-clock time.

### Move a landmark

This example moves tag 0 by 20 cm at four simulated seconds:

```bash
ros2 launch robot_bringup simulation.launch.py \
  world:=static_world \
  scenario:=tag_0_moved_20cm \
  event_type:=translated \
  event_time:=4.0 \
  event_entity:=tag_0 \
  event_tag_id:=0 \
  event_old_pose:='[1.57,2.32,1.0,1.5708,0.0,-0.594]' \
  event_new_pose:='[1.57,2.52,1.0,1.5708,0.0,-0.594]' \
  drive_trajectory:=true \
  mutation_enabled:=false \
  headless:=true rviz:=false
```

`mutation_enabled:=false` keeps map repair in shadow mode while diagnosis still
runs. Set it to `true` only when intentionally testing graph repair.

### Temporarily occlude a landmark

The worlds contain an `occluder` model below the floor. This event moves it in
front of tag 0 for eight simulated seconds and then restores it:

```bash
ros2 launch robot_bringup simulation.launch.py \
  world:=static_world \
  scenario:=tag_0_occluded \
  event_type:=occluded \
  event_time:=4.0 \
  event_duration:=8.0 \
  event_entity:=occluder \
  event_tag_id:=0 \
  event_old_pose:='[1.57,2.32,1.0,1.5708,0.0,-0.594]' \
  event_new_pose:='[1.57,2.32,1.0,1.5708,0.0,-0.594]' \
  event_entity_pose:='[1.45,2.20,1.0,0.0,0.0,-0.594]' \
  drive_trajectory:=true \
  headless:=true rviz:=false
```

### Remove a landmark

```bash
ros2 launch robot_bringup simulation.launch.py \
  world:=static_world \
  scenario:=tag_0_removed \
  event_type:=removed \
  event_time:=4.0 \
  event_entity:=tag_0 \
  event_tag_id:=0 \
  event_old_pose:='[1.57,2.32,1.0,1.5708,0.0,-0.594]' \
  event_new_pose:='[1.57,2.32,1.0,1.5708,0.0,-0.594]' \
  drive_trajectory:=true \
  headless:=true rviz:=false
```

### Inject robot odometry error

The fault is applied to wheel odometry before the EKF. This permits evaluation
of whether the health model distinguishes a shared robot-pose fault from one
moved landmark:

```bash
ros2 launch robot_bringup simulation.launch.py \
  world:=static_world \
  scenario:=robot_pose_fault \
  event_type:=robot_pose_fault \
  event_time:=4.0 \
  event_duration:=8.0 \
  odom_fault_start:=4.0 \
  odom_fault_duration:=8.0 \
  odom_fault_x:=0.35 \
  odom_fault_y:=-0.10 \
  odom_fault_yaw:=0.12 \
  drive_trajectory:=true \
  headless:=true rviz:=false
```

### Sensor-noise parameters

Noise is reproducible when the same `seed` is used:

```bash
ros2 launch robot_bringup simulation.launch.py \
  world:=static_world \
  seed:=1234 \
  camera_noise_stddev:=0.01 \
  gyro_noise_stddev:=0.002 \
  accelerometer_noise_stddev:=0.03 \
  encoder_position_stddev:=0.001 \
  encoder_velocity_stddev:=0.005 \
  headless:=true rviz:=false
```

## Important topics

### Simulator and sensor topics

| Topic | Type/purpose |
| --- | --- |
| `/clock` | Gazebo simulation time. |
| `/camera/image_raw` | Normalized camera image used by AprilTag detection. |
| `/camera/camera_info` | Camera calibration. |
| `/imu/data` | Normalized simulated IMU. |
| `/wheel_odom` | Gazebo wheel odometry before injected noise/faults. |
| `/raw_odom` | Noisy/faulted odometry supplied to the EKF. |
| `/odom` | Filtered robot-pose estimate used by localization. |
| `/ground_truth/odom` | Independent Gazebo robot ground truth. |
| `/tag_detections` | Raw AprilTag detections. |
| `/landmark_observations` | Normalized observations supplied to mapping. |

### Diagnosis and repair topics

| Topic | Purpose |
| --- | --- |
| `/visibility_expectations` | Whether the current map predicts a visible tag. |
| `/graph_diagnostics` | Residual, association, covariance, and repair evidence. |
| `/landmark_health` | Five-state landmark-health posterior. |
| `/repair_proposals` | Proposed new landmark pose epoch. |
| `/repair_status` | Committed/rejected repair transaction and validation data. |

### Ground-truth topic

`/simulator_ground_truth` contains the Gazebo robot/camera pose, affected tag
pose, visibility state, configured event, and whether Gazebo applied the event.
It is recorded for evaluation only. Perception, mapping, diagnosis, and repair
do not subscribe to `/simulator_ground_truth` or `/ground_truth/odom`.

Inspect live messages:

```bash
ros2 topic echo /simulator_ground_truth
ros2 topic echo /landmark_observations
ros2 topic echo /landmark_health
ros2 topic echo /repair_status
```

Check message rates:

```bash
ros2 topic hz /camera/image_raw
ros2 topic hz /ground_truth/odom
ros2 topic hz /landmark_observations
```

## Verify that the platform is working

After launch, verify these conditions:

```bash
ros2 node list
ros2 topic list
ros2 topic echo /landmark_observations --once
ros2 topic echo /simulator_ground_truth --once
```

A working pipeline should include nodes corresponding to Gazebo bridging,
AprilTag detection, observation normalization, EKF localization, SLAM backend,
landmark health, scenario control, and repair management.

For an injected event, confirm that `event_applied` becomes `true`:

```bash
ros2 topic echo /simulator_ground_truth --field event_applied
```

If it remains false, inspect the bridge and scenario-controller logs. The
`/world/<world>/set_pose` and `/world/<world>/remove` services must be available.

## Record a bag manually

The experiment harness records bags automatically. For manual debugging:

```bash
ros2 bag record -s mcap -o debug_bag \
  /camera/image_raw /camera/camera_info /imu/data \
  /raw_odom /odom /ground_truth/odom \
  /tag_detections /landmark_observations \
  /simulator_ground_truth /graph_diagnostics \
  /landmark_health /repair_proposals /repair_status \
  /tf /tf_static
```

Inspect it later with:

```bash
ros2 bag info debug_bag
ros2 bag play debug_bag --clock
```

## Run reproducible experiments

For research measurements, prefer the experiment harness over manually typed
launch commands:

```bash
./scripts/run_experiments.sh --suite smoke
./scripts/run_experiments.sh --suite standard
```

It validates scenarios, assigns deterministic seeds, launches the same platform,
records MCAP bags, preserves logs and failures, extracts independent truth and
estimates, computes metrics, and generates plots. See
[`../../experiments/README.md`](../../experiments/README.md).

## Troubleshooting

### No camera images or AprilTag observations

- Wait for Gazebo's renderer and ROS bridge to initialize.
- Confirm `/camera/image_raw` and `/camera/camera_info` are both publishing.
- Confirm the robot camera faces at least one tag.
- Use `headless:=true`; this still uses server-side software rendering.
- Inspect `ros2 topic hz /tag_detections` and the `apriltag` node logs.

### Gazebo cannot find models

Launch through the provided launch files. They set `GZ_SIM_RESOURCE_PATH` to the
installed `robot_simulation/models` directory. Rebuild after adding a model or
world:

```bash
colcon build --symlink-install --packages-select robot_simulation robot_bringup
source install/setup.bash
```

### DDS socket or `getifaddrs` errors

ROS and Gazebo require local networking. Restricted containers or sandboxes may
block DDS sockets. Run the simulation in a normal host/container environment
with local networking enabled.

### RViz does not open

Set `rviz:=false` on headless machines. The launch file only starts RViz when a
display is available, but explicitly disabling it makes automated runs clearer.

### Simulation is slower than real time

Software rendering can reduce the real-time factor. Experiment duration is
validated using recorded simulation timestamps, not assumptions about wall
time. Reduce camera resolution for local debugging only; do not change it
between comparable research trials.

### Event was configured but not applied

Verify the world name and entity name, then check:

```bash
ros2 service list | grep "/world/"
ros2 topic echo /simulator_ground_truth --once
```

Valid baseline entities are `tag_0` through `tag_5` and `occluder`. Pose arrays
must contain exactly six values in `x, y, z, roll, pitch, yaw` order.

## Current simulation limitations

- The robot trajectory is planar, although landmark and camera poses are 3D.
- Six AprilTag models are currently installed.
- One controlled truth event is represented per run.
- Simultaneous multi-landmark corruption and false-ID injection are not yet
  represented by the simulator truth interface.
- The platform is simulation-only; real-camera calibration and real-world
  validation remain separate research stages.
