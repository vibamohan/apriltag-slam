# Recorded real-camera and robot protocol

This protocol is required before making a practical-robustness claim. Gazebo
results do not substitute for it. The protocol and analysis must be frozen
before collecting the held-out sequences.

## Apparatus and calibration

Record the camera model, lens, resolution, frame rate, AprilTag family and tag
size, robot platform, compute hardware, exposure time, analog/digital gain,
white balance, aperture (when adjustable), illumination at the tag in lux, and
camera-to-base extrinsics. Preserve intrinsic/extrinsic calibration files and a
metric surveyed reference for every tag pose. Synchronize camera, odometry,
IMU, and external truth clocks and report residual synchronization error.

## Frozen condition matrix

Use at least three independent sequences per condition for development and at
least ten independently recorded held-out sequences per condition for formal
reporting. Do not reuse frames across splits.

1. Static control at nominal exposure and illumination.
2. Exposure/illumination sweep with fixed geometry.
3. Motion-blur sweep with measured robot angular/linear speed.
4. Partial-occlusion sweep with independently measured visible fraction.
5. Persistent tag removal and temporary occlusion.
6. Translated and rotated tag movement, surveyed before and after.
7. Robot/odometry faults applied to all landmark predictions, with the physical
   landmarks held fixed.

Each sequence must include a pre-event baseline, the preregistered event time,
and enough post-event revisits to test the applicability condition: at least
three distinct target viewpoints and two healthy anchors across three poses.
Sequences failing that condition remain in the archive and are reported as
unsupported coverage.

## Required preserved data

Preserve the original camera frames (not only detections), camera info,
timestamps, IMU, raw wheel odometry, localization output, TF, tag detections,
landmark observations, visibility expectations, graph diagnostics, health
decisions, repair proposals/status, exposure metadata, lux readings, trajectory
commands, surveyed tag truth, and external robot truth. Hash the bag, manifest,
calibration, and truth files. Any manual truth annotation must record annotator,
tool version, and uncertainty.

## Frozen analysis and pass conditions

Use the same frozen classifier and repair thresholds as the simulation study;
no held-out refitting is permitted. Report per-condition and aggregate class
confusion, paired clustered-bootstrap 95% intervals, false moved alarms per
recorded hour, latency by revisit, coverage/support rate, repair proposal and
commit rates, false repairs, absolute landmark error before/after, and robot
recovery. A committed repair passes only if post-error is below `0.10 m`, does
not exceed pre-repair error, recovery is positive, and no non-movement sequence
commits a repair.

Until bags meeting this protocol are archived and replayed from a clean frozen
revision, the repository must report real-world practical robustness as not
evaluated.
