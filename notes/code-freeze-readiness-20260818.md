# Code-freeze readiness — 2026-08-18

Status: **NOT READY / protected test split locked**

## Mandatory sequence

1. Obtain three consecutive preflight passes with `/camera/image_raw` and
   `/tag_detections` each at least 9.5 simulated Hz and zero lost intervals.
2. Collect and validate all 18 preregistered occlusion/reappearance runs.
3. Train using training runs only; select and freeze candidates using validation
   runs only.
4. Evaluate the untouched test split exactly once.
5. Require healthy recall at least 0.90, no minority-class recall collapse, GNN
   ECE at most 0.10, and zero unsafe repair commits.
6. Run the full regression suite and 11-world multi-seed study.
7. Quarantine rejected artifacts and freeze all reproducibility inputs.

## Current gate evidence

- Consecutive qualifying preflights: **0/3**.
- Best valid configuration: Ogre2, 640x360 L8 camera at 10 Hz, RTF 0.01,
  upstream image queue depth 100, AprilTag threads 2.
- Best measured cadence: both camera and detections `8.181818181818182 Hz`,
  `18/22` observed/expected intervals, four lost intervals.
- Best-run artifact:
  `/home/viba/localization/results/camera_preflight_deepraw_rtf001_01_20260818/training_static_occlusion_short_seed_00`.
- RTF 0.005 regressed to `7.083333333333332 Hz`; Ogre produced no images;
  four AprilTag threads regressed to `4.0 Hz`.
- Every Gazebo attempt is recorded in `notes/gazebo-failure-log.md`.

## Actions completed

- Restored 640x360 geometry and fixed the simulated camera rate at 10 Hz.
- Paired every normalized CameraInfo header to its image header.
- Removed the normalized image deep copy by moving the image buffer.
- Restored reliable downstream camera QoS required by AprilTag.
- Increased the best-effort bridge-to-normalizer image queue from 5 to 100.
- Added a preserved preflight-only runner and explicit effective-RTF metadata.
- Made the qualification probe reliable with depth 100 so it cannot be the
  source of measured loss.
- Reverted rejected renderer and thread-count experiments.
- Marked both rejected occlusion-safe GNN artifacts with `INVALID.md`.
- `git diff --check` passes.
- Focused regression set: 102 passed. Broader non-Gazebo collection: 130 passed;
  two ROS launch tests remain unqualified because their direct pytest runner
  attempted to use the read-only default ROS log directory.

## Locked work

The 18-run collection, retraining, model selection, untouched test evaluation,
11-world study, and final reproducibility freeze must not run while the camera
gate is red. Running them now would create incomplete evidence and risk using
the protected split during development.

## Remaining freeze outputs

- Three preserved passing preflight artifacts.
- Eighteen validated training/validation bags and manifests.
- Frozen validation-selected Bayesian, MLP, static-GNN, and temporal-GNN hashes.
- One untouched-test report containing all class recalls, GNN ECE, calibration,
  runtime, and repair-safety results.
- Full regression and 11-world multi-seed reports.
- Dependency lock, seed list, bag hashes, manifest hashes, model hashes, and a
  clean committed Git revision.
