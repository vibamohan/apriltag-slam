# Landmark residual and repair candidate from one graph snapshot.
uint32 schema_version
string run_id
int32 landmark_id
uint64 snapshot_id
uint64 map_version
uint64[] factor_ids
# Exact parallel observation/factor/pose associations. These are used instead
# of timestamp-nearest joins when producing research artifacts.
# GTSAM based TagSLAM assumes parallel observations, so we must as well
string[] observation_ids
uint64[] observation_robot_pose_indices
uint64[] robot_pose_indices
float64 innovation_mahalanobis
float64 neighbor_inconsistency_fraction
uint32 distinct_neighbor_count
uint32 inconsistent_neighbor_landmark_count
float64 candidate_pose_dispersion
bool marginal_valid
float64[36] landmark_covariance
int32[] covisible_landmark_ids
# Frozen epoch references parallel to covisible_landmark_ids. Repair scoring
# uses these to reconstruct target-independent robot viewpoints.
geometry_msgs/Pose[] covisible_landmark_reference_poses
# Number of distinct target viewpoints that are constrained by at least one
# low-residual observation of a different landmark.
# Parallel arrays identifying which low-residual anchor supports which target
# viewpoint. The health estimator filters these pairs before proposing repair.
int32[] anchor_observation_landmark_ids
uint64[] anchor_observation_pose_indices
geometry_msgs/Pose current_landmark_pose
# Guarded pre-change pose used to measure material movement and initialize
# repair hypotheses. This remains fixed while current_landmark_pose may drift
# as the live graph absorbs post-event observations.
geometry_msgs/Pose reference_landmark_pose
geometry_msgs/Pose candidate_landmark_pose
# Physical change of the independently reconstructed candidate from the
# guarded landmark-epoch health reference. Innovation is covariance-scaled
# and can be large for millimetric errors, so these values provide the causal
# magnitude needed to distinguish a moved target from a noisy healthy anchor.
float64 candidate_reference_translation
float64 candidate_reference_rotation
string[] candidate_observation_ids
uint32 independent_viewpoint_count
builtin_interfaces/Time timestamp
