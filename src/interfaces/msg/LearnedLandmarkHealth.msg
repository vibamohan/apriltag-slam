# Auditable learned landmark-health output. LandmarkHealth remains the swappable wire contract.
uint32 schema_version
string run_id
robot_interfaces/LandmarkHealth health
string model_id
string model_sha256
float64 inference_time_ms
string[] feature_names
float64[] feature_attributions
int32[] influential_neighbor_ids
float64[] neighbor_attributions
string[] influential_observation_ids
float64[] observation_attributions
bool classical_prediction_available
bool classical_agreement
builtin_interfaces/Time timestamp
