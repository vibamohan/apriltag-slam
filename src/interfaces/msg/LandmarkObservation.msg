# Minimal landmark measurement used by mapping and health estimation.
uint32 schema_version
string run_id
string observation_id
int32 id
geometry_msgs/Pose relative_pose
float64[36] covariance
float64 detection_margin
float64 projected_area
float64 observation_range
float64 incidence_angle
float64 reprojection_error
bool reprojection_valid
float64 blur_score
float64 illumination_score
float64 visible_fraction
# Raw corner observations and calibration used by repair-time reprojection
# factors. Indices correspond to tag-frame points
# [(-h,+h,0), (+h,+h,0), (+h,-h,0), (-h,-h,0)].
float64[8] image_corners
float64[9] camera_matrix
float64[5] distortion_coefficients
float64 tag_size
builtin_interfaces/Time timestamp
