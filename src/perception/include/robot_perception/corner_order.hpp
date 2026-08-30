#pragma once

#include <array>
#include <cstddef>

namespace robot_perception {

// apriltag_msgs exposes the detector's clockwise image order. The graph uses
// tag-frame points [(-h,+h), (+h,+h), (+h,-h), (-h,-h)], which is the reverse
// index order for the installed AprilTag detector.
inline constexpr std::array<std::size_t, 4> kDetectorToTagCorner{3, 2, 1, 0};

}  // namespace robot_perception
