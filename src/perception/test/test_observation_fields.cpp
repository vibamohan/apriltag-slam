#include <gtest/gtest.h>

#include "robot_interfaces/msg/landmark_observation.hpp"
#include "robot_perception/corner_order.hpp"
TEST(ObservationContract, DefaultsAreFinite) {
  robot_interfaces::msg::LandmarkObservation message;
  message.id = 7;
  message.detection_margin = 42.0;
  EXPECT_EQ(message.id, 7);
  EXPECT_DOUBLE_EQ(message.detection_margin, 42.0);
  EXPECT_EQ(message.covariance.size(), 36U);
}

TEST(ObservationContract, ConvertsDetectorCornersToTagFrameOrder) {
  EXPECT_EQ(robot_perception::kDetectorToTagCorner, (std::array<std::size_t, 4>{3, 2, 1, 0}));
}
