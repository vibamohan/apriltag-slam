#include <cmath>
#include <cstdint>
#include <memory>
#include <random>

#include "nav_msgs/msg/odometry.hpp"
#include "rclcpp/rclcpp.hpp"
#include "robot_interfaces/msg/simulator_ground_truth.hpp"

class WheelOdomNoise final : public rclcpp::Node {
 public:
  WheelOdomNoise() : Node("wheel_odom_noise") {
    const auto seed = declare_parameter<int64_t>("seed", 42);
    position_stddev_ = declare_parameter<double>("position_stddev", 0.001);
    velocity_stddev_ = declare_parameter<double>("velocity_stddev", 0.005);
    yaw_stddev_ = declare_parameter<double>("yaw_stddev", 0.0015);
    fault_start_ = declare_parameter<double>("fault_start", -1.0);
    fault_duration_ = declare_parameter<double>("fault_duration", 0.0);
    fault_x_ = declare_parameter<double>("fault_x_bias", 0.0);
    fault_y_ = declare_parameter<double>("fault_y_bias", 0.0);
    fault_yaw_ = declare_parameter<double>("fault_yaw_bias", 0.0);
    trigger_from_scenario_ = declare_parameter<bool>("fault_trigger_from_scenario", false);
    generator_.seed(static_cast<std::mt19937::result_type>(seed));
    publisher_ = create_publisher<nav_msgs::msg::Odometry>("raw_odom", 10);
    if (trigger_from_scenario_) {
      trigger_subscription_ = create_subscription<robot_interfaces::msg::SimulatorGroundTruth>(
          "/simulator_ground_truth", 10,
          [this](robot_interfaces::msg::SimulatorGroundTruth::ConstSharedPtr truth) {
            if (!triggered_ && truth->event_type == "robot_pose_fault" && truth->event_applied) {
              triggered_ = true;
              trigger_time_ = rclcpp::Time(truth->simulation_time).seconds();
            }
          });
    }
    subscription_ = create_subscription<nav_msgs::msg::Odometry>(
        "wheel_odom", rclcpp::SensorDataQoS(),
        [this](nav_msgs::msg::Odometry::ConstSharedPtr source) {
          auto output = *source;
          const double stamp = rclcpp::Time(source->header.stamp).seconds();
          const double start = trigger_from_scenario_ ? trigger_time_ : fault_start_;
          const bool enabled = trigger_from_scenario_ ? triggered_ : fault_start_ >= 0.0;
          const bool fault = enabled && stamp >= start &&
                             (fault_duration_ <= 0.0 || stamp < start + fault_duration_);
          if (fault) {
            output.pose.pose.position.x += fault_x_;
            output.pose.pose.position.y += fault_y_;
          }
          output.pose.pose.position.x += sample(position_stddev_);
          output.pose.pose.position.y += sample(position_stddev_);
          const auto& q = output.pose.pose.orientation;
          const double yaw =
              std::atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z)) +
              sample(yaw_stddev_) + (fault ? fault_yaw_ : 0.0);
          output.pose.pose.orientation.x = 0.0;
          output.pose.pose.orientation.y = 0.0;
          output.pose.pose.orientation.z = std::sin(yaw / 2.0);
          output.pose.pose.orientation.w = std::cos(yaw / 2.0);
          output.twist.twist.linear.x += sample(velocity_stddev_);
          output.twist.twist.angular.z += sample(velocity_stddev_ / 0.44);
          output.pose.covariance[0] += position_stddev_ * position_stddev_;
          output.pose.covariance[7] += position_stddev_ * position_stddev_;
          output.pose.covariance[35] += yaw_stddev_ * yaw_stddev_;
          output.twist.covariance[0] += velocity_stddev_ * velocity_stddev_;
          output.twist.covariance[35] += velocity_stddev_ * velocity_stddev_ / (0.44 * 0.44);
          publisher_->publish(output);
        });
  }

 private:
  double sample(double stddev) { return std::normal_distribution<double>(0.0, stddev)(generator_); }
  std::mt19937 generator_;
  double position_stddev_, velocity_stddev_, yaw_stddev_;
  double fault_start_, fault_duration_, fault_x_, fault_y_, fault_yaw_;
  double trigger_time_{-1.0};
  bool trigger_from_scenario_{false}, triggered_{false};
  rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr publisher_;
  rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr subscription_;
  rclcpp::Subscription<robot_interfaces::msg::SimulatorGroundTruth>::SharedPtr
      trigger_subscription_;
};

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<WheelOdomNoise>());
  rclcpp::shutdown();
  return 0;
}
