#include <algorithm>
#include <chrono>
#include <cstddef>
#include <memory>
#include <stdexcept>
#include <vector>

#include "geometry_msgs/msg/twist.hpp"
#include "geometry_msgs/msg/twist_stamped.hpp"
#include "rclcpp/rclcpp.hpp"
#include "std_msgs/msg/empty.hpp"

class TrajectoryDriver final : public rclcpp::Node {
 public:
  TrajectoryDriver() : Node("trajectory_driver") {
    durations_ =
        declare_parameter<std::vector<double>>("segment_durations", {2.0, 5.0, 2.0, 2.0, 4.0, 2.0});
    linear_targets_ = declare_parameter<std::vector<double>>("linear_velocities",
                                                             {0.0, 0.65, 0.25, 0.0, 0.60, 0.0});
    angular_targets_ = declare_parameter<std::vector<double>>("angular_velocities",
                                                              {0.0, 0.0, 0.65, 0.0, -0.45, 0.0});
    linear_acceleration_ = declare_parameter<double>("linear_acceleration", 0.65);
    angular_acceleration_ = declare_parameter<double>("angular_acceleration", 1.0);
    publish_rate_ = declare_parameter<double>("publish_rate", 50.0);

    if (durations_.empty() || durations_.size() != linear_targets_.size() ||
        durations_.size() != angular_targets_.size()) {
      throw std::invalid_argument("trajectory arrays must be non-empty and have equal lengths");
    }
    if (linear_acceleration_ <= 0.0 || angular_acceleration_ <= 0.0 || publish_rate_ <= 0.0) {
      throw std::invalid_argument("acceleration limits and publish_rate must be positive");
    }
    if (std::any_of(durations_.begin(), durations_.end(),
                    [](double duration) { return duration <= 0.0; }))
      throw std::invalid_argument("all segment durations must be positive");

    publisher_ = create_publisher<geometry_msgs::msg::Twist>("cmd_vel", 10);
    command_publisher_ =
        create_publisher<geometry_msgs::msg::TwistStamped>("trajectory_command", 10);
    start_subscription_ = create_subscription<std_msgs::msg::Empty>(
        "/study_start", rclcpp::QoS(1).reliable(), [this](const std_msgs::msg::Empty::SharedPtr) {
          if (started_) return;
          started_ = true;
          last_update_ = now();
          segment_started_ = last_update_;
          RCLCPP_INFO(get_logger(), "trajectory anchored to study start at %.6f",
                      last_update_.seconds());
        });
    last_update_ = now();
    segment_started_ = last_update_;
    const auto period = std::chrono::duration<double>(1.0 / publish_rate_);
    timer_ = create_wall_timer(std::chrono::duration_cast<std::chrono::nanoseconds>(period),
                               [this]() { update(); });
  }

 private:
  static double approach(double value, double target, double maximum_step) {
    return value + std::clamp(target - value, -maximum_step, maximum_step);
  }

  void update() {
    const auto current_time = now();
    if (!started_) {
      last_update_ = current_time;
      geometry_msgs::msg::Twist command;
      publisher_->publish(command);
      return;
    }
    const double dt = std::clamp((current_time - last_update_).seconds(), 0.0, 0.1);
    last_update_ = current_time;

    while (segment_ < durations_.size() &&
           (current_time - segment_started_).seconds() >= durations_[segment_]) {
      segment_started_ = segment_started_ + rclcpp::Duration::from_seconds(durations_[segment_]);
      ++segment_;
    }

    const double target_linear = segment_ < durations_.size() ? linear_targets_[segment_] : 0.0;
    const double target_angular = segment_ < durations_.size() ? angular_targets_[segment_] : 0.0;
    linear_ = approach(linear_, target_linear, linear_acceleration_ * dt);
    angular_ = approach(angular_, target_angular, angular_acceleration_ * dt);

    geometry_msgs::msg::Twist command;
    command.linear.x = linear_;
    command.angular.z = angular_;
    publisher_->publish(command);
    geometry_msgs::msg::TwistStamped stamped;
    stamped.header.stamp = current_time;
    stamped.header.frame_id = "base_link";
    stamped.twist = command;
    command_publisher_->publish(stamped);
  }

  std::vector<double> durations_;
  std::vector<double> linear_targets_;
  std::vector<double> angular_targets_;
  double linear_acceleration_{};
  double angular_acceleration_{};
  double publish_rate_{};
  double linear_{0.0};
  double angular_{0.0};
  std::size_t segment_{0};
  rclcpp::Time last_update_;
  rclcpp::Time segment_started_;
  rclcpp::Publisher<geometry_msgs::msg::Twist>::SharedPtr publisher_;
  rclcpp::Publisher<geometry_msgs::msg::TwistStamped>::SharedPtr command_publisher_;
  rclcpp::Subscription<std_msgs::msg::Empty>::SharedPtr start_subscription_;
  bool started_{false};
  rclcpp::TimerBase::SharedPtr timer_;
};

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<TrajectoryDriver>());
  rclcpp::shutdown();
  return 0;
}
