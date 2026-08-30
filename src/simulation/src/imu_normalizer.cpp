#include <array>
#include <memory>
#include <string>

#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/imu.hpp"

class ImuNormalizer final : public rclcpp::Node {
 public:
  ImuNormalizer()
      : Node("imu_normalizer"),
        frame_id_(declare_parameter<std::string>("frame_id", "imu_link")),
        gyro_variance_(square(declare_parameter<double>("gyro_noise_stddev", 0.002))),
        accelerometer_variance_(
            square(declare_parameter<double>("accelerometer_noise_stddev", 0.03))),
        orientation_variance_(square(declare_parameter<double>("orientation_noise_stddev", 0.01))),
        publisher_(create_publisher<sensor_msgs::msg::Imu>("imu", 10)) {
    subscription_ = create_subscription<sensor_msgs::msg::Imu>(
        "gz_imu", rclcpp::SensorDataQoS(), [this](sensor_msgs::msg::Imu::ConstSharedPtr source) {
          auto output = *source;
          output.header.frame_id = frame_id_;
          set_diagonal(output.orientation_covariance, orientation_variance_);
          set_diagonal(output.angular_velocity_covariance, gyro_variance_);
          set_diagonal(output.linear_acceleration_covariance, accelerometer_variance_);
          publisher_->publish(output);
        });
  }

 private:
  static double square(double value) { return value * value; }

  static void set_diagonal(std::array<double, 9>& covariance, double variance) {
    covariance.fill(0.0);
    covariance[0] = variance;
    covariance[4] = variance;
    covariance[8] = variance;
  }

  std::string frame_id_;
  double gyro_variance_{};
  double accelerometer_variance_{};
  double orientation_variance_{};
  rclcpp::Publisher<sensor_msgs::msg::Imu>::SharedPtr publisher_;
  rclcpp::Subscription<sensor_msgs::msg::Imu>::SharedPtr subscription_;
};

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<ImuNormalizer>());
  rclcpp::shutdown();
  return 0;
}
