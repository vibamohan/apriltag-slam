#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <deque>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "apriltag_msgs/msg/april_tag_detection_array.hpp"
#include "rclcpp/rclcpp.hpp"
#include "robot_interfaces/msg/landmark_observation.hpp"
#include "robot_perception/corner_order.hpp"
#include "sensor_msgs/msg/camera_info.hpp"
#include "sensor_msgs/msg/image.hpp"
#include "tf2/exceptions.hpp"
#include "tf2_ros/buffer.hpp"
#include "tf2_ros/transform_listener.hpp"

class ObservationManager final : public rclcpp::Node {
 public:
  ObservationManager()
      : Node("observation_manager"), tf_buffer_(get_clock()), tf_listener_(tf_buffer_) {
    camera_frame_ = declare_parameter<std::string>("camera_frame", "camera_optical_link");
    run_id_ = declare_parameter<std::string>("run_id", "unset");
    tag_size_ = declare_parameter<double>("tag_size", .2);
    tf_wait_seconds_ = declare_parameter<double>("tf_wait_seconds", .25);
    covariance_model_version_ =
        declare_parameter<std::string>("covariance_model_version", "analytic_range_v1");
    translation_sigma_base_ = declare_parameter<double>("translation_sigma_base", .02);
    translation_sigma_per_meter_ = declare_parameter<double>("translation_sigma_per_meter", .01);
    rotation_sigma_base_ = declare_parameter<double>("rotation_sigma_base", .03);
    rotation_sigma_per_meter_ = declare_parameter<double>("rotation_sigma_per_meter", .01);
    translation_coefficients_ = declare_parameter<std::vector<double>>(
        "translation_log_variance_coefficients", std::vector<double>(8, 0.));
    rotation_coefficients_ = declare_parameter<std::vector<double>>(
        "rotation_log_variance_coefficients", std::vector<double>(8, 0.));
    output_ =
        create_publisher<robot_interfaces::msg::LandmarkObservation>("landmark_observations", 20);
    input_ = create_subscription<apriltag_msgs::msg::AprilTagDetectionArray>(
        "tag_detections", rclcpp::SensorDataQoS(),
        [this](const apriltag_msgs::msg::AprilTagDetectionArray::ConstSharedPtr detections) {
          const auto deadline = now() + rclcpp::Duration::from_seconds(tf_wait_seconds_);
          for (const auto& detection : detections->detections)
            pending_.push_back({detection, detections->header.stamp, deadline});
        });
    camera_info_input_ = create_subscription<sensor_msgs::msg::CameraInfo>(
        "camera_info", rclcpp::SensorDataQoS(),
        [this](const sensor_msgs::msg::CameraInfo::ConstSharedPtr message) {
          camera_info_ = *message;
        });
    image_input_ = create_subscription<sensor_msgs::msg::Image>(
        "image_raw", rclcpp::SensorDataQoS(),
        [this](const sensor_msgs::msg::Image::ConstSharedPtr message) { image_ = *message; });
    retry_timer_ = create_wall_timer(std::chrono::milliseconds(10), [this] { process_pending(); });
  }

 private:
  struct Pending {
    apriltag_msgs::msg::AprilTagDetection detection;
    builtin_interfaces::msg::Time stamp;
    rclcpp::Time deadline;
  };

  static std::array<double, 3> rotate(const geometry_msgs::msg::Quaternion& q,
                                      const std::array<double, 3>& p) {
    const std::array<double, 3> u{q.x, q.y, q.z};
    const double dot = u[0] * p[0] + u[1] * p[1] + u[2] * p[2];
    const double uu = u[0] * u[0] + u[1] * u[1] + u[2] * u[2];
    const std::array<double, 3> cross{u[1] * p[2] - u[2] * p[1], u[2] * p[0] - u[0] * p[2],
                                      u[0] * p[1] - u[1] * p[0]};
    return {2 * dot * u[0] + (q.w * q.w - uu) * p[0] + 2 * q.w * cross[0],
            2 * dot * u[1] + (q.w * q.w - uu) * p[1] + 2 * q.w * cross[1],
            2 * dot * u[2] + (q.w * q.w - uu) * p[2] + 2 * q.w * cross[2]};
  }

  std::array<double, 2> image_statistics() const {
    if (image_.data.empty() || image_.width < 3 || image_.height < 3 || image_.step == 0)
      return {.5, 0.};
    const bool rgb = image_.encoding == "rgb8" || image_.encoding == "bgr8";
    const std::size_t channels = rgb ? 3 : 1;
    auto gray = [&](std::size_t x, std::size_t y) {
      const auto offset = y * image_.step + x * channels;
      if (offset + channels > image_.data.size()) return 0.;
      if (!rgb) return static_cast<double>(image_.data[offset]);
      return (static_cast<double>(image_.data[offset]) + image_.data[offset + 1] +
              image_.data[offset + 2]) /
             3.;
    };
    double sum = 0., laplacian_sum = 0., laplacian_squared = 0.;
    std::size_t count = 0;
    const std::size_t stride =
        std::max<std::size_t>(1, std::min(image_.width, image_.height) / 120);
    for (std::size_t y = stride; y + stride < image_.height; y += stride) {
      for (std::size_t x = stride; x + stride < image_.width; x += stride) {
        const double center = gray(x, y);
        const double laplacian = gray(x - stride, y) + gray(x + stride, y) + gray(x, y - stride) +
                                 gray(x, y + stride) - 4 * center;
        sum += center;
        laplacian_sum += laplacian;
        laplacian_squared += laplacian * laplacian;
        ++count;
      }
    }
    if (!count) return {.5, 0.};
    const double mean_laplacian = laplacian_sum / count;
    return {sum / (255. * count),
            std::max(0., laplacian_squared / count - mean_laplacian * mean_laplacian)};
  }

  double learned_variance(const std::vector<double>& coefficients, double range, double incidence,
                          double area, double margin, double blur, double illumination,
                          double visible) const {
    // Nine-element vectors from older model artifacts remain readable; their
    // final coefficient was fitted against a feature that was never recorded.
    const bool supported_size = coefficients.size() == 8 || coefficients.size() == 9;
    if (covariance_model_version_ != "calibrated_log_variance_v1" || !supported_size)
      return std::numeric_limits<double>::quiet_NaN();
    const std::array<double, 8> feature{1.,
                                        std::log1p(std::max(0., range)),
                                        std::abs(incidence),
                                        1. / std::sqrt(std::max(1., area)),
                                        1. / std::max(1., margin),
                                        1. / std::max(.001, blur),
                                        std::abs(illumination - .5) * 2.,
                                        1. - std::clamp(visible, 0., 1.)};
    double log_variance = 0.;
    for (std::size_t i = 0; i < feature.size(); ++i) log_variance += coefficients[i] * feature[i];
    return std::clamp(std::exp(log_variance), 1e-8, 1.0);
  }

  void process_pending() {
    for (auto item = pending_.begin(); item != pending_.end();) {
      try {
        const auto transform = tf_buffer_.lookupTransform(
            camera_frame_, "tag_" + std::to_string(item->detection.id), rclcpp::Time(item->stamp));
        publish(*item, transform);
        item = pending_.erase(item);
      } catch (const tf2::TransformException& error) {
        if (now() < item->deadline) {
          ++item;
          continue;
        }
        RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000, "Dropping tag %d: %s",
                             item->detection.id, error.what());
        item = pending_.erase(item);
      }
    }
  }

  void publish(const Pending& pending, const geometry_msgs::msg::TransformStamped& transform) {
    robot_interfaces::msg::LandmarkObservation observation;
    observation.schema_version = 3;
    observation.run_id = run_id_;
    observation.observation_id = std::to_string(pending.stamp.sec) + "_" +
                                 std::to_string(pending.stamp.nanosec) + "_" +
                                 std::to_string(pending.detection.id);
    observation.id = pending.detection.id;
    observation.relative_pose.position.x = transform.transform.translation.x;
    observation.relative_pose.position.y = transform.transform.translation.y;
    observation.relative_pose.position.z = transform.transform.translation.z;
    observation.relative_pose.orientation = transform.transform.rotation;
    observation.detection_margin = pending.detection.decision_margin;
    for (std::size_t i = 0; i < 4 && i < pending.detection.corners.size(); ++i) {
      const auto detector_index = robot_perception::kDetectorToTagCorner[i];
      observation.image_corners[2 * i] = pending.detection.corners[detector_index].x;
      observation.image_corners[2 * i + 1] = pending.detection.corners[detector_index].y;
    }
    observation.camera_matrix = camera_info_.k;
    for (std::size_t i = 0;
         i < observation.distortion_coefficients.size() && i < camera_info_.d.size(); ++i)
      observation.distortion_coefficients[i] = camera_info_.d[i];
    observation.tag_size = tag_size_;

    double twice_area = 0.;
    for (std::size_t i = 0; i < pending.detection.corners.size(); ++i) {
      const auto j = (i + 1) % pending.detection.corners.size();
      twice_area += pending.detection.corners[i].x * pending.detection.corners[j].y -
                    pending.detection.corners[j].x * pending.detection.corners[i].y;
    }
    observation.projected_area = std::abs(twice_area) * .5;

    const auto& t = transform.transform.translation;
    const double range = std::sqrt(t.x * t.x + t.y * t.y + t.z * t.z);
    observation.observation_range = range;
    const auto normal = rotate(transform.transform.rotation, {0., 0., 1.});
    const double facing =
        range > 0. ? std::abs((normal[0] * t.x + normal[1] * t.y + normal[2] * t.z) / range) : 1.;
    observation.incidence_angle = std::acos(std::clamp(facing, 0., 1.));
    const auto statistics = image_statistics();
    observation.illumination_score = statistics[0];
    observation.blur_score = statistics[1];
    std::size_t visible_corners = 0;
    for (std::size_t i = 0; i < 4; ++i)
      if (observation.image_corners[2 * i] >= 0. &&
          observation.image_corners[2 * i] < camera_info_.width &&
          observation.image_corners[2 * i + 1] >= 0. &&
          observation.image_corners[2 * i + 1] < camera_info_.height)
        ++visible_corners;
    observation.visible_fraction = visible_corners / 4.;

    // The detector pose and corners share an image, so this is a useful
    // self-consistency residual even before graph optimization.
    const double half = tag_size_ / 2.;
    // This order is the repository-wide tag-corner contract. Detector corners
    // were explicitly converted to the same order above.
    const std::array<std::array<double, 3>, 4> corners{std::array<double, 3>{-half, half, 0.},
                                                       {half, half, 0.},
                                                       {half, -half, 0.},
                                                       {-half, -half, 0.}};
    std::array<std::array<double, 2>, 4> projected{};
    bool projection_valid = camera_info_.k[0] > 0. && camera_info_.k[4] > 0.;
    for (std::size_t i = 0; i < corners.size(); ++i) {
      const auto point = rotate(transform.transform.rotation, corners[i]);
      const double x = point[0] + t.x, y = point[1] + t.y, z = point[2] + t.z;
      if (z <= 1e-6) projection_valid = false;
      if (!projection_valid) continue;
      const double xn = x / z, yn = y / z;
      const double r2 = xn * xn + yn * yn;
      const double k1 = camera_info_.d.size() > 0 ? camera_info_.d[0] : 0.;
      const double k2 = camera_info_.d.size() > 1 ? camera_info_.d[1] : 0.;
      const double p1 = camera_info_.d.size() > 2 ? camera_info_.d[2] : 0.;
      const double p2 = camera_info_.d.size() > 3 ? camera_info_.d[3] : 0.;
      const double k3 = camera_info_.d.size() > 4 ? camera_info_.d[4] : 0.;
      const double radial = 1. + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2;
      const double xd = xn * radial + 2. * p1 * xn * yn + p2 * (r2 + 2. * xn * xn);
      const double yd = yn * radial + p1 * (r2 + 2. * yn * yn) + 2. * p2 * xn * yn;
      projected[i] = {camera_info_.k[0] * xd + camera_info_.k[1] * yd + camera_info_.k[2],
                      camera_info_.k[4] * yd + camera_info_.k[5]};
    }
    double squared = 0.;
    if (projection_valid) {
      for (std::size_t i = 0; i < 4; ++i) {
        const double du = projected[i][0] - observation.image_corners[2 * i];
        const double dv = projected[i][1] - observation.image_corners[2 * i + 1];
        squared += du * du + dv * dv;
      }
    }
    observation.reprojection_valid = projection_valid && std::isfinite(squared);
    observation.reprojection_error = observation.reprojection_valid
                                         ? std::sqrt(squared / 4.)
                                         : std::numeric_limits<double>::quiet_NaN();

    double translation_variance = learned_variance(
        translation_coefficients_, range, observation.incidence_angle, observation.projected_area,
        observation.detection_margin, observation.blur_score, observation.illumination_score,
        observation.visible_fraction);
    double rotation_variance = learned_variance(
        rotation_coefficients_, range, observation.incidence_angle, observation.projected_area,
        observation.detection_margin, observation.blur_score, observation.illumination_score,
        observation.visible_fraction);
    if (!std::isfinite(translation_variance))
      translation_variance =
          std::pow(translation_sigma_base_ + translation_sigma_per_meter_ * range, 2);
    if (!std::isfinite(rotation_variance))
      rotation_variance = std::pow(rotation_sigma_base_ + rotation_sigma_per_meter_ * range, 2);
    for (std::size_t i = 0; i < 6; ++i)
      observation.covariance[i * 6 + i] = i < 3 ? translation_variance : rotation_variance;
    observation.timestamp = pending.stamp;
    output_->publish(observation);
  }

  rclcpp::Subscription<apriltag_msgs::msg::AprilTagDetectionArray>::SharedPtr input_;
  rclcpp::Subscription<sensor_msgs::msg::CameraInfo>::SharedPtr camera_info_input_;
  rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr image_input_;
  rclcpp::Publisher<robot_interfaces::msg::LandmarkObservation>::SharedPtr output_;
  rclcpp::TimerBase::SharedPtr retry_timer_;
  tf2_ros::Buffer tf_buffer_;
  tf2_ros::TransformListener tf_listener_;
  std::deque<Pending> pending_;
  std::string camera_frame_;
  std::string covariance_model_version_;
  std::string run_id_;
  double tf_wait_seconds_{};
  double tag_size_{};
  double translation_sigma_base_{}, translation_sigma_per_meter_{};
  double rotation_sigma_base_{}, rotation_sigma_per_meter_{};
  std::vector<double> translation_coefficients_, rotation_coefficients_;
  sensor_msgs::msg::CameraInfo camera_info_;
  sensor_msgs::msg::Image image_;
};

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<ObservationManager>());
  rclcpp::shutdown();
  return 0;
}
