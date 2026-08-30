#include <memory>
#include <string>

#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/camera_info.hpp"
#include "sensor_msgs/msg/image.hpp"

class CameraFrameNormalizer final : public rclcpp::Node {
 public:
  CameraFrameNormalizer()
      : Node("camera_frame_normalizer"),
        frame_id_(declare_parameter<std::string>("frame_id", "camera_optical_link")),
        image_pub_(create_publisher<sensor_msgs::msg::Image>("image_raw", 100)),
        info_pub_(create_publisher<sensor_msgs::msg::CameraInfo>("camera_info", 100)) {
    image_sub_ = create_subscription<sensor_msgs::msg::Image>(
        "gz_image_raw", rclcpp::QoS(100).reliable(),
        [this](sensor_msgs::msg::Image::UniquePtr source) {
          source->header.frame_id = frame_id_;
          if (camera_info_) {
            auto info = *camera_info_;
            info.header = source->header;
            info_pub_->publish(info);
          }
          image_pub_->publish(std::move(source));
        });
    info_sub_ = create_subscription<sensor_msgs::msg::CameraInfo>(
        "gz_camera_info", rclcpp::SensorDataQoS(),
        [this](sensor_msgs::msg::CameraInfo::ConstSharedPtr source) {
          camera_info_ = source;
        });
  }

 private:
  std::string frame_id_;
  rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr image_pub_;
  rclcpp::Publisher<sensor_msgs::msg::CameraInfo>::SharedPtr info_pub_;
  rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr image_sub_;
  rclcpp::Subscription<sensor_msgs::msg::CameraInfo>::SharedPtr info_sub_;
  sensor_msgs::msg::CameraInfo::ConstSharedPtr camera_info_;
};
int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<CameraFrameNormalizer>());
  rclcpp::shutdown();
  return 0;
}
