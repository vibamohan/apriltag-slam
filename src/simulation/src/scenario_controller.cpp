#include <chrono>
#include <cmath>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "nav_msgs/msg/odometry.hpp"
#include "rclcpp/rclcpp.hpp"
#include "robot_interfaces/msg/landmark_observation.hpp"
#include "robot_interfaces/msg/simulator_ground_truth.hpp"
#include "ros_gz_interfaces/msg/entity.hpp"
#include "ros_gz_interfaces/srv/delete_entity.hpp"
#include "ros_gz_interfaces/srv/set_entity_pose.hpp"
#include "std_msgs/msg/empty.hpp"

namespace robot_simulation {
namespace {

geometry_msgs::msg::Pose pose_from(const std::vector<double>& v) {
  if (v.size() != 6) throw std::invalid_argument("pose parameter must contain xyz+rpy");
  geometry_msgs::msg::Pose p;
  p.position.x = v[0];
  p.position.y = v[1];
  p.position.z = v[2];
  const double cr = std::cos(v[3] / 2), sr = std::sin(v[3] / 2), cp = std::cos(v[4] / 2),
               sp = std::sin(v[4] / 2), cy = std::cos(v[5] / 2), sy = std::sin(v[5] / 2);
  p.orientation.w = cr * cp * cy + sr * sp * sy;
  p.orientation.x = sr * cp * cy - cr * sp * sy;
  p.orientation.y = cr * sp * cy + sr * cp * sy;
  p.orientation.z = cr * cp * sy - sr * sp * cy;
  return p;
}
geometry_msgs::msg::Pose pose_from_string(std::string text) {
  for (auto& c : text)
    if (c == '[' || c == ']' || c == ',') c = ' ';
  std::istringstream stream(text);
  std::vector<double> values;
  double value;
  while (stream >> value) values.push_back(value);
  return pose_from(values);
}
geometry_msgs::msg::Pose camera_from_robot(const geometry_msgs::msg::Pose& robot) {
  geometry_msgs::msg::Pose camera = robot;
  const auto& q = robot.orientation;
  constexpr double vx = 0.20;
  constexpr double vy = 0.0;
  constexpr double vz = 0.68;
  const double tx = 2 * (q.y * vz - q.z * vy), ty = 2 * (q.z * vx - q.x * vz),
               tz = 2 * (q.x * vy - q.y * vx);
  camera.position.x += vx + q.w * tx + q.y * tz - q.z * ty;
  camera.position.y += vy + q.w * ty + q.z * tx - q.x * tz;
  camera.position.z += vz + q.w * tz + q.x * ty - q.y * tx;
  return camera;
}

}  // namespace

class ScenarioController final : public rclcpp::Node {
 public:
  ScenarioController() : Node("scenario_controller") {
    world_ = declare_parameter<std::string>("world", "static_world");
    scenario_ = declare_parameter<std::string>("scenario", "static");
    seed_ = declare_parameter<int64_t>("seed", 42);
    event_type_ = declare_parameter<std::string>("event_type", "static");
    event_time_ = declare_parameter<double>("event_time", -1.0);
    entity_name_ = declare_parameter<std::string>("entity_name", "tag_2");
    event_duration_ = declare_parameter<double>("event_duration", 0.0);
    warmup_observations_ = declare_parameter<int>("event_warmup_observations", 20);
    if (warmup_observations_ < 0)
      throw std::invalid_argument("event warmup observations cannot be negative");
    tag_id_ = declare_parameter<int>("tag_id", -1);
    old_pose_ = pose_from_string(declare_parameter<std::string>("old_pose", "[0,0,0,0,0,0]"));
    new_pose_ = pose_from_string(declare_parameter<std::string>("new_pose", "[0,0,0,0,0,0]"));
    entity_pose_ = pose_from_string(declare_parameter<std::string>("entity_pose", "[0,0,0,0,0,0]"));
    entity_restore_pose_ =
        pose_from_string(declare_parameter<std::string>("entity_restore_pose", "[0,0,-5,0,0,0]"));
    disturbance_ =
        declare_parameter<std::vector<double>>("disturbance_parameters", std::vector<double>{});
    truth_pub_ =
        create_publisher<robot_interfaces::msg::SimulatorGroundTruth>("simulator_ground_truth", 10);
    odom_sub_ = create_subscription<nav_msgs::msg::Odometry>(
        "/ground_truth/odom", 20, [this](const nav_msgs::msg::Odometry::SharedPtr m) {
          robot_pose_ = m->pose.pose;
          robot_pose_valid_ = true;
        });
    observation_sub_ = create_subscription<robot_interfaces::msg::LandmarkObservation>(
        "/landmark_observations", 100,
        [this](const robot_interfaces::msg::LandmarkObservation::SharedPtr message) {
          ++observation_counts_[message->id];
        });
    start_subscription_ = create_subscription<std_msgs::msg::Empty>(
        "/study_start", rclcpp::QoS(1).reliable(), [this](const std_msgs::msg::Empty::SharedPtr) {
          if (study_started_) return;
          study_started_ = true;
          study_start_time_ = now().seconds();
          observation_counts_.clear();
          RCLCPP_INFO(get_logger(), "scenario anchored to study start at %.6f", study_start_time_);
        });
    set_client_ =
        create_client<ros_gz_interfaces::srv::SetEntityPose>("/world/" + world_ + "/set_pose");
    delete_client_ =
        create_client<ros_gz_interfaces::srv::DeleteEntity>("/world/" + world_ + "/remove");
    timer_ = create_wall_timer(std::chrono::milliseconds(50), [this]() { tick(); });
  }

 private:
  void tick() {
    const double seconds = now().seconds();
    const double study_seconds = seconds - study_start_time_;
    if (study_started_ && !requested_ && event_time_ >= 0 && study_seconds >= event_time_ &&
        warmup_ready()) {
      actual_event_time_ = seconds;
      apply();
    }
    if ((event_type_ == "occluded" || event_type_ == "degraded") && applied_ && !restored_ &&
        event_duration_ > 0 && seconds >= actual_event_time_ + event_duration_)
      restore();
    robot_interfaces::msg::SimulatorGroundTruth t;
    t.schema_version = 1;
    t.world_id = world_;
    t.scenario_id = scenario_;
    t.seed = seed_;
    t.simulation_time = now();
    t.robot_pose = robot_pose_;
    t.camera_pose = camera_from_robot(robot_pose_);
    t.robot_pose_valid = robot_pose_valid_;
    if (tag_id_ >= 0) {
      t.tag_ids.push_back(tag_id_);
      t.tag_poses.push_back((applied_ && event_type_ != "occluded") ? new_pose_ : old_pose_);
      t.tag_visible.push_back(!applied_ || restored_ ||
                              (event_type_ != "removed" && event_type_ != "occluded"));
    }
    t.event_type = event_type_;
    if (actual_event_time_ >= 0)
      t.event_time = rclcpp::Time(static_cast<int64_t>(actual_event_time_ * 1e9));
    t.affected_tag_id = tag_id_;
    t.old_landmark_pose = old_pose_;
    t.new_landmark_pose = new_pose_;
    t.disturbance_parameters = disturbance_;
    t.event_applied = applied_;
    truth_pub_->publish(t);
  }
  bool warmup_ready() const {
    if (event_type_ == "static" || warmup_observations_ == 0) return true;
    if (event_type_ == "robot_pose_fault") {
      int ready = 0;
      for (const auto& [id, count] : observation_counts_) {
        (void)id;
        if (count >= warmup_observations_) ++ready;
      }
      return ready >= 3;
    }
    const auto found = observation_counts_.find(tag_id_);
    return found != observation_counts_.end() && found->second >= warmup_observations_;
  }
  void apply() {
    if (event_type_ == "static" || event_type_ == "robot_pose_fault") {
      requested_ = true;
      applied_ = true;
      return;
    }
    if (event_type_ == "removed") {
      if (!delete_client_->service_is_ready()) return;
      requested_ = true;
      auto q = std::make_shared<ros_gz_interfaces::srv::DeleteEntity::Request>();
      q->entity.name = entity_name_;
      q->entity.type = ros_gz_interfaces::msg::Entity::MODEL;
      delete_client_->async_send_request(
          q, [this](rclcpp::Client<ros_gz_interfaces::srv::DeleteEntity>::SharedFuture f) {
            applied_ = f.get()->success;
            if (!applied_) RCLCPP_ERROR(get_logger(), "failed to remove scenario entity");
          });
      return;
    }
    if (!set_client_->service_is_ready()) return;
    requested_ = true;
    auto q = std::make_shared<ros_gz_interfaces::srv::SetEntityPose::Request>();
    q->entity.name = entity_name_;
    q->entity.type = ros_gz_interfaces::msg::Entity::MODEL;
    q->pose = (event_type_ == "occluded" || event_type_ == "degraded") ? entity_pose_ : new_pose_;
    set_client_->async_send_request(
        q, [this](rclcpp::Client<ros_gz_interfaces::srv::SetEntityPose>::SharedFuture f) {
          applied_ = f.get()->success;
          if (!applied_) RCLCPP_ERROR(get_logger(), "failed to move scenario entity");
        });
  }
  void restore() {
    if (!set_client_->service_is_ready()) return;
    auto q = std::make_shared<ros_gz_interfaces::srv::SetEntityPose::Request>();
    q->entity.name = entity_name_;
    q->entity.type = ros_gz_interfaces::msg::Entity::MODEL;
    q->pose = entity_restore_pose_;
    set_client_->async_send_request(
        q, [this](rclcpp::Client<ros_gz_interfaces::srv::SetEntityPose>::SharedFuture f) {
          restored_ = f.get()->success;
        });
  }
  std::string world_, scenario_, event_type_, entity_name_;
  int64_t seed_;
  double event_time_, event_duration_, actual_event_time_{-1.0};
  int tag_id_, warmup_observations_;
  geometry_msgs::msg::Pose old_pose_, new_pose_, entity_pose_, entity_restore_pose_, robot_pose_;
  std::vector<double> disturbance_;
  bool requested_{false}, applied_{false}, restored_{false};
  bool robot_pose_valid_{false};
  bool study_started_{false};
  double study_start_time_{0.0};
  rclcpp::Publisher<robot_interfaces::msg::SimulatorGroundTruth>::SharedPtr truth_pub_;
  rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr odom_sub_;
  rclcpp::Subscription<robot_interfaces::msg::LandmarkObservation>::SharedPtr observation_sub_;
  rclcpp::Subscription<std_msgs::msg::Empty>::SharedPtr start_subscription_;
  std::unordered_map<int, int> observation_counts_;
  rclcpp::Client<ros_gz_interfaces::srv::SetEntityPose>::SharedPtr set_client_;
  rclcpp::Client<ros_gz_interfaces::srv::DeleteEntity>::SharedPtr delete_client_;
  rclcpp::TimerBase::SharedPtr timer_;
};
}  // namespace robot_simulation
int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<robot_simulation::ScenarioController>());
  rclcpp::shutdown();
  return 0;
}
