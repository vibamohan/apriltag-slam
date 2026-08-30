#include <memory>
/* ROS-side repair router. It mirrors the latest landmark labels, rejects any
 * proposal not currently MOVED or when mutation is disabled, forwards eligible
 * proposals to the backend transaction service, and republishes status. */
#include <unordered_map>

#include "rclcpp/rclcpp.hpp"
#include "robot_interfaces/msg/landmark_health.hpp"
#include "robot_interfaces/msg/repair_proposal.hpp"
#include "robot_interfaces/msg/repair_status.hpp"
#include "robot_interfaces/srv/commit_repair.hpp"

namespace robot_mapping {

class LocalizedRepairManager final : public rclcpp::Node {
 public:
  LocalizedRepairManager()
      : Node("localized_repair_manager"),
        mutation_enabled_(declare_parameter<bool>("mutation_enabled", false)),
        region_policy_(declare_parameter<std::string>("repair_region_policy", "connected_poses")),
        repair_strategy_(declare_parameter<std::string>("repair_strategy", "new_landmark_epoch")),
        status_publisher_(
            create_publisher<robot_interfaces::msg::RepairStatus>("repair_status", 10)),
        commit_client_(
            create_client<robot_interfaces::srv::CommitRepair>("commit_landmark_repair")) {
    health_subscription_ = create_subscription<robot_interfaces::msg::LandmarkHealth>(
        "landmark_health", 20,
        [this](const robot_interfaces::msg::LandmarkHealth::SharedPtr message) {
          health_[message->id] = message->state;
        });
    proposal_subscription_ = create_subscription<robot_interfaces::msg::RepairProposal>(
        "repair_proposals", 10,
        [this](const robot_interfaces::msg::RepairProposal::SharedPtr message) {
          handle(*message);
        });
  }

 private:
  void handle(const robot_interfaces::msg::RepairProposal& proposal) {
    // This duplicated MOVED/mutation gate makes accidental calls fail closed.
    const auto health = health_.find(proposal.landmark_id);
    if (health == health_.end() || health->second != robot_interfaces::msg::LandmarkHealth::MOVED)
      return publish_rejection(proposal, "landmark is not MOVED");
    if (!mutation_enabled_) return publish_rejection(proposal, "graph mutation is disabled");
    auto request = std::make_shared<robot_interfaces::srv::CommitRepair::Request>();
    request->proposal = proposal;
    commit_client_->async_send_request(
        request, [this](rclcpp::Client<robot_interfaces::srv::CommitRepair>::SharedFuture future) {
          auto status = future.get()->result;
          status.timestamp = now();
          status_publisher_->publish(status);
        });
  }

  void publish_rejection(const robot_interfaces::msg::RepairProposal& proposal,
                         const char* reason) {
    robot_interfaces::msg::RepairStatus status;
    status.schema_version = 2;
    status.run_id = proposal.run_id;
    status.state = robot_interfaces::msg::RepairStatus::REJECTED;
    status.proposal_id = proposal.proposal_id;
    status.region_policy = region_policy_;
    status.repair_strategy = repair_strategy_;
    status.detail = reason;
    status.affected_landmark_ids = {proposal.landmark_id};
    status.affected_factor_ids = proposal.affected_factor_ids;
    status.source_snapshot_id = proposal.source_snapshot_id;
    status.source_map_version = proposal.source_map_version;
    status.rollback_verified = true;
    status.timestamp = now();
    status_publisher_->publish(status);
  }

  bool mutation_enabled_{};
  std::string region_policy_;
  std::string repair_strategy_;
  std::unordered_map<int, std::uint8_t> health_;
  rclcpp::Publisher<robot_interfaces::msg::RepairStatus>::SharedPtr status_publisher_;
  rclcpp::Client<robot_interfaces::srv::CommitRepair>::SharedPtr commit_client_;
  rclcpp::Subscription<robot_interfaces::msg::LandmarkHealth>::SharedPtr health_subscription_;
  rclcpp::Subscription<robot_interfaces::msg::RepairProposal>::SharedPtr proposal_subscription_;
};

}  // namespace robot_mapping

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<robot_mapping::LocalizedRepairManager>());
  rclcpp::shutdown();
  return 0;
}
