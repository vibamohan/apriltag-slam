#include "robot_mapping/repair_transaction.hpp"

/* Final mutation authority. Gates are intentionally ordered from freshness and
 * observability through causal/validation evidence to structural/numeric graph
 * checks. Any rejection leaves the live graph untouched and verifies rollback;
 * only commit_candidate advances the version. */

#include <cmath>

#include "robot_mapping/gtsam_backend.hpp"

namespace robot_mapping {
RepairValidation commit_repair(GtsamBackend& live, const GraphSnapshot& baseline,
                               const GraphSnapshot& candidate, const RepairEvidence& evidence) {
  RepairValidation result;
  auto reject = [&](const char* reason) {
    // Record both the exact rejection and evidence that live topology stayed intact.
    result.reason = reason;
    result.rollback_verified =
        live.map_version() == baseline.map_version && live.graph().size() == baseline.graph.size();
    return result;
  };
  if (evidence.stale || live.map_version() != baseline.map_version)
    return reject("repair proposal is stale");
  if (evidence.anchor_count < 2) return reject("repair needs two healthy anchors");
  if (evidence.anchor_supported_viewpoint_count < 3)
    return reject("repair needs three anchor-supported viewpoints");
  if (!evidence.movement_hypothesis_wins)
    return reject("camera hypothesis explains reprojection evidence as well as landmark movement");
  if (!evidence.covariance_valid) return reject("candidate landmark covariance is invalid");
  if (!evidence.held_out_validation_passed)
    return reject("repair does not improve held-out corner reprojection error");
  if (!std::isfinite(evidence.translation) || !std::isfinite(evidence.rotation) ||
      evidence.translation > 2. || evidence.rotation > 1.57)
    return reject("pose change is outside operating limits");
  if (candidate.map_version != baseline.map_version || candidate.graph.empty() ||
      candidate.values.empty() ||
      (evidence.requires_epoch && candidate.values.size() <= baseline.values.size()))
    return reject("candidate repair graph is invalid");

  const double error_after = candidate.graph.error(candidate.values);
  // The live objective is not independent repair evidence: once a landmark has moved,
  // joint optimization can absorb its residual into robot poses.  Requiring a relative
  // reduction here therefore rejects a correct new epoch precisely when the existing
  // graph is target-contaminated.  The anchor-supported held-out gate above is the
  // independent improvement test; retain only the fail-closed finite-objective check.
  if (!std::isfinite(error_after)) return reject("candidate graph error is non-finite");

  live.commit_candidate(candidate);
  result.accepted = true;
  result.rollback_verified = true;
  result.reason = "repair committed";
  return result;
}

}  // namespace robot_mapping
