#include "n3mapping/relocalization_debug_logger.h"
#include "n3mapping/relocalization_order.h"
#include "n3mapping/world_localizing.h"
#include "relocalization_seed_plan.h"
#include "relocalization_observation.h"

#include <algorithm>
#include <omp.h>
#include <glog/logging.h>

namespace n3mapping {
void WorldLocalizing::updateRelocalizationCandidates(
    const PointCloudT::Ptr& cloud, const std::vector<LoopCandidate>& candidates,
    const Eigen::Isometry3d& odom_pose, RelocalizationObservation& observation,
    RelocalizationPerformance& cost, RelocalizationDebugEvent* event) {
  const bool starting = hypothesis_manager_.empty();
  const bool apply_initial_prior = config_.reloc_initial_prior_enabled && !has_ever_relocalized_;
  std::vector<RelocHypothesis> geometry;
  if (!has_ever_relocalized_ && !apply_initial_prior && localization_atlas_->loaded() &&
      config_.reloc_temporal_window_size >= kFastConfirmationFrames &&
      config_.icp_refine_use_gicp && relocalization_queries_ <= config_.reloc_temporal_window_size) {
    if (starting && relocalization_queries_ == 1) {
      observation.prepare(cloud, matcher_, config_, cost);
      geometry = seedFromGeometry(observation, odom_pose, cost);
    }
    const auto ranking = decision_policy_.rank(
        starting ? geometry : hypothesis_manager_.hypotheses(), odom_pose);
    if (ranking.top1 && ranking.top1->geometry_proposal &&
        ranking.hasClearVisibilityLead(config_.reloc_lock_min_margin)) {
      if (starting) {
        cost.admitted_hypotheses += geometry.size();
        hypothesis_manager_.start(std::move(geometry), odom_pose);
      }
      return;
    }
  }
  auto plan = makeRelocalizationSeedPlan(candidates, keyframe_manager_, config_);
  auto& basins = plan.basins;
  basins.erase(std::remove_if(basins.begin(), basins.end(), [&](const RelocalizationSeedPlan::Basin& basin) {
    for (const auto& hyp : hypothesis_manager_.hypotheses()) {
      if (!hyp.alive || hyp.tracking_proposal) continue;
      const Eigen::Isometry3d pose = hyp.T_map_odom * odom_pose;
      if (apply_initial_prior && !place_index_.matchesInitialPriorPose(pose)) continue;
      const Eigen::Vector3d position = pose.translation();
      const auto anchor = keyframe_manager_.getKeyframe(hyp.seed_match_id);
      if ((basin.center_pos - position).norm() <= kRelocBasinAssignRadius ||
          (anchor && (basin.center_pos - anchor->pose_optimized.translation())
                         .norm() <= kRelocBasinAssignRadius)) {
        ++cost.preserved_basins;
        return true;
      }
    }
    return false;
  }), basins.end());
  if (basins.empty() && geometry.empty() && !has_ever_relocalized_) return;

  cost.admitted_basins += basins.size();
  if (event) {
    for (const auto& basin : basins) {
      RelocDebugBasinSummary summary;
      summary.center_match_id = basin.center_match_id;
      for (const auto& member : basin.members)
        summary.member_match_ids.push_back(member.match_id);
      event->basins.push_back(std::move(summary));
    }
  }
  observation.prepare(cloud, matcher_, config_, cost);
  auto added = basins.empty() ? std::vector<RelocHypothesis>{}
      : seedRelocalization(std::move(plan), observation.registration,
                           observation.visibility, odom_pose, cost, event);
  for (auto& candidate : geometry) {
    const bool duplicate = std::any_of(added.begin(), added.end(), [&](const auto& other) {
      const Eigen::Isometry3d delta = (candidate.T_map_odom * odom_pose).inverse() *
                                      other.T_map_odom * odom_pose;
      return delta.translation().norm() < config_.gicp_downsampling_resolution &&
             Eigen::AngleAxisd(delta.linear()).angle() < 0.1;
    });
    if (!duplicate) added.push_back(std::move(candidate));
  }
  appendTrackingRecovery(odom_pose, observation, cost, added);
  cost.admitted_hypotheses += added.size();
  if (starting)
    hypothesis_manager_.start(std::move(added), odom_pose);
  else
    hypothesis_manager_.appendForNextObservation(std::move(added), odom_pose);
}

std::vector<WorldLocalizing::RelocHypothesis> WorldLocalizing::seedRelocalization(
    RelocalizationSeedPlan plan,
    const PointCloudMatcher::PreparedSource &prepared_query,
    const PreparedVisibilityObservation &visibility_observation,
    const Eigen::Isometry3d &odom_pose, RelocalizationPerformance &cost,
    RelocalizationDebugEvent *event) {
  auto &basins = plan.basins;
  candidate_evaluator_.beginSeedPlan(plan.seeds, keyframe_manager_.revision());
  std::vector<Eigen::Isometry3d> target_poses;
  for (const auto& [id, yaw] : plan.seeds) {
    auto pose = keyframe_manager_.getKeyframe(id)->pose_optimized;
    pose.linear() *= Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitZ()).toRotationMatrix();
    target_poses.push_back(pose);
  }
  localization_atlas_->prefetchTarget(prepared_query, target_poses);
  using BasinGroup = RelocalizationSeedPlan::Basin;
  std::mutex performance_mutex;
  RelocalizationDebugEvent unused_event;
  auto &debug_event = event ? *event : unused_event;
  const bool reloc_debug_enabled = event != nullptr;
  std::function<bool(const Eigen::Isometry3d&)> pose_allowed;
  if (config_.reloc_initial_prior_enabled && !has_ever_relocalized_)
    pose_allowed = [&](const auto& pose) { return place_index_.matchesInitialPriorPose(pose); };

  for (auto &basin : basins) {
    const auto count =
        std::min<std::size_t>(basin.members.size(), kRelocPerBasinVerifyCount);
    basin.targets.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
      basin.targets.push_back(
          makeRelocTargetRequest(basin.members[i].match_id));
    }
  }

  struct BasinBest {
    int64_t basin_center_id = -1;
    int64_t matched_kf_id = -1;
    LoopCandidate candidate;
    MatchResult match;
    VisibilityConsistencyResult visibility;
    std::shared_ptr<const PreparedRelocTarget> registration_target;
    RegistrationObservability registration_observability;
    double selection_score = std::numeric_limits<double>::max();
  };
  std::vector<BasinBest> basin_best_results;
  basin_best_results.reserve(basins.size() * kRelocPerBasinVerifyCount);
  const auto better_basin_mode = [](const BasinBest &candidate,
                                    const BasinBest &incumbent) {
    if (candidate.visibility.valid != incumbent.visibility.valid) {
      return candidate.visibility.valid;
    }
    if (candidate.visibility.valid) {
      const int order =
          compareRelocalizationScore(candidate.visibility.consistency_ratio,
                                     incumbent.visibility.consistency_ratio);
      if (order != 0)
        return order < 0;
    }
    const int quality_order = compareRelocalizationScore(
        -candidate.selection_score, -incumbent.selection_score);
    if (quality_order != 0)
      return quality_order < 0;
    if (candidate.matched_kf_id != incumbent.matched_kf_id)
      return candidate.matched_kf_id < incumbent.matched_kf_id;
    if (candidate.basin_center_id != incumbent.basin_center_id)
      return candidate.basin_center_id < incumbent.basin_center_id;
    return relocalizationPoseLess(candidate.match.T_target_source,
                                  incumbent.match.T_target_source);
  };

  const auto evaluate_basin = [&](const BasinGroup &basin) {
    std::vector<BasinBest> basin_modes;
    for (std::size_t i = 0; i < basin.targets.size(); ++i) {
      const auto &candidate = basin.members[i];
      RelocTargetRequest target_request = basin.targets[i];
      RelocalizationPerformance candidate_cost;
      const auto evaluations = candidate_evaluator_.evaluate(
          prepared_query, candidate, std::move(target_request),
          visibility_observation, odom_pose, &candidate_cost, pose_allowed);
      {
        std::lock_guard<std::mutex> cost_lock(performance_mutex);
        cost.addCandidate(candidate_cost);
      }
      for (const auto &evaluation : evaluations) {
        const auto &selected_match = evaluation.match;
        const auto quality = evaluateRelocMatchQuality(selected_match, config_);
        if (!quality.accepted)
          continue;

        BasinBest mode;
        mode.basin_center_id = basin.center_match_id;
        mode.matched_kf_id = evaluation.matched_keyframe_id;
        mode.candidate = candidate;
        mode.match = selected_match;
        mode.visibility = evaluation.visibility;
        mode.registration_target = evaluation.registration_target;
        if (reloc_debug_enabled) {
          mode.registration_observability = analyzeRegistrationObservability(
              selected_match,
              selected_match.converged ? "registration_endpoint"
                                       : "descriptor_initial",
              true, quality.accepted);
        }
        const double descriptor_score =
            std::isfinite(candidate.fused_score) ? candidate.fused_score : 1.0;
        mode.selection_score = selected_match.fitness_score + descriptor_score;

        auto duplicate = std::find_if(
            basin_modes.begin(), basin_modes.end(),
            [&](const BasinBest &existing) {
              const Eigen::Isometry3d delta =
                  existing.match.T_target_source.inverse() *
                  mode.match.T_target_source;
              return delta.translation().norm() <
                         config_.reloc_ambiguity_min_basin_separation &&
                     Eigen::AngleAxisd(delta.rotation()).angle() <
                         config_.reloc_track_max_rotation;
            });
        if (duplicate == basin_modes.end()) {
          basin_modes.push_back(std::move(mode));
        } else if (better_basin_mode(mode, *duplicate)) {
          *duplicate = std::move(mode);
        }
      }
    }

    std::sort(basin_modes.begin(), basin_modes.end(), better_basin_mode);
    if (basin_modes.size() >
        static_cast<std::size_t>(kRelocPerBasinVerifyCount)) {
      basin_modes.resize(kRelocPerBasinVerifyCount);
    }
    return basin_modes;
  };

  if (localization_atlas_->loaded() &&
      basins.size() > 1) {
    std::vector<std::vector<BasinBest>> results(basins.size());
#pragma omp parallel num_threads(config_.num_threads)
    {

      omp_set_max_active_levels(omp_get_active_level());
#pragma omp single
      {
        for (std::size_t i = 0; i < basins.size(); ++i) {
#pragma omp task firstprivate(i) shared(results, evaluate_basin)
          results[i] = evaluate_basin(basins[i]);
        }
      }
    }
    for (auto& basin_modes : results) {
      basin_best_results.insert(basin_best_results.end(), basin_modes.begin(),
                                basin_modes.end());
    }
  } else {
    for (const auto &basin : basins) {
      auto basin_modes = evaluate_basin(basin);
      basin_best_results.insert(basin_best_results.end(), basin_modes.begin(),
                                basin_modes.end());
    }
  }

  std::sort(basin_best_results.begin(), basin_best_results.end(),
            better_basin_mode);
  if (reloc_debug_enabled) {
    debug_event.basin_best_results.clear();
    debug_event.basin_best_results.reserve(basin_best_results.size());
    for (const auto &best : basin_best_results) {
      RelocDebugBasinBestSummary summary;
      summary.basin_center_id = best.basin_center_id;
      summary.matched_kf_id = best.matched_kf_id;
      summary.candidate = best.candidate;
      summary.pose_in_map = best.match.T_target_source;
      summary.fitness_score = best.match.fitness_score;
      summary.inlier_ratio = best.match.inlier_ratio;
      summary.selection_score = best.selection_score;
      summary.log_likelihood =
          computeRelocLogLikelihood(best.candidate, best.match);
      summary.visibility_consistency_ratio =
          best.visibility.valid ? best.visibility.consistency_ratio
                                : std::numeric_limits<double>::quiet_NaN();
      summary.visibility_observed_coverage =
          best.visibility.valid ? best.visibility.observed_coverage
                                : std::numeric_limits<double>::quiet_NaN();
      summary.visibility_foreground_conflict_ratio =
          best.visibility.valid ? best.visibility.foreground_conflict_ratio
                                : std::numeric_limits<double>::quiet_NaN();
      summary.visibility_evidence_log_odds =
          best.visibility.valid ? best.visibility.evidence_log_odds
                                : std::numeric_limits<double>::quiet_NaN();
      summary.visibility_known_bins = best.visibility.known_bins;
      summary.visibility_unknown_bins = best.visibility.unknown_bins;
      summary.visibility_known_fraction = best.visibility.known_fraction;
      summary.visibility_consistent_given_known =
          best.visibility.consistent_given_known;
      summary.visibility_foreground_conflict_given_known =
          best.visibility.foreground_conflict_given_known;
      summary.visibility_evidence_log_odds_given_known =
          best.visibility.evidence_log_odds_given_known;
      summary.registration_observability = best.registration_observability;
      debug_event.basin_best_results.push_back(std::move(summary));
    }
  }

  VLOG(1) << "Relocalization basin init: coarse_candidates="
          << cost.descriptor.returned_candidates << " basins=" << basins.size()
          << " retained_pose_modes=" << basin_best_results.size();

  std::vector<RelocHypothesis> seeded_hypotheses;
  seeded_hypotheses.reserve(basin_best_results.size());
  for (const auto &bb : basin_best_results) {
    RelocHypothesis hyp;
    hyp.seed_match_id = bb.basin_center_id;
    hyp.last_match_id = bb.matched_kf_id;
    hyp.T_map_odom = bb.match.T_target_source * odom_pose.inverse();
    hyp.recordRegistration(bb.match);
    hyp.current_registration_target = bb.registration_target;
    hyp.cumulative_log_likelihood =
        computeRelocLogLikelihood(bb.candidate, bb.match);
    hyp.num_updates = 1;
    hyp.converged_updates = 1;
    if (bb.visibility.valid) {
      hyp.visibility_consistency_sum = bb.visibility.consistency_ratio;
      hyp.visibility_evidence_sum = bb.visibility.evidence_log_odds;
      hyp.visibility_updates = 1;
    }
    hyp.last_registration_observability = bb.registration_observability;
    hyp.alive = true;
    seeded_hypotheses.push_back(hyp);
  }
  return seeded_hypotheses;
}
}
