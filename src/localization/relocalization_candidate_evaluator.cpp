#include "n3mapping/relocalization_candidate_evaluator.h"
#include "n3mapping/relocalization_order.h"
#include "n3mapping/relocalization_quality.h"
#include "relocalization_seed_plan.h"

#include <algorithm>
#include <cmath>
#include <chrono>
#include <numeric>
#include <glog/logging.h>
#include <omp.h>
#include <optional>

#include <pcl/common/transforms.h>

#include "n3mapping/pcl_compat.h"
#include "n3mapping/relocalization_state.h"

namespace n3mapping {
namespace {
constexpr std::uint64_t kSeedRetentionPlans = 32;
bool sameSeed(const std::pair<int64_t, double>& lhs,
              const std::pair<int64_t, double>& rhs) {
  return lhs.first == rhs.first &&
         std::abs(std::remainder(lhs.second - rhs.second, 2.0 * M_PI)) <
             kDescriptorYawMergeTolerance;
}
}

RelocalizationCandidateEvaluator::RelocalizationCandidateEvaluator(
    const Config &config, KeyframeManager &keyframe_manager,
    PointCloudMatcher &matcher, RelocTargetProvider &target_provider)
    : config_(config), keyframe_manager_(keyframe_manager), matcher_(matcher),
      target_provider_(target_provider) {}

void RelocalizationCandidateEvaluator::clear() {
  std::lock_guard<std::mutex> lock(seed_mutex_);
  seed_poses_.clear();
  seed_plan_epoch_ = 0;
  seed_revision_ = {};
}

void RelocalizationCandidateEvaluator::beginSeedPlan(
    const std::vector<std::pair<int64_t, double>>& seeds,
    const KeyframeMapRevision& revision) {
  std::lock_guard<std::mutex> lock(seed_mutex_);
  if (!(seed_revision_ == revision)) {
    seed_poses_.clear();
    seed_plan_epoch_ = 0;
  }
  seed_revision_ = revision;
  ++seed_plan_epoch_;
  for (auto it = seed_poses_.begin(); it != seed_poses_.end();) {
    const auto matches = [&](const auto& seed) { return sameSeed(seed, it->first); };
    if (std::any_of(seeds.begin(), seeds.end(), matches))
      it->second.last_seen_epoch = seed_plan_epoch_;
    if (seed_plan_epoch_ - it->second.last_seen_epoch >= kSeedRetentionPlans)
      it = seed_poses_.erase(it);
    else
      ++it;
  }
}

std::size_t RelocalizationCandidateEvaluator::discardSeedsNear(
    const Eigen::Vector3d& center, double radius) {
  std::lock_guard<std::mutex> lock(seed_mutex_);
  const auto before = seed_poses_.size();
  for (auto it = seed_poses_.begin(); it != seed_poses_.end();) {
    const auto anchor = keyframe_manager_.getKeyframe(it->first.first);
    if (!anchor || (anchor->pose_optimized.translation() -
                    center).norm() <= radius)
      it = seed_poses_.erase(it);
    else
      ++it;
  }
  return before - seed_poses_.size();
}

std::vector<RelocalizationCandidateEvaluation>
RelocalizationCandidateEvaluator::evaluate(
    const PointCloudMatcher::PreparedSource &prepared_query,
    const LoopCandidate &candidate, RelocTargetRequest target_request,
    const PreparedVisibilityObservation &visibility_observation,
    const Eigen::Isometry3d &odom_pose,
    RelocalizationPerformance *performance,
    const std::function<bool(const Eigen::Isometry3d&)>& pose_allowed) {
  RelocalizationPerformance unused_performance;
  auto &cost = performance ? *performance : unused_performance;
  cost.candidates = 1;
  std::vector<RelocalizationCandidateEvaluation> evaluations;
  auto match_keyframe = keyframe_manager_.getKeyframe(candidate.match_id);
  if (!match_keyframe) {
    return evaluations;
  }

  target_request.build_fallback_target = [match_keyframe]() {
    if (!match_keyframe->cloud || match_keyframe->cloud->empty()) {
      return PointCloudT::Ptr{};
    }
    auto target = pcl::make_shared<PointCloudT>();
    const Eigen::Matrix4f transform =
        match_keyframe->pose_optimized.matrix().cast<float>();
    pcl::transformPointCloud(*match_keyframe->cloud, *target, transform);
    return target;
  };
  const PreparedRelocTarget prepared_target =
      target_provider_.getTarget(target_request);
  cost.target_build_ms = prepared_target.metrics.target_build_ms;
  cost.target_prepare_ms = prepared_target.metrics.target_prepare_ms;
  cost.target_builds = prepared_target.metrics.target_builds;
  cost.target_preparations = prepared_target.metrics.target_preparations;
  cost.cache_hits = prepared_target.metrics.cache_hit;
  cost.cache_misses = prepared_target.metrics.cache_miss;
  cost.effective_cache_max_bytes = prepared_target.metrics.effective_max_bytes;
  cost.effective_cache_max_entries = prepared_target.metrics.effective_max_entries;
  if (!prepared_target.valid()) {
    return evaluations;
  }
  const auto registration_target = std::make_shared<const PreparedRelocTarget>(prepared_target);
  const auto &target = prepared_target.visibility_target;

  const auto yaw_hypotheses = buildRelocalizationYawHypotheses(candidate, config_);
  std::vector<std::optional<RelocalizationCandidateEvaluation>> seed_evaluations(yaw_hypotheses.size());
  std::vector<RelocalizationPerformance> seed_costs(yaw_hypotheses.size());
  auto seed_pose = [&](double yaw) {
    Eigen::Isometry3d pose = match_keyframe->pose_optimized;
    pose.linear() *= Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitZ()).toRotationMatrix();
    return pose;
  };
  std::vector<std::size_t> finalists(yaw_hypotheses.size());
  std::iota(finalists.begin(), finalists.end(), 0);
  if (finalists.size() > 2 && config_.rhpd_yaw_hypotheses > 1) {
    const MatchMetric coarse_metric{small_gicp::RegistrationSetting::PLANE_ICP,
        2.0 * config_.gicp_downsampling_resolution, config_.gicp_max_correspondence_distance};
    const auto started = std::chrono::steady_clock::now();
    std::vector<double> scores;
    scores.reserve(finalists.size());
    for (const double yaw : yaw_hypotheses) {
      const auto coarse = matcher_.evaluatePreparedPose(*prepared_target.registration_target,
          prepared_query, seed_pose(yaw), coarse_metric);
      scores.push_back(std::isfinite(coarse.fitness_score)
          ? coarse.inlier_ratio / (1.0 + coarse.fitness_score) : 0.0);
    }
    cost.fixed_pose_evaluations += scores.size();
    cost.fixed_pose_ms += std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - started).count();
    std::partial_sort(finalists.begin(), finalists.begin() + 2, finalists.end(),
        [&](std::size_t a, std::size_t b) {
          if (scores[a] != scores[b]) return scores[a] > scores[b];
          return a < b;
        });
    finalists.resize(2);
  }
  const auto evaluate_seed = [&](std::size_t index) {
    const double yaw = yaw_hypotheses[index];
    auto& cost = seed_costs[index];
    const auto visibility = [&](const Eigen::Isometry3d &pose) {
      const auto start = std::chrono::steady_clock::now();
      auto result = evaluatePreparedVisibilityConsistency(*target, visibility_observation, pose,
          prepared_target.visibility_indices.get(),
          prepared_target.structure_confidence.get());
      cost.visibility_ms += std::chrono::duration<double, std::milli>(
          std::chrono::steady_clock::now() - start).count();
      ++cost.visibility_evaluations;
      return result;
    };
    const auto seed = std::make_pair(candidate.match_id, yaw);
    auto stored_seed = seed;
    const Eigen::Isometry3d initial_pose = seed_pose(yaw);
    Eigen::Isometry3d prediction;
    MatchMetric previous_metric;
    bool continuing = false;
    bool needs_registration = false;
    {
      std::lock_guard<std::mutex> lock(seed_mutex_);

      const auto previous = std::find_if(seed_poses_.begin(), seed_poses_.end(),
          [&](const auto& entry) { return sameSeed(seed, entry.first); });
      if (previous != seed_poses_.end()) {
        stored_seed = previous->first;
        prediction = previous->second.map_from_odom * odom_pose;
        previous_metric = previous->second.metric;
        needs_registration = previous->second.needs_registration;
        continuing = true;
      }
    }
    MatchResult match;
    if (continuing && config_.reloc_temporal_window_size > 1) {
      ++cost.seed_continuations;
      const auto started = std::chrono::steady_clock::now();
      if (needs_registration) {
        ++cost.seed_resumptions;
        match = matcher_.alignPrepared(
            *prepared_target.registration_target, prepared_query, prediction);
        cost.align_ms += std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - started).count();
        ++cost.alignments;
      } else {
        match = matcher_.evaluatePreparedPose(
            *prepared_target.registration_target, prepared_query, prediction, previous_metric);
        cost.fixed_pose_ms += std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - started).count();
        ++cost.fixed_pose_evaluations;
      }
    }

    if (!evaluateRelocMatchQuality(match, config_).accepted) {
      ++cost.seed_initializations;
      if (continuing) ++cost.seed_retries;
      continuing = false;
      const auto align_started = std::chrono::steady_clock::now();
      match = matcher_.alignPrepared(
          *prepared_target.registration_target, prepared_query, initial_pose);
      cost.align_ms += std::chrono::duration<double, std::milli>(
          std::chrono::steady_clock::now() - align_started).count();
      ++cost.alignments;
    }
    const bool production_quality =
        isFiniteRigidPose(match.T_target_source) &&
        (match.converged || (continuing &&
         match.termination == MatchTermination::FixedPoseEvaluation)) &&
        std::isfinite(match.fitness_score) &&
        std::isfinite(match.inlier_ratio) &&
        match.fitness_score < config_.gicp_fitness_threshold &&
        match.inlier_ratio >= config_.reloc_min_inlier_ratio;
    if (!production_quality) {
      ++cost.rejected_alignments;
      VLOG(1) << "[RelocSeedReject] anchor=" << candidate.match_id << " yaw=" << yaw
              << " termination=" << matchTerminationName(match.termination)
              << " iterations=" << match.iterations << " fitness=" << match.fitness_score
              << " inlier_ratio=" << match.inlier_ratio;
      std::lock_guard<std::mutex> lock(seed_mutex_);
      const auto quality = evaluateRelocMatchQuality(match, config_);

      if (config_.reloc_temporal_window_size > 1 &&
          match.termination == MatchTermination::MaxIterations &&
          isFiniteRigidPose(match.T_target_source) && quality.fitness_pass &&
          quality.inlier_pass && quality.confidence_pass)
        seed_poses_[stored_seed] = {match.T_target_source * odom_pose.inverse(),
                                    match.metric, true, seed_plan_epoch_};
      else
        seed_poses_.erase(stored_seed);
      return;
    }

    if (pose_allowed && !pose_allowed(match.T_target_source)) {
      ++cost.initial_prior_rejections;
      std::lock_guard<std::mutex> lock(seed_mutex_);
      seed_poses_.erase(stored_seed);
      return;
    }
    const auto initial_visibility = visibility(initial_pose);
    auto selected_visibility =
        visibility(match.T_target_source);
    if ((!pose_allowed || pose_allowed(initial_pose)) &&
        registrationVisibilityRegressed(initial_visibility, selected_visibility)) {

      const auto fixed_started = std::chrono::steady_clock::now();
      match = matcher_.evaluatePreparedPose(
          *prepared_target.registration_target, prepared_query, initial_pose,
          match.metric);
      cost.fixed_pose_ms += std::chrono::duration<double, std::milli>(
          std::chrono::steady_clock::now() - fixed_started).count();
      ++cost.fixed_pose_evaluations;
      selected_visibility = initial_visibility;
    }

    {
      std::lock_guard<std::mutex> lock(seed_mutex_);
      if (config_.reloc_temporal_window_size > 1 &&
          evaluateRelocMatchQuality(match, config_).accepted)
        seed_poses_[stored_seed] = {match.T_target_source * odom_pose.inverse(),
                                    match.metric, false, seed_plan_epoch_};
      else
        seed_poses_.erase(stored_seed);
    }

    RelocalizationCandidateEvaluation evaluation;
    evaluation.match = std::move(match);
    evaluation.matched_keyframe_id = candidate.match_id;
    evaluation.visibility = selected_visibility;
    evaluation.registration_target = registration_target;
    seed_evaluations[index] = std::move(evaluation);
  };

  if (omp_in_parallel()) {
#pragma omp taskgroup
    {
      for (const auto i : finalists) {
#pragma omp task firstprivate(i) shared(evaluate_seed)
        evaluate_seed(i);
      }
    }
  } else {
    for (const auto i : finalists) evaluate_seed(i);
  }
  for (std::size_t i = 0; i < yaw_hypotheses.size(); ++i) {
    cost.addCandidate(seed_costs[i]);
    if (seed_evaluations[i]) evaluations.push_back(std::move(*seed_evaluations[i]));
  }

  cost.effective_cache_max_bytes = prepared_target.metrics.effective_max_bytes;
  cost.effective_cache_max_entries = prepared_target.metrics.effective_max_entries;

  std::sort(evaluations.begin(), evaluations.end(),
            [](const auto &lhs, const auto &rhs) {
              if (lhs.visibility.valid != rhs.visibility.valid) {
                return lhs.visibility.valid;
              }
              if (lhs.visibility.valid) {
                const int order = compareRelocalizationScore(
                    lhs.visibility.consistency_ratio, rhs.visibility.consistency_ratio);
                if (order != 0) return order < 0;
              }
              const int quality_order = compareRelocalizationScore(
                  -lhs.match.fitness_score, -rhs.match.fitness_score);
              if (quality_order != 0) return quality_order < 0;
              if (lhs.matched_keyframe_id != rhs.matched_keyframe_id)
                return lhs.matched_keyframe_id < rhs.matched_keyframe_id;
              return relocalizationPoseLess(lhs.match.T_target_source,
                                            rhs.match.T_target_source);
            });

  std::vector<RelocalizationCandidateEvaluation> distinct;
  distinct.reserve(evaluations.size());
  for (const auto &evaluation : evaluations) {
    const bool duplicate =
        std::any_of(distinct.begin(), distinct.end(), [&](const auto &kept) {
          const Eigen::Isometry3d delta =
              kept.match.T_target_source.inverse() * evaluation.match.T_target_source;
          return delta.translation().norm() <
                     config_.reloc_ambiguity_min_basin_separation &&
                 Eigen::AngleAxisd(delta.rotation()).angle() <
                     config_.reloc_track_max_rotation;
        });
    if (!duplicate) {
      distinct.push_back(evaluation);
    }
  }
  VLOG(1) << "[RelocCandidateCost] anchor=" << candidate.match_id
          << " align_ms=" << cost.align_ms << " alignments=" << cost.alignments
          << " visibility_ms=" << cost.visibility_ms
          << " visibility_evaluations=" << cost.visibility_evaluations
          << " accepted_modes=" << distinct.size();
  return distinct;
}

}
