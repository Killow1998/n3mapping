#include "n3mapping/world_localizing.h"
#include "n3mapping/global_map_cache.h"
#include "n3mapping/relocalization_quality.h"
#include "relocalization_seed_plan.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <glog/logging.h>
#include <pcl/io/pcd_io.h>

namespace n3mapping {
void WorldLocalizing::rebuildFreeSpaceGridIfNeeded() {
  const bool atlas_loaded = localization_atlas_->loaded();
  const KeyframeMapRevision current_revision = atlas_loaded
      ? loaded_atlas_revision_ : keyframe_manager_.revision();
  if (free_space_grid_revision_ != current_revision) {
    clearFreeSpaceReference();
    free_space_grid_revision_ = current_revision;
  }
  if (free_space_grid_failed_)
    return;
  const size_t current_size = keyframe_manager_.size();

  if (!free_space_grid_.valid() && atlas_loaded)
    free_space_grid_ = localization_atlas_->takeFreeSpaceGrid();
  if (free_space_grid_.valid())
  {
    free_space_grid_keyframes_ = current_size;
    return;
  }
  rebuildRelocMapCacheIfNeeded();
  PointCloudT::Ptr grid_source = reloc_map_cache_;
  if (!config_.reloc_free_space_map_pcd.empty()) {
    PointCloudT::Ptr dense(new PointCloudT);
    if (pcl::io::loadPCDFile<pcl::PointXYZI>(config_.reloc_free_space_map_pcd,
                                             *dense) == 0 &&
        !dense->empty()) {
      grid_source = dense;
      LOG(INFO) << "[Reloc/FreeSpace] grid source overridden by "
                << config_.reloc_free_space_map_pcd
                << " points=" << dense->size();
    } else {
      LOG(WARNING) << "[Reloc/FreeSpace] failed to load "
                   << config_.reloc_free_space_map_pcd;
    }
  }
  if (!grid_source || grid_source->empty()) {
    free_space_grid_failed_ = true;
    return;
  }
  std::vector<Eigen::Vector3d> origins;
  origins.reserve(keyframe_manager_.size());
  for (const auto &kf : keyframe_manager_.getAllKeyframes()) {
    if (!kf || (!atlas_loaded && !kf->isValid()))
      continue;
    origins.push_back(kf->pose_optimized.translation());
  }
  if (origins.empty()) {
    free_space_grid_failed_ = true;
    return;
  }
  const bool ok = free_space_grid_.build(
      *grid_source, origins, config_.reloc_free_space_resolution,
      config_.reloc_free_space_max_ray_length,
      config_.reloc_free_space_occupied_min_points);
  if (!ok) {
    free_space_grid_failed_ = true;
    return;
  }
  free_space_grid_keyframes_ = current_size;
  LOG(INFO) << "[Reloc/FreeSpace] grid built res="
            << free_space_grid_.resolution()
            << " occupied=" << free_space_grid_.occupiedCells()
            << " free=" << free_space_grid_.freeCells() << " in "
            << free_space_grid_.buildSeconds() << " s";
}

const WorldLocalizing::RelocHypothesis *
WorldLocalizing::freeSpaceBestHypothesis(const PointCloudT::Ptr &query_cloud,
                                         const Eigen::Isometry3d &odom_pose,
                                         const RelocHypothesis &ranked_winner,
                                         FreeSpaceGrid::Score& ranked_score) {
  if (!config_.reloc_free_space_enable || !query_cloud || query_cloud->empty())
    return nullptr;
  rebuildFreeSpaceGridIfNeeded();
  if (!free_space_grid_.valid())
    return nullptr;

  if (free_space_grid_.freeCells() == 0)
    return nullptr;
  const auto score_hypothesis = [&](const RelocHypothesis& hyp) {
    const auto score =
        free_space_grid_.score(*query_cloud, hyp.T_map_odom * odom_pose);
    if (score.valid) {
      VLOG(1) << "[Reloc/FreeSpaceCov] seed=" << hyp.seed_match_id
              << " value=" << score.value << " known_frac=" << score.known_fraction
              << " occ|known=" << score.occupied_given_known
              << " free|known=" << score.free_given_known << " n=" << score.scored_points
              << " known=" << score.known_points;
    }
    return score;
  };
  ranked_score = score_hypothesis(ranked_winner);
  if (ranked_score.hasAbsoluteConflict())
    return nullptr;

  const RelocHypothesis *best = nullptr;
  FreeSpaceGrid::Score best_score;
  for (const auto &hyp : hypothesis_manager_.hypotheses()) {
    if (&hyp == &ranked_winner || !hyp.alive || hyp.converged_updates < 1 ||
        !(hyp.cumulative_log_likelihood >= config_.reloc_lock_log_likelihood_threshold))
      continue;
    const auto score = score_hypothesis(hyp);
    if (!score.canChallenge(ranked_score))
      continue;
    if (!best || score.value > best_score.value) {
      best = &hyp;
      best_score = score;
    }
  }

  if (best && (!ranked_score.valid ||
      best_score.significantlyBetterThan(ranked_score, config_.reloc_free_space_kill_sigmas))) {
    if (ranked_score.value <= 0.0 || free_space_grid_.prefersPose(
            *query_cloud, best->T_map_odom * odom_pose, ranked_winner.T_map_odom * odom_pose,
            config_.reloc_free_space_kill_sigmas, config_.reloc_lock_min_margin))
      return best;
    return &ranked_winner;
  }
  if (best) {
    VLOG(1) << "[Reloc/FreeSpace] inconclusive delta="
            << best_score.value - ranked_score.value
            << " required=" << config_.reloc_free_space_kill_sigmas *
                std::hypot(best_score.stddev, ranked_score.stddev);
  }
  return ranked_score.valid ? &ranked_winner : nullptr;
}

std::optional<WorldLocalizing::RelocHypothesis> WorldLocalizing::strongerFloorMatch(
    const PointCloudT& query, const PointCloudMatcher::PreparedSource& source,
    const Eigen::Isometry3d& pose, const Eigen::Isometry3d& odom_pose,
    const FreeSpaceGrid::Score& score, RelocalizationPerformance& cost) {
  constexpr double kRelocLocalHeight = 1.8;
  const auto other = keyframe_manager_.findNearestByPosition(
      pose.translation(), 2.0 * kRelocBasinAssignRadius, true,
      [&](const Eigen::Vector3d& candidate) {
        const Eigen::Vector3d delta = candidate - pose.translation();
        return std::abs(delta.z()) > kRelocLocalHeight &&
               delta.head<2>().norm() <= kRelocBasinAssignRadius;
      });
  if (!other) return std::nullopt;
  Eigen::Isometry3d start = pose;
  start.translation().z() = other->getPosition().z();
  if (config_.reloc_initial_prior_enabled && !place_index_.matchesInitialPriorPose(start))
    return std::nullopt;
  const auto begin = std::chrono::steady_clock::now();
  const auto match = matcher_.alignPrepared(localization_atlas_->preparedTarget(), source, start);
  cost.align_ms += std::chrono::duration<double, std::milli>(
      std::chrono::steady_clock::now() - begin).count();
  ++cost.alignments;
  if (!evaluateRelocMatchQuality(match, config_).accepted ||
      std::abs(match.T_target_source.translation().z() - pose.translation().z()) <= kRelocLocalHeight ||
      (config_.reloc_initial_prior_enabled && !place_index_.matchesInitialPriorPose(match.T_target_source)))
    return std::nullopt;
  const auto score_start = std::chrono::steady_clock::now();
  const auto alternative = free_space_grid_.score(query, match.T_target_source);
  const double sigmas = config_.reloc_free_space_kill_sigmas;
  const bool stronger = alternative.canChallenge(score) && alternative.value > score.value &&
      (alternative.significantlyBetterThan(score, sigmas) ||
       free_space_grid_.prefersPose(query, match.T_target_source, pose, sigmas,
                                    config_.reloc_lock_min_margin));
  cost.free_space_ms += std::chrono::duration<double, std::milli>(
      std::chrono::steady_clock::now() - score_start).count();
  if (!stronger) return std::nullopt;
  RelocHypothesis hypothesis;
  hypothesis.first_observation = hypothesis_manager_.windowCount();
  hypothesis.first_odom_pose = odom_pose;
  hypothesis.seed_match_id = hypothesis.last_match_id = other->id;
  hypothesis.T_map_odom = match.T_target_source * odom_pose.inverse();
  hypothesis.recordRegistration(match);
  hypothesis.cumulative_log_likelihood = computeRelocLogLikelihood({}, match);
  hypothesis.num_updates = hypothesis.converged_updates = 1;
  return hypothesis;
}

void WorldLocalizing::killFreeSpaceDominatedHypotheses(
    const PointCloudT::Ptr &query_cloud, const Eigen::Isometry3d &odom_pose) {
  if (!config_.reloc_free_space_enable || !query_cloud || query_cloud->empty())
    return;
  auto &hypotheses = hypothesis_manager_.hypotheses();
  size_t alive = 0;
  for (const auto &hyp : hypotheses)
    if (hyp.alive)
      ++alive;
  if (alive < 2)
    return;
  rebuildFreeSpaceGridIfNeeded();
  if (!free_space_grid_.valid())
    return;

  std::vector<FreeSpaceGrid::Score> scores(hypotheses.size());
  int best = -1;
  for (size_t i = 0; i < hypotheses.size(); ++i) {
    const auto &hyp = hypotheses[i];
    if (!hyp.alive)
      continue;
    scores[i] =
        free_space_grid_.score(*query_cloud, hyp.T_map_odom * odom_pose);
    if (!scores[i].canChallenge({}))
      continue;
    if (best < 0 || scores[i].value > scores[best].value)
      best = static_cast<int>(i);
  }
  if (best < 0)
    return;

  for (size_t i = 0; i < hypotheses.size(); ++i) {
    if (!hypotheses[i].alive)
      continue;
    const Eigen::Isometry3d hp = hypotheses[i].T_map_odom * odom_pose;
    VLOG(1) << "[Reloc/FreeSpaceDump] i=" << i
            << " seed=" << hypotheses[i].seed_match_id
            << " conv=" << hypotheses[i].converged_updates
            << " value=" << scores[i].value
            << " occ=" << scores[i].occupied_fraction
            << " free=" << scores[i].free_fraction
            << " n=" << scores[i].scored_points << " sd=" << scores[i].stddev
            << " xyz=" << hp.translation().x() << "," << hp.translation().y()
            << "," << hp.translation().z();
  }

  const double sigmas = config_.reloc_free_space_kill_sigmas;
  const auto &top = scores[static_cast<size_t>(best)];
  size_t killed = 0;
  for (size_t i = 0; i < hypotheses.size(); ++i) {
    auto &hyp = hypotheses[i];
    if (!hyp.alive || static_cast<int>(i) == best || !scores[i].valid)
      continue;
    if (top.canChallenge(scores[i]) && top.significantlyBetterThan(scores[i], sigmas)) {
      hyp.alive = false;
      ++killed;
    }
  }
  if (killed > 0) {
    VLOG(1) << "[Reloc/FreeSpace] killed " << killed << " of " << alive
            << " hypotheses, best value=" << top.value
            << " occ=" << top.occupied_fraction << " free=" << top.free_fraction
            << " n=" << top.scored_points;
  }
}

void WorldLocalizing::rebuildRelocMapCacheIfNeeded() {
  const KeyframeMapRevision current_revision = keyframe_manager_.revision();
  if (localization_atlas_->loaded()) {
    const auto &atlas_map = localization_atlas_->globalMap();
    if (reloc_map_cache_ != atlas_map) {
      reloc_map_cache_ = atlas_map;
      reloc_map_cached_keyframes_ = keyframe_manager_.size();
    }
    reloc_map_revision_ = current_revision;
    return;
  }
  const std::size_t current_size = keyframe_manager_.size();
  if (reloc_map_revision_ == current_revision) {
    return;
  }

  reloc_map_cache_ = GlobalMapCache::build(
      keyframe_manager_.getAllKeyframes(), std::max(1e-3, config_.global_map_voxel_size));
  reloc_map_cached_keyframes_ = current_size;
  reloc_map_revision_ = current_revision;
}

WorldLocalizing::PointCloudT::Ptr
WorldLocalizing::buildRelocTargetCloud(int64_t center_id) {
  rebuildRelocMapCacheIfNeeded();
  const auto center_keyframe = keyframe_manager_.getKeyframe(center_id);
  if (!center_keyframe)
    return pcl::make_shared<PointCloudT>();
  return LocalizationAtlas::cropGlobalMap(
      config_, reloc_map_cache_, center_keyframe->pose_optimized.translation());
}

RelocTargetRequest WorldLocalizing::makeRelocTargetRequest(int64_t center_id) {
  const auto started = std::chrono::steady_clock::now();
  rebuildRelocMapCacheIfNeeded();
  RelocTargetRequest request;
  request.target_build_ms = std::chrono::duration<double, std::milli>(
      std::chrono::steady_clock::now() - started).count();
  request.anchor_id = center_id;
  request.map_revision = keyframe_manager_.revision();
  if (const auto center_keyframe = keyframe_manager_.getKeyframe(center_id)) {
    request.visibility_from_atlas = localization_atlas_->loaded() &&
        reloc_map_cache_ == localization_atlas_->globalMap();
    request.crop_center = center_keyframe->pose_optimized.translation();
    request.build_local_target = [this, map = reloc_map_cache_, center = request.crop_center]() {
      return LocalizationAtlas::cropGlobalMap(config_, map, center);
    };
  }
  return request;
}

double WorldLocalizing::computeRelocLogLikelihood(
    const LoopCandidate &candidate, const MatchResult &match_result) const {
  if (!hasValidRegistrationResult(match_result))
    return -config_.reloc_hypothesis_not_converged_penalty;
  const double desc_distance = candidate.fromRHPD() ? candidate.rhpd_distance
      : candidate.fromHeading() ? candidate.heading_distance : 0.0;
  const double desc_term =
      -config_.reloc_reloc_desc_dist_weight * desc_distance;
  return registrationLogLikelihood(match_result.inlier_ratio, match_result.fitness_score, config_) +
         desc_term;
}

double WorldLocalizing::computeTrackLogLikelihood(
    const MatchResult &match_result,
    const Eigen::Isometry3d &predicted_pose) const {
  if (!hasValidRegistrationResult(match_result) ||
      !isFiniteRigidPose(predicted_pose))
    return -config_.reloc_hypothesis_not_converged_penalty;

  const Eigen::Isometry3d delta =
      predicted_pose.inverse() * match_result.T_target_source;
  const double delta_t = delta.translation().norm();
  const double motion_term = -config_.reloc_track_motion_weight * delta_t;

  return registrationLogLikelihood(match_result.inlier_ratio, match_result.fitness_score, config_) +
         motion_term;
}

int64_t WorldLocalizing::directionalReference(const Eigen::Isometry3d& pose, double depth,
                                              int64_t nearest) const {
  const double radius = std::min(config_.reloc_search_radius, kRelocBasinAssignRadius);
  double best = radius * radius;
  for (const auto& frame : keyframe_manager_.getAllKeyframes()) {
    const auto& other = frame->pose_optimized;
    const double distance = (other.translation() - pose.translation()).squaredNorm();
    if (distance >= best) continue;
    const double score = distance + depth * depth *
        (other.linear().col(2) - pose.linear().col(2)).squaredNorm();
    if (score >= best || (free_space_grid_.valid() &&
        free_space_grid_.hasOccupiedBarrier(pose.translation(), other.translation()))) continue;
    best = score;
    nearest = frame->id;
  }
  return nearest;
}

int64_t WorldLocalizing::findNearestKeyframe(const Eigen::Isometry3d &pose,
                                             bool loaded_only) const {
  std::function<bool(const Eigen::Vector3d&)> accept_position;
  if (free_space_grid_.valid()) {
    accept_position = [&](const Eigen::Vector3d& candidate) {
      return !free_space_grid_.hasOccupiedBarrier(pose.translation(), candidate);
    };
  }
  const auto nearest = keyframe_manager_.findNearestByPosition(
      pose.translation(), config_.reloc_search_radius, loaded_only, accept_position);
  return nearest ? nearest->id : -1;
}

}
