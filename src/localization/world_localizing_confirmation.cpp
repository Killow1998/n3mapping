#include "n3mapping/world_localizing.h"
#include "relocalization_observation.h"
#include "relocalization_seed_plan.h"

#include <algorithm>
#include <chrono>
#include <map>
#include <Eigen/Eigenvalues>
#include <glog/logging.h>

namespace n3mapping {
namespace {
void addVisibility(RelocalizationHypothesis& hyp, const VisibilityConsistencyResult& visibility,
                   const Config& config, bool covers_history) {
  if (!visibility.valid) return;
  if (covers_history) {
    hyp.visibility_consistency_sum = visibility.consistency_ratio;
    hyp.visibility_evidence_sum = visibility.evidence_log_odds;
    hyp.visibility_updates = 1;
    return;
  }
  if (config.reloc_persist_hypotheses && hyp.visibility_updates >= config.reloc_temporal_window_size) {
    const double retained_weight = 1.0 - 1.0 / hyp.visibility_updates;
    hyp.visibility_consistency_sum *= retained_weight;
    hyp.visibility_evidence_sum *= retained_weight;
    --hyp.visibility_updates;
  }
  hyp.visibility_consistency_sum += visibility.consistency_ratio;
  hyp.visibility_evidence_sum += visibility.evidence_log_odds;
  ++hyp.visibility_updates;
}
}

std::optional<std::vector<const WorldLocalizing::RelocHypothesis*>>
WorldLocalizing::confirmRelocalization(
    const PlaceObservation& query, const Eigen::Isometry3d& odom_pose,
    RelocalizationObservation& observation, RelocalizationPerformance& cost,
    bool reloc_debug_enabled) {
  std::vector<const RelocHypothesis*> currently_registered;
  const auto& prepared_query = observation.registration;
  const auto& visibility_observation = observation.visibility;
  const auto hypothesis_visibility = [&](const PreparedRelocTarget &target,
                                         const Eigen::Isometry3d &pose) {
    const auto started = std::chrono::steady_clock::now();
    auto visibility = evaluatePreparedVisibilityConsistency(
        *target.visibility_target, visibility_observation, pose,
        target.visibility_indices.get(), target.structure_confidence.get());
    cost.visibility_ms += std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - started).count();
    ++cost.visibility_evaluations;
    return visibility;
  };

  auto& active = hypothesis_manager_.hypotheses();
  const bool covers_history = query.frame_count > hypothesis_manager_.windowCount();
  const int rejected_frames = hypothesis_manager_.persistedFrames();
  const bool overlapping_window = !has_ever_relocalized_ &&
      query.scale == ObservationScale::STATIONARY_AGGREGATE &&
      query.frame_count == config_.reloc_static_agg_max_frames &&
      rejected_frames >= config_.reloc_temporal_window_size &&
      rejected_frames % query.frame_count != 0;
  const auto ambiguous = [&](const RelocalizationRanking& ranking) {
    if (!ranking.top2) return false;
    const auto motion = hypothesis_manager_.motionBaseline(ranking.top1, odom_pose);
    const int observations = hypothesis_manager_.windowCount() - ranking.top1->first_observation + 1;
    const auto decision = decision_policy_.evaluate(ranking, observations,
        hypothesis_manager_.winnerStreak(), motion, nullptr, odom_pose);
    return decision.ambiguous && !decision.temporal_window_pending && !decision.moving_visibility_required;
  };
  const auto previous = decision_policy_.rank(active, odom_pose);
  bool check_ambiguity = overlapping_window && ambiguous(previous);
  struct Group {
    std::vector<std::size_t> members;
    std::shared_ptr<const PreparedRelocTarget> target;
  };
  std::map<int64_t, Group> target_groups;
  for (std::size_t i = 0; i < active.size(); ++i) {
    auto& hyp = active[i];
    if (!hyp.alive) continue;
    if (hyp.first_observation == hypothesis_manager_.windowCount() + 1) {
      check_ambiguity = false;
      continue;
    }
    if (reloc_debug_enabled) hyp.last_registration_observability = {};
    const int64_t nearest = findNearestKeyframe(hyp.T_map_odom * odom_pose);
    if (nearest < 0) {
      check_ambiguity = false;
      if (config_.reloc_persist_hypotheses) hyp.cumulative_log_likelihood *= 0.9;
      hyp.cumulative_log_likelihood -= config_.reloc_hypothesis_miss_penalty;
      continue;
    }
    target_groups[nearest].members.push_back(i);
  }

  const auto prepare_target = [&](int64_t nearest) {
    auto target = std::make_shared<const PreparedRelocTarget>(
        target_provider_->getTarget(makeRelocTargetRequest(nearest)));
    const auto& metrics = target->metrics;
    cost.target_build_ms += metrics.target_build_ms;
    cost.target_prepare_ms += metrics.target_prepare_ms;
    cost.target_builds += metrics.target_builds;
    cost.target_preparations += metrics.target_preparations;
    cost.cache_hits += metrics.cache_hit;
    cost.cache_misses += metrics.cache_miss;
    cost.effective_cache_max_bytes = metrics.effective_max_bytes;
    cost.effective_cache_max_entries = metrics.effective_max_entries;
    return target;
  };
  std::vector<VisibilityConsistencyResult> predictions;
  if (check_ambiguity) {
    observation.prepareVisibility(query.cloud, config_, cost);
    auto projected = active;
    predictions.resize(active.size());
    for (auto& [nearest, group] : target_groups) {
      group.target = prepare_target(nearest);
      if (!group.target->hasVisibility()) {
        check_ambiguity = false;
        continue;
      }
      for (auto i : group.members) {
        auto& hyp = projected[i];
        predictions[i] = hypothesis_visibility(*group.target, hyp.T_map_odom * odom_pose);
        if (!predictions[i].valid) check_ambiguity = false;
        addVisibility(hyp, predictions[i], config_, covers_history);
      }
    }
    const auto current = decision_policy_.rank(projected, odom_pose);
    if (check_ambiguity && current.top1 == &projected[previous.top1 - active.data()] &&
        current.top2 == &projected[previous.top2 - active.data()] && ambiguous(current)) {
      VLOG(1) << "[Reloc/Overlap] unresolved pair=" << current.top1->seed_match_id
              << "," << current.top2->seed_match_id << " margin=" << current.margin;
      return std::nullopt;
    }
  }

  hypothesis_manager_.advanceWindow();
  for (auto& [nearest_kf_id, group] : target_groups) {
    if (!group.target) group.target = prepare_target(nearest_kf_id);
    const auto& prepared_target = *group.target;
    for (auto i : group.members) {
      auto& hyp = active[i];
      if (config_.reloc_persist_hypotheses) hyp.cumulative_log_likelihood *= 0.9;
      const Eigen::Isometry3d predicted_pose = hyp.T_map_odom * odom_pose;
      ++cost.hypotheses;
      if (!prepared_target.hasVisibility()) {
        hyp.cumulative_log_likelihood -= config_.reloc_hypothesis_miss_penalty;
        continue;
      }

      observation.prepare(query.cloud, matcher_, config_, cost);
      const auto predicted_visibility = predictions.empty()
          ? hypothesis_visibility(prepared_target, predicted_pose) : predictions[i];
      MatchResult mr;
      MatchResult checked_prediction;
      bool optimized = false;
      if (prepared_target.valid()) {
        const int observations = hypothesis_manager_.windowCount() - hyp.first_observation + 1;
        const auto motion = hypothesis_manager_.motionBaseline(&hyp, odom_pose);
        const bool refine_from_moving_seed =
            motion.translation > config_.reloc_static_agg_max_translation ||
            motion.rotation > config_.reloc_static_agg_max_rotation;
        const bool weak_alternative =
            &hyp != previous.top1 && &hyp != previous.top2 &&
            hyp.visibility_updates > 0 && hyp.visibility_evidence_sum <= 0.0 &&
            predicted_visibility.valid && predicted_visibility.evidence_log_odds <= 0.0;
        const bool check_prediction = weak_alternative ||
            (refine_from_moving_seed
                 ? hyp.geometry_proposal && observations < config_.reloc_temporal_window_size
                 : observations < std::min(kFastConfirmationFrames, config_.reloc_temporal_window_size));
        if (check_prediction) {
          const auto started = std::chrono::steady_clock::now();
          mr = matcher_.evaluatePreparedPose(*prepared_target.registration_target,
                                             prepared_query, predicted_pose, hyp.metric);
          cost.fixed_pose_ms += std::chrono::duration<double, std::milli>(
              std::chrono::steady_clock::now() - started).count();
          ++cost.fixed_pose_evaluations;
          ++cost.confirmation_evaluations;
          checked_prediction = mr;
        }
        if (!evaluateRelocMatchQuality(mr, config_).accepted ||
            (hyp.tracking_proposal && mr.inlier_ratio < config_.loop_min_inlier_ratio)) {
          const auto align_started = std::chrono::steady_clock::now();
          auto setting = matcher_.getSettings();
          if (hyp.tracking_proposal) {
            setting.type = hyp.metric.type;
            setting.downsampling_resolution = hyp.metric.resolution;
            setting.max_correspondence_distance = hyp.metric.max_correspondence_distance;
            setting.max_iterations = config_.gicp_max_iterations + config_.icp_refine_max_iterations;
          }

          mr = hyp.tracking_proposal || refine_from_moving_seed
              ? matcher_.alignPrepared(*prepared_target.registration_target,
                                       prepared_query, predicted_pose, setting)
              : matcher_.resumePrepared(*prepared_target.registration_target,
                                        prepared_query, predicted_pose, hyp.metric);
          cost.align_ms += std::chrono::duration<double, std::milli>(
              std::chrono::steady_clock::now() - align_started).count();
          ++cost.alignments;
          ++cost.confirmation_registrations;
          optimized = true;
          if (!hasValidRegistrationResult(mr)) ++cost.rejected_alignments;
          if (!hyp.tracking_proposal && !refine_from_moving_seed &&
              (!evaluateRelocMatchQuality(mr, config_).accepted ||
               (predicted_pose.inverse() * mr.T_target_source).translation().norm() >
                   config_.icp_refine_max_correspondence_distance ||
               Eigen::AngleAxisd(predicted_pose.rotation().transpose() *
                                mr.T_target_source.rotation()).angle() >
                   config_.reloc_track_max_rotation)) {
            const auto fallback_started = std::chrono::steady_clock::now();
            mr = matcher_.alignPrepared(*prepared_target.registration_target,
                                        prepared_query, predicted_pose);
            cost.align_ms += std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - fallback_started).count();
            ++cost.alignments;
            ++cost.confirmation_registrations;
            if (!hasValidRegistrationResult(mr)) ++cost.rejected_alignments;
          }
        }
      }
      VisibilityConsistencyResult selected_visibility = predicted_visibility;
      const bool current_registration_converged = optimized && mr.converged;
      Eigen::Isometry3d selected_pose = predicted_pose;
      bool selected_registration_endpoint = false;
      if (optimized && hasValidRegistrationResult(mr)) {
        const auto refined_visibility =
            hypothesis_visibility(prepared_target, mr.T_target_source);
        if (refined_visibility.valid &&
            !registrationVisibilityRegressed(selected_visibility, refined_visibility)) {
          selected_visibility = refined_visibility;
          selected_pose = mr.T_target_source;
          selected_registration_endpoint = true;
        }
        if (!selected_registration_endpoint) {

          if (checked_prediction.termination == MatchTermination::FixedPoseEvaluation &&
              checked_prediction.metric.type == mr.metric.type &&
              checked_prediction.metric.resolution == mr.metric.resolution &&
              checked_prediction.metric.max_correspondence_distance ==
                  mr.metric.max_correspondence_distance) {
            mr = checked_prediction;
          } else {
            const auto fixed_started = std::chrono::steady_clock::now();
            mr = matcher_.evaluatePreparedPose(*prepared_target.registration_target,
                                               prepared_query, selected_pose,
                                               mr.metric);
            cost.fixed_pose_ms += std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - fixed_started).count();
            ++cost.fixed_pose_evaluations;
          }
        }
      }
      if (hyp.tracking_proposal &&
          (!evaluateRelocMatchQuality(mr, config_).accepted ||
           mr.inlier_ratio < config_.loop_min_inlier_ratio ||
           (predicted_pose.inverse() * selected_pose).translation().norm() >
               hyp.metric.max_correspondence_distance ||
           Eigen::AngleAxisd(predicted_pose.rotation().transpose() *
                            selected_pose.rotation()).angle() > config_.reloc_track_max_rotation ||
           !selected_visibility.valid ||
           selected_visibility.consistency_ratio < config_.loop_min_inlier_ratio)) {
        hyp.alive = false;
        continue;
      }
      const bool current_geometry_valid = evaluateRelocMatchQuality(mr, config_).accepted;
      const bool changed_place = current_geometry_valid && selected_registration_endpoint &&
          !decision_policy_.samePhysicalPose(predicted_pose, selected_pose);
      if (changed_place) {
        hyp = RelocHypothesis{};
        hyp.first_observation = hypothesis_manager_.windowCount();
        hyp.first_odom_pose = odom_pose;
        hyp.seed_match_id = findNearestKeyframe(selected_pose);
      }
      hyp.cumulative_log_likelihood += changed_place
          ? computeRelocLogLikelihood({}, mr) : computeTrackLogLikelihood(mr, predicted_pose);
      ++hyp.num_updates;
      if (current_geometry_valid) {
        if (current_registration_converged) {
          currently_registered.push_back(&hyp);
          hyp.current_registration_target = group.target;
        }
        hyp.T_map_odom = selected_pose * odom_pose.inverse();
        hyp.recordRegistration(mr);
        hyp.last_match_id = changed_place ? hyp.seed_match_id : nearest_kf_id;
        hyp.converged_updates += 1;

        const bool information_at_selected_pose =
            selected_pose.isApprox(mr.T_target_source);
        const Eigen::Matrix3d trans_info = mr.information.block<3, 3>(0, 0);
        const Eigen::Matrix3d rot_info = mr.information.block<3, 3>(3, 3);
        const Eigen::Matrix3d cross_info = mr.information.block<3, 3>(3, 0);
        const Eigen::Matrix3d rot_marginal =
            rot_info -
            cross_info *
                trans_info.completeOrthogonalDecomposition().pseudoInverse() *
                cross_info.transpose();
        const Eigen::Vector3d re =
            Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d>(rot_info)
                .eigenvalues();
        const Eigen::Vector3d rm =
            Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d>(rot_marginal)
                .eigenvalues();
        const Eigen::Vector3d te =
            Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d>(trans_info)
                .eigenvalues();
        const bool production_quality =
            mr.success && mr.fitness_score <= config_.gicp_fitness_threshold &&
            mr.inlier_ratio >= config_.reloc_min_inlier_ratio;
        hyp.last_rot_info_min = re(0);
        hyp.last_rot_info_marginal_min = rm(0);
        hyp.last_trans_info_min = te(0);
        hyp.last_pose_is_refined = selected_registration_endpoint;
        hyp.last_production_quality = production_quality;
        if (reloc_debug_enabled) {
          hyp.last_registration_observability =
              analyzeRegistrationObservability(
                  mr,
                  selected_registration_endpoint ? "registration_endpoint"
                                                 : "motion_prediction",
                  information_at_selected_pose, production_quality);
        }
        VLOG(1) << "[Reloc/Info] seed=" << hyp.seed_match_id << " pose="
                << (selected_registration_endpoint ? "refined" : "predicted")
                << " prod_quality=" << production_quality
                << " rot_eig=" << re(0) << "," << re(1) << "," << re(2)
                << " rot_marg_eig=" << rm(0) << "," << rm(1) << "," << rm(2)
                << " trans_eig=" << te(0) << "," << te(1) << "," << te(2)
                << " inliers=" << mr.num_inliers
                << " fitness=" << mr.fitness_score
                << " inlier_ratio=" << mr.inlier_ratio;
      } else if (config_.reloc_persist_hypotheses &&
                 hyp.cumulative_log_likelihood < -config_.reloc_hypothesis_miss_penalty) {
        hyp.alive = false;
      }
      addVisibility(hyp, selected_visibility, config_, covers_history);
    }
  }
  return currently_registered;
}
}
