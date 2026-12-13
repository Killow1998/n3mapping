#include "n3mapping/relocalization_decision_policy.h"
#include "n3mapping/relocalization_order.h"
#include "n3mapping/relocalization_quality.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace n3mapping {

RelocalizationDecisionPolicy::RelocalizationDecisionPolicy(const Config &config)
    : config_(config) {}

RelocalizationRanking RelocalizationDecisionPolicy::rank(
    const std::vector<RelocalizationHypothesis> &hypotheses,
    const Eigen::Isometry3d &odom_pose) const {
  RelocalizationRanking ranking;
  std::vector<const RelocalizationHypothesis *> ranked_hypotheses;
  ranked_hypotheses.reserve(hypotheses.size());
  for (const auto &hypothesis : hypotheses) {
    if (hypothesis.alive) {
      ranked_hypotheses.push_back(&hypothesis);
    }
  }

  std::sort(ranked_hypotheses.begin(), ranked_hypotheses.end(),
            [](const RelocalizationHypothesis *lhs,
               const RelocalizationHypothesis *rhs) {
              const double lhs_visibility = meanVisibilityEvidence(lhs);
              const double rhs_visibility = meanVisibilityEvidence(rhs);
              const int visibility_order =
                  compareRelocalizationScore(lhs_visibility, rhs_visibility);
              if (visibility_order != 0) return visibility_order < 0;
              const int quality_order = compareRelocalizationScore(
                  lhs->cumulative_log_likelihood, rhs->cumulative_log_likelihood);
              if (quality_order != 0) return quality_order < 0;
              if (lhs->seed_match_id != rhs->seed_match_id)
                return lhs->seed_match_id < rhs->seed_match_id;
              if (lhs->last_match_id != rhs->last_match_id)
                return lhs->last_match_id < rhs->last_match_id;
              return relocalizationPoseLess(lhs->T_map_odom, rhs->T_map_odom);
            });

  ranking.top1 =
      ranked_hypotheses.empty() ? nullptr : ranked_hypotheses.front();
  for (std::size_t i = 1; ranking.top1 && i < ranked_hypotheses.size(); ++i) {
    if (!samePhysicalPose(ranking.top1, ranked_hypotheses[i], odom_pose)) {
      ranking.top2 = ranked_hypotheses[i];
      break;
    }
  }

  ranking.top1_log_likelihood = ranking.top1
                                    ? ranking.top1->cumulative_log_likelihood
                                    : -std::numeric_limits<double>::infinity();
  ranking.top2_log_likelihood = ranking.top2
                                    ? ranking.top2->cumulative_log_likelihood
                                    : -std::numeric_limits<double>::infinity();
  ranking.top1_visibility = meanVisibilityEvidence(ranking.top1);
  ranking.top2_visibility = meanVisibilityEvidence(ranking.top2);
  ranking.top1_consistency = meanVisibilityConsistency(ranking.top1);
  ranking.top2_consistency = meanVisibilityConsistency(ranking.top2);
  ranking.uses_visibility_evidence = std::isfinite(ranking.top1_visibility);
  ranking.top1_decision_score = ranking.uses_visibility_evidence
                                    ? ranking.top1_visibility
                                    : ranking.top1_log_likelihood;
  ranking.top2_decision_score =
      ranking.top2 ? (ranking.uses_visibility_evidence &&
                              std::isfinite(ranking.top2_visibility)
                          ? ranking.top2_visibility
                          : (ranking.uses_visibility_evidence
                                 ? -std::numeric_limits<double>::infinity()
                                 : ranking.top2_log_likelihood))
                   : -std::numeric_limits<double>::infinity();
  ranking.margin =
      ranking.top2 ? ranking.top1_decision_score - ranking.top2_decision_score
                   : std::numeric_limits<double>::infinity();
  ranking.ratio =
      ranking.uses_visibility_evidence
          ? (ranking.top2 ? std::exp(std::clamp(ranking.margin, -700.0, 700.0))
                          : std::numeric_limits<double>::infinity())
          : (ranking.top2 && ranking.top2_decision_score > 1e-6
                 ? ranking.top1_decision_score / ranking.top2_decision_score
                 : std::numeric_limits<double>::infinity());

  if (ranking.top1 && ranking.top2) {
    const Eigen::Isometry3d top1_pose = ranking.top1->T_map_odom * odom_pose;
    const Eigen::Isometry3d top2_pose = ranking.top2->T_map_odom * odom_pose;
    ranking.basin_separation =
        (top1_pose.translation() - top2_pose.translation()).norm();
    ranking.basin_separated = ranking.basin_separation >=
                              config_.reloc_ambiguity_min_basin_separation;
  }
  return ranking;
}

bool RelocalizationDecisionPolicy::separatedByFreeSpace(
    const RelocalizationRanking& ranking,
    const std::vector<RelocalizationHypothesis>& hypotheses,
    const FreeSpaceGrid& grid, const pcl::PointCloud<pcl::PointXYZI>& cloud,
    const Eigen::Isometry3d& odom_pose) const {
  const Eigen::Isometry3d winner = ranking.top1->T_map_odom * odom_pose;
  bool compared_runner_up = false;
  for (const auto& rival : hypotheses) {
    if (!rival.alive || &rival == ranking.top1 ||
        (&rival != ranking.top2 &&
         ranking.top1_visibility - meanVisibilityEvidence(&rival) >= config_.reloc_lock_min_margin) ||
        samePhysicalPose(ranking.top1, &rival, odom_pose)) continue;
    const Eigen::Isometry3d pose = rival.T_map_odom * odom_pose;
    if ((winner.translation() - pose.translation()).norm() < config_.reloc_ambiguity_min_basin_separation ||
        !grid.prefersPose(cloud, winner, pose, config_.reloc_free_space_kill_sigmas,
                          config_.reloc_lock_min_margin)) return false;
    compared_runner_up |= &rival == ranking.top2;
  }
  return compared_runner_up;
}

RelocalizationDecision RelocalizationDecisionPolicy::evaluate(
    const RelocalizationRanking &ranking, int window_count, int winner_streak,
    const HypothesisMotionBaseline &motion_baseline,
    const RelocalizationHypothesis *free_space_best,
    const Eigen::Isometry3d &odom_pose,
    const FreeSpaceGrid::Score& winner_free_space) const {
  RelocalizationDecision decision;
  decision.effective_temporal_window =
      std::max(1, config_.reloc_temporal_window_size);
  if (ranking.top1 && ranking.hasClearVisibilityLead(2.0 * config_.reloc_lock_min_margin) &&
      motion_baseline.translation <= config_.reloc_static_agg_max_translation &&
      motion_baseline.rotation <= config_.reloc_static_agg_max_rotation) {
    decision.effective_temporal_window = std::min(kFastConfirmationFrames, decision.effective_temporal_window);
  }
  decision.effective_min_winner_streak =
      std::min(std::max(1, config_.reloc_lock_min_winner_streak),
               decision.effective_temporal_window);
  decision.effective_min_converged_updates =
      std::min(std::max(1, config_.reloc_lock_min_converged_updates),
               decision.effective_temporal_window);
  decision.effective_min_margin = std::max(0.0, config_.reloc_lock_min_margin);
  decision.temporal_window_pending =
      window_count < decision.effective_temporal_window;

  decision.pass_log_likelihood =
      ranking.top1 && ranking.top1_log_likelihood >=
                          config_.reloc_lock_log_likelihood_threshold;
  decision.pass_margin =
      ranking.top1 && (ranking.margin >= decision.effective_min_margin ||
                       ranking.separated_by_free_space);
  decision.pass_winner_streak =
      ranking.top1 && winner_streak >= decision.effective_min_winner_streak;
  decision.pass_converged_updates =
      ranking.top1 && ranking.top1->converged_updates >=
                          decision.effective_min_converged_updates;
  decision.moving_visibility_required =
      motion_baseline.translation > config_.reloc_static_agg_max_translation ||
      motion_baseline.rotation > config_.reloc_static_agg_max_rotation;
  decision.pass_moving_visibility =
      ranking.top1 &&
      (!decision.moving_visibility_required ||
       !ranking.uses_visibility_evidence || ranking.top1_visibility >= 0.0);
  decision.top2_viable = ranking.top2 &&
                         ranking.top2_log_likelihood >=
                             config_.reloc_lock_log_likelihood_threshold &&
                         ranking.top2->converged_updates >=
                             decision.effective_min_converged_updates;

  decision.consistency_margin =
      ranking.top1_consistency - ranking.top2_consistency;
  const bool use_consistency_gate =
      config_.reloc_ambiguity_min_consistency_margin > 0.0 &&
      std::isfinite(decision.consistency_margin);
  const bool separation_too_small =
      use_consistency_gate
          ? decision.consistency_margin <
                config_.reloc_ambiguity_min_consistency_margin
          : ((ranking.margin < config_.reloc_ambiguity_min_margin) &&
             (ranking.ratio < config_.reloc_ambiguity_min_ratio));
  const bool competing_hypothesis =
      config_.reloc_ambiguity_ignore_basin_separation
          ? (ranking.top2 != nullptr)
          : ranking.basin_separated;
  decision.ambiguous = decision.top2_viable && competing_hypothesis && separation_too_small;

  const bool corroborated_free_space = ranking.separated_by_free_space &&
      ranking.top1_consistency >= config_.reloc_ambiguity_min_ratio * ranking.top2_consistency;
  if (decision.top2_viable && competing_hypothesis && !use_consistency_gate &&
      !decision.moving_visibility_required && !corroborated_free_space &&
      ranking.top2_visibility > 0.0) {
    const double fit_gap =
        registrationLogLikelihood(ranking.top1->last_inlier_ratio, ranking.top1->last_fitness, config_) -
        registrationLogLikelihood(ranking.top2->last_inlier_ratio, ranking.top2->last_fitness, config_);
    if (std::abs(fit_gap) < std::log(config_.reloc_ambiguity_min_ratio))
      decision.pass_margin = false;
  }

  const bool absolute_free_space_conflict = winner_free_space.hasAbsoluteConflict();
  decision.pass_free_space = !absolute_free_space_conflict &&
      (config_.reloc_free_space_mode == "kill" || !free_space_best ||
       !ranking.top1 || free_space_best == ranking.top1 ||
       samePhysicalPose(free_space_best, ranking.top1, odom_pose));
  decision.accepted = !decision.ambiguous && decision.pass_log_likelihood &&
                      decision.pass_margin && decision.pass_winner_streak &&
                      decision.pass_converged_updates &&
                      decision.pass_moving_visibility &&
                      decision.pass_free_space;

  if (decision.ambiguous) {
    decision.reject_reason = "ambiguous";
  } else if (!ranking.top1) {
    decision.reject_reason = "no_active_hypothesis";
  } else if (!decision.pass_log_likelihood) {
    decision.reject_reason = "log_likelihood";
  } else if (!decision.pass_moving_visibility) {
    decision.reject_reason = "moving_visibility_disagreement";
  } else if (!decision.pass_margin) {
    decision.reject_reason = "margin";
  } else if (!decision.pass_winner_streak) {
    decision.reject_reason = "winner_streak";
  } else if (!decision.pass_converged_updates) {
    decision.reject_reason = "converged_updates";
  } else if (!decision.pass_free_space) {
    decision.reject_reason = absolute_free_space_conflict
        ? "absolute_free_space_conflict" : "free_space_veto";
  } else if (!decision.accepted) {
    decision.reject_reason = "stability_guard";
  }
  return decision;
}

double RelocalizationDecisionPolicy::meanVisibilityEvidence(
    const RelocalizationHypothesis *hypothesis) {
  return hypothesis && hypothesis->visibility_updates > 0
             ? hypothesis->visibility_evidence_sum /
                   static_cast<double>(hypothesis->visibility_updates)
             : std::numeric_limits<double>::quiet_NaN();
}

double RelocalizationDecisionPolicy::meanVisibilityConsistency(
    const RelocalizationHypothesis *hypothesis) {
  return hypothesis && hypothesis->visibility_updates > 0
             ? hypothesis->visibility_consistency_sum /
                   static_cast<double>(hypothesis->visibility_updates)
             : std::numeric_limits<double>::quiet_NaN();
}

bool RelocalizationDecisionPolicy::samePhysicalPose(
    const RelocalizationHypothesis *lhs, const RelocalizationHypothesis *rhs,
    const Eigen::Isometry3d &odom_pose) const {
  if (!lhs || !rhs) {
    return false;
  }
  return samePhysicalPose(lhs->T_map_odom * odom_pose, rhs->T_map_odom * odom_pose);
}

bool RelocalizationDecisionPolicy::samePhysicalPose(
    const Eigen::Isometry3d &a, const Eigen::Isometry3d &b) const {
  return (a.translation() - b.translation()).norm() < config_.reloc_ambiguity_min_basin_separation &&
         Eigen::AngleAxisd(a.linear().transpose() * b.linear()).angle() < config_.reloc_track_max_rotation;
}

}
