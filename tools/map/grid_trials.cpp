#include "grid_trials.h"
#include "n3mapping/core/n3mapping_core.h"
#include "n3mapping/synthetic_relocalization_query.h"

#include <omp.h>
#include <pcl/kdtree/kdtree_flann.h>
#include <random>
#include <iostream>

namespace n3mapping {
namespace {
Json::Value evaluateHeading(N3MappingCore &core, const synthetic::Cloud &visible,
                            const Eigen::Isometry3d &truth, const Eigen::Matrix3d &tilt,
                            const GridOptions &options, uint32_t seed, std::size_t trial_id) {
  Json::Value trial;
  trial["seed"] = seed;
  trial["visible_points"] = Json::UInt64(visible.size());
  trial["outcome"] = "insufficient";
  if (visible.size() < synthetic::queryGenerationThresholds(true).minimum_query_points) return trial;

  std::mt19937 generator(seed);
  std::uniform_real_distribution<double> uniform;
  std::normal_distribution<float> noise(0.0, kNoiseSigma);
  core::LioFrame frame;
  frame.source_frame_id = "grid_" + std::to_string(trial_id) + "_" + std::to_string(seed);
  frame.pose_valid = true;
  frame.T_world_lidar.linear() = tilt;
  double wall_ms = 0.0;
  double cpu_ms = 0.0;
  double descriptor_ms = 0.0;
  double alignment_ms = 0.0;
  double visibility_ms = 0.0;
  int registrations = 0;
  trial["outcome"] = "unlocked";
  for (int index = 0; index < options.max_frames; ++index) {
    frame.stamp.nsec = (index + 1LL) * 100000000;
    frame.undistorted_cloud = pcl::make_shared<synthetic::Cloud>();
    frame.undistorted_cloud->reserve(visible.size());
    for (auto point : visible) {
      if (uniform(generator) < kDropout) continue;
      point.x += noise(generator);
      point.y += noise(generator);
      point.z += noise(generator);
      frame.undistorted_cloud->push_back(point);
    }
    const auto result = core.processLocalizationFrame(frame);
    const auto &cost = result.relocalization_performance;
    wall_ms += cost.total_ms;
    cpu_ms += cost.process_cpu_ms;
    descriptor_ms += cost.descriptor.total.wall_ms;
    alignment_ms += cost.align_ms;
    visibility_ms += cost.visibility_ms;
    registrations += cost.alignments;
    trial["frames"] = index + 1;
    trial["decision"] = result.relocalization_decision;
    if (!hasAuthoritativeRelocalizationInitializationPose(result.relocalization_state,
                                                          result.pose_source))
      continue;
    const Eigen::Isometry3d delta = truth.inverse() * result.T_world_lidar;
    const double distance = delta.translation().norm();
    const double angle = Eigen::AngleAxisd(delta.rotation()).angle() * 180.0 / M_PI;
    trial["position_error_m"] = distance;
    trial["rotation_error_deg"] = angle;
    trial["seed_keyframe_id"] = Json::Int64(result.relocalization_seed_keyframe_id);
    trial["support_keyframe_id"] = Json::Int64(result.relocalization_support_keyframe_id);
    for (int axis = 0; axis < 3; ++axis)
      trial["estimated_xyz"].append(result.T_world_lidar.translation()[axis]);
    trial["estimated_yaw_deg"] = canonicalRollPitchYaw(result.T_world_lidar).z() * 180.0 / M_PI;
    if (cost.directional_checked && std::isfinite(cost.directional_min_support))
      trial["minimum_directional_support"] = cost.directional_min_support;
    trial["outcome"] = distance <= kPositionLimit && angle <= kRotationLimitDeg ? "correct" : "wrong";
    break;
  }
  trial["search_ms"] = wall_ms;
  if (!options.parallel_cells) trial["cpu_ms"] = cpu_ms;
  trial["descriptor_ms"] = descriptor_ms;
  trial["alignment_call_ms"] = alignment_ms;
  trial["visibility_call_ms"] = visibility_ms;
  trial["registrations"] = registrations;
  return trial;
}

}

std::vector<Json::Value> GridTrials::run(const std::vector<GridSite> &sites, int headings) const {
  synthetic::QuerySynthesisOptions synthesis;
  pcl::KdTreeFLANN<pcl::PointXYZI> tree(false);
  tree.setInputCloud(map);
  std::vector<Json::Value> results(sites.size());
  int completed = 0;
  const auto evaluate = [&](std::size_t i, N3MappingCore &core) {
    const auto &site = sites[i];
    const double x = site.x, y = site.y, z = site.z + options.sensor_height;
    std::vector<int> indices;
    std::vector<float> distances;
    pcl::PointXYZI center;
    center.x = x;
    center.y = y;
    center.z = z;
    tree.radiusSearch(center, synthesis.range_max, indices, distances);
    auto local = pcl::make_shared<synthetic::Cloud>(*map, indices);
    auto &sample = results[i];
    sample["x"] = x;
    sample["y"] = y;
    sample["z"] = site.z;
    int correct = 0, wrong = 0, evaluated = 0;
    for (int heading = 0; heading < headings; ++heading) {
      const uint32_t trial_seed = site.seed + heading;
      const double yaw = heading * 2.0 * M_PI / headings;
      Eigen::Isometry3d truth = Eigen::Isometry3d::Identity();
      truth.translation() = Eigen::Vector3d(x, y, z);
      truth.linear() = Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitZ()) * tilt;
      const auto visible =
          synthetic::synthesizeBodyCloudFromMapCloud(local, truth, synthesis, trial_seed, scan);
      const double mask_start = maskStart(trial_seed, options.mask_deg);
      if (options.mask_deg > 0.0) {
        visible->erase(
            std::remove_if(visible->begin(), visible->end(),
                           [&](const auto &point) {
                             const double azimuth = std::atan2(point.y, point.x) * 180.0 / M_PI;
                             return synthetic::wrap360(azimuth - mask_start) < options.mask_deg;
                           }),
            visible->end());
      }
      auto trial =
          evaluateHeading(core, *visible, truth, tilt, options, trial_seed, i * headings + heading);
      if (options.mask_deg > 0.0) trial["mask_start_deg"] = mask_start;
      trial["yaw_deg"] = yaw * 180.0 / M_PI;
      correct += trial["outcome"] == "correct";
      wrong += trial["outcome"] == "wrong";
      evaluated += trial["outcome"] != "insufficient";
      sample["trials"].append(std::move(trial));
    }
    sample["evaluated"] = evaluated;
    sample["correct"] = correct;
    sample["wrong"] = wrong;
    sample["unlocked"] = evaluated - correct - wrong;
    const double rate = evaluated ? static_cast<double>(correct) / evaluated : 0.0;
    sample["success_rate"] = evaluated ? Json::Value(rate) : Json::Value();
    int progress;
#pragma omp atomic capture
    progress = ++completed;
    if (progress % 10 == 0 || progress == int(sites.size()))
      std::clog << "Ground cells " << progress << "/" << sites.size() << '\n';
  };
  if (workers.size() == 1) {
    for (std::size_t i = 0; i < sites.size(); ++i)
      evaluate(i, *workers.front());
  } else {
#pragma omp parallel for num_threads(workers.size()) schedule(dynamic)
    for (std::size_t i = 0; i < sites.size(); ++i)
      evaluate(i, *workers[omp_get_thread_num()]);
  }
  return results;
}
}
