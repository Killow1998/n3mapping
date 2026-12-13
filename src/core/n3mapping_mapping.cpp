#include "n3mapping/core/n3mapping_core.h"
#include "n3mapping_session.h"
#include "../mapping/causal_submap.h"
#include "n3mapping/floor_attitude.h"
#include <algorithm>
#include <glog/logging.h>

namespace n3mapping {

void N3MappingCore::addKeyframeDescriptors(int64_t keyframe_id, const PointCloud::Ptr& cloud) {
  auto rhpd_cloud = cloud;
  if (config_.rhpd_submap_kf_radius > 0 && keyframe_id > 0) {
    rhpd_cloud = session_->keyframes.buildCausalSubmapInRootFrame(
        keyframe_id, config_.rhpd_submap_kf_radius, keyframe_id,
        KeyframeManager::PoseSource::Odometry);
  }
  rhpd_cloud = maybeVoxelizeRhpdCloud(rhpd_cloud, config_.rhpd_submap_voxel_size);
  if (rhpd_cloud == cloud) {
    session_->detector.addFeatures(keyframe_id, cloud);
  } else {
    session_->detector.addDescriptor(keyframe_id, cloud);
    session_->detector.addRHPD(keyframe_id, rhpd_cloud);
  }
}

core::MappingBlockReason
N3MappingCore::mappingInputBlockReason(const core::LioFrame &frame) {
  if (!frame.pose_valid || !frame.undistorted_cloud ||
      frame.undistorted_cloud->empty() || !isFiniteRigidPose(frame.T_world_lidar)) {
    return core::MappingBlockReason::InvalidInput;
  }

  const double timestamp = static_cast<double>(frame.stamp.nsec) * 1e-9;

  if (config_.odom_sanity_enable) {
    const bool was_valid = odometry_sanity_.verdict().consecutive == 0;
    const auto& verdict = odometry_sanity_.check(timestamp, frame.T_world_lidar);
    if (was_valid && verdict.consecutive > 0 && external_dense_trajectory_recording_enabled_) {
      dense_trajectory_samples_.erase(std::remove_if(
          dense_trajectory_samples_.begin(), dense_trajectory_samples_.end(),
          [&](const auto& sample) {
            return sample.timestamp >= verdict.first_violation_timestamp;
          }), dense_trajectory_samples_.end());
    }
    if (verdict.diverged) {
      return core::MappingBlockReason::OdometryDiverged;
    }
    if (verdict.consecutive > 0) {
      return core::MappingBlockReason::InvalidInput;
    }
  }
  return core::MappingBlockReason::None;
}

core::BackendOutput
N3MappingCore::processMappingFrame(const core::LioFrame &input) {
  const auto frame = sanitizedFrame(input);
  extension_anchor_frame_.reset();
  const auto blocked = mappingInputBlockReason(frame);
  if (blocked != core::MappingBlockReason::None) {
    auto output = makeOutput(false, frame.T_world_lidar, frame.undistorted_cloud);
    output.mapping_block_reason = blocked;
    return output;
  }
  const double timestamp = static_cast<double>(frame.stamp.nsec) * 1e-9;

  if (config_.mapping_static_start_guard_enable) {
    if (!static_start_guard_.update(timestamp, *frame.undistorted_cloud,
                                   frame.T_world_lidar)) {
      auto output = makeOutput(false, frame.T_world_lidar, frame.undistorted_cloud);
      output.mapping_block_reason = core::MappingBlockReason::StaticStartGuard;
      return output;
    }
  }

  auto &keyframes = session_->keyframes;
  if (!keyframes.shouldAddKeyframe(frame.T_world_lidar, frame.undistorted_cloud.get())) {
    Eigen::Isometry3d pose_map = frame.T_world_lidar;
    if (const auto latest = keyframes.getLatestKeyframe()) {

      pose_map = latest->pose_optimized * latest->pose_odom.inverse() *
                 frame.T_world_lidar;
    }
    if (!external_dense_trajectory_recording_enabled_) {
      appendDenseTrajectorySampleWithLatestAnchor(timestamp,
                                                  frame.T_world_lidar);
    }
    return makeOutput(true, pose_map, frame.undistorted_cloud);
  }

  const int64_t keyframe_id = keyframes.getNextKeyframeId();

  if (keyframe_id == 0) {
    session_->optimizer.addPriorFactor(keyframe_id, frame.T_world_lidar);
  } else if (!addOdometryConstraint(keyframe_id, frame.T_world_lidar)) {
    return makeOutput(false, frame.T_world_lidar, frame.undistorted_cloud);
  }

  bool floor_valid = false;
  if (config_.floor_attitude_enable) {
    FloorNormalOptions floor_options;
    floor_options.max_radius_m = config_.floor_attitude_max_radius_m;
    floor_options.min_points = config_.floor_attitude_min_points;
    const auto floor = estimateFloorNormal(*frame.undistorted_cloud,
                                           frame.T_world_lidar, floor_options);
    floor_valid = floor.valid;
    if (floor_valid)
      session_->optimizer.addFloorAttitudeFactor(keyframe_id,
                                                        floor.normal_body);
  }

  if (config_.loop_geometry_enable)
    session_->optimizer.appendPlaneObservations(
        keyframe_id, extractPlaneMoments(*frame.undistorted_cloud));
  if (!session_->optimizer.incrementalOptimize())
    return makeOutput(false, frame.T_world_lidar, frame.undistorted_cloud);
  keyframes.addKeyframe(timestamp, frame.T_world_lidar, frame.undistorted_cloud);
  addKeyframeDescriptors(keyframe_id, frame.undistorted_cloud);
  if (config_.floor_attitude_enable) {
    if (floor_valid) ++floor_attitude_accepted_;
    else ++floor_attitude_rejected_;
  }
  refreshOptimizedPoses();

  if (session_->submaps.enabled()) {
    const auto committed_keyframe = keyframes.getKeyframe(keyframe_id);
    if (!session_->submaps.appendKeyframe(committed_keyframe)) {
      LOG(ERROR) << "Shadow submap append failed for committed keyframe id="
                << keyframe_id << '\n';
    } else {

      refreshSubmapPoses("submap_append");
    }
  }

  auto output = makeOutput(true, session_->optimizer.getOptimizedPose(keyframe_id),
                           frame.undistorted_cloud);
  output.accepted_keyframe = true;
  output.keyframe_id = keyframe_id;
  if (!external_dense_trajectory_recording_enabled_) {
    if (auto kf = keyframes.getKeyframe(keyframe_id)) {
      appendDenseTrajectorySample(timestamp, frame.T_world_lidar, keyframe_id,
                                  kf->pose_odom);
    }
  }

  {
    std::lock_guard<std::mutex> lock(loop_queue_mutex_);
    loop_detection_queue_.push_back({keyframe_id});
  }
  return output;
}

}
