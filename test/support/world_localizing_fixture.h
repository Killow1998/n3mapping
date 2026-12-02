#pragma once

#include "n3mapping/world_localizing.h"
#include "n3mapping/keyframe_manager.h"
#include "n3mapping/loop_detector.h"
#include "n3mapping/point_cloud_matcher.h"
#include "n3mapping/pcl_compat.h"
#include <gtest/gtest.h>
#include <pcl/common/transforms.h>
#include <random>

namespace n3mapping::test {

class WorldLocalizingTest : public ::testing::Test {
protected:
  void SetUp() override {
    config_.keyframe_distance_threshold = 1.0;
    config_.keyframe_angle_threshold = 0.5;
    config_.gicp_downsampling_resolution = 0.5;
    config_.gicp_max_correspondence_distance = 2.0;
    config_.gicp_max_iterations = 30;
    config_.gicp_fitness_threshold = 0.5;
    config_.heading_dist_threshold = 0.3;
    config_.heading_num_candidates = 3;
    config_.reloc_num_candidates = 5;
    config_.reloc_heading_dist_threshold = 0.4;
    config_.reloc_search_radius = 15.0;
    config_.reloc_max_track_failures = 5;
    config_.reloc_temporal_window_size = 3;
    config_.reloc_lock_log_likelihood_threshold = -100.0;
    config_.reloc_min_confidence = 0.05;
    config_.reloc_min_inlier_ratio = 0.0;
    config_.reloc_ambiguity_min_basin_separation = 100.0;
    config_.reloc_static_agg_enable = false;
    config_.rhpd_enabled = true;
    config_.rhpd_dist_threshold = 100.0;
    config_.rhpd_num_candidates = 5;
    config_.rhpd_yaw_hypotheses = 4;
    config_.num_threads = 2;

    keyframe_manager_ = std::make_unique<KeyframeManager>(config_);
    loop_detector_ = std::make_unique<LoopDetector>(config_);
    matcher_ = std::make_unique<PointCloudMatcher>(config_);
  }

  pcl::PointCloud<pcl::PointXYZI>::Ptr
  generateCorridorCloud(const Eigen::Isometry3d &pose,
                        double corridor_width = 3.0) {
    auto world_cloud = pcl::make_shared<pcl::PointCloud<pcl::PointXYZI>>();
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> noise(-0.05f, 0.05f);
    const float center_x = static_cast<float>(pose.translation().x());

    for (float x = center_x - 5.0f; x <= center_x + 5.0f; x += 0.2f) {
      for (float z = 0.0f; z <= 2.5f; z += 0.3f) {
        pcl::PointXYZI pt_left;
        pt_left.x = x + noise(rng);
        pt_left.y = -corridor_width / 2.0f + noise(rng);
        pt_left.z = z + noise(rng);
        pt_left.intensity = 50.0f;
        world_cloud->push_back(pt_left);
        pcl::PointXYZI pt_right;
        pt_right.x = x + noise(rng);
        pt_right.y = corridor_width / 2.0f + noise(rng);
        pt_right.z = z + noise(rng);
        pt_right.intensity = 50.0f;
        world_cloud->push_back(pt_right);
      }
    }
    for (float x = center_x - 5.0f; x <= center_x + 5.0f; x += 0.3f) {
      for (float y = -corridor_width / 2.0f; y <= corridor_width / 2.0f;
           y += 0.3f) {
        pcl::PointXYZI pt;
        pt.x = x + noise(rng);
        pt.y = y + noise(rng);
        pt.z = noise(rng);
        pt.intensity = 30.0f;
        world_cloud->push_back(pt);
      }
    }

    constexpr float kLandmarkX = 8.35f;
    if (std::abs(kLandmarkX - center_x) <= 5.0f) {
      for (float y = -0.9f; y <= -0.1f; y += 0.12f) {
        for (float z = 0.2f; z <= 2.3f; z += 0.12f) {
          pcl::PointXYZI point;
          point.x = kLandmarkX + noise(rng) * 0.2f;
          point.y = y + noise(rng) * 0.2f;
          point.z = z + noise(rng) * 0.2f;
          point.intensity = 90.0f;
          world_cloud->push_back(point);
        }
      }
    }

    auto body_cloud = pcl::make_shared<pcl::PointCloud<pcl::PointXYZI>>();
    pcl::transformPointCloud(*world_cloud, *body_cloud,
                             pose.inverse().matrix().cast<float>());

    body_cloud->width = body_cloud->size();
    body_cloud->height = 1;
    body_cloud->is_dense = true;
    return body_cloud;
  }

  void buildTestMap(int num_keyframes = 10, double spacing = 2.0,
                    double origin_x = 0.0) {
    Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
    pose.translation().x() = origin_x;
    for (int i = 0; i < num_keyframes; ++i) {
      auto cloud = generateCorridorCloud(pose);
      int64_t kf_id = keyframe_manager_->addKeyframe(i * 0.1, pose, cloud);
      loop_detector_->addDescriptor(kf_id, cloud);
      auto rhpd = loop_detector_->addRHPD(kf_id, cloud);
      auto kf = keyframe_manager_->getKeyframe(kf_id);
      ASSERT_NE(kf, nullptr);
      pose.translation().x() += spacing;
    }
  }

  Config config_;
  std::unique_ptr<KeyframeManager> keyframe_manager_;
  std::unique_ptr<LoopDetector> loop_detector_;
  std::unique_ptr<PointCloudMatcher> matcher_;
};

}
