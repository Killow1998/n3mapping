#pragma once

#include "n3mapping/core/n3mapping_core.h"
#include "n3mapping/pcl_compat.h"

namespace n3mapping::test {

inline core::LioFrame makeFrame(int64_t stamp_nsec,
                         const Eigen::Isometry3d& pose,
                         std::size_t num_points = 120)
{
    auto cloud = pcl::make_shared<core::LioFrame::PointCloud>();
    cloud->reserve(num_points);
    for (std::size_t i = 0; i < num_points; ++i) {
        pcl::PointXYZI point;
        point.x = static_cast<float>(i % 12) * 0.1f;
        point.y = static_cast<float>(i / 12) * 0.1f;
        point.z = static_cast<float>((i % 5) * 0.05f);
        point.intensity = 1.0f;
        cloud->push_back(point);
    }
    cloud->width = static_cast<std::uint32_t>(cloud->size());
    cloud->height = 1;
    cloud->is_dense = true;

    core::LioFrame frame;
    frame.stamp.nsec = stamp_nsec;
    frame.T_world_lidar = pose;
    frame.undistorted_cloud = cloud;
    frame.pose_valid = true;
    return frame;
}

inline Config makeCoreTestConfig()
{
    Config config;
    config.keyframe_distance_threshold = 0.5;
    config.keyframe_angle_threshold = 0.2;
    config.rhpd_submap_kf_radius = 1;
    config.rhpd_submap_voxel_size = 0.0;
    config.loop_min_path_length_m = 1.0;
    config.loop_kf_gap = 1;

    config.mapping_static_start_guard_enable = false;
    return config;
}

}
