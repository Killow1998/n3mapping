#pragma once

#include "n3mapping/keyframe.h"
#include "n3mapping/config.h"

#include <algorithm>
#include <array>
#include <cmath>

namespace n3mapping {

struct ViewCoverage {
    int previous = 0;
    int current = 0;
    int common = 0;

    bool supported() const { return std::min(previous, current) >= 32; }
    double gain() const { return double(current - common) / current; }
    double overlap() const { return double(common) / std::max(previous, current); }
};

inline ViewCoverage compareViews(const Keyframe::PointCloudT& previous,
                                 const Keyframe::PointCloudT& current,
                                 const Eigen::Isometry3d& current_to_previous) {
    struct Beam {
        float nearest = 0;
        int hits = 0;
    };
    constexpr int columns = 60, rows = 30;
    const auto project = [](const Keyframe::PointCloudT& cloud, const Eigen::Isometry3f& transform) {
        std::array<Beam, columns * rows> beams{};
        for (const auto& point : cloud) {
            const Eigen::Vector3f p = transform * point.getVector3fMap();
            const float range = p.norm();
            if (!(range > 0.2f && range <= 30.f)) continue;
            const int x = int((std::atan2(p.y(), p.x()) + M_PI) * columns / (2 * M_PI));
            const int y = int((std::atan2(p.z(), p.head<2>().norm()) + M_PI_2) * rows / M_PI);
            auto& beam = beams[std::min(y, rows - 1) * columns + x % columns];
            if (beam.hits++ == 0 || range < beam.nearest) beam.nearest = range;
        }
        return beams;
    };
    const auto reference = project(previous, Eigen::Isometry3f::Identity());
    const auto observed = project(current, current_to_previous.cast<float>());
    ViewCoverage coverage;
    for (std::size_t i = 0; i < reference.size(); ++i) {
        const auto& a = reference[i];
        const auto& b = observed[i];
        coverage.previous += a.hits >= 2;
        coverage.current += b.hits >= 2;
        if (a.hits >= 2 && b.hits >= 2 &&
            std::abs(a.nearest - b.nearest) <= 0.15f + 0.05f * std::min(a.nearest, b.nearest))
            ++coverage.common;
    }
    return coverage;
}

inline bool needsKeyframe(const Config& config, const Keyframe& anchor,
                          const Eigen::Isometry3d& pose, const Keyframe::PointCloudT* cloud) {
    const Eigen::Isometry3d delta = anchor.pose_odom.inverse() * pose;
    const double travel = delta.translation().norm() / config.keyframe_distance_threshold;
    const double turn = Eigen::AngleAxisd(delta.rotation()).angle() / config.keyframe_angle_threshold;
    const double motion = std::max(travel, turn);
    if (motion >= 1.0) return true;
    if (motion < 0.7 || !cloud || !anchor.cloud) return false;
    const auto views = compareViews(*anchor.cloud, *cloud, delta);
    return views.supported() && views.gain() >= 0.45;
}

}
