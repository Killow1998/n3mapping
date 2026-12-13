#pragma once

#include "../localization/visibility_angular_bins.h"
#include "n3mapping/keyframe.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <unordered_map>

namespace n3mapping {

class SphericalDepthBins {
public:
  explicit SphericalDepthBins(double resolution)
      : azimuth_count_(static_cast<int>(std::ceil(360.0 / resolution))),
        elevation_count_(static_cast<int>(std::ceil(180.0 / resolution))),
        azimuth_(180.0, resolution, azimuth_count_, true),
        elevation_(90.0, resolution, elevation_count_, false) {}

  using Depths = std::unordered_map<uint64_t, double>;

  Depths project(const Keyframe::PointCloudT& cloud, double min_range, double max_range) const {
    Depths depths;
    depths.reserve(cloud.size());
    for (const auto& point : cloud) {
      const auto position = point.getVector3fMap().cast<double>();
      const double range = position.norm();
      if (!(range >= min_range && range <= max_range)) continue;
      const auto [azimuth, elevation] = bins(position);
      const auto [it, inserted] = depths.try_emplace(index(azimuth, elevation), range);
      if (!inserted) it->second = std::min(it->second, range);
    }
    return depths;
  }

  enum class Evidence { Unknown, Pass, Hit };

  Evidence evidence(const Depths& depths, const Eigen::Vector3d& point,
                    double range, double margin) const {
    const auto [azimuth, elevation] = bins(point);
    const auto center = depths.find(index(azimuth, elevation));
    if (center == depths.end() || center->second < range - margin) return Evidence::Unknown;
    if (center->second <= range + margin) return Evidence::Hit;
    return hasNearbyReturn(depths, azimuth, elevation, 0.0, range + margin)
        ? Evidence::Unknown : Evidence::Pass;
  }

  bool seesSurface(const Depths& depths, const Eigen::Vector3d& point,
                   double range, double margin) const {
    const auto [azimuth, elevation] = bins(point);
    return hasNearbyReturn(depths, azimuth, elevation, range - margin, range + margin);
  }

private:
  bool hasNearbyReturn(const Depths& depths, int azimuth, int elevation,
                       double min_depth, double max_depth) const {
    const int previous = azimuth == 0 ? azimuth_count_ - 1 : azimuth - 1;
    const int next = azimuth == azimuth_count_ - 1 ? 0 : azimuth + 1;
    for (int row = std::max(0, elevation - 1);
         row <= std::min(elevation_count_ - 1, elevation + 1); ++row) {
      for (const int column : {previous, azimuth, next}) {
        const auto neighbor = depths.find(index(column, row));
        if (neighbor != depths.end() && neighbor->second >= min_depth &&
            neighbor->second <= max_depth) return true;
      }
    }
    return false;
  }

  std::pair<int, int> bins(const Eigen::Vector3d& point) const {
    return {azimuth_(point.y(), point.x()), elevation_.elevation(point.z(), point.x(), point.y())};
  }

  uint64_t index(int azimuth, int elevation) const {
    return static_cast<uint64_t>(elevation) * azimuth_count_ + azimuth;
  }

  int azimuth_count_;
  int elevation_count_;
  visibility_detail::AngularBinLookup azimuth_;
  visibility_detail::AngularBinLookup elevation_;
};

}
