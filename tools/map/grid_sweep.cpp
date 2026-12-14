#include "grid_sweep.h"
#include "../../src/localization/visibility_angular_bins.h"
#include <algorithm>
#include <cmath>

namespace n3mapping {
namespace {
constexpr float kLayerHeight = 0.5f;
constexpr int kLayers = 5;
constexpr float kRadius = GridSweep::radius;
constexpr float kBlockWidth = kRadius / 3;
constexpr int kRays = GridSweep::rays;
constexpr double kDegrees = 360.0 / kRays;
const visibility_detail::AngularBinLookup azimuth(0, kDegrees, kRays, true);
const visibility_detail::AngularBinLookup elevation(90 + kDegrees / 2, kDegrees, kRays / 2 + 1,
                                                    false);
}

GridSweepIndex::Bin GridSweepIndex::bin(float x, float y, float z) {
  return {int(std::floor(x / kBlockWidth)), int(std::floor(y / kBlockWidth)),
          int(std::floor(z / kLayerHeight))};
}

GridSweepIndex::GridSweepIndex(const Keyframe::PointCloudT &map, double voxel_size)
    : depth_tolerance_(2 * voxel_size) {
  for (const auto &p : map)
    blocks_[bin(p.x, p.y, p.z)].push_back(p.getVector3fMap());
}

GridSweep GridSweepIndex::scan(const Eigen::Vector3d &origin) const {
  GridSweep scan;
  const Eigen::Vector3f p = origin.cast<float>();
  const auto first = bin(p.x() - kRadius, p.y() - kRadius, p.z() - kLayerHeight / 2);
  const auto last = bin(p.x() + kRadius, p.y() + kRadius, p.z() + (kLayers - .5f) * kLayerHeight);
  struct Column {
    std::array<float, kLayers> ranges;
    std::array<int, kLayers> elevations{};
    std::array<float, 1 + kRays / 2> nearest_by_elevation;
    Column() {
      ranges.fill(kRadius);
      nearest_by_elevation.fill(kRadius);
    }
  };
  std::array<Column, kRays> columns;
  for (int x = first[0]; x <= last[0]; ++x)
    for (int y = first[1]; y <= last[1]; ++y)
      for (int z = first[2]; z <= last[2]; ++z) {
        const auto block = blocks_.find({x, y, z});
        if (block == blocks_.end())
          continue;
        for (const auto &point : block->second) {
          const Eigen::Vector3f delta = point - p;
          if (delta.squaredNorm() > kRadius * kRadius)
            continue;
          const int layer = std::floor(delta.z() / kLayerHeight + .5f);
          if (layer < 0 || layer >= kLayers)
            continue;
          const int i = azimuth(delta.y(), delta.x());
          auto &column = columns[i];
          const float r = delta.head<2>().norm();
          const int row = elevation(delta.z(), r);
          auto &nearest = column.nearest_by_elevation[row];
          nearest = std::min(nearest, r);
          if (r >= column.ranges[layer])
            continue;
          column.ranges[layer] = r;
          column.elevations[layer] = row;
          if (layer == 0)
            scan.horizontal[i] = {r, delta.z(), 0};
        }
      }

  std::array<float, kRays> ranges{};
  for (int i = 0; i < kRays; ++i) {
    const auto &column = columns[i];
    auto &hit = scan.horizontal[i];
    int aligned = 0;
    for (int layer = 0; layer < kLayers; ++layer) {
      const float r = column.ranges[layer];
      if (r == kRadius) {
        ranges[i] += kRadius;
        continue;
      }
      const float visible = column.nearest_by_elevation[column.elevations[layer]];
      ranges[i] += visible;
      if (std::abs(r - hit.range) < depth_tolerance_ &&
          std::abs(visible - hit.range) < depth_tolerance_)
        ++aligned;
    }
    hit.support = static_cast<float>(aligned) / kLayers;
    ranges[i] /= kLayers;
  }
  std::sort(ranges.begin(), ranges.end());
  for (std::size_t i = 0; i < scan.profile.size(); ++i)
    scan.profile[i] = std::log1p(ranges[(2 * i + 1) * kRays / (2 * scan.profile.size())]);
  return scan;
}

}
