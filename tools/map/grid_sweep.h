#pragma once

#include "n3mapping/keyframe.h"
#include <array>
#include <cmath>
#include <map>
#include <vector>

namespace n3mapping {

struct GridSweep {
  static constexpr int rays = 120;
  static constexpr double step = 2.0 * M_PI / rays;
  static constexpr float radius = 12.0f;
  using Profile = std::array<float, 12>;

  struct Hit {
    float range = radius;
    float height = 0;
    float support = 0;
  };
  std::array<Hit, rays> horizontal;
  Profile profile;
};

class GridSweepIndex {
public:
  GridSweepIndex(const Keyframe::PointCloudT &map, double voxel_size);
  GridSweep scan(const Eigen::Vector3d &origin) const;

private:
  using Bin = std::array<int, 3>;
  static Bin bin(float x, float y, float z);
  std::map<Bin, std::vector<Eigen::Vector3f>> blocks_;
  double depth_tolerance_;
};

}
