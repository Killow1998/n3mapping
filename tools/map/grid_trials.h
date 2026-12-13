#pragma once

#include "grid_relocalization.h"
#include "n3mapping/keyframe.h"
#include <json/value.h>

namespace n3mapping {
class N3MappingCore;
constexpr double kPositionLimit = 0.25;
constexpr double kRotationLimitDeg = 5.0;
constexpr double kDropout = 0.20;
constexpr double kNoiseSigma = 0.02;

struct GridTrials {
  const GridOptions &options;
  const std::vector<std::unique_ptr<N3MappingCore>> &workers;
  Keyframe::PointCloudT::Ptr map;
  Keyframe::PointCloudT::Ptr scan;
  Eigen::Matrix3d tilt;
  std::vector<Json::Value> run(const std::vector<GridSite> &sites, int headings) const;
};
}
