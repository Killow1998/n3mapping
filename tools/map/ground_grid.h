#pragma once

#include "n3mapping/keyframe.h"

namespace n3mapping {

struct GroundCell {
  int column;
  int row;
  double height;
};

std::vector<GroundCell> observedGroundGrid(const Keyframe::PointCloudT &cloud,
                                           const std::vector<Keyframe::Ptr> &frames, double resolution,
                                           double sensor_height);

}
