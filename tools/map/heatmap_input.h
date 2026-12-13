#pragma once

#include <string>
#include <vector>

#include "n3mapping/keyframe.h"

namespace n3mapping {

struct Config;
class LocalizationAtlas;

struct HeatmapInput {
  std::vector<Keyframe::Ptr> frames;
  Keyframe::PointCloudT::Ptr cloud;
  std::string sha256;
  std::string frame_name;

  bool load(const Config &config, LocalizationAtlas &atlas, std::string &error);
};

}
