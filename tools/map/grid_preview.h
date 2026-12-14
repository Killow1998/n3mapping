#pragma once

#include "grid_relocalization.h"
#include "n3mapping/keyframe.h"
#include <json/value.h>

namespace n3mapping {
struct Config;
namespace synthetic {
struct ObservedScanEnvelope;
}

Json::Value previewGrid(const GridOptions &options, const std::vector<GridSite> &sites,
                        const std::vector<Keyframe::Ptr> &frames, const Keyframe::PointCloudT &map,
                        const Eigen::Matrix3d &tilt,
                        const synthetic::ObservedScanEnvelope &envelope, const Config &config,
                        int threads);
}
