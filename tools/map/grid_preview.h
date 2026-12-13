#pragma once

#include "grid_relocalization.h"
#include "n3mapping/keyframe.h"
#include "n3mapping/synthetic_relocalization_query.h"
#include <json/value.h>

namespace n3mapping {
Json::Value previewGrid(const GridOptions &options, const std::vector<GridSite> &sites,
                        const std::vector<Keyframe::Ptr> &frames, const synthetic::Cloud::Ptr &map,
                        const Eigen::Matrix3d &tilt, const synthetic::ObservedScanEnvelope &envelope,
                        int threads);
}
