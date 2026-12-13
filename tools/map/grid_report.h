#pragma once

#include "grid_relocalization.h"
#include "n3mapping/keyframe.h"
#include <json/value.h>

namespace n3mapping {

bool loadSites(const std::filesystem::path &path, int headings, Json::Value &report,
               std::vector<GridSite> &sites, std::string &error);

std::string structureData(const Keyframe::PointCloudT &map);

bool writeGridReport(const std::filesystem::path &output_dir, const std::string &structure,
                     const Json::Value &report, bool fast, std::string &error);
}
