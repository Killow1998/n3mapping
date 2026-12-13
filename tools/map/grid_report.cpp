#include "grid_report.h"
#include "grid_view.h"

#include <algorithm>
#include <array>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string_view>
#include <json/json.h>
#include <pcl/io/pcd_io.h>

namespace n3mapping {
bool loadSites(const std::filesystem::path &path, int headings, Json::Value &report,
               std::vector<GridSite> &sites, std::string &error) {
  std::ifstream input(path);
  Json::Value data;
  if (!input || !Json::parseFromStream(Json::CharReaderBuilder{}, input, &data, &error) ||
      data["map_sha256"] != report["map_sha256"] || !data["cells"].isArray()) {
    error = "Expected a site list for this map (map_sha256, cells)";
    return false;
  }
  for (const auto &c : data["cells"]) {
    if (!c["x"].isNumeric() || !c["y"].isNumeric() || !c["z"].isNumeric() ||
        (c.isMember("seed") && !c["seed"].isUInt())) {
      error = "Each site needs numeric x, y, z (floor height) and an optional unsigned seed";
      return false;
    }
    sites.push_back({c["x"].asDouble(), c["y"].asDouble(), c["z"].asDouble(),
                     c.get("seed", uint32_t(sites.size() * headings + 1)).asUInt()});
  }
  if (data.isMember("surface")) {
    const auto &surface = data["surface"];
    const auto &tiles = surface["tiles"];
    if (!surface["resolution_m"].isNumeric() || surface["resolution_m"].asDouble() <= 0 ||
        !tiles.isArray() || tiles.empty()) {
      error = "Surface needs a positive resolution_m and tiles";
      return false;
    }
    for (const auto &tile : tiles) {
      if (!tile.isArray() || tile.size() < 4 || tile.size() % 2 || !tile[0].isInt() ||
          !tile[1].isInt()) {
        error = "Expected [column,row,site,weight,...] for each surface tile";
        return false;
      }
      for (Json::ArrayIndex j = 2; j < tile.size(); j += 2) {
        if (!tile[j].isUInt() || tile[j].asUInt() >= sites.size() || !tile[j + 1].isNumeric() ||
            tile[j + 1].asDouble() <= 0) {
          error = "Invalid surface sample index or weight";
          return false;
        }
      }
    }
    report["surface"]["resolution_m"] = surface["resolution_m"];
    report["surface"]["tiles"] = std::move(data["surface"]["tiles"]);
  }
  if (data.isMember("regions")) {
    auto &names = data["regions"];
    if (!names.isArray() || names.size() != sites.size() ||
        !std::all_of(names.begin(), names.end(), [](const auto &n) {
          return n.isString() && n.asString().find('<') == std::string::npos;
        })) {
      error = "Expected one plain region name per site";
      return false;
    }
    report["regions"] = std::move(names);
  }
  report["custom_sites"] = true;
  return true;
}

std::string structureData(const Keyframe::PointCloudT &map) {
  std::vector<std::array<int, 3>> structure;
  structure.reserve(map.size());
  for (const auto &point : map) {
    structure.push_back(
        {int(std::lround(point.x * 8)), int(std::lround(point.y * 8)), int(std::lround(point.z * 4))});
  }
  std::sort(structure.begin(), structure.end());
  structure.erase(std::unique(structure.begin(), structure.end()), structure.end());
  std::ostringstream data;
  for (const auto &point : structure)
    data << point[0] << ',' << point[1] << ',' << point[2] << ',';
  return data.str();
}

bool writeGridReport(const std::filesystem::path &output_dir, const std::string &structure,
                     const Json::Value &report, bool fast, std::string &error) {
  const std::string name = fast ? "fast" : "grid";
  pcl::PointCloud<pcl::PointXYZRGB> colored;
  const auto addPoint = [&](const Json::Value &sample) {
    const bool wrong = sample["wrong"].asInt() > 0;
    const bool evaluated = fast || sample["evaluated"].asInt() > 0;
    const auto rate = sample[fast ? "rank_fraction" : "success_rate"].asDouble();
    pcl::PointXYZRGB point;
    point.getVector3fMap() =
        Eigen::Vector3f(sample["x"].asFloat(), sample["y"].asFloat(), sample["z"].asFloat());
    point.r = wrong ? 214 : (evaluated ? 246 - 219 * rate : 130);
    point.g = wrong ? 48 : (evaluated ? 157 + 12 * rate : 135);
    point.b = wrong ? 74 : (evaluated ? 45 + 89 * rate : 145);
    colored.push_back(point);
  };
  const auto &samples = report["cells"];
  for (const auto &sample : samples)
    addPoint(sample);
  for (const auto &sample : samples)
    for (const auto &child : sample["children"])
      addPoint(child);
  std::ofstream html(output_dir / (name + ".html"));
  const std::string_view view(kGridView);
  constexpr std::string_view script = "<script>";
  const auto split = view.find(script) + script.size();
  html << view.substr(0, split) << "const structure = [";
  html << structure;
  Json::StreamWriterBuilder writer;
  writer["indentation"] = "";
  const auto data = Json::writeString(writer, report);
  html << "]; const study = " << data << ";\n" << view.substr(split);
  html.close();
  std::ofstream json(output_dir / (name + ".json"));
  json << data << '\n';
  json.close();
  if (!html || !json ||
      pcl::io::savePCDFileBinary((output_dir / (name + ".pcd")).string(), colored) != 0) {
    error = "Cannot save grid heatmap";
    return false;
  }
  std::clog << "Saved " << output_dir / (name + ".html") << std::endl;
  return true;
}
}
