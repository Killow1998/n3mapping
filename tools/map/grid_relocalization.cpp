#include "grid_relocalization.h"
#include "grid_preview.h"
#include "grid_report.h"
#include "grid_trials.h"
#include "ground_grid.h"
#include "n3mapping/core/n3mapping_core.h"
#include "n3mapping/localization_atlas.h"
#include "heatmap_input.h"
#include "n3mapping/synthetic_relocalization_query.h"

#include <algorithm>
#include <chrono>
#include <iostream>
#include <map>
#include <json/json.h>
#include <pcl/common/transforms.h>

namespace n3mapping {
namespace {
using GroundIndex = std::map<std::pair<int, int>, std::vector<std::size_t>>;

GroundIndex refinementAreas(const std::vector<GroundCell> &cells, const Json::Value &samples) {
  GroundIndex index, selected;
  for (std::size_t i = 0; i < cells.size(); ++i)
    index[{cells[i].column, cells[i].row}].push_back(i);
  for (std::size_t i = 0; i < cells.size(); ++i) {
    const auto &c = cells[i];
    const auto &sample = samples[Json::ArrayIndex(i)];
    bool refine = sample["wrong"].asInt() > 0;
    const auto neighbor = [&](int dx, int dy) {
      const auto found = index.find({c.column + dx, c.row + dy});
      if (found == index.end()) return false;
      for (auto j : found->second) {
        const auto dz = std::abs(c.height - cells[j].height);
        if (dz > 0.25) continue;
        const auto &other = samples[Json::ArrayIndex(j)];
        if (dz > 0.12 ||
            (sample["evaluated"].asInt() && other["evaluated"].asInt() &&
             std::abs(sample["success_rate"].asDouble() - other["success_rate"].asDouble()) >= 0.5))
          refine = true;
        return true;
      }
      return false;
    };
    const bool left = neighbor(-1, 0), right = neighbor(1, 0);
    const bool front = neighbor(0, 1), back = neighbor(0, -1);
    const bool narrow = (left && right && !front && !back) || (front && back && !left && !right);
    if (refine || narrow) selected[{c.column, c.row}].push_back(i);
  }
  return selected;
}
}

bool saveGridRelocalization(const GridOptions &options, const std::string &map_path,
                            const std::string &atlas_path, int threads,
                            const std::filesystem::path &output_dir, std::string &error) {
  const auto started = std::chrono::steady_clock::now();
  const auto elapsed = [&] {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
  };
  auto config = makeProductLocalizationConfig(map_path, atlas_path);
  config.reloc_atlas_enable = !atlas_path.empty();
  config.num_threads = options.parallel_cells ? 1 : threads;
  if (options.lock_margin) config.reloc_lock_min_margin = *options.lock_margin;
  if (!config.validate(&error)) return false;
  std::vector<std::unique_ptr<N3MappingCore>> workers;
  const auto loadWorker = [&] {
    workers.push_back(
        std::make_unique<N3MappingCore>(config, N3MappingCore::WorldCloudOutput::Disabled));
    if (workers.back()->loadMap(map_path)) return true;
    error = "Could not load the localization map";
    return false;
  };
  HeatmapInput input;
  auto &frames = input.frames;
  auto &map = input.cloud;
  if (options.tier == GridTier::Precise) {
    if (!loadWorker()) return false;
    frames = workers.front()->getAllKeyframes();
    map = workers.front()->buildGlobalMap();
    input.sha256 = LocalizationAtlas::fileSha256(map_path, &error);
    if (input.sha256.empty()) return false;
  } else {
    PointCloudMatcher matcher(config);
    LocalizationAtlas atlas(config, matcher);
    if (!input.load(config, atlas, error)) return false;
  }
  Json::Value report;
  report["map_sha256"] = input.sha256;
  std::vector<GroundCell> cells;
  std::vector<GridSite> sites;
  if (options.sites.empty()) {
    cells = observedGroundGrid(*map, frames, options.cell_size, options.sensor_height);
    for (const auto &c : cells)
      sites.push_back({(c.column + 0.5) * options.cell_size, (c.row + 0.5) * options.cell_size,
                       c.height, uint32_t(sites.size() * options.headings + 1)});
  } else if (!loadSites(options.sites, options.headings, report, sites, error)) {
    return false;
  }
  if (sites.empty()) {
    error = "No supported floor cells. Check the sensor height and map coverage.";
    return false;
  }
  std::filesystem::create_directories(output_dir);
  report["cell_size_m"] = options.cell_size;
  report["sensor_height_m"] = options.sensor_height;
  report["headings"] = options.headings;
  report["mask_deg"] = options.mask_deg;
  report["atlas"] = config.reloc_atlas_enable;
  report["threads"] = threads;
  std::vector<double> rolls, pitches;
  for (const auto &keyframe : frames) {
    const auto angles = canonicalRollPitchYaw(keyframe->pose_optimized);
    rolls.push_back(angles.x());
    pitches.push_back(angles.y());
    const auto position = keyframe->getPosition();
    Json::Value anchor(Json::arrayValue);
    for (int axis = 0; axis < 3; ++axis)
      anchor.append(position[axis]);
    report["keyframes"].append(anchor);
  }
  std::sort(rolls.begin(), rolls.end());
  std::sort(pitches.begin(), pitches.end());
  const double roll = rolls[rolls.size() / 2];
  const double pitch = pitches[pitches.size() / 2];
  const Eigen::Matrix3d tilt = (Eigen::AngleAxisd(pitch, Eigen::Vector3d::UnitY()) *
                                Eigen::AngleAxisd(roll, Eigen::Vector3d::UnitX()))
                                   .toRotationMatrix();
  report["pitch_rad"] = pitch;
  report["roll_rad"] = roll;
  const auto recordEnvelope = [&](const synthetic::Cloud::Ptr &scan) {
    const auto envelope = synthetic::estimateObservedScanEnvelope(scan, {});
    report["vertical_min_deg"] = envelope.vertical_min_deg;
    report["vertical_max_deg"] = envelope.vertical_max_deg;
    return envelope;
  };
  const auto structure = structureData(*map);
  if (options.tier != GridTier::Precise) {
    report["schema"] = "n3mapping_ground_preview_v1";
    const auto envelope = recordEnvelope(frames[frames.size() / 2]->cloud);
    report["cells"] = previewGrid(options, sites, frames, *map, tilt, envelope, config, threads);
    if (!writeGridReport(output_dir, structure, report, true, error)) return false;
    std::clog << "Fast preview ready after " << elapsed() << " s (" << sites.size() << " sites)\n";
    if (options.tier == GridTier::Fast) return true;
    report.removeMember("cells");
    frames.clear();
  }
  report["schema"] = "n3mapping_ground_relocalization_v1";
  report["max_frames"] = options.max_frames;
  report["lock_margin"] = config.reloc_lock_min_margin;
  report["position_limit_m"] = kPositionLimit;
  report["rotation_limit_deg"] = kRotationLimitDeg;
  report["dropout"] = kDropout;
  report["noise_sigma_m"] = kNoiseSigma;
  const int workers_needed = options.parallel_cells ? std::min(threads, int(sites.size())) : 1;
  while (int(workers.size()) < workers_needed)
    if (!loadWorker()) return false;
  report["workers"] = workers_needed;
  auto &core = *workers.front();
  if (frames.empty()) frames = core.getAllKeyframes();
  const auto &reference = frames[frames.size() / 2];
  auto scan = pcl::make_shared<synthetic::Cloud>();
  if (const auto cloud = core.keyframeCloudInMap(reference->id))
    pcl::transformPointCloud(*cloud, *scan,
                             reference->pose_optimized.inverse().matrix().cast<float>().eval());
  recordEnvelope(scan);
  GridTrials trials{options, workers, map, scan, tilt};
  auto &samples = report["cells"];
  for (auto &sample : trials.run(sites, options.headings))
    samples.append(std::move(sample));
  if (options.adaptive) {
    const double spacing = options.cell_size / 2;
    const auto selected = refinementAreas(cells, samples);
    report["refined_cell_size_m"] = spacing;
    report["refined_headings"] = 2 * options.headings;
    std::clog << "Refining " << selected.size() << " ground columns at " << spacing << " m\n";
    std::vector<std::size_t> parents;
    std::vector<GridSite> children;
    for (const auto &child : observedGroundGrid(*map, frames, spacing, options.sensor_height)) {
      const auto candidates =
          selected.find({int(std::floor(child.column / 2.0)), int(std::floor(child.row / 2.0))});
      if (candidates == selected.end()) continue;
      for (auto i : candidates->second) {
        if (std::abs(cells[i].height - child.height) > 0.12) continue;
        parents.push_back(i);
        children.push_back({(child.column + 0.5) * spacing, (child.row + 0.5) * spacing, child.height,
                            uint32_t((sites.size() + 2 * children.size()) * options.headings + 1)});
        break;
      }
    }
    auto refined = trials.run(children, 2 * options.headings);
    for (std::size_t i = 0; i < refined.size(); ++i)
      samples[Json::ArrayIndex(parents[i])]["children"].append(std::move(refined[i]));
  }
  if (!writeGridReport(output_dir, structure, report, false, error)) return false;
  std::clog << "Precise grid ready after " << elapsed() << " s (" << workers_needed << " workers)\n";
  return true;
}
}
