#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <limits>
#include <map>
#include <optional>
#include <string>

#include <glog/logging.h>

#include "grid_relocalization.h"
#include "heatmap_input.h"
#include "n3mapping/global_map_cache.h"
#include "n3mapping/localization_atlas.h"
#include "n3mapping/relocalizability_analyzer.h"

namespace {
struct Options {
  std::string map_path;
  std::string atlas_path;
  std::filesystem::path output_dir;
  n3mapping::RelocalizabilityThresholds thresholds;
  n3mapping::GridOptions grid;
  std::optional<double> map_voxel;
  int threads = n3mapping::Config{}.num_threads;
};

void usage(const char *program) {
  std::cout << "Usage: " << program << " --map MAP.pbstream [--atlas ATLAS.pb] --output-dir DIR\n"
            << "  [--red-alias-score N] [--max-alias-score N]\n"
            << "  [--red-alias-margin N] [--yellow-alias-margin N]\n"
            << "  [--red-observability N] [--yellow-observability N]\n"
            << "  [--min-inliers N] [--min-inlier-ratio N] [--min-relative-inlier-ratio N]\n"
            << "  [--map-voxel METRES] [--threads N]\n"
            << "Ground grid mode replaces keyframe scoring options with:\n"
            << "  (--grid-size METRES | --sites SITES.json) --sensor-height METRES [--headings 4] "
               "[--adaptive]\n"
            << "  [--tier fast|precise|both] [--parallel-cells]\n"
            << "  [--max-frames 10] [--mask-deg 0] [--lock-min-margin VALUE]\n";
}

bool parseArgs(int argc, char **argv, Options &options) {
  auto &thresholds = options.thresholds;
  auto &grid = options.grid;
  bool grid_mode = false;
  bool keyframe_mode = false;
  const std::map<std::string, double *> controls{
      {"--red-alias-score", &thresholds.red_alias_score},
      {"--max-alias-score", &thresholds.max_alias_score},
      {"--red-alias-margin", &thresholds.red_alias_margin},
      {"--yellow-alias-margin", &thresholds.yellow_alias_margin},
      {"--red-observability", &thresholds.red_observability},
      {"--yellow-observability", &thresholds.yellow_observability},
      {"--min-relative-inlier-ratio", &thresholds.min_relative_inlier_ratio}};
  for (int index = 1; index < argc; ++index) {
    const std::string option = argv[index];
    if (option == "--adaptive" || option == "--parallel-cells") {
      grid_mode = true;
      if (option == "--adaptive")
        grid.adaptive = true;
      else
        grid.parallel_cells = true;
      continue;
    }
    if (index + 1 >= argc) return false;
    const char *value = argv[++index];
    if (option == "--map")
      options.map_path = value;
    else if (option == "--atlas")
      options.atlas_path = value;
    else if (option == "--output-dir")
      options.output_dir = value;
    else if (option == "--tier") {
      grid_mode = true;
      const std::string name(value);
      if (name == "fast")
        grid.tier = n3mapping::GridTier::Fast;
      else if (name == "precise")
        grid.tier = n3mapping::GridTier::Precise;
      else if (name == "both")
        grid.tier = n3mapping::GridTier::Both;
      else
        return false;
    } else if (option == "--sites") {
      grid_mode = true;
      grid.sites = value;
    } else {
      char *end = nullptr;
      const double number = std::strtod(value, &end);
      if (end == value || *end != '\0' || !std::isfinite(number)) return false;
      const auto field = controls.find(option);
      if (option != "--threads") {
        if (field != controls.end() || option == "--min-inlier-ratio" || option == "--map-voxel" ||
            option == "--min-inliers")
          keyframe_mode = true;
        else
          grid_mode = true;
      }
      if (field != controls.end()) {
        *field->second = number;
      } else if (option == "--grid-size") {
        grid.cell_size = number;
      } else if (option == "--sensor-height") {
        grid.sensor_height = number;
      } else if (option == "--mask-deg") {
        grid.mask_deg = number;
      } else if (option == "--lock-min-margin") {
        grid.lock_margin = number;
      } else if (option == "--min-inlier-ratio") {
        thresholds.min_inlier_ratio = number;
      } else if (option == "--map-voxel") {
        options.map_voxel = number;
      } else if (option == "--min-inliers" || option == "--threads" || option == "--headings" ||
                 option == "--max-frames") {
        if (number < 1.0 || number > std::numeric_limits<int>::max() || std::floor(number) != number)
          return false;
        const int count = static_cast<int>(number);
        if (option == "--min-inliers") thresholds.min_inliers = count;
        if (option == "--threads") options.threads = count;
        if (option == "--headings") grid.headings = count;
        if (option == "--max-frames") grid.max_frames = count;
      } else {
        return false;
      }
    }
  }
  if (!grid.sites.empty() && grid.cell_size == 0) grid.cell_size = 0.5;
  return !options.map_path.empty() && !options.output_dir.empty() &&
         (!grid_mode ||
          (!keyframe_mode && (!grid.adaptive || grid.sites.empty()) &&
           (grid.tier != n3mapping::GridTier::Fast || (!grid.adaptive && !grid.parallel_cells)) &&
           grid.cell_size >= (grid.adaptive ? 0.30 : 0.15) && grid.cell_size <= 1.0 &&
           (!grid.adaptive || grid.headings <= std::numeric_limits<int>::max() / 2) &&
           grid.sensor_height > 0.0 && grid.mask_deg >= 0.0 && grid.mask_deg < 360.0 &&
           (!grid.lock_margin || *grid.lock_margin >= 0.0))) &&
         thresholds.red_alias_score >= 0.0 &&
         thresholds.red_alias_score <= thresholds.max_alias_score &&
         thresholds.red_alias_margin <= thresholds.yellow_alias_margin &&
         thresholds.red_observability >= 0.0 &&
         thresholds.red_observability <= thresholds.yellow_observability &&
         (!thresholds.min_inlier_ratio ||
          (*thresholds.min_inlier_ratio >= 0.0 && *thresholds.min_inlier_ratio <= 1.0)) &&
         thresholds.min_relative_inlier_ratio >= 0.0 && thresholds.min_relative_inlier_ratio <= 1.0 &&
         (!options.map_voxel || *options.map_voxel >= 0.0);
}
}

int main(int argc, char **argv) {
  google::InitGoogleLogging(argv[0]);
  FLAGS_logtostderr = true;
  if (argc == 2 && (std::string(argv[1]) == "--help" || std::string(argv[1]) == "-h")) {
    usage(argv[0]);
    return 0;
  }
  Options options;
  if (!parseArgs(argc, argv, options)) {
    usage(argv[0]);
    return 2;
  }

  using namespace n3mapping;
  const auto fail = [](const std::string &error) {
    std::cerr << error << '\n';
    return 1;
  };
  try {
    std::string error;
    if (options.grid.cell_size > 0.0) {
      if (!saveGridRelocalization(options.grid, options.map_path, options.atlas_path, options.threads,
                                  options.output_dir, error))
        return fail(error);
      return 0;
    }
    Config config;
    config.num_threads = options.threads;
    RelocalizabilityReport report;
    report.thresholds = options.thresholds;
    if (!report.thresholds.min_inlier_ratio)
      report.thresholds.min_inlier_ratio = config.reloc_min_inlier_ratio;
    config.map_path = options.map_path;
    config.reloc_atlas_path = options.atlas_path;
    PointCloudMatcher matcher(config);
    LocalizationAtlas atlas(config, matcher);
    HeatmapInput input;
    if (!input.load(config, atlas, error)) return fail(error);
    const auto &frames = input.frames;
    report.map_sha256 = input.sha256;
    report.map_frame = input.frame_name;
    report.used_atlas = atlas.loaded();
    report.map_voxel_size_m = options.map_voxel.value_or(config.global_map_voxel_size);
    auto free_space = atlas.takeFreeSpaceGrid();
    if (!free_space.valid()) {
      std::vector<Eigen::Vector3d> origins;
      origins.reserve(frames.size());
      for (const auto &frame : frames)
        origins.push_back(frame->getPosition());
      free_space.build(*input.cloud, origins, config.reloc_free_space_resolution,
                       config.reloc_free_space_max_ray_length,
                       config.reloc_free_space_occupied_min_points);
    }
    report.free_space_valid = free_space.valid();
    std::clog << "Analyzing " << frames.size() << " keyframes in " << report.map_frame << '\n';
    report.keyframes = analyzeRelocalizability(config, frames, free_space, options.thresholds,
                                               report.used_atlas ? &atlas : nullptr);
    const auto output_map = report.map_voxel_size_m == config.global_map_voxel_size
                                ? input.cloud
                                : GlobalMapCache::build(frames, report.map_voxel_size_m);
    if (!saveRelocalizabilityReport(report, *output_map, options.output_dir, error)) return fail(error);

    std::cout << "Heatmap saved to " << options.output_dir << '\n';
    return 0;
  } catch (const std::exception &error) {
    return fail(error.what());
  }
}
