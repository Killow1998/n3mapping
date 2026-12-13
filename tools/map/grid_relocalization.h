#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <optional>
#include <random>

namespace n3mapping {

inline double maskStart(uint32_t seed, double width) {
  if (width == 0) return 0;
  std::mt19937 generator(seed);
  return std::uniform_real_distribution<double>(0.0, 360.0)(generator);
}

struct GridSite {
  double x, y, z;
  std::uint32_t seed;
};

enum class GridTier { Fast, Precise, Both };

struct GridOptions {
  GridTier tier = GridTier::Precise;
  std::filesystem::path sites;
  bool parallel_cells = false;
  double cell_size = 0.0;
  double sensor_height = 0.0;
  double mask_deg = 0.0;
  int headings = 4;
  int max_frames = 10;
  bool adaptive = false;
  std::optional<double> lock_margin;
};

bool saveGridRelocalization(const GridOptions &options, const std::string &map_path,
                            const std::string &atlas_path, int threads,
                            const std::filesystem::path &output_dir, std::string &error);

}
