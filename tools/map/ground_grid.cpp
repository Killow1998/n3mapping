#include "ground_grid.h"

#include <algorithm>
#include <bitset>
#include <cmath>
#include <map>

namespace n3mapping {

std::vector<GroundCell> observedGroundGrid(const Keyframe::PointCloudT& cloud,
                                          const std::vector<Keyframe::Ptr>& frames,
                                          double resolution, double sensor_height) {
  using Index = std::pair<int, int>;
  struct Sample {
    float height;
    unsigned quadrant;
  };
  std::map<Index, std::vector<Sample>> columns;
  const double radius = std::clamp(0.55 * resolution, 0.21, 0.32);
  for (const auto& point : cloud) {
    const int left = std::ceil((point.x - radius) / resolution - 0.5);
    const int bottom = std::ceil((point.y - radius) / resolution - 0.5);
    for (int column = left; (column + 0.5) * resolution <= point.x + radius; ++column) {
      for (int row = bottom; (row + 0.5) * resolution <= point.y + radius; ++row) {
        const double dx = point.x - (column + 0.5) * resolution;
        const double dy = point.y - (row + 0.5) * resolution;
        if (dx * dx + dy * dy > radius * radius) continue;
        const unsigned quadrant = (dx >= 0.0) + 2u * (dy >= 0.0);
        columns[{column, row}].push_back({point.z, quadrant});
      }
    }
  }

  std::map<Index, std::vector<double>> surfaces;
  for (auto& [index, samples] : columns) {
    std::sort(samples.begin(), samples.end(), [](const Sample& lhs, const Sample& rhs) {
      return lhs.height < rhs.height;
    });
    for (std::size_t first = 0; first < samples.size();) {
      std::size_t end = first;
      std::bitset<4> covered;
      while (end < samples.size() && samples[end].height - samples[first].height <= 0.08) {
        covered.set(samples[end].quadrant);
        ++end;
      }
      const double height = samples[(first + end) / 2].height;
      first = end;
      if (covered.count() < 3) continue;
      const bool obstructed = std::any_of(samples.begin() + end, samples.end(),
          [&](const Sample& sample) {
            return sample.height > height + 0.12 && sample.height < height + sensor_height + 0.15;
          });
      if (obstructed) continue;
      auto& heights = surfaces[index];
      if (heights.empty() || height - heights.back() > sensor_height)
        heights.push_back(height);
    }
  }

  std::vector<GroundCell> cells;
  const auto admit = [&](int column, int row, double expected, double tolerance) {
    auto found = surfaces.find({column, row});
    if (found == surfaces.end()) return;
    auto& heights = found->second;
    const auto nearest = std::min_element(heights.begin(), heights.end(),
        [&](double lhs, double rhs) {
          return std::abs(lhs - expected) < std::abs(rhs - expected);
        });
    if (std::abs(*nearest - expected) > tolerance) return;
    cells.push_back({column, row, *nearest});
    heights.erase(nearest);
    if (heights.empty()) surfaces.erase(found);
  };
  for (const auto& frame : frames) {
    const auto position = frame->getPosition();
    const int column = std::floor(position.x() / resolution);
    const int row = std::floor(position.y() / resolution);
    for (int dx = -1; dx <= 1; ++dx)
      for (int dy = -1; dy <= 1; ++dy)
        admit(column + dx, row + dy, position.z() - sensor_height, 0.16);
  }
  for (std::size_t index = 0; index < cells.size(); ++index) {
    const auto cell = cells[index];
    for (const int offset : {-1, 1}) {
      admit(cell.column + offset, cell.row, cell.height, 0.12);
      admit(cell.column, cell.row + offset, cell.height, 0.12);
    }
  }
  return cells;
}

}
