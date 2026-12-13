#include "grid_preview.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <map>

namespace n3mapping {
namespace {
constexpr int kRays = 120;
constexpr double kStep = 2.0 * M_PI / kRays;
constexpr double kRadius = 12.0;
constexpr double kBlind = synthetic::QuerySynthesisOptions{}.range_min;
using Ranges = std::array<float, kRays>;
using Profile = std::array<float, 12>;

Profile rangeProfile(Ranges ranges) {
  std::sort(ranges.begin(), ranges.end());
  Profile profile;
  for (int i = 0; i < int(profile.size()); ++i)
    profile[i] = std::log1p(ranges[(2 * i + 1) * kRays / (2 * profile.size())]);
  return profile;
}

struct Bearing {
  double azimuth;
  bool visible;
};

double planarSupport(const Ranges &ranges, const std::array<Bearing, kRays> &view, double mask_start,
                     double mask_deg, double baseline) {
  Eigen::Matrix3d info = Eigen::Matrix3d::Zero();
  const auto visible = [&](int i) {
    return ranges[i] >= kBlind && ranges[i] < kRadius && view[i].visible &&
           synthetic::wrap360(view[i].azimuth - mask_start) >= mask_deg;
  };
  for (int i = 0; i < kRays; ++i) {
    const int prev = (i + kRays - 1) % kRays, next = (i + 1) % kRays;
    if (!visible(i) || !visible(prev) || !visible(next)) continue;
    const double r = ranges[i];
    if (std::max(std::abs(ranges[next] - r), std::abs(ranges[prev] - r)) > 0.25 * r) continue;
    const double theta = (i + 0.5) * kStep;
    const double slope = (ranges[next] - ranges[prev]) / (2 * kStep * r);
    const double a = std::cos(theta), b = std::sin(theta);
    const Eigen::Vector3d j(a + b * slope, b - a * slope, -r * slope);
    info.noalias() += (r / (r + baseline) / (1 + slope * slope)) * j * j.transpose();
  }
  if (info(2, 2) <= 0) return 0;
  Eigen::Matrix2d xy = info.topLeftCorner<2, 2>();
  const auto cross = info.topRightCorner<2, 1>();
  xy.noalias() -= cross * cross.transpose() / info(2, 2);
  return std::max(0., xy.trace() - std::hypot(xy(0, 0) - xy(1, 1), 2 * xy(0, 1))) / kRays;
}
}

Json::Value previewGrid(const GridOptions &options, const std::vector<GridSite> &sites,
                        const std::vector<Keyframe::Ptr> &frames, const synthetic::Cloud::Ptr &map,
                        const Eigen::Matrix3d &tilt, const synthetic::ObservedScanEnvelope &envelope,
                        int threads) {
  std::vector<std::array<Bearing, kRays>> views(options.headings);
  for (int h = 0; h < options.headings; ++h) {
    for (int i = 0; i < kRays; ++i) {
      const double angle = (i + 0.5) * kStep - h * 2.0 * M_PI / options.headings;
      const Eigen::Vector3d ray =
          tilt.transpose() * Eigen::Vector3d(std::cos(angle), std::sin(angle), 0);
      const double az = synthetic::wrap360(std::atan2(ray.y(), ray.x()) * 180.0 / M_PI);
      const double el = std::asin(ray.z()) * 180.0 / M_PI;
      views[h][i] = {az, synthetic::withinObservedEnvelope(az, el, envelope)};
    }
  }
  using Bin = std::array<int, 3>;
  const auto bin = [](double x, double y, double z) {
    return Bin{int(std::floor(x / kRadius)), int(std::floor(y / kRadius)), int(std::floor(z / kBlind))};
  };
  std::map<Bin, std::vector<Eigen::Vector3f>> index;
  for (const auto &point : *map)
    index[bin(point.x, point.y, point.z)].push_back(point.getVector3fMap());
  const auto sweep = [&](const Eigen::Vector3d &p) {
    Ranges ranges;
    ranges.fill(kRadius);
    const auto first = bin(p.x() - kRadius, p.y() - kRadius, p.z() - kBlind / 2);
    const auto last = bin(p.x() + kRadius, p.y() + kRadius, p.z() + kBlind / 2);
    for (int x = first[0]; x <= last[0]; ++x)
      for (int y = first[1]; y <= last[1]; ++y)
        for (int z = first[2]; z <= last[2]; ++z) {
          const auto block = index.find({x, y, z});
          if (block == index.end()) continue;
          for (const auto &point : block->second) {
            const double dz = point.z() - p.z();
            if (std::abs(dz) > kBlind / 2) continue;
            const float dx = point.x() - p.x(), dy = point.y() - p.y();
            const float d2 = dx * dx + dy * dy;
            if (d2 + dz * dz > kRadius * kRadius) continue;
            const int sector = int((std::atan2(dy, dx) + 2 * M_PI) / kStep) % kRays;
            ranges[sector] = std::min(ranges[sector], std::sqrt(d2));
          }
        }
    return ranges;
  };
  std::vector<Profile> references(frames.size());
#pragma omp parallel for num_threads(threads) schedule(dynamic)
  for (std::size_t k = 0; k < frames.size(); ++k)
    references[k] = rangeProfile(sweep(frames[k]->getPosition()));
  std::vector<Json::Value> samples(sites.size());
#pragma omp parallel for num_threads(threads) schedule(dynamic)
  for (std::size_t i = 0; i < sites.size(); ++i) {
    const auto &site = sites[i];
    const Eigen::Vector3d origin(site.x, site.y, site.z + options.sensor_height);
    const auto ranges = sweep(origin);
    const auto signature = rangeProfile(ranges);
    double local = INFINITY, remote = INFINITY, baseline = INFINITY;
    for (std::size_t k = 0; k < frames.size(); ++k) {
      const Eigen::Vector3d delta = frames[k]->getPosition() - origin;
      double distance = 0;
      for (std::size_t j = 0; j < signature.size(); ++j)
        distance += std::abs(signature[j] - references[k][j]);
      if (std::abs(delta.z()) <= 1.8 && delta.head<2>().squaredNorm() <= 64) {
        local = std::min(local, distance);
        baseline = std::min(baseline, delta.norm());
      } else {
        remote = std::min(remote, distance);
      }
    }
    const double uniqueness =
        !std::isfinite(remote) ? 1.0 : (local + remote > 0 ? remote / (local + remote) : 0.5);
    auto &cell = samples[i];
    cell["x"] = site.x;
    cell["y"] = site.y;
    cell["z"] = site.z;
    cell["seed"] = site.seed;
    if (std::isfinite(baseline)) cell["nearest_anchor_m"] = baseline;
    if (std::isfinite(remote)) cell["profile_contrast"] = uniqueness;
    double mean = 0;
    for (int h = 0; h < options.headings; ++h) {
      const double support = planarSupport(ranges, views[h], maskStart(site.seed + h, options.mask_deg),
                                           options.mask_deg, baseline);
      cell["planar_support"].append(support);
      mean += support / options.headings;
    }
    cell["score"] = mean * uniqueness;
  }
  std::vector<double> scores;
  for (const auto &sample : samples)
    scores.push_back(sample["score"].asDouble());
  std::sort(scores.begin(), scores.end());
  for (auto &sample : samples) {
    const auto bounds = std::equal_range(scores.begin(), scores.end(), sample["score"].asDouble());
    sample["rank_fraction"] =
        ((bounds.first - scores.begin()) + (bounds.second - scores.begin())) / (2.0 * scores.size());
  }
  Json::Value result(Json::arrayValue);
  for (auto &sample : samples)
    result.append(std::move(sample));
  return result;
}
}
