#include "grid_preview.h"
#include "grid_sweep.h"
#include "n3mapping/config.h"
#include "n3mapping/synthetic_relocalization_query.h"

#include <algorithm>
#include <array>
#include <cmath>

namespace n3mapping {
namespace {
constexpr double kAnchorRadius = 8.0;
constexpr double kSameFloorHeight = 1.8;
constexpr int kRays = GridSweep::rays;
constexpr double kStep = GridSweep::step;
constexpr double kBlind = synthetic::QuerySynthesisOptions{}.range_min;

double planarSupport(const GridSweep &scan, const Eigen::Matrix3d &sensor,
                     const synthetic::ObservedScanEnvelope &envelope, double mask_start,
                     double mask_deg, double baseline, double voxel_size) {
  const auto &hits = scan.horizontal;
  std::array<bool, kRays> visible{};
  for (int i = 0; i < kRays; ++i) {
    const auto &hit = hits[i];
    if (hit.range < kBlind || hit.range >= GridSweep::radius)
      continue;
    const double theta = (i + .5) * kStep;
    const Eigen::Vector3d ray = sensor * Eigen::Vector3d(hit.range * std::cos(theta),
                                                         hit.range * std::sin(theta), hit.height);
    const double az = synthetic::wrap360(std::atan2(ray.y(), ray.x()) * 180 / M_PI);
    const double el = std::atan2(ray.z(), ray.head<2>().norm()) * 180 / M_PI;
    visible[i] = synthetic::withinObservedEnvelope(az, el, envelope) &&
                 synthetic::wrap360(az - mask_start) >= mask_deg;
  }
  Eigen::Matrix3d info = Eigen::Matrix3d::Zero();
  for (int i = 0; i < kRays; ++i) {
    const int prev = (i + kRays - 1) % kRays, next = (i + 1) % kRays;
    if (!visible[i] || !visible[prev] || !visible[next])
      continue;
    const double r = hits[i].range;
    if (std::max(std::abs(hits[next].range - r), std::abs(hits[prev].range - r)) > 0.25 * r)
      continue;
    const double theta = (i + 0.5) * kStep;
    const double slope = (hits[next].range - hits[prev].range) / (2 * kStep * r);
    const double a = std::cos(theta), b = std::sin(theta);
    const Eigen::Vector3d j(a + b * slope, b - a * slope, -r * slope);
    const double extent = std::max(voxel_size, r * kStep) / (GridSweep::radius * kStep);
    const double weight = hits[i].support * extent * r / (r + baseline);
    info.noalias() += (weight / (1 + slope * slope)) * j * j.transpose();
  }
  if (info(2, 2) <= 0)
    return 0;
  Eigen::Matrix2d xy = info.topLeftCorner<2, 2>();
  const auto cross = info.topRightCorner<2, 1>();
  xy.noalias() -= cross * cross.transpose() / info(2, 2);
  return std::max(0., xy.trace() - std::hypot(xy(0, 0) - xy(1, 1), 2 * xy(0, 1))) / kRays;
}
}

Json::Value previewGrid(const GridOptions &options, const std::vector<GridSite> &sites,
                        const std::vector<Keyframe::Ptr> &frames, const Keyframe::PointCloudT &map,
                        const Eigen::Matrix3d &tilt,
                        const synthetic::ObservedScanEnvelope &envelope, const Config &config,
                        int threads) {
  std::vector<Eigen::Matrix3d> views;
  for (int h = 0; h < options.headings; ++h)
    views.push_back(tilt.transpose() *
                    Eigen::AngleAxisd(-h * 2 * M_PI / options.headings, Eigen::Vector3d::UnitZ()));
  const GridSweepIndex index(map, config.global_map_voxel_size);
  const double separation = config.reloc_ambiguity_min_basin_separation;
  std::vector<GridSweep::Profile> references(frames.size());
#pragma omp parallel for num_threads(threads) schedule(dynamic)
  for (std::size_t k = 0; k < frames.size(); ++k)
    references[k] = index.scan(frames[k]->getPosition()).profile;
  struct Geometry {
    double anchor_distance = INFINITY;
    std::optional<double> contrast;
    std::vector<double> support;
    double score = 0;
  };
  std::vector<Geometry> samples(sites.size());
#pragma omp parallel for num_threads(threads) schedule(dynamic)
  for (std::size_t i = 0; i < sites.size(); ++i) {
    const auto &site = sites[i];
    const Eigen::Vector3d origin(site.x, site.y, site.z + options.sensor_height);
    const auto scan = index.scan(origin);
    const auto &signature = scan.profile;
    auto &sample = samples[i];
    double closest_profile = INFINITY;
    for (std::size_t k = 0; k < frames.size(); ++k) {
      const Eigen::Vector3d delta = frames[k]->getPosition() - origin;
      const double xy_squared = delta.head<2>().squaredNorm();
      const bool same_floor = std::abs(delta.z()) <= kSameFloorHeight;
      if (same_floor && xy_squared <= kAnchorRadius * kAnchorRadius)
        sample.anchor_distance = std::min(sample.anchor_distance, delta.norm());
      if (same_floor && xy_squared < separation * separation)
        continue;
      double distance = 0;
      for (std::size_t j = 0; j < signature.size(); ++j)
        distance += std::abs(signature[j] - references[k][j]);
      closest_profile = std::min(closest_profile, distance / signature.size());
    }
    if (std::isfinite(closest_profile))
      sample.contrast = -std::expm1(-closest_profile);
    sample.support.resize(options.headings);
    for (int h = 0; h < options.headings; ++h) {
      sample.support[h] =
          planarSupport(scan, views[h], envelope, maskStart(site.seed + h, options.mask_deg),
                        options.mask_deg, sample.anchor_distance, config.global_map_voxel_size);
      sample.score += sample.support[h] / options.headings;
    }
  }
  std::vector<double> contrasts;
  for (const auto &sample : samples)
    if (sample.contrast)
      contrasts.push_back(*sample.contrast);
  double median_contrast = 1.0;
  if (!contrasts.empty()) {
    const auto middle = contrasts.begin() + contrasts.size() / 2;
    std::nth_element(contrasts.begin(), middle, contrasts.end());
    median_contrast = *middle;
  }
  std::vector<double> scores;
  scores.reserve(samples.size());
  for (auto &sample : samples) {
    sample.score *= sample.contrast.value_or(median_contrast);
    scores.push_back(sample.score);
  }
  std::sort(scores.begin(), scores.end());
  Json::Value result(Json::arrayValue);
  for (std::size_t i = 0; i < sites.size(); ++i) {
    const auto &site = sites[i];
    const auto &sample = samples[i];
    Json::Value cell;
    cell["x"] = site.x;
    cell["y"] = site.y;
    cell["z"] = site.z;
    cell["seed"] = site.seed;
    if (std::isfinite(sample.anchor_distance))
      cell["nearest_anchor_m"] = sample.anchor_distance;
    if (sample.contrast)
      cell["profile_contrast"] = *sample.contrast;
    for (const auto support : sample.support)
      cell["planar_support"].append(support);
    cell["score"] = sample.score;
    const auto bounds = std::equal_range(scores.begin(), scores.end(), sample.score);
    cell["rank_fraction"] = ((bounds.first - scores.begin()) + (bounds.second - scores.begin())) /
                            (2.0 * scores.size());
    result.append(std::move(cell));
  }
  return result;
}
}
