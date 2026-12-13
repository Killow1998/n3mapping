#include "n3mapping/visibility_consistency.h"

#include "n3mapping/config.h"
#include "visibility_angular_bins.h"

#include <algorithm>
#include <cmath>
#include <vector>
#include <Eigen/Eigenvalues>

#include <pcl/common/point_tests.h>

namespace n3mapping {
namespace {

double percentile(std::vector<double>& values, double quantile) {
  if (values.empty())
    return std::numeric_limits<double>::quiet_NaN();
  const double index =
      std::clamp(quantile, 0.0, 1.0) * static_cast<double>(values.size() - 1);
  const std::size_t lower = static_cast<std::size_t>(std::floor(index));
  const std::size_t upper = static_cast<std::size_t>(std::ceil(index));
  const auto high = values.begin() + upper;
  std::nth_element(values.begin(), high, values.end());
  if (lower == upper)
    return *high;
  const double alpha = index - static_cast<double>(lower);
  return *std::max_element(values.begin(), high) * (1.0 - alpha) + *high * alpha;
}

struct SphericalDepthImage {
  int azimuth_bins = 0;
  int elevation_bins = 0;
  std::vector<double> ranges;

  std::vector<double> match_ranges;
  std::vector<std::uint8_t> confidence;
  std::vector<Eigen::Vector3d> nearest_points;
};

SphericalDepthImage makeDepthImage(double resolution_deg) {
  SphericalDepthImage image;
  image.azimuth_bins =
      std::max(1, static_cast<int>(std::ceil(360.0 / resolution_deg)));
  image.elevation_bins =
      std::max(1, static_cast<int>(std::ceil(180.0 / resolution_deg)));
  image.ranges.assign(static_cast<std::size_t>(image.azimuth_bins) *
                          static_cast<std::size_t>(image.elevation_bins),
                      std::numeric_limits<double>::infinity());
  return image;
}

void insertPoint(const Eigen::Vector3d& point, double range, int azimuth_index,
                 int elevation_index, SphericalDepthImage* image,
                 const std::vector<double>* measured = nullptr,
                 std::uint8_t confidence = 255) {
  const std::size_t index =
      static_cast<std::size_t>(elevation_index) *
          static_cast<std::size_t>(image->azimuth_bins) +
      static_cast<std::size_t>(azimuth_index);
  double &stored = image->ranges[index];
  if (range < stored) {
    stored = range;
    if (!image->confidence.empty() && image->match_ranges.empty())
      image->confidence[index] = confidence;
    if (!image->nearest_points.empty()) image->nearest_points[index] = point;
  }

  if (measured != nullptr && !image->match_ranges.empty()) {
    const double measured_range = (*measured)[index];
    if (std::isfinite(measured_range)) {
      double &best = image->match_ranges[index];
      if (!std::isfinite(best) ||
          std::abs(range - measured_range) < std::abs(best - measured_range)) {
        best = range;
        if (!image->confidence.empty()) image->confidence[index] = confidence;
      }
    }
  }
}

}

PreparedVisibilityObservation prepareVisibilityObservation(
    const pcl::PointCloud<pcl::PointXYZI> &query_cloud,
    const VisibilityConsistencyOptions &options) {
  return prepareVisibilityObservation(query_cloud, options,
                                      options.range_tolerance_m);
}

PreparedVisibilityObservation prepareVisibilityObservation(
    const pcl::PointCloud<pcl::PointXYZI> &query_cloud,
    const VisibilityConsistencyOptions &options,
    double angular_sampling_spacing_m) {
  PreparedVisibilityObservation result;
  result.options = options;
  if (query_cloud.empty() ||
      options.range_max_m <= options.range_min_m ||
      options.range_tolerance_m <= 0.0 ||
      !std::isfinite(angular_sampling_spacing_m) ||
      angular_sampling_spacing_m <= 0.0) {
    return result;
  }

  std::vector<double> query_ranges;
  query_ranges.reserve(query_cloud.size());
  for (const auto &point : query_cloud) {
    if (!pcl::isFinite(point))
      continue;
    const double range = Eigen::Vector3d(point.x, point.y, point.z).norm();
    if (std::isfinite(range) && range >= options.range_min_m &&
        range <= options.range_max_m) {
      query_ranges.push_back(range);
    }
  }
  if (query_ranges.empty())
    return result;

  const double median_query_range = percentile(query_ranges, 0.5);
  const double inferred_resolution_deg =
      std::atan2(angular_sampling_spacing_m,
                 std::max(options.range_min_m, median_query_range)) *
      180.0 / M_PI;
  const double resolution_deg =
      std::clamp(inferred_resolution_deg,
                 std::max(1e-3, options.min_angular_resolution_deg),
                 std::max(options.min_angular_resolution_deg,
                          options.max_angular_resolution_deg));
  auto observed = makeDepthImage(resolution_deg);

  for (const auto &point : query_cloud) {
    if (!pcl::isFinite(point))
      continue;
    const Eigen::Vector3d p(point.x, point.y, point.z);
    const double range = p.norm();
    if (range < options.range_min_m || range > options.range_max_m) continue;
    const int a = visibility_detail::originalAngularBin(
        p.y(), p.x(), 180.0, resolution_deg, observed.azimuth_bins, true);
    const int e = visibility_detail::originalAngularBin(
        p.z(), std::hypot(p.x(), p.y()), 90.0, resolution_deg, observed.elevation_bins, false);
    insertPoint(p, range, a, e, &observed);
  }
  result.resolution_deg = resolution_deg;
  result.ranges = std::move(observed.ranges);
  return result;
}

VisibilityConsistencyResult evaluatePreparedVisibilityConsistency(
    const pcl::PointCloud<pcl::PointXYZI> &map_cloud,
    const PreparedVisibilityObservation &observed,
    const Eigen::Isometry3d &T_map_lidar,
    const std::vector<std::uint32_t> *indices,
    const std::vector<std::uint8_t> *structure_confidence) {
  VisibilityConsistencyResult result;
  if (map_cloud.empty() || observed.ranges.empty() ||
      !T_map_lidar.matrix().array().isFinite().all()) {
    return result;
  }
  const auto &options = observed.options;
  const double resolution_deg = observed.resolution_deg;
  if (!std::isfinite(resolution_deg) || resolution_deg <= 0.0) return result;
  const double azimuth_bins = std::max(1.0, std::ceil(360.0 / resolution_deg));
  const double elevation_bins = std::max(1.0, std::ceil(180.0 / resolution_deg));
  if (azimuth_bins > std::numeric_limits<int>::max() ||
      elevation_bins > std::numeric_limits<int>::max()) return result;
  const auto azimuth_count = static_cast<std::size_t>(azimuth_bins);
  const auto elevation_count = static_cast<std::size_t>(elevation_bins);
  if (observed.ranges.size() / azimuth_count != elevation_count ||
      observed.ranges.size() % azimuth_count != 0) return result;
  auto predicted = makeDepthImage(resolution_deg);
  if (structure_confidence && !structure_confidence->empty())
    predicted.confidence.assign(observed.ranges.size(), 255);
  const bool has_planar = !observed.planar_jacobians.empty();
  const bool has_surfaces = has_planar && !options.occlusion_aware;
  if ((has_planar && observed.planar_jacobians.size() != observed.ranges.size()) ||
      (has_surfaces && observed.planar_surfaces.size() != observed.ranges.size()))
    return result;
  if (has_surfaces) predicted.nearest_points.resize(predicted.ranges.size());
  if (options.occlusion_aware) {
    predicted.match_ranges.assign(predicted.ranges.size(),
                                  std::numeric_limits<double>::infinity());
  }
  const bool fill = has_planar || (options.weight_by_range && !options.occlusion_aware);
  const Eigen::Isometry3d T_lidar_map = T_map_lidar.inverse();
  const visibility_detail::AngularBinLookup azimuth(
      180.0, resolution_deg, predicted.azimuth_bins, true, fill);
  const visibility_detail::AngularBinLookup elevation(
      90.0, resolution_deg, predicted.elevation_bins, false, fill);
  std::vector<double> interpolated(fill ? observed.ranges.size() : 0,
                                  std::numeric_limits<double>::infinity());
  std::vector<Eigen::Vector3d> interpolated_points(
      has_surfaces ? observed.ranges.size() : 0);
  std::vector<std::uint8_t> interpolated_confidence(fill ? predicted.confidence.size() : 0);
  const auto project = [&](std::size_t point_index) {
    const auto& point = map_cloud[point_index];
    const auto confidence = predicted.confidence.empty() ? 255 : (*structure_confidence)[point_index];
    if (!pcl::isFinite(point)) return;
    const Eigen::Vector3d p =
        T_lidar_map * Eigen::Vector3d(point.x, point.y, point.z);
    const double range = p.norm();
    if (!std::isfinite(range) || range < options.range_min_m || range > options.range_max_m)
      return;
    int left, bottom;
    const int column = azimuth(p.y(), p.x(), fill ? &left : nullptr);
    const int row = elevation.elevation(p.z(), p.x(), p.y(), fill ? &bottom : nullptr);
    insertPoint(p, range, column, row, &predicted,
                options.occlusion_aware ? &observed.ranges : nullptr, confidence);
    if (!fill) return;
    for (int da : {0, 1}) {
      const int a = (left + da + predicted.azimuth_bins) % predicted.azimuth_bins;
      for (int de : {0, 1}) {
        const int e = bottom + de;
        if (e < 0 || e >= predicted.elevation_bins) continue;
        const std::size_t index = e * predicted.azimuth_bins + a;
        if (range < interpolated[index]) {
          interpolated[index] = range;
          if (!interpolated_confidence.empty()) interpolated_confidence[index] = confidence;
          if (has_surfaces) interpolated_points[index] = p;
        }
      }
    }
  };
  if (indices) {
    for (const auto index : *indices) {
      if (index >= map_cloud.size()) return {};
      project(index);
    }
  } else {
    for (std::size_t i = 0; i < map_cloud.size(); ++i) project(i);
  }

  std::vector<double> residuals;
  Eigen::Matrix3d planar_support = Eigen::Matrix3d::Zero();
  Eigen::Matrix3d planar_known = Eigen::Matrix3d::Zero();
  Eigen::Matrix3d planar_conflict = Eigen::Matrix3d::Zero();
  residuals.reserve(observed.ranges.size());
  double matched = 0.0, conflicted = 0.0, total_weight = 0.0;
  for (std::size_t i = 0; i < observed.ranges.size(); ++i) {
    const bool has_observation = std::isfinite(observed.ranges[i]);
    const bool direct = std::isfinite(predicted.ranges[i]);
    const bool has_prediction = direct || (fill && std::isfinite(interpolated[i]));
    if (has_prediction)
      ++result.predicted_bins;
    if (!has_observation)
      continue;
    ++result.observed_bins;
    const double weight = options.weight_by_range ? observed.ranges[i] : 1.0;
    total_weight += weight;
    if (!has_prediction) {
      conflicted += weight;
      continue;
    }
    if (!direct) {
      predicted.ranges[i] = interpolated[i];
      if (!interpolated_confidence.empty()) predicted.confidence[i] = interpolated_confidence[i];
      if (has_surfaces) predicted.nearest_points[i] = interpolated_points[i];
    }
    ++result.common_bins;

    const double predicted_range =
        (options.occlusion_aware && !predicted.match_ranges.empty() &&
         std::isfinite(predicted.match_ranges[i]))
            ? predicted.match_ranges[i]
            : predicted.ranges[i];
    const double signed_error = predicted_range - observed.ranges[i];
    const double absolute_error = std::abs(signed_error);
    if (direct) residuals.push_back(absolute_error);
    const bool range_consistent = absolute_error <= options.range_tolerance_m;
    if (range_consistent) ++result.consistent_bins;
    const double confidence = predicted.confidence.empty() ? 1.0 : predicted.confidence[i] / 255.0;
    (range_consistent ? matched : conflicted) += weight * confidence;

    const bool surface_consistent = has_surfaces &&
        std::abs(observed.planar_surfaces[i].head<3>().dot(predicted.nearest_points[i]) +
                 observed.planar_surfaces[i][3]) <= options.range_tolerance_m;
    const bool new_occlusion = signed_error > options.range_tolerance_m && !surface_consistent;
    if (new_occlusion) ++result.occluded_bins;
    if (has_planar) {
      const auto &j = observed.planar_jacobians[i];
      if (!new_occlusion) planar_known.noalias() += j * j.transpose();
      if (range_consistent || surface_consistent) {
        planar_support.noalias() += j * j.transpose();
      } else if (!new_occlusion) {
        planar_conflict.noalias() += j * j.transpose();
      }
    }
    if (signed_error < -options.range_tolerance_m)
      ++result.foreground_conflict_bins;
  }

  result.known_bins = result.common_bins;
  result.unknown_bins = result.observed_bins - result.common_bins;
  if (result.observed_bins > 0) {
    result.known_fraction =
        static_cast<double>(result.known_bins) /
        static_cast<double>(result.observed_bins);
  }
  constexpr double kJeffreysPrior = 0.5;
  if (result.known_bins > 0) {
    const double known_denominator =
        static_cast<double>(result.known_bins);
    result.consistent_given_known =
        static_cast<double>(result.consistent_bins) / known_denominator;
    result.foreground_conflict_given_known =
        static_cast<double>(result.foreground_conflict_bins) /
        known_denominator;
    result.evidence_log_odds_given_known = std::log(
        (static_cast<double>(result.consistent_bins) + kJeffreysPrior) /
        (static_cast<double>(result.known_bins - result.consistent_bins) +
         kJeffreysPrior));
  }

  if (result.observed_bins == 0 || result.predicted_bins == 0)
    return result;
  const double observed_denominator = static_cast<double>(result.observed_bins);
  result.valid = true;
  if (has_planar) {
    const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> solver(planar_support);
    if (solver.info() == Eigen::Success)
      result.planar_min_support = std::clamp(solver.eigenvalues()[0], 0.0, 1.0);
    const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> known(planar_known);
    const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> conflict(planar_conflict);
    if (conflict.info() == Eigen::Success)
      result.planar_max_conflict =
          std::clamp(conflict.eigenvalues()[2], 0.0, 1.0);
    if (known.info() == Eigen::Success) {
      result.planar_min_known = std::clamp(known.eigenvalues()[0], 0.0, 1.0);
      if (known.eigenvalues()[0] >
          3.0 * std::numeric_limits<double>::epsilon() * known.eigenvalues()[2]) {
        const Eigen::GeneralizedSelfAdjointEigenSolver<Eigen::Matrix3d> conditional(
            planar_support, planar_known, Eigen::EigenvaluesOnly);
        if (conditional.info() == Eigen::Success)
          result.planar_min_support_given_known =
              std::clamp(conditional.eigenvalues()[0], 0.0, 1.0);
      }
    }
  }
  result.angular_resolution_deg = resolution_deg;
  result.observed_coverage =
      static_cast<double>(result.common_bins) / observed_denominator;
  result.consistency_ratio =
      static_cast<double>(result.consistent_bins) / observed_denominator;
  result.foreground_conflict_ratio =
      static_cast<double>(result.foreground_conflict_bins) /
      observed_denominator;

  const double prior = kJeffreysPrior * total_weight / observed_denominator;
  result.evidence_log_odds = std::log((matched + prior) / (conflicted + prior));
  result.median_abs_range_error_m = percentile(residuals, 0.5);
  result.p90_abs_range_error_m = percentile(residuals, 0.9);
  return result;
}

bool registrationVisibilityRegressed(const VisibilityConsistencyResult& prediction,
                                     const VisibilityConsistencyResult& registration) {
  constexpr double meaningful_conflict_increase = 0.05;
  if (!prediction.valid || !registration.valid || prediction.consistency_ratio < 0.5)
    return false;
  if (registration.foreground_conflict_ratio >
      prediction.foreground_conflict_ratio + meaningful_conflict_increase)
    return true;
  const bool exact_reference = prediction.consistency_ratio >= 0.90 &&
      prediction.p90_abs_range_error_m < 1e-4;
  return (exact_reference && registration.p90_abs_range_error_m > 0.01) ||
      (registration.consistency_ratio + meaningful_conflict_increase <
           prediction.consistency_ratio &&
       registration.p90_abs_range_error_m > prediction.p90_abs_range_error_m + 0.30);
}

VisibilityConsistencyResult evaluateVisibilityConsistency(
    const pcl::PointCloud<pcl::PointXYZI> &map_cloud,
    const pcl::PointCloud<pcl::PointXYZI> &query_cloud,
    const Eigen::Isometry3d &T_map_lidar,
    const VisibilityConsistencyOptions &options) {
  if (map_cloud.empty() || query_cloud.empty() ||
      !T_map_lidar.matrix().array().isFinite().all()) {
    return {};
  }
  return evaluatePreparedVisibilityConsistency(
      map_cloud, prepareVisibilityObservation(query_cloud, options), T_map_lidar);
}

VisibilityConsistencyOptions visibilityOptionsFromConfig(const Config& config) {
  VisibilityConsistencyOptions options;
  options.range_min_m = 0.5;
  options.range_max_m = std::max(1.0, config.rhpd_max_range);
  options.range_tolerance_m =
      std::max(0.05, 3.0 * std::max(config.global_map_voxel_size,
                                    config.gicp_downsampling_resolution));
  options.occlusion_aware = config.reloc_visibility_occlusion_aware;
  return options;
}

}
