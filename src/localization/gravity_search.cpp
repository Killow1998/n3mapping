#include "n3mapping/world_localizing.h"
#include "n3mapping/relocalization_quality.h"
#include "../registration/registration_search.h"
#include "relocalization_observation.h"
#include "relocalization_seed_plan.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <random>
#include <set>
#include <tuple>

namespace n3mapping {
namespace {
using Clock = std::chrono::steady_clock;

struct Peak {
  int x, y, z, yaw, score;
};

bool higherScore(const Peak &a, const Peak &b) {
  if (a.score != b.score)
    return a.score > b.score;
  return std::tie(a.x, a.y, a.z, a.yaw) < std::tie(b.x, b.y, b.z, b.yaw);
}

std::vector<Eigen::Isometry3d>
searchGravityAlignedPoses(const pcl::PointCloud<pcl::PointXYZI> &map,
                          const std::vector<Keyframe::Ptr> &anchors,
                          const small_gicp::PointCloud &scan,
                          const Eigen::Isometry3d &odom, const Config &config) {
  constexpr double resolution = 0.2;
  constexpr int stride = 2;
  constexpr double radius = 5.2;
  constexpr int steps = radius / (stride * resolution);
  constexpr double range = 15.0;
  constexpr double height = 5.0;
  const Eigen::Matrix3d tilt =
      Eigen::Quaterniond::FromTwoVectors(odom.linear().transpose() *
                                             Eigen::Vector3d::UnitZ(),
                                         Eigen::Vector3d::UnitZ())
          .toRotationMatrix();
  std::vector<Eigen::Vector3f> points;
  constexpr int layers = height / resolution;
  std::array<int, 2 * layers + 1> counts{};
  const auto layer = [](const Eigen::Vector3f &p) {
    return std::lrint(p.z() / static_cast<float>(resolution)) + layers;
  };
  for (const auto &p : scan.points) {
    Eigen::Vector3f point = (tilt * p.head<3>()).cast<float>();
    if (point.head<2>().squaredNorm() >= range * range ||
        std::abs(point.z()) >= height)
      continue;
    points.push_back(point);
    ++counts[layer(point)];
  }
  if (points.size() < 10)
    return {};
  std::mt19937 rng(0);
  std::shuffle(points.begin(), points.end(), rng);
  std::stable_partition(points.begin(), points.end(), [&](const auto &p) {
    return counts[layer(p)] * 10 < static_cast<int>(points.size());
  });

  Eigen::AlignedBox3d bounds;
  for (const auto &frame : anchors)
    bounds.extend(frame->getPosition());
  constexpr double margin = radius + range + (stride + 3 + 2) * resolution;
  const Eigen::Vector3d pad(margin, margin, height + 5 * resolution);
  const Eigen::Vector3d origin = (bounds.min() - pad).array().floor();
  const Eigen::Vector3d size =
      ((bounds.max() + pad - origin) / resolution).array().ceil();
  if (size.prod() > std::min<double>(config.reloc_target_cache_max_bytes,
                                     std::numeric_limits<int>::max()))
    return {};
  const Eigen::Vector3i dims = size.cast<int>();
  const int nx = dims.x(), ny = dims.y();
  const auto index = [=](int x, int y, int z) { return x + nx * (y + ny * z); };
  const auto cell = [&](const Eigen::Vector3d &p) {
    return (((p - origin) / resolution).array() + 0.5)
        .cast<int>()
        .matrix()
        .eval();
  };
  std::vector<std::uint8_t> field(dims.prod());
  constexpr std::array<std::uint8_t, 4> weights{255, 105, 43, 18};
  std::vector<std::pair<int, std::uint8_t>> kernel;
  for (int x = -1; x <= 1; ++x)
    for (int y = -1; y <= 1; ++y)
      for (int z = -1; z <= 1; ++z)
        kernel.emplace_back(index(x, y, z), weights[x * x + y * y + z * z]);
  for (const auto &p : map) {
    const auto b = cell(p.getVector3fMap().cast<double>());
    if ((b.array() < 1).any() || (b.array() + 1 >= dims.array()).any())
      continue;
    auto *center = field.data() + index(b.x(), b.y(), b.z());
    if (*center == weights[0])
      continue;
    for (auto [offset, value] : kernel)
      center[offset] = std::max(value, center[offset]);
  }

  std::vector<std::pair<int, int>> spans;
  spans.reserve(anchors.size() * (2 * steps + 1));
  for (const auto &frame : anchors) {
    const auto b = cell(frame->getPosition());
    const int x = b.x() / stride * stride, y = b.y() / stride * stride;
    for (int j = -steps; j <= steps; ++j) {
      const int half = static_cast<int>(std::sqrt(steps * steps - j * j)) * stride;
      const int mid = index(x, y + j * stride, b.z());
      spans.emplace_back(mid - half, mid + half);
    }
  }
  std::sort(spans.begin(), spans.end());
  std::size_t rows = 0;
  for (const auto &span : spans) {
    if (rows && span.first <= spans[rows - 1].second + stride)
      spans[rows - 1].second = std::max(spans[rows - 1].second, span.second);
    else
      spans[rows++] = span;
  }
  spans.resize(rows);

  std::array<std::vector<int>, 360> rotations;
  const auto rotate = [&](int yaw, int count) -> const std::vector<int> & {
    auto &offsets = rotations[(yaw + 360) % 360];
    if (static_cast<int>(offsets.size()) < count) {
      const float angle = yaw * M_PI / 180., c = std::cos(angle) / resolution,
                  s = std::sin(angle) / resolution;
      for (int j = offsets.size(); j < count; ++j) {
        const auto &p = points[j];
        offsets.push_back(index(std::lrint(c * p.x() - s * p.y()),
                                std::lrint(s * p.x() + c * p.y()),
                                std::lrint(p.z() / resolution)));
      }
    }
    return offsets;
  };
  const auto score = [&](int center, int yaw, int count) {
    const auto &offsets = rotate(yaw, count);
    int sum = 0;
    const auto *base = field.data() + center;
    for (int i = 0; i < count; ++i)
      sum += base[offsets[i]];
    return sum;
  };

  std::vector<Peak> peaks;
  constexpr int yawStep = 8;
  constexpr int coarseCount = 72;
  constexpr int headings = 360 / yawStep;
  const auto selectPeaks = [&](int count) {
    const auto end =
        peaks.begin() + std::min<int>(peaks.size(), count * headings);
    std::partial_sort(peaks.begin(), end, peaks.end(), higherScore);
    std::vector<Peak> selected;
    for (auto it = peaks.begin();
         it != end && static_cast<int>(selected.size()) < count; ++it) {
      if (std::none_of(selected.begin(), selected.end(), [&](const Peak &b) {
            return std::abs(it->x - b.x) <= stride && std::abs(it->y - b.y) <= stride &&
                   std::abs(it->z - b.z) <= 3 &&
                   std::abs(std::remainder(it->yaw - b.yaw, 360.)) <= 12;
          }))
        selected.push_back(*it);
    }
    peaks.clear();
    return selected;
  };
  constexpr int capacity = coarseCount * headings;
  peaks.reserve(capacity * 2);
  const int coarseSamples = std::min<int>(points.size(), 96);
  int cutoff = 0;
  std::vector<std::uint16_t> sums;
  for (int yaw = 0; yaw < 360; yaw += yawStep) {
    const auto &offsets = rotate(yaw, coarseSamples);
    for (auto [first, last] : spans) {
      const int length = (last - first) / stride + 1;
      sums.assign(length, 0);
      for (int offset : offsets) {
        const auto *row = field.data() + first + offset;
        for (int i = 0; i < length; ++i)
          sums[i] += row[stride * i];
      }
      for (int i = 0; i < length; ++i) {
        if (sums[i] < cutoff)
          continue;
        const int center = first + i * stride;
        peaks.push_back({center % nx, (center / nx) % ny, center / (nx * ny), yaw, sums[i]});
        if (peaks.size() == capacity * 2) {
          std::nth_element(peaks.begin(), peaks.begin() + capacity, peaks.end(), higherScore);
          cutoff = peaks[capacity].score;
          peaks.resize(capacity);
        }
      }
    }
  }
  const auto refine = [&](int keep, int yawRange, int yawStride, int xy, int z,
                          int samples) {
    const int count = std::min<int>(points.size(), samples);
    for (const auto &b : selectPeaks(keep))
      for (int a = b.yaw - yawRange; a <= b.yaw + yawRange; a += yawStride)
        for (int i = b.x - xy; i <= b.x + xy; ++i)
          for (int j = b.y - xy; j <= b.y + xy; ++j)
            for (int k = b.z - z; k <= b.z + z; ++k)
              peaks.push_back({i, j, k, a, score(index(i, j, k), a, count)});
  };
  refine(coarseCount, 4, 2, 2, 0, 384);
  constexpr int finalists = 24;
  refine(finalists, 1, 1, 1, 1, 900);

  std::vector<Eigen::Isometry3d> poses;
  for (const auto &peak : selectPeaks(finalists)) {
    auto pose = Eigen::Isometry3d::Identity();
    pose.linear() =
        Eigen::AngleAxisd(peak.yaw * M_PI / 180., Eigen::Vector3d::UnitZ()) *
        tilt;
    pose.translation() =
        origin + Eigen::Vector3d(peak.x, peak.y, peak.z) * resolution;
    poses.push_back(pose);
  }
  return poses;
}
}

std::vector<WorldLocalizing::RelocHypothesis>
WorldLocalizing::seedFromGeometry(const RelocalizationObservation &observation,
                                  const Eigen::Isometry3d &odom_pose,
                                  RelocalizationPerformance &cost) {
  if (observation.registration.plane_levels.empty())
    return {};
  const auto &coarse = *observation.registration.plane_levels.front().cloud;
  const auto start = Clock::now();
  const auto poses = searchGravityAlignedPoses(
      *localization_atlas_->globalMap(), keyframe_manager_.getAllKeyframes(),
      coarse, odom_pose, config_);
  const auto shortlist = Clock::now();
  const double correlation_ms =
      std::chrono::duration<double, std::milli>(shortlist - start).count();
  cost.query_build_ms += correlation_ms;
  if (poses.empty())
    return {};

  const auto &target = localization_atlas_->preparedTarget();
  auto setting = matcher_.getSettings();
  setting.max_correspondence_distance =
      config_.icp_refine_max_correspondence_distance;
  setting.max_iterations = 3;
  setting.num_threads = 1;
  setting.type = small_gicp::RegistrationSetting::PLANE_ICP;
  const double variance = std::pow(config_.gicp_downsampling_resolution, 2);
  std::vector<std::pair<double, std::size_t>> ranked;
  for (std::size_t i = 0; i < poses.size(); ++i) {
    const auto fit = registration_detail::align(target.plane_levels.front(),
                                                coarse, poses[i], setting);
    const double score =
        fit.num_inliers / (coarse.size() + fit.error / variance);
    if (score > 0)
      ranked.emplace_back(-score, i);
  }
  std::sort(ranked.begin(), ranked.end());
  const double shortlist_ms =
      std::chrono::duration<double, std::milli>(Clock::now() - shortlist)
          .count();
  cost.alignments += poses.size();
  cost.align_ms += shortlist_ms;
  VLOG(1) << "[Reloc/GravitySearch] correlation_ms=" << correlation_ms
          << " probes=" << poses.size() << " probe_ms=" << shortlist_ms;
  if (ranked.size() > kRelocMaxBasinCount) {
    std::size_t keep = kRelocMaxBasinCount;
    while (keep < ranked.size() &&
           -ranked[keep].first * config_.reloc_ambiguity_min_ratio >= -ranked.front().first)
      ++keep;
    if (keep > kRelocMaxBasinCount) {
      std::set<int64_t> anchors;
      for (std::size_t i = 0; i < keep; ++i)
        anchors.insert(findNearestKeyframe(poses[ranked[i].second]));
      if (anchors.count(-1) || anchors.size() > kRelocMaxBasinCount)
        return {};
    }
    ranked.resize(keep);
  }
  std::vector<RelocHypothesis> hypotheses;
  for (const auto &entry : ranked) {
    const auto align_start = Clock::now();
    const auto match = matcher_.alignPrepared(target, observation.registration,
                                              poses[entry.second]);
    cost.align_ms +=
        std::chrono::duration<double, std::milli>(Clock::now() - align_start)
            .count();
    ++cost.alignments;
    ++cost.seed_initializations;
    if (!evaluateRelocMatchQuality(match, config_).accepted) {
      ++cost.rejected_alignments;
      continue;
    }
    const auto &pose = match.T_target_source;
    if (std::any_of(hypotheses.begin(), hypotheses.end(), [&](const auto &h) {
          const Eigen::Isometry3d delta =
              pose.inverse() * h.T_map_odom * odom_pose;
          return delta.translation().norm() <
                     config_.gicp_downsampling_resolution &&
                 Eigen::AngleAxisd(delta.linear()).angle() < 0.1;
        }))
      continue;
    const auto anchor = findNearestKeyframe(pose);
    if (anchor < 0)
      continue;
    auto prepared = std::make_shared<PreparedRelocTarget>(
        target_provider_->getTarget(makeRelocTargetRequest(anchor)));
    cost.target_build_ms += prepared->metrics.target_build_ms;
    cost.target_prepare_ms += prepared->metrics.target_prepare_ms;
    cost.target_builds += prepared->metrics.target_builds;
    cost.target_preparations += prepared->metrics.target_preparations;
    cost.cache_hits += prepared->metrics.cache_hit;
    cost.cache_misses += prepared->metrics.cache_miss;
    if (!prepared->valid())
      continue;
    const auto visibility_start = Clock::now();
    const auto visibility = evaluatePreparedVisibilityConsistency(
        *prepared->visibility_target, observation.visibility, pose,
        prepared->visibility_indices.get(),
        prepared->structure_confidence.get());
    ++cost.visibility_evaluations;
    cost.visibility_ms += std::chrono::duration<double, std::milli>(
                              Clock::now() - visibility_start)
                              .count();
    if (!visibility.valid || visibility.evidence_log_odds <= 0.)
      continue;

    auto &hyp = hypotheses.emplace_back();
    hyp.geometry_proposal = true;
    hyp.T_map_odom = pose * odom_pose.inverse();
    hyp.seed_match_id = hyp.last_match_id = anchor;
    hyp.recordRegistration(match);
    hyp.current_registration_target = std::move(prepared);
    hyp.cumulative_log_likelihood = computeRelocLogLikelihood({}, match);
    hyp.num_updates = hyp.converged_updates = hyp.visibility_updates = 1;
    hyp.visibility_consistency_sum = visibility.consistency_ratio;
    hyp.visibility_evidence_sum = visibility.evidence_log_odds;
  }
  return hypotheses;
}
}
