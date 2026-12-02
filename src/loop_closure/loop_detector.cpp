#include <map>
#include <chrono>
#include "../mapping/causal_submap.h"
#include "n3mapping/keyframe_manager.h"

#include "n3mapping/loop_detector.h"
#include "../third_party/KDTreeVectorOfVectorsAdaptor.h"

#include <algorithm>
#include <cmath>
#include <iterator>
#include <limits>
#include <utility>

#include <glog/logging.h>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {
using KeyMat = std::vector<std::vector<float>>;
using InvKeyTree = KDTreeVectorOfVectorsAdaptor<KeyMat, float>;
double wrapYaw(double yaw) {
    while (yaw >= M_PI) yaw -= 2.0 * M_PI;
    while (yaw < -M_PI) yaw += 2.0 * M_PI;
    return yaw;
}
}

namespace n3mapping {

std::vector<double> buildDescriptorYawHypotheses(
    const LoopCandidate& candidate, const Config& config) {
    std::vector<double> yaws;
    const auto append_unique = [&](double yaw) {
        const double wrapped = wrapYaw(yaw);
        const bool duplicate = std::any_of(
            yaws.begin(), yaws.end(), [&](double existing) {
                return std::abs(wrapYaw(existing - wrapped)) < kDescriptorYawMergeTolerance;
            });
        if (!duplicate) yaws.push_back(wrapped);
    };

    double heading_phase = 0.0;
    if (config.rhpd_use_heading_yaw && candidate.fromHeading() &&
        std::isfinite(candidate.heading_distance)) {
        const double sector_rad =
            2.0 * M_PI / static_cast<double>(std::max(4, config.heading_num_sectors));

        const double base_yaw = -static_cast<double>(candidate.yaw_diff_rad);
        heading_phase = base_yaw;
        append_unique(base_yaw);
        append_unique(base_yaw - sector_rad);
        append_unique(base_yaw + sector_rad);
    }
    if (candidate.fromRHPD() || yaws.empty()) {
        const int count = std::max(1, config.rhpd_yaw_hypotheses);

        for (int i = 0; i < count; ++i) {
            append_unique(heading_phase + 2.0 * M_PI * static_cast<double>(i) /
                          static_cast<double>(count));
        }
    }
    return yaws;
}

LoopDetector::LoopDetector(const Config& config)
    : config_(config), rhpd_manager_(rhpdParamsFromConfig(config)) {}

namespace {
Keyframe::PointCloudT::Ptr placeDescriptorCloud(
    const Config& config, const KeyframeManager& manager, const Keyframe& frame) {
    auto cloud = config.rhpd_submap_kf_radius > 0
        ? manager.buildCausalSubmapInRootFrame(
              frame.id, config.rhpd_submap_kf_radius, frame.id,
              KeyframeManager::PoseSource::OptimizedWithinSession)
        : frame.cloud;
    if (!cloud || cloud->empty()) cloud = frame.cloud;
    return maybeVoxelizeRhpdCloud(cloud, config.rhpd_submap_voxel_size);
}
}

void LoopDetector::restoreMapDescriptors(
    const KeyframeManager& manager, const RHPDPlaceCache& submaps,
    const std::map<int64_t, RHPDHeadingPtr>& headings) {
    const auto started = std::chrono::steady_clock::now();
    const auto keyframes = manager.getAllKeyframes();
    size_t cached = 0;
    for (const auto& kf : keyframes) {
        const auto heading = headings.find(kf->id);
        if (heading != headings.end()) addDescriptor(kf->id, heading->second);
        else addDescriptor(kf->id, kf->cloud);
        const auto submap = submaps.find(kf->id);
        if (submap != submaps.end()) {
            rhpd_manager_.add(kf->id, *submap->second);
            ++cached;
        } else {
            addRHPD(kf->id, placeDescriptorCloud(config_, manager, *kf));
        }
    }
    LOG(INFO) << "[MapDescriptors] keyframes=" << keyframes.size()
              << " cached_submaps=" << cached << " cached_headings=" << headings.size()
              << " wall_ms=" << std::chrono::duration<double, std::milli>(
                     std::chrono::steady_clock::now() - started).count();
}

void LoopDetector::refreshMapDescriptors(const KeyframeManager& manager,
                                          const std::set<int64_t>& changed_clouds) {
    std::set<int64_t> affected = changed_clouds;
    for (const auto id : changed_clouds) {
        const auto session = manager.getKeyframe(id)->session_id;
        for (int offset = 1; offset <= config_.rhpd_submap_kf_radius; ++offset) {
            const auto frame = manager.getKeyframe(id + offset);
            if (frame && frame->is_from_loaded_map && frame->session_id == session)
                affected.insert(frame->id);
        }
    }
    for (const auto id : affected) {
        const auto frame = manager.getKeyframe(id);
        const auto heading = computeHeading(frame->cloud);
        const auto descriptor = computeRHPD(placeDescriptorCloud(config_, manager, *frame));
        std::lock_guard<std::mutex> lock(mutex_);
        addDescriptorUnlocked(id, heading, true);
        rhpd_manager_.add(id, descriptor, true);
    }
}

RHPDHeadingPtr LoopDetector::computeHeading(const PointCloudT::Ptr& cloud) {
    return rhpd_manager_.computeHeading(cloud);
}

RHPDescriptor::Features LoopDetector::computeFeatures(const PointCloudT::Ptr& cloud) const {
    return rhpd_manager_.computeWithHeading(cloud);
}

void LoopDetector::addFeatures(int64_t keyframe_id, const PointCloudT::Ptr& cloud) {
    const auto features = computeFeatures(cloud);
    std::lock_guard<std::mutex> lock(mutex_);
    if (isHeadingShapeValid(features.heading))
        addDescriptorUnlocked(keyframe_id, features.heading);
    rhpd_manager_.add(keyframe_id, features.place);
}

RHPDHeadingPtr LoopDetector::addDescriptor(int64_t id, const PointCloudT::Ptr& cloud) {
    if (!cloud || cloud->empty()) return RHPDHeadingPtr();
    std::lock_guard<std::mutex> lock(mutex_);
    const RHPDHeadingPtr descriptor = computeHeading(cloud);
    if (!isHeadingShapeValid(descriptor)) return RHPDHeadingPtr();
    addDescriptorUnlocked(id, descriptor);
    return descriptors_[id_to_index_.at(id)];
}

void LoopDetector::addDescriptor(int64_t id, const RHPDHeadingPtr& descriptor) {
    if (!descriptor) return;
    std::lock_guard<std::mutex> lock(mutex_);
    if (!isHeadingShapeValid(descriptor)) {
        LOG(WARNING) << "[LoopDetector] Skip incompatible RHPD heading for keyframe "
                     << id << ": got " << descriptor->rings * RHPDHeadingParams::channels << "x" << descriptor->sectors
                     << ", expected " << getRHPDParams().heading.rows() << "x" << getRHPDParams().heading.sectors;
        return;
    }
    addDescriptorUnlocked(id, descriptor);
}

void LoopDetector::addDescriptorUnlocked(int64_t id, const RHPDHeadingPtr& descriptor,
                                         bool replace) {
    const auto existing = id_to_index_.find(id);
    if (existing != id_to_index_.end()) {
        if (replace) descriptors_[existing->second] = descriptor;
        else LOG(WARNING) << "[LoopDetector] Duplicate RHPD heading id " << id
                          << ", keeping existing descriptor.";
        return;
    }
    id_to_index_[id] = descriptors_.size();
    index_to_id_.push_back(id);
    descriptors_.push_back(descriptor);
}

std::vector<LoopCandidate> LoopDetector::detectLoopCandidates(
    int64_t query_id, const std::map<int64_t, Keyframe::Ptr>& keyframes,
    const MatchFilter& accept_match, const MatchFilter& within_work_bound) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto candidates = rankLoopCandidates(query_id, keyframes, accept_match);
    if (within_work_bound &&
        std::none_of(candidates.begin(), candidates.end(), [&](const auto& candidate) {
            return within_work_bound(candidate.match_id);
        })) {

        const auto usable = rankLoopCandidates(query_id, keyframes, [&](int64_t id) {
            return (!accept_match || accept_match(id)) && within_work_bound(id);
        });
        if (!usable.empty()) candidates.push_back(usable.front());
    }
    return candidates;
}

std::unordered_map<int64_t, double> LoopDetector::eligiblePathsToQuery(
    const std::map<int64_t, Keyframe::Ptr>& keyframes,
    std::map<int64_t, Keyframe::Ptr>::const_iterator query) const {
    const auto& query_frame = *query->second;
    Eigen::Vector3d next_position = query_frame.pose_odom.translation();
    double path_length_m = 0.0;
    std::unordered_map<int64_t, double> eligible;
    for (auto it = std::make_reverse_iterator(query); it != keyframes.rend(); ++it) {
        const auto& [id, frame] = *it;
        if (!frame) continue;
        if (frame->session_id != query_frame.session_id) {
            eligible.emplace(id, 0.0);
            continue;
        }
        const Eigen::Vector3d position = frame->pose_odom.translation();
        path_length_m += (next_position - position).norm();
        next_position = position;
        if (path_length_m >= config_.loop_min_path_length_m) {
            eligible.emplace(id, path_length_m);
        }
    }
    return eligible;
}

std::vector<LoopCandidate> LoopDetector::rankLoopCandidates(
    int64_t query_id, const std::map<int64_t, Keyframe::Ptr>& keyframes,
    const MatchFilter& accept_match) {
    std::vector<LoopCandidate> candidates;

    auto it = id_to_index_.find(query_id);
    if (it == id_to_index_.end()) return candidates;
    const auto query = keyframes.find(query_id);
    if (query == keyframes.end() || !query->second) return candidates;
    const size_t query_index = it->second;
    const auto paths = eligiblePathsToQuery(keyframes, query);
    const auto accept_candidate = [&](int64_t id) {
        return paths.count(id) && (!accept_match || accept_match(id));
    };

    const RHPDHeadingPtr& query_desc = descriptors_[query_index];
    const bool heading_query_available = static_cast<bool>(query_desc);

    if (config_.rhpd_enabled && rhpd_manager_.size() > 0) {
        RHPDPlace query_rhpd;
        if (rhpd_manager_.get(query_id, &query_rhpd) && !query_rhpd.isZero()) {
            const int preselect = std::max(config_.rhpd_num_candidates * 3, config_.heading_num_candidates * 4);

            auto accept_rhpd = [&](int64_t id) {
                const auto match = id_to_index_.find(id);
                return match != id_to_index_.end() && match->second < query_index &&
                    accept_candidate(id);
            };
            auto rhpd_hits = rhpd_manager_.searchFiltered(
                query_rhpd, std::max(1, preselect), config_.rhpd_preselect_candidates, accept_rhpd);
            std::vector<LoopCandidate> ranked;
            ranked.reserve(rhpd_hits.size());

            int rhpd_rank = 0;
            for (const auto& [match_id, rhpd_dist] : rhpd_hits) {
                auto mit = id_to_index_.find(match_id);
                if (mit == id_to_index_.end()) continue;
                const size_t match_index = mit->second;
                LoopCandidate candidate;
                candidate.query_id = query_id;
                candidate.match_id = match_id;
                candidate.path_length_m = paths.at(match_id);
                candidate.rhpd_distance = rhpd_dist;
                candidate.source_flags = LoopCandidate::SOURCE_RHPD;
                candidate.candidate_source = LoopCandidate::Source::RhpdPrimary;
                candidate.rhpd_rank = rhpd_rank++;

                const bool heading_match_available = match_index < descriptors_.size() && static_cast<bool>(descriptors_[match_index]);
                if (config_.rhpd_use_heading_yaw && heading_query_available && heading_match_available) {
                    auto [heading_dist, yaw_shift] = computeDistance(query_desc, descriptors_[match_index]);
                    candidate.heading_distance = heading_dist;
                    candidate.yaw_diff_rad = static_cast<float>(yaw_shift) *
                        static_cast<float>(getRHPDParams().heading.sectorAngleDeg()) * static_cast<float>(M_PI / 180.0);
                    candidate.source_flags |= LoopCandidate::SOURCE_HEADING;
                    candidate.heading_rank = -1;
                    if (config_.heading_aux_veto_enabled && heading_dist > config_.heading_aux_veto_threshold) {
                        continue;
                    }
                }

                const double rhpd_norm = rhpd_dist / std::max(1e-6, config_.rhpd_dist_threshold);
                const double heading_norm = candidate.fromHeading() && std::isfinite(candidate.heading_distance)
                    ? candidate.heading_distance / std::max(1e-6, config_.heading_aux_veto_threshold)
                    : 0.0;
                candidate.fused_score =
                    config_.rhpd_primary_weight * rhpd_norm + config_.heading_aux_weight * heading_norm;
                candidate.descriptor_score = 1.0 / (1.0 + candidate.fused_score);
                ranked.push_back(candidate);
            }

            std::sort(ranked.begin(), ranked.end(),
                      [](const LoopCandidate& a, const LoopCandidate& b) {
                          if (a.fused_score != b.fused_score) return a.fused_score < b.fused_score;
                          return a.rhpd_distance < b.rhpd_distance;
                      });

            const int keep = std::min(config_.rhpd_num_candidates, static_cast<int>(ranked.size()));
            for (int i = 0; i < keep; ++i) {
                ranked[i].fused_rank = i;
                candidates.push_back(ranked[i]);
            }
            if (!candidates.empty()) {
                VLOG(1) << "[Loop/RHPDPrimary] query=" << query_id
                        << " kept=" << candidates.size()
                        << " top_match=" << candidates.front().match_id
                        << " rhpd=" << candidates.front().rhpd_distance
                        << " heading=" << candidates.front().heading_distance
                        << " yaw=" << candidates.front().yaw_diff_rad;
                return candidates;
            }
        }
    }

    const auto& query_ringkey_vec = descriptors_[query_index]->ring_key;

    KeyMat search_keys;
    std::vector<size_t> search_indices;
    const auto capacity = std::min(query_index, paths.size());
    search_keys.reserve(capacity);
    search_indices.reserve(capacity);
    for (size_t i = 0; i < query_index; ++i) {
        if (!accept_candidate(index_to_id_[i])) {
            continue;
        }
        search_keys.push_back(descriptors_[i]->ring_key);
        search_indices.push_back(i);
    }
    if (search_keys.empty()) return candidates;
    int tree_dim = getRHPDParams().heading.rows();
    InvKeyTree search_tree(tree_dim, search_keys, 10);

    constexpr size_t NUM_CANDIDATES_FROM_TREE = 20;
    size_t num_search = std::min(NUM_CANDIDATES_FROM_TREE, search_keys.size());
    std::vector<size_t> knn_indices(num_search);
    std::vector<float>  knn_dists(num_search);
    nanoflann::KNNResultSet<float> result_set(num_search);
    result_set.init(knn_indices.data(), knn_dists.data());
    search_tree.index->findNeighbors(result_set, query_ringkey_vec.data(),
                                     nanoflann::SearchParams(10));

    if (num_search > 0) {
        VLOG(1) << "[Heading] query=" << query_id
                << " eligible=" << search_keys.size()
                << " kd_top1_idx=" << index_to_id_[search_indices[knn_indices[0]]]
                << " kd_top1_L2=" << knn_dists[0];
    }

    std::vector<std::tuple<double, int, size_t>> refined_candidates;
    refined_candidates.reserve(num_search);

    for (size_t k = 0; k < num_search; ++k) {
        if (knn_indices[k] >= search_indices.size()) continue;
        size_t match_index = search_indices[knn_indices[k]];
        auto [dist, yaw_shift] = computeDistance(query_desc, descriptors_[match_index]);
        refined_candidates.emplace_back(dist, yaw_shift, match_index);
    }

    std::sort(refined_candidates.begin(), refined_candidates.end(),
              [](const auto& a, const auto& b) { return std::get<0>(a) < std::get<0>(b); });

    if (!refined_candidates.empty()) {
        VLOG(1) << "[Heading] query=" << query_id
                << " refined_top1_match=" << index_to_id_[std::get<2>(refined_candidates[0])]
                << " refined_top1_dist=" << std::get<0>(refined_candidates[0])
                << " threshold=" << config_.heading_dist_threshold;
    }

    int num_candidates = std::min(config_.heading_num_candidates,
                                  static_cast<int>(refined_candidates.size()));
    for (int i = 0; i < num_candidates; ++i) {
        double dist = std::get<0>(refined_candidates[i]);
        int yaw_shift = std::get<1>(refined_candidates[i]);
        size_t match_index = std::get<2>(refined_candidates[i]);

        LoopCandidate candidate;
        candidate.query_id = query_id;
        candidate.match_id = index_to_id_[match_index];
        candidate.path_length_m = paths.at(candidate.match_id);
        candidate.heading_distance = dist;
        candidate.rhpd_distance = std::numeric_limits<double>::max();
        candidate.yaw_diff_rad = static_cast<float>(yaw_shift) *
            static_cast<float>(getRHPDParams().heading.sectorAngleDeg()) * static_cast<float>(M_PI / 180.0);
        candidate.source_flags = LoopCandidate::SOURCE_HEADING;
        candidate.candidate_source = LoopCandidate::Source::HeadingFallback;
        candidate.fused_score = dist;
        candidate.descriptor_score = 1.0 / (1.0 + dist / std::max(1e-6, config_.heading_dist_threshold));
        candidate.fused_rank = i;
        candidate.heading_rank = i;
        candidates.push_back(candidate);
    }
    return candidates;
}

std::vector<std::pair<int64_t, RHPDHeadingPtr>> LoopDetector::getDescriptors() const {
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<std::pair<int64_t, RHPDHeadingPtr>> result;
    result.reserve(descriptors_.size());
    for (size_t i = 0; i < descriptors_.size(); ++i) result.emplace_back(index_to_id_[i], descriptors_[i]);
    return result;
}

bool LoopDetector::isHeadingShapeValid(const RHPDHeadingPtr& descriptor) const {
    return descriptor &&
           descriptor->rings * RHPDHeadingParams::channels == getRHPDParams().heading.rows() &&
           descriptor->sectors == getRHPDParams().heading.sectors;
}

void LoopDetector::swapWith(LoopDetector& other) {
    if (this == &other) return;
    std::lock(mutex_, other.mutex_);
    std::lock_guard<std::mutex> lock_this(mutex_, std::adopt_lock);
    std::lock_guard<std::mutex> lock_other(other.mutex_, std::adopt_lock);
    using std::swap;
    swap(config_, other.config_);
    rhpd_manager_.swapWith(other.rhpd_manager_);
    swap(id_to_index_, other.id_to_index_);
    swap(index_to_id_, other.index_to_id_);
    swap(descriptors_, other.descriptors_);
}

size_t LoopDetector::size() const { std::lock_guard<std::mutex> lock(mutex_); return descriptors_.size(); }

void LoopDetector::clear() {
    std::lock_guard<std::mutex> lock(mutex_);
    id_to_index_.clear(); index_to_id_.clear(); descriptors_.clear();
    rhpd_manager_.clear();
}

std::pair<int, int> LoopDetector::getDescriptorDimensions() const {
    return { getRHPDParams().heading.rows(), getRHPDParams().heading.sectors };
}

RHPDHeadingPtr LoopDetector::getDescriptor(int64_t keyframe_id) const {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = id_to_index_.find(keyframe_id);
    return (it != id_to_index_.end()) ? descriptors_[it->second] : RHPDHeadingPtr();
}

std::pair<double, int> LoopDetector::computeDistance(const RHPDHeadingPtr& sc1, const RHPDHeadingPtr& sc2) {
    if (!isHeadingShapeValid(sc1) || !isHeadingShapeValid(sc2)) return {1.0, 0};
    return matchRHPDHeading(*sc1, *sc2, getRHPDParams().heading);
}

RHPDPlace LoopDetector::computeRHPD(const PointCloudT::Ptr& cloud) const {
    return rhpd_manager_.compute(cloud);
}

RHPDPlace LoopDetector::addRHPD(int64_t kf_id, const PointCloudT::Ptr& cloud) {
    std::lock_guard<std::mutex> lock(mutex_);
    return rhpd_manager_.addCloud(kf_id, cloud);
}

}
