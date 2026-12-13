#include "n3mapping/localization_atlas.h"
#include "n3mapping/visibility_consistency.h"
#include "../mapping/spherical_depth_bins.h"
#include "../registration/spatial_point_blocks.h"

#include <array>
#include <chrono>
#include <map>
#include <glog/logging.h>

namespace n3mapping {

void LocalizationAtlas::prepareStructureConfidence(const std::vector<Keyframe::Ptr>& keyframes) {
    const auto start = std::chrono::steady_clock::now();
    using Evidence = SphericalDepthBins::Evidence;
    struct Votes {
        int hits = 0;
        int passes = 0;
        Evidence current = Evidence::Unknown;
    };
    std::map<std::array<int, 3>, std::vector<Keyframe::Ptr>> views;
    for (const auto& frame : keyframes) {
        if (!frame || !frame->isValid()) continue;
        const Eigen::Vector3i cell =
            (frame->pose_optimized.translation() / kRelocViewpointRadius).array().floor().cast<int>();
        views[{cell.x(), cell.y(), cell.z()}].push_back(frame);
    }

    const double min_range = visibilityOptionsFromConfig(config_).range_min_m;
    const double max_range = config_.continuation_penetration_max_range_m;
    const SphericalDepthBins bins(config_.continuation_penetration_resolution_deg);
    std::vector<Votes> votes(global_map_->size());
    std::vector<std::size_t> touched;
    for (const auto& view : views) {
        for (const auto& frame : view.second) {
            const auto depths = bins.project(*frame->cloud, min_range, max_range);
            const auto sensor_from_map = frame->pose_optimized.inverse();
            blocks_->forEachCandidate(frame->pose_optimized.translation(), max_range * max_range,
                [&](std::size_t i) {
                    auto& vote = votes[i].current;
                    if (vote == Evidence::Hit) return;
                    const Eigen::Vector3d p =
                        sensor_from_map * (*global_map_)[i].getVector3fMap().cast<double>();
                    const double r2 = p.squaredNorm();
                    if (r2 < min_range * min_range || r2 > max_range * max_range) return;
                    const auto next = bins.evidence(depths, p, std::sqrt(r2),
                                                    config_.continuation_penetration_margin_m);
                    if (next == Evidence::Unknown) return;
                    if (vote == Evidence::Unknown) touched.push_back(i);
                    vote = next;
                });
        }
        for (auto i : touched) {
            auto& v = votes[i];
            if (v.current == Evidence::Hit) ++v.hits;
            else ++v.passes;
            v.current = Evidence::Unknown;
        }
        touched.clear();
    }

    auto weights = std::make_shared<std::vector<std::uint8_t>>();
    std::size_t discounted = 0;
    for (std::size_t i = 0; i < votes.size(); ++i) {
        const auto& v = votes[i];
        if (std::min(v.hits, v.passes) < config_.continuation_penetration_min_views) continue;
        if (weights->empty()) weights->resize(votes.size(), 255);
        (*weights)[i] = std::lround(255.0 * (1 + v.hits) / (1 + v.hits + v.passes));
        ++discounted;
    }
    structure_confidence_ = std::move(weights);
    LOG(INFO) << "[Reloc/StructureConfidence] viewpoints=" << views.size()
              << " points=" << votes.size() << " downweighted=" << discounted
              << " wall_ms=" << std::chrono::duration<double, std::milli>(
                     std::chrono::steady_clock::now() - start).count();
}

}
