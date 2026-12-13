#include "n3mapping/relocalization_place_index.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <tuple>

namespace n3mapping {
void RelocalizationPlaceIndex::prepare(
    const RHPDPlaceCache &cached_frames,
    DescriptorSearchPerformance *performance,
    const RelocalizationPlaceCatalog *cached_catalog) {
  if (!config_.rhpd_enabled)
    return;
  const auto revision = keyframe_manager_.revision();
  if (revision == view_revision_ && !views_.empty())
    return;
  DescriptorPhaseTimer timer(performance ? &performance->index_rebuild
                                         : nullptr);
  const auto keyframes = keyframe_manager_.getAllKeyframes();
  if (revision.generation != frame_rhpd_revision_.generation ||
      revision.structure_revision != frame_rhpd_revision_.structure_revision) {
    RHPDPlaceCache updated;
    for (const auto &keyframe : keyframes) {
      if (!keyframe || !keyframe->cloud || keyframe->cloud->empty())
        continue;
      const auto cached = cached_frames.find(keyframe->id);
      if (cached != cached_frames.end()) {
        updated.emplace(*cached);
        if (performance)
          ++performance->cached_frames;
      } else {

        auto place = std::make_shared<const RHPDPlace>(
            descriptor_.compute(keyframe->cloud));
        if (!place->isZero())
          updated.emplace(keyframe->id, std::move(place));
      }
    }
    frames_.swap(updated);
    frame_rhpd_revision_ = revision;
    frame_rhpd_indexed_keyframes_ = keyframes.size();
    if (performance)
      performance->indexed_keyframes += frames_.size();
  }
  const auto& manager = loop_detector_.getRHPDManager();
  const auto submaps = manager.snapshot();
  RHPDHeadingCache headings;
  for (const auto &[id, heading] : loop_detector_.getDescriptors())
    headings.emplace(id, heading);
  const auto catalog =
      cached_catalog ? *cached_catalog
                     : compileRelocalizationPlaceCatalog(
                           config_, keyframes, frames_, submaps, headings);
  std::map<int64_t, Eigen::Vector3d> positions;
  for (const auto& keyframe : keyframes)
    positions.emplace(keyframe->id, keyframe->pose_optimized.translation());
  views_.clear();
  views_.reserve(keyframes.size());
  place_count_ = catalog.size();
  for (const auto &members : catalog) {
    for (const auto id : members) {
      const auto frame = frames_.find(id);
      const auto submap = submaps.find(id);
      const auto heading = headings.find(id);
      View view{id, positions.at(id), frame == frames_.end() ? nullptr : frame->second,
                submap == submaps.end() ? nullptr : submap->second,
                heading == headings.end() ? nullptr : heading->second, {}, {}};
      if (view.frame) view.frame_coarse = manager.makeCoarseKey(*view.frame);
      if (view.submap) view.submap_coarse = manager.makeCoarseKey(*view.submap);
      views_.push_back(std::move(view));
    }
  }
  std::sort(views_.begin(), views_.end(), [](const View& a, const View& b) { return a.id < b.id; });
  view_revision_ = revision;
}

}
