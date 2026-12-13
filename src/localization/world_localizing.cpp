#include "n3mapping/world_localizing.h"
#include "n3mapping/global_map_cache.h"
#include "n3mapping/tracking_target_cache.h"
#include "n3mapping/async_log.h"

#include <cmath>
#include <glog/logging.h>

namespace n3mapping {
WorldLocalizing::WorldLocalizing(const Config &config,
                                 KeyframeManager &keyframe_manager,
                                 LoopDetector &loop_detector,
                                 PointCloudMatcher &matcher)
    : config_(config), keyframe_manager_(keyframe_manager),
      matcher_(matcher),
      query_builder_(config_),
      place_index_(config_, keyframe_manager_, loop_detector),
      localization_atlas_(
          std::make_unique<LocalizationAtlas>(config_, matcher_)),
      target_provider_(
          makeRelocTargetProvider(config_, matcher_, *localization_atlas_)),
      candidate_evaluator_(config_, keyframe_manager_, matcher_,
                           *target_provider_),
      decision_policy_(config_), debug_emitter_(config_),
      reloc_map_cache_(pcl::make_shared<PointCloudT>()),
      reloc_map_cached_keyframes_(0),
      tracking_targets_(std::make_unique<TrackingTargetCache>(
          config_, keyframe_manager_, matcher_)),
      is_relocalized_(false), has_ever_relocalized_(false),
      T_map_odom_(Eigen::Isometry3d::Identity()), last_matched_id_(-1),
      relocalization_seed_id_(-1),
      last_odom_pose_(Eigen::Isometry3d::Identity()),
      consecutive_track_failures_(0) {
}

WorldLocalizing::~WorldLocalizing() = default;

bool WorldLocalizing::isRelocalized() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return is_relocalized_;
}

Eigen::Isometry3d WorldLocalizing::getMapToOdomTransform() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return T_map_odom_;
}

void WorldLocalizing::rebaseMapToOdomTransform(const Eigen::Isometry3d& correction) {
  std::lock_guard<std::mutex> lock(mutex_);
  T_map_odom_ = correction * T_map_odom_;
  remaining_map_shift_ = correction.linear() * remaining_map_shift_;
  if (directional_proposal_)
    *directional_proposal_ = correction.linear() * *directional_proposal_;
}

void WorldLocalizing::resetLocalizationState() {
  std::lock_guard<std::mutex> lock(mutex_);
  resetTrackingStateLocked();
  releaseSearchPreparation();
}

void WorldLocalizing::resetTrackingStateLocked() {
  is_relocalized_ = false;
  has_ever_relocalized_ = false;
  T_map_odom_ = Eigen::Isometry3d::Identity();
  remaining_map_shift_.setZero();
  directional_proposal_.reset();
  last_matched_id_ = -1;
  relocalization_seed_id_ = -1;
  last_odom_pose_ = Eigen::Isometry3d::Identity();
  consecutive_track_failures_ = 0;
  query_builder_.reset();
  hypothesis_manager_.reset();
}

void WorldLocalizing::releaseSearchPreparation() {
  search_offset_ = 0;
  relocalization_queries_ = 0;
  candidate_evaluator_.clear();
  target_provider_->clear();
  reloc_map_cache_ = pcl::make_shared<PointCloudT>();
  reloc_map_cached_keyframes_ = 0;
  reloc_map_revision_ = {};
}

void WorldLocalizing::clearFreeSpaceReference() {
  free_space_grid_ = FreeSpaceGrid();
  free_space_grid_keyframes_ = 0;
  free_space_grid_revision_ = {};
  free_space_grid_failed_ = false;
}

void WorldLocalizing::notifyMapReplaced() {
  std::lock_guard<std::mutex> lock(mutex_);
  resetTrackingStateLocked();

  place_index_.resetMapDerivedState();
  releaseSearchPreparation();
  clearFreeSpaceReference();
  tracking_targets_->clearMap();
  localization_atlas_->clear();
}

void WorldLocalizing::reset() { resetLocalizationState(); }

WorldLocalizing::WorldLocalizingCacheDiagnostics
WorldLocalizing::cacheDiagnostics() const {
  std::lock_guard<std::mutex> lock(mutex_);
  WorldLocalizingCacheDiagnostics d;
  d.atlas_loaded = localization_atlas_->loaded();
  d.frame_rhpd_indexed_keyframes = place_index_.indexedKeyframes();
  d.reloc_map_cached_keyframes = reloc_map_cached_keyframes_;
  d.free_space_grid_keyframes = free_space_grid_keyframes_;
  d.free_space_grid_valid = free_space_grid_.valid();
  d.free_space_grid_failed = free_space_grid_failed_;
  const auto target_diag = target_provider_->diagnostics();
  d.reloc_target_cache_hits = target_diag.cache_hits;
  d.reloc_target_cache_misses = target_diag.cache_misses;
  d.reloc_target_cache_bytes = target_diag.cache_total_bytes;
  d.reloc_target_cache_entries = target_diag.cache_entries;
  const auto tracking = tracking_targets_->diagnostics();
  d.localization_target_cache_hits = tracking.local_hits;
  d.localization_target_cache_misses = tracking.local_misses;
  d.localization_target_cache_bytes = tracking.local_bytes;
  d.localization_target_cache_entries = tracking.local_entries;
  d.loaded_map_target_cache_hits = tracking.loaded_hits;
  d.loaded_map_target_cache_misses = tracking.loaded_misses;
  d.loaded_map_target_cache_entries = tracking.loaded_entries;
  return d;
}

void WorldLocalizing::setMapToOdomTransform(
    const Eigen::Isometry3d &T_map_odom) {
  std::lock_guard<std::mutex> lock(mutex_);
  T_map_odom_ = T_map_odom;
  remaining_map_shift_.setZero();
  directional_proposal_.reset();
  is_relocalized_ = true;
  has_ever_relocalized_ = true;
  relocalization_seed_id_ = -1;
  query_builder_.reset();
  hypothesis_manager_.reset();
  releaseSearchPreparation();
}

int64_t WorldLocalizing::getLastMatchedKeyframeId() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return last_matched_id_;
}

void WorldLocalizing::installOptimizedReference(
    LocalizationAtlas& atlas, const Eigen::Isometry3d& correction) {
  std::lock_guard<std::mutex> lock(mutex_);
  localization_atlas_->swapData(atlas);
  reference_atlas_indices_.clear();
  if (localization_atlas_->loaded()) {
    tracking_targets_->installLoadedReference(
        localization_atlas_->globalMap(), localization_atlas_->preparedTarget(),
        localization_atlas_->visibilityBlocks());
  } else {
    tracking_targets_->clearMap();
  }
  loaded_atlas_revision_ = keyframe_manager_.revision();
  clearFreeSpaceReference();
  T_map_odom_ = correction * T_map_odom_;
  remaining_map_shift_.setZero();
  directional_proposal_.reset();
  query_builder_.reset();
  hypothesis_manager_.reset();
  releaseSearchPreparation();
  if (config_.reloc_free_space_enable) rebuildFreeSpaceGridIfNeeded();
}

bool WorldLocalizing::loadLocalizationAtlas(const std::string &map_path,
                                            std::string *error,
                                            LoopDetector* restore_descriptors,
                                            const std::string& map_sha256) {
  localization_atlas_->clear();
  clearFreeSpaceReference();
  reference_atlas_indices_.clear();
  target_provider_->clear();
  if (!config_.reloc_atlas_enable) {
    if (restore_descriptors) restore_descriptors->restoreMapDescriptors(keyframe_manager_);
    place_index_.prepare();
    return true;
  }
  const std::string atlas_path =
      config_.reloc_atlas_path.empty()
          ? LocalizationAtlas::defaultAtlasPath(map_path)
          : config_.reloc_atlas_path;
  LocalizationAtlasStats stats;
  std::string rebuild_reason;
  const bool auto_prepare = config_.reloc_atlas_path.empty();
  const bool loaded = map_sha256.empty()
      ? localization_atlas_->load(map_path, atlas_path, &stats, &rebuild_reason, auto_prepare)
      : localization_atlas_->loadForMapSha256(
          map_sha256, atlas_path, &stats, &rebuild_reason, auto_prepare);
  if (!loaded) {

    if (!auto_prepare) {
      if (error) *error = rebuild_reason;
      return false;
    }
    LogOperation rebuild("atlas_rebuild", atlas_path);
    logEvent("atlas_rebuild_required", "path=" + atlas_path + " reason=" + rebuild_reason);
    if (!localization_atlas_->compileAndSave(map_path, keyframe_manager_.getAllKeyframes(),
                                             atlas_path, true, &stats, error, map_sha256))
      return false;
    LOG(INFO) << "[LocalizationAtlas] Updated " << atlas_path
              << " global_map_ms=" << stats.global_map_ms
              << " prepare_ms=" << stats.prepare_ms
              << " descriptor_prepare_ms=" << stats.descriptor_prepare_ms
              << " serialize_ms=" << stats.serialize_ms;
    rebuild.succeed();
  }
  if (!localization_atlas_->structureConfidence())
    localization_atlas_->prepareStructureConfidence(keyframe_manager_.getAllKeyframes());
  DescriptorSearchPerformance index_cost;
  const auto *catalog = localization_atlas_->placeCatalog();
  if (catalog) {
    for (const auto &members : *catalog) {
      for (const auto id : members) {
        if (!keyframe_manager_.getKeyframe(id)) {
          if (error) *error = "atlas place catalog refers to an unknown keyframe";
          return false;
        }
      }
    }
  }
  if (restore_descriptors)
    restore_descriptors->restoreMapDescriptors(keyframe_manager_,
        localization_atlas_->submapDescriptors(), localization_atlas_->headingDescriptors());
  place_index_.prepare(localization_atlas_->frameDescriptors(), &index_cost, catalog);
  LOG(INFO) << "[Reloc/PlaceIndex] ready keyframes=" << place_index_.indexedKeyframes()
            << " retrieval_views=" << place_index_.indexedViews()
            << " compiled_places=" << (catalog ? catalog->size() : 0)
            << " cached_frames=" << index_cost.cached_frames
            << " cache_decode_ms=" << stats.descriptor_load_ms
            << " prepare_ms=" << index_cost.index_rebuild.wall_ms;
  tracking_targets_->installLoadedReference(
      localization_atlas_->globalMap(), localization_atlas_->preparedTarget(),
      localization_atlas_->visibilityBlocks());
  LOG(INFO) << "[LocalizationAtlas] Loaded " << atlas_path
            << " global_points=" << stats.global_point_count
            << " prepared_points=" << stats.prepared_point_count
            << " bytes=" << stats.sidecar_bytes << " load_ms=" << stats.load_ms
            << " kdtree_ms=" << stats.kdtree_ms
            << " paged_geometry=" << stats.paged_geometry
            << " mapped_load_ms=" << stats.mapped_load_ms
            << " free_space_load_ms=" << stats.free_space_load_ms;
  loaded_atlas_revision_ = keyframe_manager_.revision();
  if (config_.reloc_free_space_enable) {
    free_space_grid_ = localization_atlas_->takeFreeSpaceGrid();
    free_space_grid_revision_ = loaded_atlas_revision_;
    if (free_space_grid_.valid()) free_space_grid_keyframes_ = keyframe_manager_.size();
  }
  return true;
}

bool WorldLocalizing::localizationAtlasLoaded() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return localization_atlas_->loaded();
}

bool WorldLocalizing::compactLoadedKeyframeClouds() {
  std::lock_guard<std::mutex> lock(mutex_);
  if (!localization_atlas_->loaded()) return false;
  reference_atlas_indices_ = GlobalMapCache::observedVoxels(
      keyframe_manager_.getAllKeyframes(), *localization_atlas_->globalMap(),
      std::max(1e-3, config_.global_map_voxel_size));
  keyframe_manager_.releaseKeyframeClouds();
  return true;
}

WorldLocalizing::PointCloudT::ConstPtr WorldLocalizing::atlasGlobalMap() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return localization_atlas_->globalMap();
}

WorldLocalizing::PointCloudT::Ptr WorldLocalizing::compactKeyframeCloudInMap(int64_t id) const {
  const auto observed = reference_atlas_indices_.find(id);
  if (observed == reference_atlas_indices_.end() || observed->second.empty()) return {};
  auto cloud = pcl::make_shared<PointCloudT>();
  cloud->reserve(observed->second.size());
  const auto& global = *localization_atlas_->globalMap();
  for (const auto index : observed->second) cloud->push_back(global[index]);
  return cloud;
}

WorldLocalizing::PointCloudT::ConstPtr WorldLocalizing::keyframeCloudInMap(int64_t id) const {
  std::lock_guard<std::mutex> lock(mutex_);
  const auto frame = keyframe_manager_.getKeyframe(id);
  if (!frame) return {};
  if (frame->cloud) return keyframe_manager_.buildLocalSubmap(id, 0);
  return compactKeyframeCloudInMap(id);
}

std::string WorldLocalizing::atlasSourceMapSha256() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return localization_atlas_->mapSha256();
}

void WorldLocalizing::warmLoadedMapTrackingTarget(int64_t anchor_id) {
  if (anchor_id < 0) return;
  std::lock_guard<std::mutex> lock(mutex_);
  tracking_targets_->acquireLoaded(anchor_id);
}

LoadedMapVisibilityEvaluator WorldLocalizing::snapshotLoadedMapVisibility() const {
  std::lock_guard<std::mutex> lock(mutex_);
  if (!localization_atlas_->loaded()) return {};
  return [config = config_, map = localization_atlas_->globalMap(),
          blocks = localization_atlas_->visibilityBlocks()](
             const PointCloudT& query, const Eigen::Isometry3d& pose) {
    const auto target = LocalizationAtlas::cropGlobalMap(
        config, map, pose.translation(), blocks.get());
    if (!target) return VisibilityConsistencyResult{};
    return evaluateVisibilityConsistency(*target, query, pose, visibilityOptionsFromConfig(config));
  };
}

}
