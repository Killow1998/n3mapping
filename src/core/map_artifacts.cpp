#include "n3mapping/core/map_artifacts.h"
#include "n3mapping/async_log.h"
#include "n3mapping/config.h"
#include "n3mapping/core/n3mapping_core.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <json/json.h>
#include <vector>
#include "n3mapping/map_serializer.h"

namespace n3mapping {

MapArtifacts::MapArtifacts(const Config &config)
    : map_save_path_(config.map_save_path),
      save_global_map_(config.save_global_map_on_shutdown),
      mode_(parseCoreRunMode(config.mode)), cache_(config.global_map_voxel_size) {}

MapKeyframeSnapshot snapshotMapKeyframes(const N3MappingCore &core) {
  if (auto cloud = core.compactLocalizationCloud())
    return {{}, core.mapRevision(), std::move(cloud)};
  const auto keyframes = core.getAllKeyframes();
  std::vector<Keyframe::Ptr> snapshots;
  snapshots.reserve(keyframes.size());
  for (const auto &keyframe : keyframes) {
    auto snapshot = std::make_shared<Keyframe>();
    snapshot->id = keyframe->id;
    snapshot->timestamp = keyframe->timestamp;
    snapshot->pose_odom = keyframe->pose_odom;
    snapshot->pose_optimized = keyframe->pose_optimized;
    snapshot->cloud = keyframe->cloud;
    snapshot->is_from_loaded_map = keyframe->is_from_loaded_map;
    snapshots.push_back(std::move(snapshot));
  }
  return {std::move(snapshots), core.mapRevision(), {}};
}

bool MapArtifacts::save(N3MappingCore &core, std::string &error,
                        GlobalMapCache::PointCloudConstPtr &saved_cloud) {
  return save(core, error, save_global_map_ ? &saved_cloud : nullptr, {});
}

bool MapArtifacts::save(N3MappingCore &core, std::string &error,
                        GlobalMapCache::PointCloudConstPtr *saved_cloud,
                        const MapSaveProgress &progress) {
  if (!coreRunModeSavesMap(mode_)) {
    error = std::string("save_disabled_in_mode:") + coreRunModeName(mode_);
    return false;
  }
  const auto count = core.getAllKeyframes().size();
  if (progress) progress("preparing", 0, count);
  if (count == 0) {
    error = "no_keyframes";
    return false;
  }
  std::error_code directory_error;
  std::filesystem::create_directories(map_save_path_, directory_error);
  if (directory_error) {
    error = "create_map_directory_failed";
    return false;
  }
  if (!core.saveMap(map_save_path_ + "/n3map.pbstream", saved_cloud, progress)) {
    error = "save_pbstream_failed";
    return false;
  }
  return true;
}

bool MapArtifacts::saveRequested(N3MappingCore &core, std::mutex &data_mutex, std::string &error,
                                 const std::function<void(const std::string&)> &publish) {
  std::lock_guard<std::mutex> saving(manual_save_mutex_);
  using Clock = std::chrono::steady_clock;
  const auto start = Clock::now();
  auto last_update = start;
  std::size_t count = 0;
  std::vector<std::pair<std::string, double>> stage_starts;
  CoreRunMode mode;
  const auto report = [&](const char* next, std::size_t done, std::size_t total) {
    const auto now = Clock::now();
    const double elapsed = std::chrono::duration<double>(now - start).count();
    if (stage_starts.empty() || stage_starts.back().first != next) {
      stage_starts.emplace_back(next, elapsed);
    } else {
      const bool halfway = done > 0 && done == total / 2;
      if (!halfway && now - last_update < std::chrono::seconds(1)) return;
    }
    last_update = now;
    const auto& [stage, stage_start] = stage_starts.back();
    if (stage == "preparing") count = total;
    Json::Value event;
    event["type"] = "map_save_progress";
    event["stage"] = stage;
    event["elapsed_sec"] = static_cast<Json::UInt64>(elapsed);
    const double stage_elapsed = elapsed - stage_start;
    const bool has_rate = done > 0 && done < total;
    const double stage_left = has_rate ? stage_elapsed * (total - done) / done : 0.0;
    if (has_rate) {
      event["stage_eta_sec"] = std::ceil(stage_left);
      event["completed"] = Json::UInt64(done);
      event["total"] = Json::UInt64(total);
    }
    const auto previous = previous_timings_.find(stage);
    if (previous_save_mode_ == mode && previous != previous_timings_.end()) {
      const auto& timing = previous->second;
      const double remaining = has_rate ? stage_left : timing.stage_sec_per_keyframe * count - stage_elapsed;
      const double eta = std::max(0.0, remaining) + timing.subsequent_sec_per_keyframe * count;
      if (eta > 0) event["eta_sec"] = std::ceil(eta);
    }
    Json::StreamWriterBuilder writer;
    writer["indentation"] = "";
    publish(Json::writeString(writer, event));
  };
  GlobalMapCache::PointCloudConstPtr cloud;
  bool saved;
  {
    std::lock_guard<std::mutex> lock(data_mutex);
    mode = mode_;
    saved = save(core, error, &cloud, report);
  }
  if (saved) {
    report("pointcloud", 0, 0);
    saveDebug(*cloud, error);
    saved = error.empty();
  }
  report(saved ? "written" : "failed", 0, 0);
  if (saved) {
    const double finish = stage_starts.back().second;
    previous_timings_.clear();
    for (std::size_t i = 0; i + 1 < stage_starts.size(); ++i) {
      const auto& [name, started] = stage_starts[i];
      const double end = stage_starts[i + 1].second;
      previous_timings_[name] = {(end - started) / count, (finish - end) / count};
    }
    previous_save_mode_ = mode;
  }
  return saved;
}

void MapArtifacts::saveDebug(const GlobalMapCache::PointCloud &saved_cloud,
                             std::string &warning) {
  warning.clear();
  LogOperation operation("map_save_pcd", map_save_path_);
  std::lock_guard<std::mutex> lock(mutex_);
  if (saved_cloud.empty()) {
    warning = "save_global_map_empty";
    return;
  }
  if (!MapSerializer::saveGlobalMap(map_save_path_ + "/global_map.pcd", saved_cloud)) {
    warning = "save_global_map_failed";
    return;
  }
  operation.succeed();
}

void MapArtifacts::withGlobalCloud(
    const MapKeyframeSnapshot &snapshot,
    const std::function<void(const GlobalCloud &)> &consume) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (snapshot.atlas_cloud) {
    consume({*snapshot.atlas_cloud, snapshot.revision.generation});
    return;
  }
  const auto cloud = cache_.update(snapshot.keyframes, snapshot.revision);
  consume({*cloud, cache_.revision()});
}

void MapArtifacts::clear() {
  std::lock_guard<std::mutex> lock(mutex_);
  cache_.clear();
}

void MapArtifacts::invalidate() {
  std::lock_guard<std::mutex> lock(mutex_);
  cache_.markFullRebuildRequired();
}

}
