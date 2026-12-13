#pragma once
#include "n3mapping/core/run_mode.h"
#include "n3mapping/global_map_cache.h"
#include <functional>
#include <map>
#include <mutex>
#include <string>

namespace n3mapping {
struct Config;
class N3MappingCore;
struct MapKeyframeSnapshot {
  std::vector<Keyframe::Ptr> keyframes;
  KeyframeMapRevision revision;
  GlobalMapCache::PointCloudConstPtr atlas_cloud;
};

MapKeyframeSnapshot snapshotMapKeyframes(const N3MappingCore &core);
class MapArtifacts {
public:
  explicit MapArtifacts(const Config &config);

  bool save(N3MappingCore &core, std::string &error,
            GlobalMapCache::PointCloudConstPtr &saved_cloud);
  bool saveRequested(N3MappingCore &core, std::mutex &data_mutex, std::string &error,
                     const std::function<void(const std::string&)> &publish);

  void setMode(CoreRunMode mode) { mode_ = mode; }
  void saveDebug(const GlobalMapCache::PointCloud &saved_cloud, std::string &warning);
  struct GlobalCloud {
    const GlobalMapCache::PointCloud &cloud;
    std::uint64_t revision;
  };

  void withGlobalCloud(const MapKeyframeSnapshot &snapshot,
                       const std::function<void(const GlobalCloud &)> &consume);
  void clear();
  void invalidate();
private:
  bool save(N3MappingCore &core, std::string &error, GlobalMapCache::PointCloudConstPtr *cloud,
            const MapSaveProgress &progress);
  std::mutex manual_save_mutex_;
  struct StageTiming {
    double stage_sec_per_keyframe;
    double subsequent_sec_per_keyframe;
  };
  std::map<std::string, StageTiming> previous_timings_;
  CoreRunMode previous_save_mode_{};
  const std::string map_save_path_;
  const bool save_global_map_;
  CoreRunMode mode_;
  std::mutex mutex_;
  GlobalMapCache cache_;
};
}
