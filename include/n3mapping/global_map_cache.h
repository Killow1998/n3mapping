#pragma once

#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <pcl/point_cloud.h>
#include <pcl/point_types.h>

#include "n3mapping/keyframe_map_revision.h"
#include "n3mapping/core/map_save_progress.h"
#include "n3mapping/keyframe.h"

namespace n3mapping {

class GlobalMapCache {
public:
    using PointCloud = pcl::PointCloud<pcl::PointXYZI>;
    using PointCloudPtr = PointCloud::Ptr;
    using PointCloudConstPtr = PointCloud::ConstPtr;

    explicit GlobalMapCache(double voxel_size = 0.0);

    static PointCloudPtr build(const std::vector<Keyframe::Ptr>& keyframes, double voxel_size);
    static PointCloudPtr build(const std::vector<Keyframe::Ptr>& keyframes, double voxel_size,
                               const MapSaveProgress& progress);
    static std::map<int64_t, std::vector<std::uint32_t>> observedVoxels(
        const std::vector<Keyframe::Ptr>& keyframes, const PointCloud& atlas, double voxel_size);
    void setVoxelSize(double voxel_size);
    double voxelSize() const { return voxel_size_; }

    void clear();
    void markFullRebuildRequired();

    PointCloudConstPtr update(
        const std::vector<Keyframe::Ptr>& keyframes,
        const KeyframeMapRevision& map_revision);
    PointCloudConstPtr cloud() const { return cloud_; }

    std::uint64_t revision() const { return revision_; }
    std::size_t cachedKeyframeCount() const { return cached_keyframe_ids_.size(); }
    bool fullRebuildRequired() const { return full_rebuild_required_; }

private:
    PointCloudConstPtr update(const std::vector<Keyframe::Ptr>& keyframes,
                              const KeyframeMapRevision& map_revision, const MapSaveProgress& progress);
    struct VoxelKey {
        std::int64_t x = 0;
        std::int64_t y = 0;
        std::int64_t z = 0;

        bool operator==(const VoxelKey& other) const
        {
            return x == other.x && y == other.y && z == other.z;
        }
    };

    struct VoxelKeyHash {
        std::size_t operator()(const VoxelKey& key) const;
    };

    struct VoxelAccum {
        double sx = 0.0;
        double sy = 0.0;
        double sz = 0.0;
        double si = 0.0;
        std::uint32_t count = 0;
    };

    bool useVoxelGrid() const;
    void resetStorage();
    bool appendKeyframe(const Keyframe::Ptr& keyframe);
    bool voxelKeyForPoint(const pcl::PointXYZI& point, VoxelKey* key) const;
    void rebuildCloudFromVoxelCache();
    void finalizeRawCloud();

    double voxel_size_ = 0.0;
    bool full_rebuild_required_ = true;
    std::uint64_t revision_ = 0;
    std::optional<KeyframeMapRevision> cached_map_revision_;
    std::size_t cached_input_keyframe_count_ = 0;
    PointCloudPtr cloud_;
    std::unordered_set<int64_t> cached_keyframe_ids_;
    std::unordered_map<VoxelKey, VoxelAccum, VoxelKeyHash> voxel_cache_;
};

}
