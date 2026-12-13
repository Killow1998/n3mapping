#pragma once
#include <iosfwd>
#include <string_view>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include <Eigen/Core>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>

#include "n3mapping/config.h"
#include "n3mapping/core/map_save_progress.h"
#include "n3mapping/free_space_grid.h"
#include "n3mapping/keyframe.h"
#include "n3mapping/point_cloud_matcher.h"
#include "n3mapping/relocalization_place_catalog.h"

namespace n3mapping {
class SpatialPointBlocks;
namespace registration_detail { class AtlasMapping; }

struct LocalizationAtlasStats {
    std::size_t keyframe_count = 0;
    std::size_t global_point_count = 0;
    std::size_t prepared_point_count = 0;
    std::uintmax_t sidecar_bytes = 0;
    double global_map_ms = 0.0;
    double prepare_ms = 0.0;
    double serialize_ms = 0.0;
    double load_ms = 0.0;
    double kdtree_ms = 0.0;
    bool paged_geometry = false;
    double mapped_load_ms = 0.0;
    double descriptor_prepare_ms = 0.0;
    double descriptor_load_ms = 0.0;
    double free_space_prepare_ms = 0.0;
    double free_space_load_ms = 0.0;
};

class LocalizationAtlas {
public:
    using PointT = pcl::PointXYZI;
    using PointCloudT = pcl::PointCloud<PointT>;

    LocalizationAtlas(const Config& config, PointCloudMatcher& matcher);

    bool prepare(const std::vector<Keyframe::Ptr>& keyframes,
                 LocalizationAtlasStats* stats = nullptr);
    void swapData(LocalizationAtlas& other);

    bool compileAndSave(const std::string& map_path,
                        const std::vector<Keyframe::Ptr>& keyframes,
                        const std::string& atlas_path,
                        bool overwrite,
                        LocalizationAtlasStats* stats = nullptr,
                        std::string* error = nullptr,
                        const std::string& expected_map_sha256 = {});
    bool compileAndSave(const std::string& map_path,
                        const std::vector<Keyframe::Ptr>& keyframes,
                        const std::string& atlas_path, bool overwrite,
                        LocalizationAtlasStats* stats, std::string* error,
                        const std::string& expected_map_sha256, const MapSaveProgress& progress);
    bool load(const std::string& map_path,
              const std::string& atlas_path,
              LocalizationAtlasStats* stats = nullptr,
              std::string* error = nullptr,
              bool require_current_cache = false);
    void clear();
    FreeSpaceGrid takeFreeSpaceGrid();
    void prefetchTarget(const PointCloudMatcher::PreparedSource& source,
                        const std::vector<Eigen::Isometry3d>& poses);

    bool loaded() const { return loaded_; }
    void prepareStructureConfidence(const std::vector<Keyframe::Ptr>& keyframes);
    const auto& structureConfidence() const { return structure_confidence_; }
    const PointCloudT::Ptr& globalMap() const { return global_map_; }
    const std::shared_ptr<const SpatialPointBlocks>& visibilityBlocks() const { return blocks_; }
    const PointCloudMatcher::PreparedTarget& preparedTarget() const {
        return prepared_target_;
    }
    const std::string& mapSha256() const { return map_sha256_; }
    const std::string& configSha256() const { return config_sha256_; }
    const RHPDPlaceCache& frameDescriptors() const { return frame_descriptors_; }
    const RHPDPlaceCache& submapDescriptors() const { return submap_descriptors_; }
    const RHPDHeadingCache& headingDescriptors() const { return heading_descriptors_; }
    const RelocalizationPlaceCatalog* placeCatalog() const {
        return place_catalog_ready_ ? &place_catalog_ : nullptr;
    }

    PointCloudT::Ptr cropVisibilityTarget(const Eigen::Vector3d& center) const;

    std::shared_ptr<const std::vector<std::uint32_t>> cropVisibilityIndices(
        const Eigen::Vector3d& center) const;

    static PointCloudT::Ptr cropGlobalMap(const Config& config,
                                          const PointCloudT::Ptr& global_map,
                                          const Eigen::Vector3d& center,
                                          const SpatialPointBlocks* blocks = nullptr);
    static std::string defaultAtlasPath(const std::string& map_path);
    static std::string fileSha256(const std::string& path, std::string* error = nullptr);
    static std::string streamSha256(std::istream& input, std::string* error);
    static std::string sha256(std::string_view bytes);
    bool loadForMapSha256(const std::string& map_sha256, const std::string& atlas_path,
                          LocalizationAtlasStats* stats, std::string* error,
                          bool require_current_cache = false);
    static std::string configSha256(const Config& config);

private:
    bool prepare(const std::vector<Keyframe::Ptr>& keyframes, LocalizationAtlasStats* stats,
                 const MapSaveProgress& progress);
    Config config_;
    PointCloudMatcher& matcher_;
    bool loaded_ = false;
    PointCloudT::Ptr global_map_;
    std::shared_ptr<const std::vector<std::uint8_t>> structure_confidence_;
    PointCloudMatcher::PreparedTarget prepared_target_;
    std::string map_sha256_;
    std::string config_sha256_;
    RHPDPlaceCache frame_descriptors_, submap_descriptors_;
    RHPDHeadingCache heading_descriptors_;
    RelocalizationPlaceCatalog place_catalog_;
    bool place_catalog_ready_ = false;
    FreeSpaceGrid free_space_grid_;
    std::shared_ptr<registration_detail::AtlasMapping> mapping_;
    std::shared_ptr<const SpatialPointBlocks> blocks_;
};

}
