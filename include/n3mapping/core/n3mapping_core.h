#pragma once

#include "n3mapping/core/map_save_progress.h"
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "n3mapping/odometry_sanity.h"
#include "n3mapping/static_start_guard.h"
#include "n3mapping/config.h"
#include "n3mapping/core/run_mode.h"
#include "n3mapping/core/types.h"
#include "n3mapping/keyframe.h"
#include "n3mapping/loop_types.h"
#include "n3mapping/keyframe_map_revision.h"
#include "n3mapping/core/loop_closure_result.h"

namespace n3mapping {
namespace core { struct N3MappingSession; }
struct LoopDebugCandidateEvent;
struct LoopDebugOptimizationEvent;
struct RegistrationSeedProbeResult;

struct DetectedLoopQuery;
struct LoopClosureOutcome;
struct AsyncLoopState;

class N3MappingCore {
  public:
    enum class WorldCloudOutput { Enabled, Disabled };
    explicit N3MappingCore(
        const Config& config,
        WorldCloudOutput world_cloud_output = WorldCloudOutput::Enabled);
    ~N3MappingCore();

    core::BackendOutput processMappingFrame(const core::LioFrame& frame);
    core::BackendOutput processLocalizationFrame(const core::LioFrame& frame);
    core::BackendOutput processMapExtensionFrame(const core::LioFrame& frame);
    core::BackendOutput processFrame(CoreRunMode mode, const core::LioFrame& frame);
    CoreLoopClosureResult processPendingLoopClosures();

    CoreLoopClosureResult processPendingLoopClosuresAsync();

    bool loadMap(const std::string& map_path);

    bool startMapExtension(std::string* error = nullptr);
    bool saveMap(const std::string& map_path,
                 core::LioFrame::PointCloud::ConstPtr* saved_cloud = nullptr);
    bool saveMap(const std::string& map_path, core::LioFrame::PointCloud::ConstPtr* saved_cloud,
                 const MapSaveProgress& progress);
    bool saveGlobalMap(const std::string& pcd_path);
    bool saveMapSnapshot(std::string* error = nullptr);
    core::LioFrame::PointCloud::Ptr buildGlobalMap() const;
    core::LioFrame::PointCloud::ConstPtr compactLocalizationCloud() const;
    bool mapLoaded() const;
    const StaticStartGuard& staticStartGuard() const { return static_start_guard_; }
    const OdometrySanityVerdict& odometrySanity() const {
      return odometry_sanity_.verdict();
    }

    RegistrationSeedProbeResult probeLocalizationRegistration(
        const core::LioFrame::PointCloud::Ptr& cloud,
        const Eigen::Isometry3d& odom_pose,
        const Eigen::Isometry3d& oracle_pose);

    Keyframe::Ptr getKeyframe(int64_t id) const;
    core::LioFrame::PointCloud::ConstPtr keyframeCloudInMap(int64_t id) const;
    std::vector<Keyframe::Ptr> getAllKeyframes() const;
    KeyframeMapRevision mapRevision() const;
    std::map<int64_t, Eigen::Isometry3d> getOptimizedPoses() const;
    std::vector<core::DenseTrajectoryPose> getDenseOptimizedTrajectory() const;
    void setExternalDenseTrajectoryRecordingEnabled(bool enabled);
    void recordDenseTrajectoryPose(CoreRunMode mode,
                                   double timestamp,
                                   const Eigen::Isometry3d& pose_world_lidar);

  private:
    void addKeyframeDescriptors(int64_t keyframe_id, const core::LioFrame::PointCloud::Ptr& cloud);
    bool readLocalizationKeyframeClouds(
        std::map<int64_t, Keyframe::PointCloudT::Ptr>& clouds) const;
    std::string compact_localization_map_path_;
    using PointCloud = core::LioFrame::PointCloud;
    static core::LioFrame sanitizedFrame(const core::LioFrame& input);
    std::vector<DetectedLoopQuery> detectPendingLoopCandidates(CoreLoopClosureResult& result);
    void publishLoopOutcome(const LoopClosureOutcome& outcome);
    CoreLoopClosureResult advanceAsyncLoopClosures(bool wait);

    core::BackendOutput makeOutput(bool success,
                                   const Eigen::Isometry3d& pose,
                                   const PointCloud::Ptr& cloud) const;
    core::MappingBlockReason
    mappingInputBlockReason(const core::LioFrame &frame);
    void appendDenseTrajectorySample(double timestamp,
                                     const Eigen::Isometry3d& raw_pose,
                                     int64_t anchor_keyframe_id,
                                     const Eigen::Isometry3d& anchor_raw_pose,
                                     bool use_bracketing_correction = true);
    void appendDenseTrajectorySampleWithLatestAnchor(double timestamp,
                                                     const Eigen::Isometry3d& raw_pose,
                                                     bool use_bracketing_correction = true);
    Eigen::Isometry3d interpolateDenseCorrection(
        double timestamp, const std::vector<Keyframe::Ptr>& time_index) const;
    bool addOdometryConstraint(int64_t keyframe_id, const Eigen::Isometry3d& pose);
    void refreshOptimizedPoses(const char* context = "graph_update");
    bool refreshSubmapPoses(const char* context);
    void appendLoopDebugCandidate(const LoopDebugCandidateEvent& event) const;
    void appendLoopDebugOptimization(const LoopDebugOptimizationEvent& event) const;

    Config config_;
    const WorldCloudOutput world_cloud_output_;
    std::unique_ptr<core::N3MappingSession> session_;
    std::unique_ptr<AsyncLoopState> async_loops_;
    mutable std::mutex loop_queue_mutex_;
    mutable std::mutex loop_debug_mutex_;
    struct PendingLoopQuery {
        int64_t id;
        bool tracked_against_loaded_map = false;
    };
    std::vector<PendingLoopQuery> loop_detection_queue_;
    std::optional<Eigen::Vector3d> pending_loop_anchor_odom_;
    std::unordered_map<int64_t, double> loop_anchor_offsets_;
    std::vector<core::AnchoredDenseTrajectorySample> dense_trajectory_samples_;
    core::DenseTrajectoryMetadata dense_trajectory_metadata_;
    bool external_dense_trajectory_recording_enabled_ = false;
    int64_t last_loop_check_id_ = -1000;

    OdometrySanity odometry_sanity_;
    StaticStartGuard static_start_guard_;
    int floor_attitude_accepted_ = 0;
    int floor_attitude_rejected_ = 0;
    std::size_t loop_count_ = 0;
    std::string localization_source_frame_id_;
    std::optional<core::LioFrame> extension_anchor_frame_;
    bool map_loaded_ = false;
};

}
