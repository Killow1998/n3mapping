#include "../../../test/support/submap_trial_fixture.h"
#include "n3mapping/product_build_identity.h"

namespace n3mapping {
namespace {

using test::ScopedTestDirectory;
using test::makeReadySingleNodeSnapshot;
using test::readLines;

SubmapGraphSnapshot makeDisconnectedSnapshot() {
    SubmapGraphSnapshot snapshot = makeReadySingleNodeSnapshot();
    SubmapGraphNodeProjection second = snapshot.nodes.front();
    second.submap_id = 9;
    second.anchor_keyframe_id = 90;
    second.T_map_submap.translation().x() = 8.0;
    snapshot.nodes.push_back(second);
    snapshot.keyframe_ownership.emplace(90, 9);
    SubmapGraphKeyframeProjection projection;
    projection.keyframe_id = 90;
    projection.submap_id = 9;
    projection.session_id = second.session_id;
    projection.T_submap_keyframe = Eigen::Isometry3d::Identity();
    projection.T_map_keyframe_reference = second.T_map_submap;
    snapshot.keyframe_projections.push_back(projection);
    return snapshot;
}

TEST(SubmapGraphTrialRuntimeTest, CheckpointPolicyIsLowFrequencyAndExact) {
    EXPECT_TRUE(isSubmapGraphTrialCheckpointContext("save_map"));
    EXPECT_TRUE(isSubmapGraphTrialCheckpointContext("save_extended_map"));
    EXPECT_TRUE(isSubmapGraphTrialCheckpointContext("loop_commit"));
    EXPECT_TRUE(isSubmapGraphTrialCheckpointContext("cross_session_loop"));
    EXPECT_FALSE(isSubmapGraphTrialCheckpointContext("graph_update"));
    EXPECT_FALSE(isSubmapGraphTrialCheckpointContext("submap_append"));
    EXPECT_FALSE(isSubmapGraphTrialCheckpointContext("keyframe_commit"));
    EXPECT_FALSE(isSubmapGraphTrialCheckpointContext("save_map_extra"));
    EXPECT_FALSE(isSubmapGraphTrialCheckpointContext(""));
}

TEST(SubmapGraphTrialRuntimeTest,
     UnreadyCheckpointPersistsFailClosedReasonAndAppends) {
    ScopedTestDirectory directory("unready_checkpoint");
    Config config;
    config.submap_shadow_enable = true;
    config.map_save_path = directory.path().string();
    const auto snapshot = makeDisconnectedSnapshot();

    const auto first = runSubmapGraphTrialCheckpoint(
        snapshot, config, "mapping_resuming", "save_extended_map");
    const auto second = runSubmapGraphTrialCheckpoint(
        snapshot, config, "mapping_resuming", "cross_session_loop");

    EXPECT_TRUE(first.checkpoint);
    EXPECT_TRUE(first.log_enqueued);
    EXPECT_FALSE(first.diagnostics.valid);
    EXPECT_FALSE(first.diagnostics.attempted);
    EXPECT_EQ(first.diagnostics.failure_reason, "topology_not_ready");
    EXPECT_TRUE(second.log_enqueued);
    EXPECT_EQ(second.diagnostics.failure_reason,
              first.diagnostics.failure_reason);

    const auto lines = readLines(first.output_path);
    ASSERT_EQ(lines.size(), 2u);
    EXPECT_NE(lines[0].find("\"valid\":false"), std::string::npos);
    EXPECT_NE(lines[0].find("\"attempted\":false"), std::string::npos);
    EXPECT_NE(lines[0].find(
                  "\"failure_reason\":\"topology_not_ready\""),
              std::string::npos);
    EXPECT_NE(lines[1].find("\"context\":\"cross_session_loop\""),
              std::string::npos);
}

TEST(SubmapGraphTrialRuntimeTest,
     PersistenceFailureDoesNotInvalidateOrMutateTrialResult) {
    ScopedTestDirectory directory("persistence_failure");
    const auto blocking_file = directory.path() / "not_a_directory";
    {
        std::ofstream output(blocking_file);
        ASSERT_TRUE(output.is_open());
        output << "block child creation";
    }
    Config config;
    config.submap_shadow_enable = true;
    config.map_save_path = (blocking_file / "child").string();
    const auto snapshot = makeReadySingleNodeSnapshot();

    const auto result = runSubmapGraphTrialCheckpoint(
        snapshot, config, "core", "save_map");

    EXPECT_TRUE(result.checkpoint);
    EXPECT_TRUE(result.log_enqueued);
    ASSERT_TRUE(AsyncLog::instance().drain());
    EXPECT_GT(AsyncLog::instance().statistics().write_failures, 0u);
    EXPECT_TRUE(result.diagnostics.valid)
        << result.diagnostics.failure_reason;
    EXPECT_TRUE(result.diagnostics.solved);
    EXPECT_TRUE(snapshot.nodes.front().T_map_submap.matrix().isApprox(
        makeReadySingleNodeSnapshot().nodes.front().T_map_submap.matrix(),
        0.0));
}

TEST(SubmapGraphTrialRuntimeTest, PathResolutionUsesExistingDebugConvention) {
    Config config;
    config.map_save_path.clear();
    EXPECT_EQ(resolveSubmapGraphTrialPath(config),
              "submap_graph_trial.jsonl");
    config.map_save_path = "/tmp/n3mapping map";
    EXPECT_EQ(resolveSubmapGraphTrialPath(config),
              "/tmp/n3mapping map/submap_graph_trial.jsonl");
}

}
}
