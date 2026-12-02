#include "../support/submap_trial_fixture.h"
#include "n3mapping/product_build_identity.h"

namespace n3mapping {
namespace {

using test::ScopedTestDirectory;
using test::makeReadySingleNodeSnapshot;
using test::readLines;

TEST(SubmapGraphTrialRuntimeTest,
     DisabledOrNonCheckpointContextDoesNotSolveOrWrite) {
    ScopedTestDirectory directory("disabled_or_non_checkpoint");
    Config config;
    config.map_save_path = directory.path().string();
    const auto snapshot = makeReadySingleNodeSnapshot();

    const auto disabled = runSubmapGraphTrialCheckpoint(
        snapshot, config, "core", "save_map");
    EXPECT_FALSE(disabled.checkpoint);
    EXPECT_FALSE(disabled.log_enqueued);
    EXPECT_FALSE(disabled.diagnostics.attempted);

    config.submap_shadow_enable = true;
    const auto high_frequency = runSubmapGraphTrialCheckpoint(
        snapshot, config, "core", "graph_update");
    EXPECT_FALSE(high_frequency.checkpoint);
    EXPECT_FALSE(high_frequency.log_enqueued);
    EXPECT_FALSE(high_frequency.diagnostics.attempted);
    EXPECT_FALSE(std::filesystem::exists(
        directory.path() / "submap_graph_trial.jsonl"));
}

TEST(SubmapGraphTrialRuntimeTest,
     ReadyCheckpointPersistsDeterministicNoWritebackEvidence) {
    ScopedTestDirectory directory("ready_checkpoint");
    Config config;
    config.submap_shadow_enable = true;
    config.map_save_path = directory.path().string();
    const auto snapshot = makeReadySingleNodeSnapshot();
    const Eigen::Matrix4d before =
        snapshot.nodes.front().T_map_submap.matrix();

    const auto result = runSubmapGraphTrialCheckpoint(
        snapshot, config, "core\"runtime", "save_map");

    EXPECT_TRUE(result.checkpoint);
    EXPECT_TRUE(result.log_enqueued);
    EXPECT_EQ(result.output_path,
              (directory.path() / "submap_graph_trial.jsonl").string());
    ASSERT_TRUE(result.diagnostics.valid)
        << result.diagnostics.failure_reason;
    EXPECT_TRUE(result.diagnostics.solved);
    ASSERT_EQ(result.diagnostics.nodes.size(), 1u);
    EXPECT_TRUE(snapshot.nodes.front().T_map_submap.matrix().isApprox(
        before, 0.0));

    const auto lines = readLines(result.output_path);
    ASSERT_EQ(lines.size(), 1u);
    EXPECT_NE(lines.front().find(
                  "\"schema\":\"n3mapping_submap_graph_trial_v1\""),
              std::string::npos);
    EXPECT_NE(lines.front().find("\"runtime_source\":\"core\\\"runtime\""),
              std::string::npos);
    EXPECT_NE(lines.front().find("\"context\":\"save_map\""),
              std::string::npos);
    EXPECT_NE(lines.front().find("\"no_writeback\":true"),
              std::string::npos);
    const auto identity = productBuildIdentity();
    EXPECT_NE(lines.front().find(
                  "\"product_commit\":\"" + identity.commit + "\""),
              std::string::npos);
    EXPECT_NE(lines.front().find(
                  std::string("\"product_verified\":") +
                  (identity.verified ? "true" : "false")),
              std::string::npos);
    EXPECT_NE(lines.front().find("\"valid\":true"),
              std::string::npos);
    EXPECT_NE(lines.front().find("\"solved\":true"),
              std::string::npos);
    EXPECT_NE(lines.front().find("\"submap_id\":4"),
              std::string::npos);
    EXPECT_NE(lines.front().find("\"gauge_anchor\":true"),
              std::string::npos);
    EXPECT_NE(lines.front().find(
                  "\"optimized_keyframe_reference_count\":1"),
              std::string::npos);
    EXPECT_NE(lines.front().find(
                  "\"optimized_keyframe_reference_max_translation_error_m\":0"),
              std::string::npos);
    EXPECT_NE(lines.front().find("\"keyframes\":[{"),
              std::string::npos);
    EXPECT_NE(lines.front().find("\"keyframe_id\":40"),
              std::string::npos);
    EXPECT_NE(lines.front().find("\"optimized_shadow_pose\":{"),
              std::string::npos);
}

}
}
