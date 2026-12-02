#include <filesystem>
#include <gtest/gtest.h>
#include "n3mapping/core/n3mapping_core.h"
#include "../support/localization_scene.h"

namespace n3mapping {
namespace test {
namespace {

using synthetic_scene::Cloud;
using synthetic_scene::makePose;
using synthetic_scene::makeWorldScene;
using synthetic_scene::synthesizeBodyCloud;
using synthetic_scene::makeFrame;
using synthetic_scene::makeSyntheticRelocConfig;

double yawError(const Eigen::Isometry3d& estimated, const Eigen::Isometry3d& expected)
{
    const Eigen::Matrix3d R = expected.rotation().transpose() * estimated.rotation();
    return std::abs(Eigen::AngleAxisd(R).angle());
}

}

TEST(SyntheticRelocalizationTest, CoreRelocalizesBodyCloudWithFakeOdomFrame)
{
    Config config = makeSyntheticRelocConfig();
    const auto world_scene = makeWorldScene();
    const std::vector<Eigen::Isometry3d> trajectory = {
        makePose(0.0, 0.0, 0.0),
        makePose(1.5, 0.0, 0.02),
        makePose(3.0, 0.0, -0.03),
        makePose(4.5, 0.2, 0.05),
        makePose(6.0, 0.2, 0.0),
        makePose(7.5, -0.1, -0.04),
        makePose(9.0, -0.1, 0.03)
    };

    const std::filesystem::path dir =
        std::filesystem::temp_directory_path() / "n3mapping_synthetic_relocalization";
    std::filesystem::create_directories(dir);
    const std::filesystem::path map_path = dir / "synthetic.pbstream";

    {
        N3MappingCore mapper(config);
        for (std::size_t i = 0; i < trajectory.size(); ++i) {
            auto body_cloud = synthesizeBodyCloud(world_scene, trajectory[i], 12.0, 0.0, 0.0, 100U + i);
            ASSERT_GT(body_cloud->size(), 200U);
            auto output = mapper.processMappingFrame(makeFrame(
                static_cast<std::int64_t>(i + 1) * 1000000000LL, trajectory[i], body_cloud));
            ASSERT_TRUE(output.success);
            ASSERT_TRUE(output.accepted_keyframe);
        }
        ASSERT_TRUE(mapper.saveMap(map_path.string()));
    }

    N3MappingCore localizer(config);
    ASSERT_TRUE(localizer.loadMap(map_path.string()));

    const std::size_t query_index = 4;
    const Eigen::Isometry3d T_map_lidar_gt = trajectory[query_index];
    auto query_cloud = synthesizeBodyCloud(world_scene, T_map_lidar_gt, 12.0, 0.35, 0.01, 900U);
    ASSERT_GT(query_cloud->size(), 150U);

    Eigen::Isometry3d T_map_odom_fake = makePose(20.0, -8.0, M_PI / 2.0);
    T_map_odom_fake.translation().z() = 1.0;
    const Eigen::Isometry3d T_odom_lidar_input = T_map_odom_fake.inverse() * T_map_lidar_gt;

    const auto output = localizer.processLocalizationFrame(
        makeFrame(10000000000LL, T_odom_lidar_input, query_cloud));

    ASSERT_TRUE(output.success);
    EXPECT_TRUE(output.relocalization_locked);
    EXPECT_GE(output.matched_keyframe_id, 0);
    const double map_error = (output.T_world_lidar.translation() - T_map_lidar_gt.translation()).norm();
    const double odom_passthrough_error =
        (T_odom_lidar_input.translation() - T_map_lidar_gt.translation()).norm();
    EXPECT_GT(odom_passthrough_error, 10.0);
    EXPECT_LT(map_error, 1.0);
    EXPECT_LT(yawError(output.T_world_lidar, T_map_lidar_gt), 0.2);

    std::filesystem::remove(map_path);
    std::filesystem::remove_all(dir);
}

}
}
