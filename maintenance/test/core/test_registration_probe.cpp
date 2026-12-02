#include "../../../test/support/mapping_fixture.h"
#include "../../../test/support/world_localizing_fixture.h"
#include "n3mapping/world_localizing.h"
#include "n3mapping/registration_probe.h"

namespace n3mapping::test {

TEST(N3MappingCoreTest, RegistrationProbeRequiresLoadedMap)
{
    N3MappingCore core(makeCoreTestConfig());
    const auto frame = makeFrame(1000000000, Eigen::Isometry3d::Identity());
    const auto result = core.probeLocalizationRegistration(
        frame.undistorted_cloud, frame.T_world_lidar, frame.T_world_lidar);

    EXPECT_FALSE(result.valid);
    EXPECT_EQ(result.error, "map_not_loaded");
    EXPECT_TRUE(result.attempts.empty());
}

TEST_F(WorldLocalizingTest, RegistrationProbeRequiresLoadedAtlas) {
  buildTestMap(3);
  WorldLocalizing reloc(config_, *keyframe_manager_, *loop_detector_,
                        *matcher_);
  const Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
  const auto result =
      reloc.probeRegistrationSeeds(generateCorridorCloud(pose), pose, pose);

  EXPECT_FALSE(result.valid);
  EXPECT_EQ(result.error, "atlas_required");
  EXPECT_TRUE(result.attempts.empty());
}

}
