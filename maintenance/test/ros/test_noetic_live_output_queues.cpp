#include "../../../test/support/noetic_queue_fixture.h"

TEST(NoeticLiveOutputQueues, OriginalSingleQueueAblationDoesDelayOdom) {
  EXPECT_FALSE(n3mapping::test::odomCompletesBeforeCloudRelease(false));
}
