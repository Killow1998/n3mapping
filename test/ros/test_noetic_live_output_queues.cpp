#include "../support/noetic_queue_fixture.h"

TEST(NoeticLiveOutputQueues, SlowCloudDoesNotDelayIndependentOdomQueue) {
  EXPECT_TRUE(n3mapping::test::odomCompletesBeforeCloudRelease(true));
}
