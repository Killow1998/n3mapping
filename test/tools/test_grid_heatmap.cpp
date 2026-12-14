#include "../support/localization_episode.h"
#include "n3mapping/localization_atlas.h"

namespace n3mapping::test {

TEST_F(LocalizationEpisode, PreviewAndParallelVerificationPreserveIndependentColdStarts) {
  Json::Value sites;
  std::string error;
  sites["map_sha256"] = LocalizationAtlas::fileSha256(map_path_.string(), &error);
  for (const double x : {1.5, 6.0, 4.5, 1.5}) {
    Json::Value cell;
    cell["x"] = x;
    cell["y"] = 0;
    cell["z"] = -0.25;
    cell["seed"] = 17;
    sites["cells"].append(cell);
  }
  const auto input = directory_ / "sites.json";
  std::ofstream(input) << sites;
  const std::string command = std::string("\"") + N3MAPPING_HEATMAP_CLI + "\" --map " + map_path_.string() +
      " --sensor-height .25 --threads 2 --headings 1 --max-frames 5 --output-dir " + directory_.string();
  ASSERT_EQ(std::system((command + " --tier both --parallel-cells --sites " + input.string()).c_str()), 0);
  Json::Value fast, parallel, serial;
  const auto preview = directory_ / "fast.json";
  std::ifstream(preview) >> fast;
  std::ifstream(directory_ / "grid.json") >> parallel;
  ASSERT_EQ(std::system((command + " --tier precise --sites " + preview.string()).c_str()), 0);
  std::ifstream(directory_ / "grid.json") >> serial;
  ASSERT_EQ(fast["cells"].size(), 4u);
  ASSERT_EQ(parallel["cells"].size(), 4u);
  ASSERT_EQ(serial["cells"].size(), 4u);
  EXPECT_EQ(fast["cells"][0], fast["cells"][3]);
  for (int i = 0; i < 4; ++i) {
    const auto& c = fast["cells"][i];
    EXPECT_FALSE(c.isMember("success_rate"));
    EXPECT_TRUE(c["score"].isNumeric());
    EXPECT_EQ(c["planar_support"].size(), 1u);
    EXPECT_TRUE(c["profile_contrast"].isNumeric());
    EXPECT_GT(c["rank_fraction"].asDouble(), 0.0);
    EXPECT_LT(c["rank_fraction"].asDouble(), 1.0);
    EXPECT_EQ(c["x"].asDouble(), sites["cells"][i]["x"].asDouble());
    const auto& trial = parallel["cells"][i]["trials"][0];
    const auto& replay = serial["cells"][i]["trials"][0];
    EXPECT_EQ(trial["seed"].asUInt(), 17u);
    EXPECT_GE(trial["frames"].asInt(), 3);
    EXPECT_EQ(trial["outcome"].asString(), "correct");
    EXPECT_EQ(trial["outcome"], replay["outcome"]);
    EXPECT_EQ(trial["frames"], replay["frames"]);
    EXPECT_EQ(trial["decision"], replay["decision"]);
  }
}

}
