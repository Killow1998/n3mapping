#pragma once

#include "n3mapping/async_log.h"
#include "n3mapping/submap_graph_trial_runtime.h"


#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace n3mapping::test {

class ScopedTestDirectory {
  public:
    explicit ScopedTestDirectory(const std::string& name)
      : path_(std::filesystem::temp_directory_path() /
              ("n3mapping_submap_graph_trial_runtime_" + name)) {
        std::filesystem::remove_all(path_);
        std::filesystem::create_directories(path_);
    }

    ~ScopedTestDirectory() {
        std::error_code error;
        std::filesystem::remove_all(path_, error);
    }

    const std::filesystem::path& path() const { return path_; }

  private:
    std::filesystem::path path_;
};

inline SubmapGraphSnapshot makeReadySingleNodeSnapshot() {
    SubmapGraphSnapshot snapshot;
    snapshot.valid = true;
    SubmapGraphNodeProjection node;
    node.submap_id = 4;
    node.session_id = 2;
    node.anchor_keyframe_id = 40;
    node.keyframe_count = 1;
    node.closed = true;
    node.content_revision = 3;
    node.T_map_submap = Eigen::Isometry3d::Identity();
    node.T_map_submap.translation() = Eigen::Vector3d(1.0, -2.0, 0.5);
    snapshot.nodes.push_back(node);
    snapshot.keyframe_ownership.emplace(40, 4);
    SubmapGraphKeyframeProjection projection;
    projection.keyframe_id = 40;
    projection.submap_id = 4;
    projection.session_id = 2;
    projection.T_submap_keyframe = Eigen::Isometry3d::Identity();
    projection.T_map_keyframe_reference = node.T_map_submap;
    snapshot.keyframe_projections.push_back(projection);
    return snapshot;
}

inline std::vector<std::string> readLines(const std::filesystem::path& path) {
    EXPECT_TRUE(AsyncLog::instance().drain());
    std::ifstream input(path);
    std::vector<std::string> lines;
    std::string line;
    while (std::getline(input, line)) lines.push_back(line);
    return lines;
}

}
