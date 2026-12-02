#pragma once

#include "n3mapping/submap_builder.h"

namespace n3mapping::test {

inline Keyframe::Ptr makeKeyframe(int64_t id, MapSessionId session_id, double x,
                           std::size_t point_count = 2) {
  auto cloud = pcl::make_shared<Keyframe::PointCloudT>();
  for (std::size_t i = 0; i < point_count; ++i) {
    pcl::PointXYZI point;
    point.x = static_cast<float>(i);
    point.y = static_cast<float>(id);
    point.z = 0.0f;
    point.intensity = static_cast<float>(10 + i);
    cloud->push_back(point);
  }
  Eigen::Isometry3d session_pose = Eigen::Isometry3d::Identity();
  session_pose.translation().x() = x;
  Eigen::Isometry3d map_pose = session_pose;
  map_pose.translation().y() = static_cast<double>(session_id) * 10.0;
  return Keyframe::create(id, static_cast<double>(id), session_pose, map_pose,
                          cloud, session_id);
}

inline std::vector<MapSessionInfo> makeSessions() {
  MapSessionInfo session0;
  session0.id = 0;
  MapSessionInfo session1;
  session1.id = 1;
  return {session0, session1};
}

inline Eigen::Isometry3d makePose(double x, double y, double yaw) {
  Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
  pose.translation() = Eigen::Vector3d(x, y, 0.0);
  pose.rotate(Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitZ()));
  return pose;
}

}
