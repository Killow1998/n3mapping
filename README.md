# N3Mapping

**Loop closure, relocalization, and map reuse for LiDAR–inertial odometry.**

N3Mapping is a C++ SLAM backend for external LIO frontends such as FAST-LIO.
It takes deskewed point clouds and odometry, optimizes the map and trajectory,
and localizes the robot against a saved point-cloud map.

ROS 2 Humble and ROS 1 Noetic share the same backend through thin ROS adapters.

## What it does

- **Mapping:** build a 3D point-cloud map with online loop closure and asynchronous graph and geometry optimization.
- **Localization:** find a place in a saved map with RHPD descriptors, verify it geometrically, and track the robot's pose.
- **Map extension:** continue an existing map, including switching directly from an established localization.
- **Map reuse:** save and reload maps, export PCD point clouds, and precompute an Atlas for repeated localization.

```text
LIO frontend                     N3Mapping                      Outputs
────────────                     ─────────                      ───────
Deskewed body-frame clouds ──┐    Place recognition          ┌── Corrected poses
                            ├──▶ Geometric registration ───┼── Trajectories
Odometry ───────────────────┘    Loop closure & optimization└── Reusable maps
```

The LIO frontend handles sensor fusion and deskewing. N3Mapping handles global
map alignment, loop closure, and map persistence.

## Recommended frontends

These maintained forks have been tested with N3Mapping. Both provide native
Noetic and Humble adapters around a shared C++ core on their `main` branch.
Choose the frontend for your sensor inputs:

| Repository | Sensor inputs | N3M `cloud_topic` | N3M `odom_topic` |
| --- | --- | --- | --- |
| [Killow1998/FAST_LIO](https://github.com/Killow1998/FAST_LIO) | LiDAR + IMU | `/cloud_registered_body` | `/Odometry` |
| [Killow1998/FAST-LIVO2](https://github.com/Killow1998/FAST-LIVO2) | LiDAR + IMU + calibrated RGB camera | `/cloud_body` | `/odom_fused` |

For FAST-LIO, keep `publish.scan_publish_en` and
`publish.scan_bodyframe_pub_en` enabled.

The FAST-LIVO2 fork pairs `/cloud_body` with `/odom_fused`: a complete
deskewed LiDAR cloud in the IMU body frame and the final fused pose after the
visual update, with the same acquisition timestamp. The original
`/cloud_registered` and `/aft_mapped_to_init` topics remain available.
`/aft_mapped_to_init` publishes the same odometry as `/odom_fused`;
`/cloud_registered` is a world-frame visualization cloud and, in visual mode,
may contain only camera-visible colored points. Use the body-cloud output for
N3M's geometric input.

For either frontend, configure sensor extrinsics and timestamps, and keep the
cloud's body frame consistent with odometry. The IMU body origin may differ
from the robot base.

## Getting started

The Humble and Noetic adapters share the `n3mapping` package name. Select the
adapter for your ROS distribution from the workspace root before running
`rosdep` or building. For ROS 2 Humble, assuming the repository is cloned at
`src/n3mapping`:

```bash
source /opt/ros/humble/setup.bash
src/n3mapping/scripts/select_distro_wrapper.sh humble
colcon list
```

The selector creates local ignore markers for `ros_wrapper/noetic/`. Verify that
`colcon list` shows `n3mapping` only once, at `src/n3mapping/ros_wrapper/humble`.

Continue with the [Humble build instructions](docs/getting_started.md#ros-2-humble)
or follow the [Noetic instructions](docs/getting_started.md#ros-1-noetic) for
ROS 1. Source the workspace after building.

Copy [the default configuration](config/n3mapping.yaml) and set your frontend's
topics, coordinate frames, and map paths. This example uses the FAST-LIO topic
pair; select the FAST-LIVO2 pair from the table above when using that frontend:

```yaml
n3mapping_node:
  ros__parameters:
    cloud_topic: "/cloud_registered_body"
    odom_topic: "/Odometry"
    body_frame: "body"
    world_frame: "map"
    map_path: "/path/to/n3map.pbstream"
    map_save_path: "/path/to/output_map"
```

### ROS 2 Humble

```bash
# Choose a startup mode.
ros2 launch n3mapping mapping.launch.py
ros2 launch n3mapping localization.launch.py
ros2 launch n3mapping map_extension.launch.py
```

### ROS 1 Noetic

```bash
# Choose a startup mode.
roslaunch n3mapping mapping.launch
roslaunch n3mapping localization.launch
roslaunch n3mapping map_extension.launch
```

Choose the mode with the launch file. Set input topics, frames, `map_path` and
`map_save_path` in `config/n3mapping.yaml`. Noetic product localization uses the verified bundle selected in `config/launch_noetic.yaml`
(`product.arguments`); it does not accept raw-map overrides. The managed ETC development
entry receives the selected raw map and session through generated runtime YAML.

Visualization switches and standalone tool options live in `config/launch_noetic.yaml`
and `config/launch_humble.yaml`. Atlas is enabled by default and prepared
automatically when needed. See [Atlas setup](docs/getting_started.md#prepare-an-atlas-for-localization)
to prepare it ahead of startup or manage a fixed deployment.

## Use and reuse a map

The main outputs are `/n3mapping/odometry`, `/n3mapping/path`, and
`/n3mapping/global_map`. `/localization/status` reports the current mode and
localization state. See the [ROS interface](docs/ros_interface.md) for message
fields, frames, and integration details.

Save a mapping or extension session:

```bash
# Humble
ros2 service call /n3mapping/save_map std_srvs/srv/Trigger '{}'

# Noetic
rosservice call /n3mapping/save_map '{}'
```

An explicit save writes the localization map, its enabled Atlas, and `global_map.pcd` even when shutdown point cloud export is disabled. On both ROS versions, the resolved save service publishes JSON on `<save service>/progress` (`std_msgs/String`). Each update gives the actual `stage` and `elapsed_sec`. The Atlas reports scan merging, voxel ordering, spatial indexing, matching geometry, free space, keyframe descriptors, place catalog, writing and verification as they occur. While encoding keyframes, merging scans or computing descriptors, `completed`, `total`, and `stage_eta_sec` reflect measured throughput in the current step. After a successful save in the same node and mode, `eta_sec` estimates the remaining N3M time using measured stage timings and the current keyframe count. An unavailable estimate is omitted. The `written` stage covers N3M files only. ETC reports archive completion separately.

An already localized node can start extending the same map without another
global search. Configure `map_save_path` before startup, then call:

```bash
# Humble
ros2 service call /n3mapping/start_map_extension std_srvs/srv/Trigger '{}'

# Noetic
rosservice call /n3mapping/start_map_extension '{}'
```

This switch requires a current geometric lock. It preserves the live coordinate
transform and localization session.

Saved maps contain `n3map.pbstream` for continued mapping and localization,
its matching `.localization_atlas.pb` cache, and `global_map.pcd` for point-cloud
tools. Keep the map and Atlas together when deploying to another machine.

## Documentation

| Guide | Contents |
| --- | --- |
| [Build and setup](docs/getting_started.md) | Dependencies, ROS builds, configuration, Atlas preparation |
| [Relocalization heatmaps](docs/getting_started.md#analyze-where-a-map-can-relocalize) | Compare starting areas by geometry or simulate cold starts on the same map |
| [ROS interface](docs/ros_interface.md) | Topics, services, coordinate frames, status and timing |
| [Logging and DDS](docs/logging.md) | Log storage, health counters, local point-cloud transport |
| [Field testing](docs/field_testing_zh.md) | Release installation and robot testing, in Chinese |

## License

[BSD 3-Clause](LICENSE).
