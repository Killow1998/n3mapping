# Build and start N3Mapping

[Project overview](../README.md) · [ROS interface](ros_interface.md)

## Prerequisites

Use ROS 2 Humble on Ubuntu 22.04 or ROS 1 Noetic on Ubuntu 20.04.
N3Mapping consumes deskewed body-frame point clouds and odometry from a running
LIO frontend. The frontend can run in the same workspace or publish from another one.

The C++ dependencies are PCL, Eigen3, OpenCV, Protobuf, OpenSSL, glog, OpenMP,
TBB, GTSAM and small_gicp. Install the Ubuntu development packages and build tools:

```bash
sudo apt-get update
sudo apt-get install -y build-essential cmake ccache \
  libprotobuf-dev protobuf-compiler libgoogle-glog-dev libpcl-dev \
  libeigen3-dev libopencv-dev libboost-all-dev libtbb-dev libssl-dev
```

Provide [GTSAM](https://github.com/borglab/gtsam/tree/4.1.1) and
[small_gicp](https://github.com/koide3/small_gicp) through your dependency workspace
or CMake prefix.
GTSAM 4.1.1 is used by the existing build profiles; build it with
`GTSAM_USE_SYSTEM_EIGEN=ON` and `GTSAM_BUILD_WITH_MARCH_NATIVE=OFF` to use the
same Eigen as PCL and avoid exporting `-march=native` to N3Mapping. For dependencies
without a ROS environment hook, set `CMAKE_PREFIX_PATH` and `LD_LIBRARY_PATH`
to their install prefix and its `lib` directory. Unpatched GTSAM 4.1.1 uses serial graph elimination.

## Workspace

```bash
mkdir -p ~/ros_ws/src
cd ~/ros_ws/src
git clone https://github.com/Killow1998/n3mapping.git
```

When updating an existing checkout from the top-level `humble/` or `noetic/` layout, select the adapter again and use a fresh CMake build directory for that package. Copy any map paths previously set in `config/localization.yaml` or `config/map_extension.yaml` to `config/n3mapping.yaml`. For different maps per session, use separate parameter files with the node.

For site-specific YAML created before the ScanContext cleanup, carry over the
settings under their current names on both Humble and Noetic.

| Previous key | Current key |
| --- | --- |
| `sc_dist_threshold` | `heading_dist_threshold` |
| `sc_num_candidates` | `heading_num_candidates` |
| `sc_max_radius` | `heading_max_radius` |
| `sc_num_rings` | `heading_num_rings` |
| `sc_num_sectors` | `heading_num_sectors` |
| `reloc_sc_dist_threshold` | `reloc_heading_dist_threshold` |
| `sc_aux_weight` | `heading_aux_weight` |
| `sc_aux_veto_enabled` | `heading_aux_veto_enabled` |
| `sc_aux_veto_threshold` | `heading_aux_veto_threshold` |
| `rhpd_use_sc_yaw` | `rhpd_use_heading_yaw` |

Remove the retired settings `sc_num_exclude_recent`, `reloc_target_mode`,
`rhpd_v2_enable`, `rhpd_v3_enable`, `rhpd_part_a_scale`, and `rhpd_aux_scale`.

Select the adapter before running `rosdep`, so only the intended package is
visible. The selection script creates local ignore markers.

## ROS 2 Humble

```bash
source /opt/ros/humble/setup.bash
cd ~/ros_ws
src/n3mapping/scripts/select_distro_wrapper.sh humble
rosdep install --from-paths src --ignore-src -r -y
```

Keep the cache and build directories between edits. Each build profile has its
own build, install and log paths.

```bash
source /opt/ros/humble/setup.bash
cd ~/ros_ws
# Source any dependency workspace here, before the selected profile below.
src/n3mapping/scripts/select_distro_wrapper.sh humble

export CCACHE_DIR="$PWD/build/ccache" CCACHE_TEMPDIR="$PWD/build/ccache/tmp"
mkdir -p "$CCACHE_TEMPDIR"
ccache --max-size 8G
export CMAKE_BUILD_PARALLEL_LEVEL=4 MAKEFLAGS=-j4
N3M_BUILD_TYPE=RelWithDebInfo
N3M_PROFILE="n3mapping-$N3M_BUILD_TYPE"

colcon --log-base "log/$N3M_PROFILE" build \
  --symlink-install --executor sequential --packages-up-to n3mapping \
  --build-base "build/$N3M_PROFILE" --install-base "install/$N3M_PROFILE" \
  --cmake-args -DCMAKE_BUILD_TYPE="$N3M_BUILD_TYPE" -DBUILD_TESTING=ON \
  -DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache \
  -DCMAKE_EXPORT_COMPILE_COMMANDS=ON \
  -DN3MAPPING_BUILD_RESEARCH_TOOLS=OFF -DN3MAPPING_PRODUCT_COMMIT=

source "install/$N3M_PROFILE/setup.bash"
ros2 pkg prefix n3mapping
```

Once dependencies are built and sourced, use `--packages-select n3mapping` for
package-only iteration. In a new terminal, restore the cache environment and
source ROS/dependencies first, then the chosen profile last. Use `Debug` for
unoptimized debugging, `RelWithDebInfo` for daily development, and `Release` for
runtime comparisons; each value selects its own directories. With GCC they use
`-g`, `-O2 -g -DNDEBUG`, and `-O3 -DNDEBUG`, respectively; `MinSizeRel`
uses `-Os -DNDEBUG`. The wrappers do not override CMake's optimization flags.
Inspect `build/$N3M_PROFILE/n3mapping/compile_commands.json` and `ccache --show-stats`
to verify the effective flags and cache activity. An unchanged build has no
compilations to cache. Cache hits accelerate compilation, not runtime execution.

## ROS 1 Noetic

```bash
source /opt/ros/noetic/setup.bash
cd ~/ros_ws
src/n3mapping/scripts/select_distro_wrapper.sh noetic
rosdep install --from-paths src --ignore-src -r -y
```

```bash
source /opt/ros/noetic/setup.bash
cd ~/ros_ws
src/n3mapping/scripts/select_distro_wrapper.sh noetic

export CCACHE_DIR="$PWD/build/ccache" CCACHE_TEMPDIR="$PWD/build/ccache/tmp"
mkdir -p "$CCACHE_TEMPDIR"
N3M_BUILD_TYPE=RelWithDebInfo
N3M_PROFILE="n3mapping-noetic-$N3M_BUILD_TYPE"
catkin config --init --install --profile "$N3M_PROFILE" \
  --build-space "build/$N3M_PROFILE" --devel-space "devel/$N3M_PROFILE" \
  --install-space "install/$N3M_PROFILE" --log-space "log/$N3M_PROFILE" \
  --cmake-args -DCMAKE_BUILD_TYPE="$N3M_BUILD_TYPE" \
  -DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache \
  -DCMAKE_EXPORT_COMPILE_COMMANDS=ON \
  -DN3MAPPING_BUILD_RESEARCH_TOOLS=OFF -DN3MAPPING_PRODUCT_COMMIT=
catkin build --profile "$N3M_PROFILE" n3mapping --no-status -j4 -p1

source "install/$N3M_PROFILE/setup.bash"
```

Use a separate `Release` profile for
performance testing and `Debug` for unoptimized debugging. Native
[catkin profiles](https://catkin-tools.readthedocs.io/en/latest/verbs/catkin_profile.html)
keep build/devel/install/log paths separate; retain existing profiles and caches.
After dependencies are ready, `catkin build ... --no-deps` limits iteration to
n3mapping.

## Configure and launch

Copy [config/n3mapping.yaml](../config/n3mapping.yaml) for your robot. Set the
input topics, `body_frame`, `world_frame`, `map_path` and `map_save_path`.
By default, map outputs are written to `./map` relative to the node process.
For deployment, set an explicit writable `map_save_path`. Use a separate save
directory when extending a map you want to retain. A failed startup map load
is recorded as `map_load_failed`. Localization reports `map_not_loaded`
when processing observations and withholds map-frame pose output.
The [ROS interface](ros_interface.md) defines frame and velocity conventions.

Pass your configuration to the selected launch file:

```bash
# Humble
ros2 launch n3mapping mapping.launch.py

# Noetic
roslaunch n3mapping mapping.launch
```

Replace `mapping` with `localization` or `map_extension` to change the startup
mode. Set map paths in `config/n3mapping.yaml`. Noetic product localization selects its verified bundle
in `config/launch_noetic.yaml`. Visualization is configured in
`config/launch_noetic.yaml` or `config/launch_humble.yaml`; launch accepts no arguments.
The launch files default to
`OMP_WAIT_POLICY=PASSIVE` unless it is already set in the environment.

Set explicit map or product-bundle paths for installed deployments. See the [field guide](field_testing_zh.md)
for versioned release installation and test capture.

## Prepare an Atlas for localization

An Atlas stores map-derived registration geometry, frame/submap descriptors,
heading features and visibility data so localization can reuse them. Saving a
map generates its Atlas automatically. The first load of an older map also
prepares or updates its default Atlas. To move that one-time work ahead of
startup, compile it after building and sourcing the workspace:

```bash
# Humble
ros2 run n3mapping n3mapping_localization_atlas_compile --map /path/to/n3map.pbstream --ensure

# Noetic
rosrun n3mapping n3mapping_localization_atlas_compile --map /path/to/n3map.pbstream --ensure
```

`--ensure` validates the Atlas against the source map, the compiler's localization
configuration and the current cache format. It reuses a matching file in place
and builds a replacement when needed. For deployments with an explicit
`reloc_atlas_path`, pass that path as `--output` before starting localization.

When a route revisits a place, the Atlas groups nearby views that share
visible surfaces. It omits redundant views from retrieval and keeps
complementary views as separate starting poses for registration. All
keyframes stay in the map for trajectory optimization. During mapping
and continuation, new surface coverage can trigger an earlier keyframe.
The configured distance and rotation still limit the spacing.
If only the view grouping is outdated, loading keeps the original
registration geometry and rebuilds the grouping in memory. A newly saved
Atlas includes the grouping.

When ranking relocalization candidates, N3Mapping gives less weight to
surfaces that later scans have repeatedly seen through. Scans from one
50 cm viewpoint cell contribute at most one vote per surface. A nearer
obstacle or a missing return supplies no evidence of removal. With the
default settings, at least three different cells must see the surface and
three others must see past it. This affects ranking only. It does not
delete map points or relax the geometric checks.

The Atlas stores these weights. Saving a continuation recomputes them from
the saved keyframes. For an explicitly selected v5 Atlas without the weights,
localization computes them in memory on each load. Run `--ensure` before
deployment to avoid repeating that work.

Atlas is enabled by default in both ROS adapters and the C++ core. Saving a map
also generates `<map_path>.localization_atlas.pb`, including maps without loop
or shared-plane constraints. Keep the two files together. With the default
empty `reloc_atlas_path`, loading regenerates missing, outdated or mismatched
caches from the map's point clouds using the active configuration. The new
cache is used immediately and reused on later loads. The map itself is not
rewritten. Cache publication failure reports an error and retains the previous
live session; the map directory must be writable for automatic preparation.

An explicit `reloc_atlas_path` remains an externally managed artifact, including
Product bundles and frozen deployments. Its map/configuration fingerprints
must match; it is read without automatic changes. Compile a replacement before
switching that deployment to the new artifact.
`--output` selects a new file and `--force` replaces an existing one.

Precomputation adds map-save time, disk usage, and resident target geometry
during localization in exchange for less online preparation. Set
`reloc_atlas_enable: false` to use the ordinary profile's local preparation path
on a memory-constrained deployment or an older map. Product localization
requires Atlas. Existing robot YAML files keep their explicit setting.
Newly compiled Atlases use the sectioned v5 format. Recompile older explicit
sidecars with the binary that will read them. Keep separate map directories
or explicit sidecar paths when comparing different versions.

Humble launch files use a 64 MiB Fast DDS SHM profile with normal UDP interfaces
when `FASTRTPS_DEFAULT_PROFILES_FILE` is unset. Existing profiles are preserved;
`dds_profile` in `config/launch_humble.yaml` selects the default profile. See [DDS and container setup](logging.md#humble-and-fast-dds-shared-memory)
for the supplied single-host profile and container capacity.

## Analyze where a map can relocalize

Run the heatmap tool after saving a map. It reads the pbstream and optionally
its matching Atlas. It is separate from the map save operation and does not
need a running ROS graph. Both ROS packages install the tool.

### Choose a starting area

Start with `--tier fast`. Supply the height of the point cloud frame origin
above the floor (53 cm in this example) and the desired grid spacing.

```bash
ros2 run n3mapping n3mapping_relocalizability_heatmap \
  --map /path/to/n3map.pbstream --atlas /path/to/n3map.pbstream.localization_atlas.pb \
  --grid-size 0.5 --sensor-height 0.53 --tier fast \
  --threads 4 --output-dir /path/to/ground
```

On Noetic replace `ros2 run` with `rosrun`. Choose a tier:

| Option | Open locally | What it shows |
| --- | --- | --- |
| `--tier fast` | `fast.html` | Rank starting areas by map geometry without running registration. |
| `--tier precise` (grid default) | `grid.html` | Run cold starts with synthetic scans from the same map. |
| `--tier both` | `fast.html`, then `grid.html` | Preview the area first, then simulate every sampled position. |

Blue areas rank higher than orange areas. Click a point to see its percentile
among the sampled positions on this map. The ranking combines how well nearby
structures constrain horizontal motion with how different the view is from
similar places, including on other floors.

A high rank is **not** a success probability or a check for traversability.
Verify candidate starts with fresh scans from a separate visit. Blank areas
have not been evaluated.

### Simulate cold starts

Use the precise tier to check for ambiguity, missed locks and wrong locks
under simulated disturbances. The query and reference share the same map,
so even a perfect score does not establish real-world reliability. Set
`--lock-min-margin` to match the deployment configuration.

```bash
ros2 run n3mapping n3mapping_relocalizability_heatmap \
  --map /path/to/n3map.pbstream --atlas /path/to/n3map.pbstream.localization_atlas.pb \
  --grid-size 0.5 --sensor-height 0.53 --tier both --parallel-cells \
  --headings 4 --max-frames 10 --lock-min-margin 0.25 --threads 4 \
  --output-dir /path/to/ground
```

`--parallel-cells` gives each worker a separate, single-threaded localizer.
The worker count is bounded by `--threads` and the number of sites. Omit it
on memory-constrained machines to use one localizer. In parallel mode, use
process-level CPU measurements; individual trial records omit `cpu_ms`
because the process counter includes other workers.

In `grid.html`, click a sample to inspect its headings. Red dots mark
wrong locks, orange dots mark timeouts and gray cells lack observations.
Blank areas are unevaluated. Both tiers also write JSON and a colored PCD.
Only the precise JSON includes trial poses, decisions and costs.

### Evaluate a fixed set of positions

Replace `--grid-size 0.5` with `--sites /path/to/ground/fast.json` to reuse
the preview positions. Keep the sensor height, heading count and masking
settings unchanged for comparisons. A custom site list can also describe a
room, stairs or several floors. Use the pbstream SHA-256 and map coordinates
in metres. Each `z` is the support height, **not** the sensor height.

```json
{
  "map_sha256": "<sha256 of n3map.pbstream>",
  "cells": [{"x": 1.05, "y": 2.05, "z": 0.0, "seed": 1},
            {"x": 1.15, "y": 2.05, "z": 0.0, "seed": 5}],
  "regions": ["Room", "Room"],
  "surface": {"resolution_m": 0.1, "tiles": [[10, 20, 0, 1], [11, 20, 1, 1]]}
}
```

`seed` starts the sequence for the headings at that position. The optional
`regions` array supplies one view name per position. The optional `surface`
uses tiles of the form `[column, row, nearest_site, weight, site, weight, ...]`,
with zero-based site indices and positive weights. The first site assigns
the tile to its region. Supply weights only along connected surfaces, not
through walls or between overlapping floors. The display interpolates these
tiles; they do not add trials. Without tiles a custom list displays points.

### Refine a regular grid

Add `--adaptive` to sample narrow passages, steps, wrong locks and sharp
changes in success rate more closely. With the settings above, the tool
evaluates observed floor patches at 25 cm spacing and eight headings in
those areas. The rest of the map keeps 50 cm spacing and four headings.
Toggle **局部加密** to compare the two resolutions at the same zoom.
Hollow red circles preserve warnings from the original grid. The counters
use only the displayed trials, so refined areas contribute more trials.
Use the original grid for like-for-like comparisons between maps. In
`grid.json`, each refined cell keeps its original results and stores the
additional samples under `children`.

The tool follows observed floor surfaces from the mapped trajectory, including
nearby areas without keyframes. It samples a stationary scan at each heading
from the map, using the recorded tilt and an estimated field of view. Each
trial starts without a known map pose. Scans have 20% independent dropout
and 2 cm Gaussian noise per axis. Add `--mask-deg 60` to hide a fixed random
60° azimuth sector throughout each trial. Repeat with a different output
directory for an unobstructed comparison.

The default display counts first locks within 25 cm and 5° of the simulated
pose. The 10 cm view tightens the position limit. Timeouts count as failures.
Insufficient observations are excluded. These fractions describe simulated
starts on this map. They do not establish real-world success probabilities
or certify the floor as traversable. Finer spacing, more headings and longer
searches increase offline work without changing the online map.

### Inspect recorded keyframes

```bash
ros2 run n3mapping n3mapping_relocalizability_heatmap \
  --map /path/to/n3map.pbstream --atlas /path/to/n3map.pbstream.localization_atlas.pb \
  --output-dir /path/to/heatmap
```

On Noetic, use `rosrun n3mapping n3mapping_relocalizability_heatmap` with the
same arguments. The tool produces `relocalizability.json` with per-keyframe
scores, thresholds and reasons, plus colored keyframe and full-map PCDs.
`--help` lists threshold, output voxel size and thread overrides.

Remote aliasing uses frame-level RHPD and Heading comparisons, with the best
forward and reversed matches reported separately. Nearby observations within
8 m horizontally and 1.8 m vertically are local unless separated by an occupied
barrier. The geometric score uses point-to-plane linearization at the saved
pose against nearby independent scans, then removes the effect of yaw via a
Schur complement. Yellow or red can describe different failure modes, so use
the reason codes before selecting a relocalization point. The tool assesses the
supplied map and its poses offline.
