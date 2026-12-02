cmake_minimum_required(VERSION 3.10)
project(n3mapping)

if(POLICY CMP0074)
  cmake_policy(SET CMP0074 NEW)
endif()

set(N3MAPPING_ROOT "${CMAKE_CURRENT_LIST_DIR}/../..")
get_filename_component(N3MAPPING_ROOT "${N3MAPPING_ROOT}" ABSOLUTE)

add_compile_definitions(N3MAPPING_SOURCE_DIR="${N3MAPPING_ROOT}")
option(BUILD_TESTING "Build the testing tree." OFF)
option(N3MAPPING_BUILD_RESEARCH_TOOLS
  "Build and install offline synthetic/dataset/research tools." OFF)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
include(${N3MAPPING_ROOT}/cmake/n3mapping_product_identity.cmake)
add_compile_options(-Wall -Wextra)

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(std_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(visualization_msgs REQUIRED)
find_package(std_srvs REQUIRED)
find_package(message_filters REQUIRED)
find_package(tf2 REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(tf2_geometry_msgs REQUIRED)
find_package(pcl_conversions REQUIRED)
find_package(rosidl_default_generators REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME}
  "${N3MAPPING_ROOT}/interfaces:msg/RelocalizationStatus.msg"
  DEPENDENCIES std_msgs geometry_msgs
)

include(${N3MAPPING_ROOT}/cmake/n3mapping_dependencies.cmake)

include_directories(
  ${N3MAPPING_ROOT}/include
  ${PCL_INCLUDE_DIRS}
  ${EIGEN3_INCLUDE_DIR}
  ${OpenCV_INCLUDE_DIRS}
  ${GTSAM_INCLUDE_DIR}
  ${PROTOBUF_INCLUDE_DIRS}
  ${PROTO_GEN_DIR}
  ${GLOG_INCLUDE_DIRS}
)

link_directories(${PCL_LIBRARY_DIRS})
add_definitions(${PCL_DEFINITIONS})

include(${N3MAPPING_ROOT}/cmake/n3mapping_core.cmake)
include(${N3MAPPING_ROOT}/cmake/n3mapping_nav_resource_reader.cmake)
include(${N3MAPPING_ROOT}/cmake/n3mapping_humble.cmake)
include(${N3MAPPING_ROOT}/cmake/n3mapping_tests.cmake)
include(${N3MAPPING_ROOT}/cmake/n3mapping_checks.cmake)

set(N3MAPPING_HUMBLE_WRAPPER_SOURCES
  ${CMAKE_CURRENT_SOURCE_DIR}/src/config_humble.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/src/conversions.cpp
)

add_library(n3mapping_core SHARED
  ${N3MAPPING_CORE_SOURCES}
)
n3mapping_guard_product_target(n3mapping_core)
n3mapping_configure_core_target(n3mapping_core)

n3mapping_add_nav_resource_reader(n3map_nav_resource_reader)

add_library(n3mapping_humble_wrapper SHARED
  ${N3MAPPING_HUMBLE_WRAPPER_SOURCES}
)
n3mapping_guard_product_target(n3mapping_humble_wrapper)
n3mapping_configure_humble_wrapper_target(n3mapping_humble_wrapper)

rosidl_get_typesupport_target(n3mapping_typesupport_target
  ${PROJECT_NAME} rosidl_typesupport_cpp)
# Production and live-output E2E tests link the same compiled node methods.
add_library(n3mapping_humble_node_impl STATIC
  ${CMAKE_CURRENT_SOURCE_DIR}/src/n3mapping_node_lifecycle.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/src/n3mapping_node_logging.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/src/n3mapping_node_live.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/src/n3mapping_node_backend.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/src/n3mapping_node_visualization.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/src/n3mapping_node_map.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/src/n3mapping_node_probe.cpp
)
n3mapping_guard_product_target(n3mapping_humble_node_impl)
n3mapping_configure_humble_node_target(n3mapping_humble_node_impl)
target_link_libraries(n3mapping_humble_node_impl "${n3mapping_typesupport_target}")

add_executable(n3mapping_node
  ${CMAKE_CURRENT_SOURCE_DIR}/src/n3mapping_node.cpp
)
n3mapping_guard_product_target(n3mapping_node)
target_link_libraries(n3mapping_node n3mapping_humble_node_impl)

add_executable(n3mapping_localization_atlas_compile
  ${N3MAPPING_ROOT}/tools/map/n3mapping_localization_atlas_compile.cpp
)
target_link_libraries(n3mapping_localization_atlas_compile
  n3mapping_core
  glog::glog
)

add_executable(n3mapping_relocalizability_heatmap
  ${N3MAPPING_ROOT}/tools/map/n3mapping_relocalizability_heatmap.cpp
)
target_link_libraries(n3mapping_relocalizability_heatmap
  n3mapping_core
  glog::glog
)

add_executable(n3mapping_rhpd_recall_eval
  ${N3MAPPING_ROOT}/tools/evaluation/rhpd_recall_eval.cpp
)
target_link_libraries(n3mapping_rhpd_recall_eval
  n3mapping_core
  ${PCL_LIBRARIES}
)

add_executable(n3mapping_filter_nav_pbstream
  ${N3MAPPING_ROOT}/tools/map/n3mapping_filter_nav_pbstream.cpp
)
target_link_libraries(n3mapping_filter_nav_pbstream
  n3mapping_core
  ${PCL_LIBRARIES}
)

add_executable(n3mapping_dense_trajectory_export
  ${N3MAPPING_ROOT}/tools/map/n3mapping_dense_trajectory_export.cpp
)
target_link_libraries(n3mapping_dense_trajectory_export
  n3map_nav_resource_reader
  OpenSSL::Crypto
)

add_executable(n3mapping_relocalization_manifest_eval
  ${N3MAPPING_ROOT}/tools/evaluation/n3mapping_relocalization_manifest_eval.cpp
)
n3mapping_guard_product_target(n3mapping_relocalization_manifest_eval)
target_link_libraries(n3mapping_relocalization_manifest_eval
  n3mapping_core
  ${PCL_LIBRARIES}
  glog::glog
)

if(N3MAPPING_BUILD_RESEARCH_TOOLS)
  add_executable(n3mapping_planar_geometry_eval
    ${N3MAPPING_ROOT}/tools/evaluation/n3mapping_planar_geometry_eval.cpp
  )
  target_include_directories(n3mapping_planar_geometry_eval PRIVATE ${JSONCPP_INCLUDE_DIRS})
  target_link_libraries(n3mapping_planar_geometry_eval n3mapping_core ${JSONCPP_LIBRARIES} TBB::tbb)

  add_executable(n3mapping_registration_cross_eval
    ${N3MAPPING_ROOT}/tools/evaluation/n3mapping_registration_cross_eval.cpp
  )
  target_link_libraries(n3mapping_registration_cross_eval
    n3mapping_core
    ${PCL_LIBRARIES}
    glog::glog
  )

  add_executable(n3mapping_synthetic_relocalization_eval
    ${N3MAPPING_ROOT}/tools/evaluation/n3mapping_synthetic_relocalization_eval.cpp
  )
  target_link_libraries(n3mapping_synthetic_relocalization_eval
    n3mapping_core
    ${PCL_LIBRARIES}
    glog::glog
  )

  add_executable(n3mapping_kitti360_reader
    ${N3MAPPING_ROOT}/tools/evaluation/n3mapping_kitti360_reader.cpp
  )

  add_executable(n3mapping_kitti360_eval
    ${N3MAPPING_ROOT}/tools/evaluation/n3mapping_kitti360_eval.cpp
  )
  target_link_libraries(n3mapping_kitti360_eval
    n3mapping_core
    ${PCL_LIBRARIES}
    glog::glog
  )

  add_executable(n3mapping_m2dgr_eval
    ${N3MAPPING_ROOT}/tools/evaluation/n3mapping_m2dgr_eval.cpp
  )
  target_link_libraries(n3mapping_m2dgr_eval
    n3mapping_core
    ${PCL_LIBRARIES}
    glog::glog
    OpenSSL::Crypto
  )

  add_executable(n3mapping_synthetic_relocalization_publisher
    ${N3MAPPING_ROOT}/tools/evaluation/n3mapping_synthetic_relocalization_publisher.cpp
  )
  target_link_libraries(n3mapping_synthetic_relocalization_publisher
    n3mapping_core
    ${PCL_LIBRARIES}
  )
  ament_target_dependencies(n3mapping_synthetic_relocalization_publisher
    rclcpp
    sensor_msgs
    nav_msgs
    pcl_conversions
  )

  add_executable(n3mapping_synthetic_relocalization_visualizer
    ${N3MAPPING_ROOT}/tools/evaluation/n3mapping_synthetic_relocalization_visualizer.cpp
  )
  target_link_libraries(n3mapping_synthetic_relocalization_visualizer
    n3mapping_core
    ${PCL_LIBRARIES}
  )
  ament_target_dependencies(n3mapping_synthetic_relocalization_visualizer
    rclcpp
    sensor_msgs
    visualization_msgs
    pcl_conversions
  )
endif()

install(TARGETS
  n3mapping_core
  n3map_nav_resource_reader
  n3mapping_humble_wrapper
  n3mapping_node
  n3mapping_localization_atlas_compile
  n3mapping_relocalizability_heatmap
  n3mapping_filter_nav_pbstream
  n3mapping_dense_trajectory_export
  n3mapping_relocalization_manifest_eval
  n3mapping_rhpd_recall_eval
  EXPORT export_n3mapping
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION lib/${PROJECT_NAME}
)

install(PROGRAMS
  ${N3MAPPING_ROOT}/tools/replay/extract_ros1_relocalization_manifest.py
  ${N3MAPPING_ROOT}/tools/replay/n3mapping_ros1_raw_bag_inventory.py
  ${N3MAPPING_ROOT}/tools/replay/n3mapping_same_frame_reference_join.py
  ${N3MAPPING_ROOT}/tools/product/n3mapping_product_bundle.py
  ${N3MAPPING_ROOT}/tools/product/n3mapping_support_bundle.py
  ${N3MAPPING_ROOT}/tools/product/n3mapping_product_gate.py
  ${N3MAPPING_ROOT}/tools/product/n3mapping_product_identity.py
  ${N3MAPPING_ROOT}/tools/product/n3mapping_product_preflight.py
  ${N3MAPPING_ROOT}/tools/product/n3mapping_product_authority_runner.py
  ${N3MAPPING_ROOT}/tools/product/n3mapping_product_runtime.py
  ${N3MAPPING_ROOT}/tools/replay/n3mapping_deterministic_ros2_replay.py
  ${N3MAPPING_ROOT}/tools/replay/n3mapping_normalize_point_time.py
  ${N3MAPPING_ROOT}/tools/product/n3mapping_raw_lio_replay_evidence.py
  ${N3MAPPING_ROOT}/tools/product/n3mapping_ros1_raw_bag_slice.py
  ${N3MAPPING_ROOT}/tools/product/n3mapping_submap_graph_trial_qualify.py
  ${N3MAPPING_ROOT}/tools/product/n3mapping_submap_graph_trial_compare.py
  ${N3MAPPING_ROOT}/tools/product/n3mapping_runtime_performance_analyze.py
  ${N3MAPPING_ROOT}/tools/product/n3mapping_process_resource_sample.py
  ${N3MAPPING_ROOT}/tools/product/n3mapping_runtime_performance_run.py
  ${N3MAPPING_ROOT}/tools/product/n3mapping_runtime_performance_gate.py
  DESTINATION lib/${PROJECT_NAME}
)

if(N3MAPPING_BUILD_RESEARCH_TOOLS)
  install(TARGETS
    n3mapping_planar_geometry_eval
    n3mapping_registration_cross_eval
    n3mapping_synthetic_relocalization_eval
    n3mapping_kitti360_reader
    n3mapping_kitti360_eval
    n3mapping_m2dgr_eval
    n3mapping_synthetic_relocalization_publisher
    n3mapping_synthetic_relocalization_visualizer
    RUNTIME DESTINATION lib/${PROJECT_NAME}
  )

  install(PROGRAMS
    ${N3MAPPING_ROOT}/tools/evaluation/run_synthetic_relocalization_matrix.py
    ${N3MAPPING_ROOT}/tools/evaluation/n3mapping_loop_debug_analyze.py
    ${N3MAPPING_ROOT}/tools/evaluation/n3mapping_loop_candidate_benchmark.py
    ${N3MAPPING_ROOT}/tools/evaluation/n3mapping_dataset_readiness.py
    ${N3MAPPING_ROOT}/tools/evaluation/n3mapping_episode_freeze.py
    ${N3MAPPING_ROOT}/tools/evaluation/n3mapping_episode_benchmark.py
    ${N3MAPPING_ROOT}/tools/evaluation/n3mapping_episode_diagnose.py
    ${N3MAPPING_ROOT}/tools/evaluation/n3mapping_episode_review_prepare.py
    ${N3MAPPING_ROOT}/tools/evaluation/n3mapping_surface_overlap_audit.py
    ${N3MAPPING_ROOT}/tools/evaluation/n3mapping_runtime_signal_audit.py
    ${N3MAPPING_ROOT}/tools/evaluation/n3mapping_keyframe_surface_support_audit.py
    ${N3MAPPING_ROOT}/tools/evaluation/n3mapping_multiview_free_space_audit.py
    ${N3MAPPING_ROOT}/tools/evaluation/n3mapping_verifier_pair_freeze.py
    ${N3MAPPING_ROOT}/tools/evaluation/n3mapping_verifier_split_freeze.py
    ${N3MAPPING_ROOT}/tools/evaluation/n3mapping_frozen_bev_verifier_audit.py
    ${N3MAPPING_ROOT}/tools/evaluation/n3mapping_eval_matrix.py
    ${N3MAPPING_ROOT}/tools/evaluation/n3mapping_eval_validate.py
    ${N3MAPPING_ROOT}/tools/evaluation/n3mapping_eval_compare.py
    ${N3MAPPING_ROOT}/tools/evaluation/n3mapping_synthetic_eval_gate.py
    ${N3MAPPING_ROOT}/tools/product/n3mapping_fa02_freeze.py
    ${N3MAPPING_ROOT}/tools/product/n3mapping_fa02_gate.py
    ${N3MAPPING_ROOT}/tools/product/n3mapping_fa02_run.py
    ${N3MAPPING_ROOT}/tools/product/n3mapping_fa02b_gate.py
    ${N3MAPPING_ROOT}/tools/product/n3mapping_fa02b_run.py
    DESTINATION lib/${PROJECT_NAME}
  )

  install(FILES
    ${N3MAPPING_ROOT}/test/fixtures/eval_v2/synthetic_frozen_contract.yaml
    DESTINATION share/${PROJECT_NAME}/eval_contracts
  )
endif()

install(FILES ${PROTO_HDRS} DESTINATION include)
ament_export_targets(export_n3mapping HAS_LIBRARY_TARGET)
ament_export_dependencies(
  rclcpp
  std_msgs
  sensor_msgs
  nav_msgs
  geometry_msgs
  visualization_msgs
  std_srvs
  message_filters
  tf2
  tf2_ros
  tf2_geometry_msgs
  pcl_conversions
  rosidl_default_runtime
  small_gicp
  OpenSSL
  OpenMP
  Eigen3
  GTSAM
  PCL
  OpenCV
  Protobuf
  glog
)

install(DIRECTORY ${N3MAPPING_ROOT}/include/
  DESTINATION include
)

install(DIRECTORY include/
  DESTINATION include
)

install(FILES
  launch/n3_launch.py
  launch/localization.launch.py
  launch/map_extension.launch.py
  launch/mapping.launch.py
  launch/n3.rviz
  DESTINATION share/${PROJECT_NAME}/launch
)
if(N3MAPPING_BUILD_RESEARCH_TOOLS)
  install(FILES
    launch/synthetic_relocalization_visualization.launch.py
    launch/synthetic_relocalization_visualization.rviz
    DESTINATION share/${PROJECT_NAME}/launch
  )
endif()

install(DIRECTORY ${N3MAPPING_ROOT}/config/
  DESTINATION share/${PROJECT_NAME}/config
)

install(FILES ${N3MAPPING_ROOT}/tools/product/requirements-product-tools.txt
  DESTINATION share/${PROJECT_NAME}
)

if(BUILD_TESTING)
  n3mapping_find_test_dependencies()
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  add_test(NAME test_logging_ros_e2e
    COMMAND ${Python3_EXECUTABLE} -B ${N3MAPPING_ROOT}/test/e2e/logging_ros_e2e.py
      --ros humble --node $<TARGET_FILE:n3mapping_node>)
  set_tests_properties(test_logging_ros_e2e PROPERTIES TIMEOUT 60 RUN_SERIAL TRUE)

  add_test(NAME test_map_extension_ros_e2e
    COMMAND ${Python3_EXECUTABLE} -B ${N3MAPPING_ROOT}/test/e2e/map_extension_ros_e2e.py
      --ros humble --node $<TARGET_FILE:n3mapping_node>)
  set_tests_properties(test_map_extension_ros_e2e PROPERTIES TIMEOUT 120 RUN_SERIAL TRUE)

  add_test(
    NAME test_n3mapping_support_bundle
    COMMAND ${Python3_EXECUTABLE} -B ${N3MAPPING_ROOT}/test/tools/test_n3mapping_support_bundle.py
  )
  set_tests_properties(test_n3mapping_support_bundle PROPERTIES TIMEOUT 30)

  add_test(
    NAME test_n3mapping_product_bundle
    COMMAND ${CMAKE_COMMAND} -E env
      PYTHONDONTWRITEBYTECODE=1
      ${Python3_EXECUTABLE} -B ${N3MAPPING_ROOT}/test/tools/test_n3mapping_product_bundle.py
  )
  set_tests_properties(test_n3mapping_product_bundle PROPERTIES TIMEOUT 30)

  add_test(
    NAME test_n3mapping_product_gate
    COMMAND ${CMAKE_COMMAND} -E env
      PYTHONDONTWRITEBYTECODE=1
      ${Python3_EXECUTABLE} -B ${N3MAPPING_ROOT}/test/tools/test_n3mapping_product_gate.py
  )
  set_tests_properties(test_n3mapping_product_gate PROPERTIES TIMEOUT 30)

  add_test(
    NAME test_n3mapping_product_runtime
    COMMAND ${CMAKE_COMMAND} -E env
      PYTHONDONTWRITEBYTECODE=1
      ${Python3_EXECUTABLE} -B ${N3MAPPING_ROOT}/test/tools/test_n3mapping_product_runtime.py
  )
  set_tests_properties(test_n3mapping_product_runtime PROPERTIES TIMEOUT 30)

  add_test(
    NAME test_n3mapping_product_preflight
    COMMAND ${CMAKE_COMMAND} -E env
      PYTHONDONTWRITEBYTECODE=1
      ${Python3_EXECUTABLE} -B ${N3MAPPING_ROOT}/test/tools/test_n3mapping_product_preflight.py
  )
  set_tests_properties(test_n3mapping_product_preflight PROPERTIES TIMEOUT 60)

  add_test(
    NAME test_n3mapping_source_tree_guard
    COMMAND ${CMAKE_COMMAND} -E env
      PYTHONDONTWRITEBYTECODE=1
      ${Python3_EXECUTABLE} -B
      ${N3MAPPING_ROOT}/test/tools/test_n3mapping_source_tree_guard.py
  )
  set_tests_properties(test_n3mapping_source_tree_guard PROPERTIES TIMEOUT 30)

  add_test(
    NAME test_n3mapping_raw_lio_replay_evidence
    COMMAND ${CMAKE_COMMAND} -E env
      PYTHONDONTWRITEBYTECODE=1
      ${Python3_EXECUTABLE} -B ${N3MAPPING_ROOT}/test/tools/test_n3mapping_raw_lio_replay_evidence.py
  )
  set_tests_properties(test_n3mapping_raw_lio_replay_evidence PROPERTIES TIMEOUT 60)

  add_test(
    NAME test_n3mapping_normalize_point_time
    COMMAND ${CMAKE_COMMAND} -E env PYTHONDONTWRITEBYTECODE=1
      ${Python3_EXECUTABLE} -B ${N3MAPPING_ROOT}/test/tools/test_n3mapping_normalize_point_time.py
  )
  set_tests_properties(test_n3mapping_normalize_point_time PROPERTIES TIMEOUT 30)

  add_test(
    NAME test_n3mapping_ros1_raw_bag_slice
    COMMAND ${CMAKE_COMMAND} -E env
      PYTHONDONTWRITEBYTECODE=1
      ${Python3_EXECUTABLE} -B ${N3MAPPING_ROOT}/test/tools/test_n3mapping_ros1_raw_bag_slice.py
  )
  set_tests_properties(test_n3mapping_ros1_raw_bag_slice PROPERTIES TIMEOUT 60)

  add_test(
    NAME test_config_reaches_behaviour
    COMMAND ${CMAKE_COMMAND} -E env
      PYTHONDONTWRITEBYTECODE=1
      ${Python3_EXECUTABLE} -B ${N3MAPPING_ROOT}/test/core/test_config_reaches_behaviour.py
  )
  set_tests_properties(test_config_reaches_behaviour PROPERTIES TIMEOUT 60)

  add_test(
    NAME test_n3mapping_data_contract_tools
    COMMAND ${CMAKE_COMMAND} -E env
      PYTHONDONTWRITEBYTECODE=1
      ${Python3_EXECUTABLE} -B ${N3MAPPING_ROOT}/test/tools/test_n3mapping_data_contract_tools.py
  )
  set_tests_properties(test_n3mapping_data_contract_tools PROPERTIES TIMEOUT 30)

  add_test(
    NAME test_n3mapping_submap_graph_trial_qualify
    COMMAND ${CMAKE_COMMAND} -E env
      PYTHONDONTWRITEBYTECODE=1
      ${Python3_EXECUTABLE} -B
      ${N3MAPPING_ROOT}/test/tools/test_n3mapping_submap_graph_trial_qualify.py
  )
  set_tests_properties(test_n3mapping_submap_graph_trial_qualify PROPERTIES TIMEOUT 30)

  add_test(
    NAME test_n3mapping_submap_graph_trial_compare
    COMMAND ${CMAKE_COMMAND} -E env
      PYTHONDONTWRITEBYTECODE=1
      ${Python3_EXECUTABLE} -B
      ${N3MAPPING_ROOT}/test/tools/test_n3mapping_submap_graph_trial_compare.py
  )
  set_tests_properties(test_n3mapping_submap_graph_trial_compare PROPERTIES TIMEOUT 30)

  add_test(
    NAME test_n3mapping_runtime_performance_analyze
    COMMAND ${CMAKE_COMMAND} -E env
      PYTHONDONTWRITEBYTECODE=1
      ${Python3_EXECUTABLE} -B
      ${N3MAPPING_ROOT}/test/tools/test_n3mapping_runtime_performance_analyze.py
  )
  set_tests_properties(test_n3mapping_runtime_performance_analyze PROPERTIES TIMEOUT 30)

  add_test(
    NAME test_n3mapping_runtime_performance_run
    COMMAND ${CMAKE_COMMAND} -E env
      PYTHONDONTWRITEBYTECODE=1
      ${Python3_EXECUTABLE} -B
      ${N3MAPPING_ROOT}/test/tools/test_n3mapping_runtime_performance_run.py
  )
  set_tests_properties(test_n3mapping_runtime_performance_run PROPERTIES TIMEOUT 30)

  add_test(
    NAME test_n3mapping_runtime_performance_gate
    COMMAND ${CMAKE_COMMAND} -E env
      PYTHONDONTWRITEBYTECODE=1
      ${Python3_EXECUTABLE} -B
      ${N3MAPPING_ROOT}/test/tools/test_n3mapping_runtime_performance_gate.py
  )
  set_tests_properties(test_n3mapping_runtime_performance_gate PROPERTIES TIMEOUT 30)

  if(N3MAPPING_BUILD_RESEARCH_TOOLS)
    add_test(
      NAME test_n3mapping_eval_tools
      COMMAND ${CMAKE_COMMAND} -E env
        PYTHONDONTWRITEBYTECODE=1
        ${Python3_EXECUTABLE} -B ${N3MAPPING_ROOT}/test/tools/test_n3mapping_eval_tools.py
    )
    set_tests_properties(test_n3mapping_eval_tools PROPERTIES TIMEOUT 60)

    add_test(
      NAME test_n3mapping_fa02_tools
      COMMAND ${CMAKE_COMMAND} -E env
        PYTHONDONTWRITEBYTECODE=1
        ${Python3_EXECUTABLE} -B ${N3MAPPING_ROOT}/test/tools/test_n3mapping_fa02_tools.py
    )
    set_tests_properties(test_n3mapping_fa02_tools PROPERTIES TIMEOUT 60)

    add_test(
      NAME test_n3mapping_fa02b_tools
      COMMAND ${CMAKE_COMMAND} -E env
        PYTHONDONTWRITEBYTECODE=1
        ${Python3_EXECUTABLE} -B ${N3MAPPING_ROOT}/test/tools/test_n3mapping_fa02b_tools.py
    )
    set_tests_properties(test_n3mapping_fa02b_tools PROPERTIES TIMEOUT 60)
  endif()

  ament_add_gtest(test_ros_output_contract ${N3MAPPING_ROOT}/test/ros/test_ros_output_contract.cpp)
  target_compile_definitions(test_ros_output_contract PRIVATE N3MAPPING_ROS2_OUTPUT_TEST)
  target_include_directories(test_ros_output_contract PRIVATE ${JSONCPP_INCLUDE_DIRS})
  target_link_libraries(test_ros_output_contract n3mapping_humble_wrapper ${JSONCPP_LIBRARIES})
  ament_target_dependencies(test_ros_output_contract nav_msgs)

  ament_add_gtest(test_humble_conversions ${N3MAPPING_ROOT}/test/ros/test_humble_conversions.cpp)
  target_link_libraries(test_humble_conversions n3mapping_humble_wrapper)
  ament_target_dependencies(test_humble_conversions nav_msgs sensor_msgs pcl_conversions)

  ament_add_gtest(test_humble_live_output ${N3MAPPING_ROOT}/test/ros/test_humble_live_output.cpp TIMEOUT 60)
  target_link_libraries(test_humble_live_output n3mapping_humble_node_impl)
  target_include_directories(test_humble_live_output PRIVATE ${JSONCPP_INCLUDE_DIRS})
  target_link_libraries(test_humble_live_output "${n3mapping_typesupport_target}" ${JSONCPP_LIBRARIES})

  ament_add_gtest(test_product_config_humble
    ${N3MAPPING_ROOT}/test/ros/test_product_config_humble.cpp)
  if(TARGET test_product_config_humble)
    target_link_libraries(test_product_config_humble
      n3mapping_core
      n3mapping_humble_wrapper
    )
    ament_target_dependencies(test_product_config_humble rclcpp)
  endif()

  include(${N3MAPPING_ROOT}/cmake/n3mapping_core_tests.cmake)

  n3mapping_add_static_checks()
endif()

ament_package()
