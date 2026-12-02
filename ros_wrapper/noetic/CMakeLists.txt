cmake_minimum_required(VERSION 3.10)
project(n3mapping)

if(POLICY CMP0074)
  cmake_policy(SET CMP0074 NEW)
endif()

set(N3MAPPING_ROOT "${CMAKE_CURRENT_LIST_DIR}/../..")
get_filename_component(N3MAPPING_ROOT "${N3MAPPING_ROOT}" ABSOLUTE)

add_compile_definitions(N3MAPPING_SOURCE_DIR="${N3MAPPING_ROOT}")
option(N3MAPPING_BUILD_RESEARCH_TOOLS
  "Build the dev branch research tools and evaluation suite." OFF)
if(N3MAPPING_BUILD_RESEARCH_TOOLS AND NOT EXISTS "${N3MAPPING_ROOT}/maintenance/research.cmake")
  message(FATAL_ERROR "Research tools are maintained on the dev branch.")
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
include(${N3MAPPING_ROOT}/cmake/n3mapping_product_identity.cmake)
add_compile_options(-Wall -Wextra)

find_package(catkin REQUIRED COMPONENTS
  roscpp
  std_msgs
  std_srvs
  sensor_msgs
  nav_msgs
  geometry_msgs
  visualization_msgs
  tf2_ros
  message_filters
  pcl_ros
  pcl_conversions
  message_generation
)

add_message_files(
  DIRECTORY msg
  BASE_DIR ${N3MAPPING_ROOT}/interfaces/msg
  FILES RelocalizationStatus.msg
)
generate_messages(
  DEPENDENCIES std_msgs geometry_msgs
)

include(${N3MAPPING_ROOT}/cmake/n3mapping_dependencies.cmake)

add_custom_target(n3mapping_proto_headers ALL
  COMMAND ${CMAKE_COMMAND} -E make_directory ${CATKIN_DEVEL_PREFIX}/include
  COMMAND ${CMAKE_COMMAND} -E copy_if_different ${PROTO_HDRS} ${CATKIN_DEVEL_PREFIX}/include
  DEPENDS ${PROTO_HDRS})

include_directories(
  ${N3MAPPING_ROOT}/include
  ${CMAKE_CURRENT_SOURCE_DIR}/include
  ${PCL_INCLUDE_DIRS}
  ${EIGEN3_INCLUDE_DIR}
  ${OpenCV_INCLUDE_DIRS}
  ${GTSAM_INCLUDE_DIR}
  ${PROTOBUF_INCLUDE_DIRS}
  ${PROTO_GEN_DIR}
  ${GLOG_INCLUDE_DIRS}
  ${catkin_INCLUDE_DIRS}
)

link_directories(${PCL_LIBRARY_DIRS})
add_definitions(${PCL_DEFINITIONS})

include(${N3MAPPING_ROOT}/cmake/n3mapping_core.cmake)
include(${N3MAPPING_ROOT}/cmake/n3mapping_nav_resource_reader.cmake)

add_library(n3mapping_core SHARED
  ${N3MAPPING_CORE_SOURCES}
)
n3mapping_guard_product_target(n3mapping_core)
n3mapping_configure_core_target(n3mapping_core)

n3mapping_add_nav_resource_reader(n3map_nav_resource_reader)
add_dependencies(n3map_nav_resource_reader n3mapping_proto_headers)

add_library(n3mapping_noetic_wrapper SHARED
  src/config_noetic.cpp
  src/conversions.cpp
)
n3mapping_guard_product_target(n3mapping_noetic_wrapper)
target_include_directories(n3mapping_noetic_wrapper PUBLIC
  ${N3MAPPING_ROOT}/include
  ${CMAKE_CURRENT_SOURCE_DIR}/include
  ${catkin_INCLUDE_DIRS}
  ${PROTO_GEN_DIR}
)
target_link_libraries(n3mapping_noetic_wrapper
  n3mapping_core
  ${catkin_LIBRARIES}
  ${PCL_LIBRARIES}
)
set_target_properties(n3mapping_core n3mapping_noetic_wrapper PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY ${CATKIN_DEVEL_PREFIX}/lib
)
set_target_properties(n3map_nav_resource_reader PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY ${CATKIN_DEVEL_PREFIX}/lib
)

add_library(n3mapping_noetic_node_impl STATIC
  src/n3mapping_node_lifecycle.cpp
  src/n3mapping_node_logging.cpp
  src/n3mapping_node_live.cpp
  src/n3mapping_node_backend.cpp
  src/n3mapping_node_visualization.cpp
  src/n3mapping_node_map.cpp
)
n3mapping_guard_product_target(n3mapping_noetic_node_impl)
target_link_libraries(n3mapping_noetic_node_impl PUBLIC
  log4cxx
  n3mapping_noetic_wrapper
  ${catkin_LIBRARIES}
)
add_dependencies(n3mapping_noetic_node_impl
  ${${PROJECT_NAME}_EXPORTED_TARGETS}
  ${catkin_EXPORTED_TARGETS}
)
add_executable(n3mapping_node src/n3mapping_node.cpp)
n3mapping_guard_product_target(n3mapping_node)
target_link_libraries(n3mapping_node n3mapping_noetic_node_impl)
add_dependencies(n3mapping_node ${${PROJECT_NAME}_EXPORTED_TARGETS})
set_target_properties(n3mapping_node PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY ${CATKIN_DEVEL_PREFIX}/lib/${PROJECT_NAME}
)

add_executable(n3mapping_localization_atlas_compile
  ${N3MAPPING_ROOT}/tools/map/n3mapping_localization_atlas_compile.cpp
)
target_link_libraries(n3mapping_localization_atlas_compile
  n3mapping_core
  glog::glog
)
set_target_properties(n3mapping_localization_atlas_compile PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY ${CATKIN_DEVEL_PREFIX}/lib/${PROJECT_NAME}
)

add_executable(n3mapping_relocalizability_heatmap
  ${N3MAPPING_ROOT}/tools/map/n3mapping_relocalizability_heatmap.cpp
)
target_link_libraries(n3mapping_relocalizability_heatmap n3mapping_core)
set_target_properties(n3mapping_relocalizability_heatmap PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY ${CATKIN_DEVEL_PREFIX}/lib/${PROJECT_NAME}
)

add_executable(n3mapping_filter_nav_pbstream
  ${N3MAPPING_ROOT}/tools/map/n3mapping_filter_nav_pbstream.cpp
)
target_link_libraries(n3mapping_filter_nav_pbstream
  n3mapping_core
  ${PCL_LIBRARIES}
)
set_target_properties(n3mapping_filter_nav_pbstream PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY ${CATKIN_DEVEL_PREFIX}/lib/${PROJECT_NAME}
)

add_executable(n3mapping_dense_trajectory_export
  ${N3MAPPING_ROOT}/tools/map/n3mapping_dense_trajectory_export.cpp
)
target_link_libraries(n3mapping_dense_trajectory_export
  n3map_nav_resource_reader
  OpenSSL::Crypto
)
set_target_properties(n3mapping_dense_trajectory_export PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY ${CATKIN_DEVEL_PREFIX}/lib/${PROJECT_NAME}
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
set_target_properties(n3mapping_relocalization_manifest_eval PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY ${CATKIN_DEVEL_PREFIX}/lib/${PROJECT_NAME}
)

catkin_package(
  INCLUDE_DIRS include ../../include
  LIBRARIES n3mapping_core n3map_nav_resource_reader n3mapping_noetic_wrapper
  CATKIN_DEPENDS
    roscpp
    std_msgs
    std_srvs
    sensor_msgs
    nav_msgs
    geometry_msgs
    visualization_msgs
    tf2_ros
    message_filters
    pcl_ros
    pcl_conversions
    message_runtime
)

install(TARGETS
  n3mapping_core
  n3map_nav_resource_reader
  n3mapping_noetic_wrapper
  n3mapping_node
  n3mapping_localization_atlas_compile
  n3mapping_relocalizability_heatmap
  n3mapping_filter_nav_pbstream
  n3mapping_dense_trajectory_export
  n3mapping_relocalization_manifest_eval
  ARCHIVE DESTINATION ${CATKIN_PACKAGE_LIB_DESTINATION}
  LIBRARY DESTINATION ${CATKIN_PACKAGE_LIB_DESTINATION}
  RUNTIME DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)

install(PROGRAMS
  ${N3MAPPING_ROOT}/tools/product/n3mapping_product_bundle.py
  ${N3MAPPING_ROOT}/tools/product/n3mapping_support_bundle.py
  ${N3MAPPING_ROOT}/tools/product/n3mapping_product_identity.py
  ${N3MAPPING_ROOT}/tools/product/n3mapping_product_runtime.py
  ${N3MAPPING_ROOT}/tools/replay/n3mapping_deterministic_ros2_replay.py
  ${N3MAPPING_ROOT}/tools/product/n3mapping_ros1_raw_bag_slice.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)

install(DIRECTORY ${N3MAPPING_ROOT}/include/
  DESTINATION ${CATKIN_PACKAGE_INCLUDE_DESTINATION}
)
install(FILES ${PROTO_HDRS} DESTINATION ${CATKIN_GLOBAL_INCLUDE_DESTINATION})

install(DIRECTORY include/
  DESTINATION ${CATKIN_PACKAGE_INCLUDE_DESTINATION}
)

install(DIRECTORY ${N3MAPPING_ROOT}/config
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}
)
install(PROGRAMS scripts/yaml_arguments.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)
install(FILES
  launch/development_runtime.launch
  launch/localization.launch
  launch/map_extension.launch
  launch/mapping.launch
  launch/n3_noetic.rviz
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}/launch
)

install(FILES ${N3MAPPING_ROOT}/tools/product/requirements-product-tools.txt
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}
)

if(CATKIN_ENABLE_TESTING)
  add_test(NAME test_logging_ros_e2e
    COMMAND ${PYTHON_EXECUTABLE} -B ${N3MAPPING_ROOT}/test/e2e/logging_ros_e2e.py
      --ros noetic --node $<TARGET_FILE:n3mapping_node>)
  set_tests_properties(test_logging_ros_e2e PROPERTIES TIMEOUT 60 RUN_SERIAL TRUE)

  add_test(NAME test_map_extension_ros_e2e
    COMMAND ${PYTHON_EXECUTABLE} -B ${N3MAPPING_ROOT}/test/e2e/map_extension_ros_e2e.py
      --ros noetic --node $<TARGET_FILE:n3mapping_node>)
  set_tests_properties(test_map_extension_ros_e2e PROPERTIES TIMEOUT 120 RUN_SERIAL TRUE)

  add_test(
    NAME test_noetic_output_smoke
    COMMAND ${PYTHON_EXECUTABLE} -B ${N3MAPPING_ROOT}/test/e2e/noetic_output_smoke.py
      $<TARGET_FILE:n3mapping_node>
  )
  set_tests_properties(test_noetic_output_smoke PROPERTIES TIMEOUT 60)

  catkin_add_gtest(test_noetic_live_output_queues
    ${N3MAPPING_ROOT}/test/ros/test_noetic_live_output_queues.cpp
    ${N3MAPPING_ROOT}/test/support/n3mapping_gtest_main.cpp
  )
  if(TARGET test_noetic_live_output_queues)
    target_link_libraries(test_noetic_live_output_queues ${catkin_LIBRARIES})
  endif()
  catkin_add_gtest(test_ros_output_contract
    ${N3MAPPING_ROOT}/test/ros/test_ros_output_contract.cpp
    ${N3MAPPING_ROOT}/test/support/n3mapping_gtest_main.cpp)
  if(TARGET test_ros_output_contract)
    target_include_directories(test_ros_output_contract PRIVATE ${JSONCPP_INCLUDE_DIRS})
    target_link_libraries(test_ros_output_contract n3mapping_noetic_wrapper ${JSONCPP_LIBRARIES})
  endif()

  include(${N3MAPPING_ROOT}/cmake/n3mapping_checks.cmake)
  include(${N3MAPPING_ROOT}/cmake/n3mapping_core_tests.cmake)

  n3mapping_add_static_checks()

  add_test(
    NAME test_n3mapping_support_bundle
    COMMAND ${PYTHON_EXECUTABLE} -B ${N3MAPPING_ROOT}/test/tools/test_n3mapping_support_bundle.py
  )
  set_tests_properties(test_n3mapping_support_bundle PROPERTIES TIMEOUT 30)

  add_test(
    NAME test_n3mapping_product_bundle
    COMMAND ${CMAKE_COMMAND} -E env
      PYTHONDONTWRITEBYTECODE=1
      ${PYTHON_EXECUTABLE} -B
      ${N3MAPPING_ROOT}/test/tools/test_n3mapping_product_bundle.py
  )
  set_tests_properties(test_n3mapping_product_bundle PROPERTIES TIMEOUT 30)

  add_test(
    NAME test_n3mapping_product_runtime
    COMMAND ${CMAKE_COMMAND} -E env
      PYTHONDONTWRITEBYTECODE=1
      ${PYTHON_EXECUTABLE} -B
      ${N3MAPPING_ROOT}/test/tools/test_n3mapping_product_runtime.py
  )
  set_tests_properties(test_n3mapping_product_runtime PROPERTIES TIMEOUT 30)

  add_test(
    NAME test_n3mapping_source_tree_guard
    COMMAND ${CMAKE_COMMAND} -E env
      PYTHONDONTWRITEBYTECODE=1
      ${PYTHON_EXECUTABLE} -B
      ${N3MAPPING_ROOT}/test/tools/test_n3mapping_source_tree_guard.py
  )
  set_tests_properties(test_n3mapping_source_tree_guard PROPERTIES TIMEOUT 30)

  add_test(
    NAME test_n3mapping_ros1_raw_bag_slice
    COMMAND ${CMAKE_COMMAND} -E env
      PYTHONDONTWRITEBYTECODE=1
      ${PYTHON_EXECUTABLE} -B
      ${N3MAPPING_ROOT}/test/tools/test_n3mapping_ros1_raw_bag_slice.py
  )
  set_tests_properties(test_n3mapping_ros1_raw_bag_slice PROPERTIES TIMEOUT 60)

  add_test(
    NAME test_config_reaches_behaviour
    COMMAND ${CMAKE_COMMAND} -E env
      PYTHONDONTWRITEBYTECODE=1
      ${PYTHON_EXECUTABLE} -B
      ${N3MAPPING_ROOT}/test/core/test_config_reaches_behaviour.py
  )
  set_tests_properties(test_config_reaches_behaviour PROPERTIES TIMEOUT 60)

endif()

if(N3MAPPING_BUILD_RESEARCH_TOOLS)
  include(${N3MAPPING_ROOT}/maintenance/research.cmake)
endif()
