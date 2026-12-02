set(research_dir ${N3MAPPING_ROOT}/maintenance)
set(research_tools ${research_dir}/tools)
if(COMMAND ament_package)
  set(research_ros humble)
  set(research_bin lib/${PROJECT_NAME})
  set(research_share share/${PROJECT_NAME})
  set(research_tests ${BUILD_TESTING})
  set(research_python ${Python3_EXECUTABLE})
else()
  set(research_ros noetic)
  set(research_bin ${CATKIN_PACKAGE_BIN_DESTINATION})
  set(research_share ${CATKIN_PACKAGE_SHARE_DESTINATION})
  set(research_tests ${CATKIN_ENABLE_TESTING})
  set(research_python ${PYTHON_EXECUTABLE})
endif()

foreach(tool IN ITEMS planar_geometry_eval registration_cross_eval synthetic_relocalization_eval kitti360_eval m2dgr_eval)
  add_executable(n3mapping_${tool} ${research_tools}/evaluation/n3mapping_${tool}.cpp)
  target_link_libraries(n3mapping_${tool} n3mapping_core)
endforeach()
foreach(tool IN ITEMS planar_geometry_eval registration_cross_eval)
  target_include_directories(n3mapping_${tool} PRIVATE ${JSONCPP_INCLUDE_DIRS})
  target_link_libraries(n3mapping_${tool} ${JSONCPP_LIBRARIES})
endforeach()
target_link_libraries(n3mapping_planar_geometry_eval TBB::tbb)
target_link_libraries(n3mapping_m2dgr_eval OpenSSL::Crypto)
add_executable(n3mapping_kitti360_reader ${research_tools}/evaluation/n3mapping_kitti360_reader.cpp)
set(research_targets n3mapping_planar_geometry_eval n3mapping_registration_cross_eval
  n3mapping_synthetic_relocalization_eval n3mapping_kitti360_eval n3mapping_m2dgr_eval
  n3mapping_kitti360_reader n3mapping_synthetic_relocalization_visualizer)

if(research_ros STREQUAL "humble")
  add_executable(n3mapping_rhpd_recall_eval ${research_tools}/evaluation/rhpd_recall_eval.cpp)
  target_link_libraries(n3mapping_rhpd_recall_eval n3mapping_core)
  add_executable(n3mapping_synthetic_relocalization_publisher
    ${research_tools}/evaluation/n3mapping_synthetic_relocalization_publisher.cpp)
  target_link_libraries(n3mapping_synthetic_relocalization_publisher n3mapping_core)
  ament_target_dependencies(n3mapping_synthetic_relocalization_publisher rclcpp sensor_msgs nav_msgs pcl_conversions)
  add_executable(n3mapping_synthetic_relocalization_visualizer
    ${research_tools}/evaluation/n3mapping_synthetic_relocalization_visualizer.cpp)
  target_link_libraries(n3mapping_synthetic_relocalization_visualizer n3mapping_core)
  ament_target_dependencies(n3mapping_synthetic_relocalization_visualizer rclcpp sensor_msgs visualization_msgs pcl_conversions)
  list(APPEND research_targets n3mapping_rhpd_recall_eval n3mapping_synthetic_relocalization_publisher)
else()
  add_executable(n3mapping_synthetic_relocalization_visualizer
    ${research_dir}/ros_wrapper/noetic/src/synthetic_relocalization_visualizer.cpp)
  target_link_libraries(n3mapping_synthetic_relocalization_visualizer n3mapping_core ${catkin_LIBRARIES})
  set_target_properties(${research_targets} PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CATKIN_DEVEL_PREFIX}/${research_bin})
endif()
install(TARGETS ${research_targets} RUNTIME DESTINATION ${research_bin})

set(research_programs
  ${research_tools}/evaluation/n3mapping_dataset_readiness.py
  ${research_tools}/evaluation/n3mapping_episode_benchmark.py
  ${research_tools}/evaluation/n3mapping_episode_diagnose.py
  ${research_tools}/evaluation/n3mapping_episode_freeze.py
  ${research_tools}/evaluation/n3mapping_episode_review_prepare.py
  ${research_tools}/evaluation/n3mapping_eval_matrix.py
  ${research_tools}/evaluation/n3mapping_frozen_bev_verifier_audit.py
  ${research_tools}/evaluation/n3mapping_keyframe_surface_support_audit.py
  ${research_tools}/evaluation/n3mapping_loop_candidate_benchmark.py
  ${research_tools}/evaluation/n3mapping_loop_debug_analyze.py
  ${research_tools}/evaluation/n3mapping_multiview_free_space_audit.py
  ${research_tools}/evaluation/n3mapping_runtime_signal_audit.py
  ${research_tools}/evaluation/n3mapping_surface_overlap_audit.py
  ${research_tools}/evaluation/n3mapping_verifier_pair_freeze.py
  ${research_tools}/evaluation/n3mapping_verifier_split_freeze.py
  ${research_tools}/product/n3mapping_fa02_freeze.py
  ${research_tools}/product/n3mapping_fa02_gate.py
  ${research_tools}/product/n3mapping_fa02_run.py
  ${research_tools}/product/n3mapping_fa02b_gate.py
  ${research_tools}/product/n3mapping_fa02b_run.py
  ${research_tools}/product/n3mapping_process_resource_sample.py
  ${research_tools}/product/n3mapping_product_gate.py
  ${research_tools}/product/n3mapping_product_preflight.py
  ${research_tools}/product/n3mapping_raw_lio_replay_evidence.py
  ${research_tools}/product/n3mapping_runtime_performance_analyze.py
  ${research_tools}/product/n3mapping_runtime_performance_gate.py
  ${research_tools}/product/n3mapping_runtime_performance_run.py
  ${research_tools}/product/n3mapping_submap_graph_trial_compare.py
  ${research_tools}/product/n3mapping_submap_graph_trial_qualify.py
  ${research_tools}/replay/extract_ros1_relocalization_manifest.py
  ${research_tools}/replay/n3mapping_ros1_raw_bag_inventory.py
  ${research_tools}/replay/n3mapping_same_frame_reference_join.py
)
if(research_ros STREQUAL "humble")
  list(APPEND research_programs
    ${research_tools}/evaluation/n3mapping_eval_compare.py
    ${research_tools}/evaluation/n3mapping_eval_validate.py
    ${research_tools}/evaluation/n3mapping_synthetic_eval_gate.py
    ${research_tools}/evaluation/run_synthetic_relocalization_matrix.py
    ${research_tools}/product/n3mapping_product_authority_runner.py
  )
  install(FILES ${research_dir}/test/fixtures/eval_v2/synthetic_frozen_contract.yaml
    DESTINATION ${research_share}/eval_contracts)
endif()
install(PROGRAMS ${research_programs} DESTINATION ${research_bin})
install(DIRECTORY ${research_dir}/ros_wrapper/${research_ros}/launch/ DESTINATION ${research_share}/launch)
install(FILES ${research_dir}/config/launch_${research_ros}_research.yaml DESTINATION ${research_share}/config)

if(research_tests)
  foreach(test IN ITEMS kitti360_reader kitti360_eval m2dgr_eval)
    n3mapping_add_core_test(test_${test} SOURCES ${research_dir}/test/tools/test_${test}.cpp LIBRARIES n3mapping_core)
  endforeach()
  foreach(test IN ITEMS registration_probe submap_builder submap_graph_trial submap_graph_trial_runtime synthetic_relocalization)
    n3mapping_add_core_test(test_research_${test} SOURCES ${research_dir}/test/core/test_${test}.cpp LIBRARIES n3mapping_core)
  endforeach()
  if(research_ros STREQUAL "noetic" AND TARGET test_noetic_live_output_queues)
    target_sources(test_noetic_live_output_queues PRIVATE ${research_dir}/test/ros/test_noetic_live_output_queues.cpp)
  endif()
  set(research_python_tests
    test_n3mapping_data_contract_tools
    test_n3mapping_fa02_tools
    test_n3mapping_fa02b_tools
    test_n3mapping_product_gate
    test_n3mapping_product_preflight
    test_n3mapping_raw_lio_replay_evidence
    test_n3mapping_runtime_performance_analyze
    test_n3mapping_runtime_performance_gate
    test_n3mapping_runtime_performance_run
    test_n3mapping_submap_graph_trial_compare
    test_n3mapping_submap_graph_trial_qualify
  )
  if(research_ros STREQUAL "humble")
    list(APPEND research_python_tests test_n3mapping_eval_tools)
  endif()
  foreach(test IN LISTS research_python_tests)
    add_test(NAME ${test} COMMAND ${research_python} -B ${research_dir}/test/tools/${test}.py)
    set_tests_properties(${test} PROPERTIES TIMEOUT 60 ENVIRONMENT "PYTHONDONTWRITEBYTECODE=1")
  endforeach()
endif()
