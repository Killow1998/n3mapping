set(map_tools "${N3MAPPING_ROOT}/tools/map")
add_executable(n3mapping_relocalizability_heatmap
  ${map_tools}/n3mapping_relocalizability_heatmap.cpp
  ${map_tools}/heatmap_input.cpp
  ${map_tools}/ground_grid.cpp
  ${map_tools}/grid_relocalization.cpp
  ${map_tools}/grid_trials.cpp
  ${map_tools}/grid_report.cpp
  ${map_tools}/grid_preview.cpp
  ${map_tools}/grid_sweep.cpp
)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${map_tools}/grid_view.html")
file(READ "${map_tools}/grid_view.html" grid_view)
file(GENERATE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/grid_view.h"
  CONTENT "constexpr char kGridView[] = R\"n3m(${grid_view})n3m\";\n")
target_include_directories(n3mapping_relocalizability_heatmap PRIVATE
  ${CMAKE_CURRENT_BINARY_DIR} ${JSONCPP_INCLUDE_DIRS})
target_link_libraries(n3mapping_relocalizability_heatmap n3mapping_core ${JSONCPP_LIBRARIES})
