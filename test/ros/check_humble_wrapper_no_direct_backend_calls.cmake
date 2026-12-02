set(FORBIDDEN_PATTERNS
  "detectLoopCandidates("
  "incrementalOptimize("
  "WorldLocalizing"
  "MappingResuming"
  "LoopClosureManager"
  "GraphOptimizer"
  "PointCloudMatcher"
  "MapSerializer"
  "KeyframeManager"
  "RelocalizationOutputAuthority"
  "core::RealtimeOdometry"
  "localizationStatusJson("
  "updateCorrection("
  "last_observation_stamp_"
  "last_correction_stamp_"
)

set(CHECK_FILES
  "${ROOT_DIR}/ros_wrapper/humble/src/n3mapping_node.cpp"
)

foreach(CHECK_DIR
    "${ROOT_DIR}/ros_wrapper/humble/include/n3mapping/humble"
    "${ROOT_DIR}/ros_wrapper/humble/src")
  if(EXISTS "${CHECK_DIR}")
    file(GLOB_RECURSE WRAPPER_FILES
      "${CHECK_DIR}/*.h"
      "${CHECK_DIR}/*.hpp"
      "${CHECK_DIR}/*.hh"
      "${CHECK_DIR}/*.c"
      "${CHECK_DIR}/*.cc"
      "${CHECK_DIR}/*.cpp"
    )
    list(APPEND CHECK_FILES ${WRAPPER_FILES})
  endif()
endforeach()

set(OFFENDING_FILES "")

foreach(CHECK_FILE IN LISTS CHECK_FILES)
  if(NOT EXISTS "${CHECK_FILE}")
    continue()
  endif()

  file(READ "${CHECK_FILE}" FILE_CONTENTS)
  foreach(FORBIDDEN_PATTERN IN LISTS FORBIDDEN_PATTERNS)
    string(FIND "${FILE_CONTENTS}" "${FORBIDDEN_PATTERN}" PATTERN_INDEX)
    if(NOT PATTERN_INDEX EQUAL -1)
      list(APPEND OFFENDING_FILES
        "${CHECK_FILE}: forbidden backend token '${FORBIDDEN_PATTERN}'")
    endif()
  endforeach()
endforeach()

if(OFFENDING_FILES)
  list(JOIN OFFENDING_FILES "\n" OFFENDING_OUTPUT)
  message(FATAL_ERROR
    "Humble wrapper directly references backend internals:\n${OFFENDING_OUTPUT}")
endif()

file(READ "${ROOT_DIR}/ros_wrapper/humble/src/n3mapping_node_backend.cpp" BACKEND_CONTENTS)
if(NOT BACKEND_CONTENTS MATCHES "executor\\.spin_all\\(std::chrono::milliseconds\\([1-9][0-9]*\\)\\)")
  message(FATAL_ERROR
    "Humble localization admission must drain ready callbacks before processing. Use executor.spin_all with a positive millisecond budget in N3MappingNode::spinOnce; spin_some alone leaves DDS input queued.")
endif()
