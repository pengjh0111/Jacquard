include_directories(SYSTEM ${LLVM_INCLUDE_DIRS} ${MLIR_INCLUDE_DIRS})
include_directories("${CMAKE_CURRENT_SOURCE_DIR}/include" "${CMAKE_CURRENT_BINARY_DIR}/include")
add_definitions(${LLVM_DEFINITIONS})
if(NOT LLVM_ENABLE_RTTI)
    add_compile_options(-fno-rtti)
endif()

add_subdirectory(include/jq/Transforms)
add_subdirectory(include/jq/Dialect/Graph)
add_subdirectory(include/jq/Dialect/Tile)
add_subdirectory(include/jq/Dialect/Warp)
add_subdirectory(include/jq/Dialect/Sched)
add_library(jq-compiler STATIC
    lib/Dialect/Graph/Graph.cpp
    lib/Dialect/Tile/Tile.cpp
    lib/Dialect/Warp/Warp.cpp
    lib/Dialect/Sched/Sched.cpp
    lib/Emit/CudaEmitter.cpp
    lib/Emit/ObjectEmitter.cpp
    lib/Support/OpRegistry.cpp
    lib/Support/Derived.cpp
    lib/Support/ScheduleFile.cpp
    lib/Support/RuntimeTables.cpp
    lib/Support/CostModel.cpp
    lib/Support/SpecFiles.cpp
    lib/Support/Specs.cpp
    lib/Transforms/AttachSpecs.cpp
    lib/Transforms/GraphNormalize.cpp
    lib/Transforms/GraphLayout.cpp
    lib/Transforms/GraphToTile.cpp
    lib/Transforms/TileEvents.cpp
    lib/Transforms/TileDecompose.cpp
    lib/Support/Capabilities.cpp
    lib/Transforms/ChooseCapabilities.cpp
    lib/Transforms/ChooseSchedule.cpp
    lib/Transforms/TileToWarp.cpp
    lib/Transforms/ObjectLowering.cpp
    lib/Transforms/WarpRoles.cpp
    lib/Transforms/WarpToSched.cpp)
add_dependencies(jq-compiler JqPassIncGen JqGraphIncGen JqTileIncGen JqWarpIncGen JqSchedIncGen)
target_link_libraries(jq-compiler PUBLIC MLIRIR MLIRPass MLIRFuncDialect)

add_library(jq-test-passes STATIC test/lib/TestRename.cpp test/lib/TestCostModel.cpp)
add_dependencies(jq-test-passes JqGraphIncGen JqTileIncGen JqWarpIncGen)
target_link_libraries(jq-test-passes PRIVATE jq-compiler)

add_subdirectory(tools/jq-opt)
add_subdirectory(tools/jq-compile)
install(DIRECTORY "${PROJECT_SOURCE_DIR}/targets/" DESTINATION jacquard/targets)
install(FILES config/policy.yaml DESTINATION jacquard/data)
install(DIRECTORY ${CMAKE_SOURCE_DIR}/calibration/ DESTINATION jacquard/data/calibration
        FILES_MATCHING PATTERN "*.json")
