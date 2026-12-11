add_library(jq-lib INTERFACE)
target_include_directories(jq-lib INTERFACE
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${PROJECT_SOURCE_DIR}/third_party/cutlass/include")
install(DIRECTORY "${PROJECT_SOURCE_DIR}/third_party/cutlass/include/cute"
                  "${PROJECT_SOURCE_DIR}/third_party/cutlass/include/cutlass"
        DESTINATION jacquard/include)

install(DIRECTORY jq DESTINATION jacquard/include)

set_source_files_properties(tools/jq-lib-manifest.cpp PROPERTIES LANGUAGE CUDA)
add_executable(jq-lib-manifest tools/jq-lib-manifest.cpp)
set_target_properties(jq-lib-manifest PROPERTIES CUDA_ARCHITECTURES "${JQ_LIB_TEST_ARCH}-real")
target_link_libraries(jq-lib-manifest PRIVATE jq-lib)
add_custom_command(OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/ops.json"
    COMMAND jq-lib-manifest "${CMAKE_CURRENT_BINARY_DIR}/ops.json"
    DEPENDS jq-lib-manifest VERBATIM)
add_custom_target(jq-lib-registry ALL DEPENDS "${CMAKE_CURRENT_BINARY_DIR}/ops.json")
install(TARGETS jq-lib-manifest RUNTIME DESTINATION jacquard/bin)
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/ops.json" DESTINATION jacquard/data)
