add_library(jq-lib INTERFACE)
target_include_directories(jq-lib INTERFACE
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${PROJECT_SOURCE_DIR}/third_party/cutlass/include")
install(DIRECTORY "${PROJECT_SOURCE_DIR}/third_party/cutlass/include/cute"
                  "${PROJECT_SOURCE_DIR}/third_party/cutlass/include/cutlass"
        DESTINATION jacquard/include)

install(DIRECTORY jq DESTINATION jacquard/include)
