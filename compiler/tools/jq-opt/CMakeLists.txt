add_executable(jq-opt jq-opt.cpp)
target_link_libraries(jq-opt PRIVATE jq-test-passes jq-compiler MLIROptLib)
install(TARGETS jq-opt RUNTIME DESTINATION jacquard/bin)
