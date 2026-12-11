add_executable(jq-compile jq-compile.cpp)
target_link_libraries(jq-compile PRIVATE jq-compiler MLIRParser)
install(TARGETS jq-compile RUNTIME DESTINATION jacquard/bin)
