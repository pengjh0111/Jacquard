enable_testing()

function(jq_cuda_test name)
    add_executable(${name} ${name}.cu)
    set_target_properties(${name} PROPERTIES CUDA_ARCHITECTURES "${JQ_LIB_TEST_ARCH}-real")
    target_link_libraries(${name} PRIVATE jq-lib CUDA::cudart)
    target_compile_options(${name} PRIVATE --expt-relaxed-constexpr)
    add_test(NAME ${name} COMMAND ${name})
endfunction()

jq_cuda_test(test_smoke)

jq_cuda_test(test_aref)
jq_cuda_test(test_events)
