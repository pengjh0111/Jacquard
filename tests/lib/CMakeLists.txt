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

jq_cuda_test(test_tma_load_tile)
target_link_libraries(test_tma_load_tile PRIVATE CUDA::cuda_driver)
jq_cuda_test(test_gather_rows)

jq_cuda_test(test_mma_chain_ss)
jq_cuda_test(test_epilogues)

jq_cuda_test(test_topk_select)
jq_cuda_test(test_combine_rows)
jq_cuda_test(test_plan_moe)
jq_cuda_test(test_cluster)
jq_cuda_test(test_remote)
jq_cuda_test(test_tma_ext)
target_link_libraries(test_tma_ext PRIVATE CUDA::cuda_driver)
jq_cuda_test(test_bulk)
jq_cuda_test(test_async)
jq_cuda_test(test_reduce)
jq_cuda_test(test_policy)
jq_cuda_test(test_control)
