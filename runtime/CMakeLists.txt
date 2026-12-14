find_library(JQ_TORCH_PYTHON torch_python HINTS "${TORCH_INSTALL_PREFIX}/lib" REQUIRED)
python_add_library(jq-runtime MODULE WITH_SOABI
    csrc/module.cpp csrc/engine.cpp csrc/tma.cpp csrc/launch.cpp csrc/residency.cu)
set_target_properties(jq-runtime PROPERTIES CUDA_ARCHITECTURES "${JQ_LIB_TEST_ARCH}-real" OUTPUT_NAME _C INSTALL_RPATH_USE_LINK_PATH TRUE)
target_include_directories(jq-runtime PRIVATE ${TORCH_INCLUDE_DIRS})
target_link_libraries(jq-runtime PRIVATE jq-lib ${TORCH_LIBRARIES} "${JQ_TORCH_PYTHON}"
                                          CUDA::cuda_driver CUDA::cudart)
install(TARGETS jq-runtime LIBRARY DESTINATION jacquard)
