cmake_minimum_required(VERSION 3.28)
project(jacquard LANGUAGES C CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

set(JQ_LLVM_PREFIX "${CMAKE_CURRENT_SOURCE_DIR}/third_party/install/llvm" CACHE PATH
    "LLVM and MLIR installation prefix")
set(JQ_LIB_TEST_ARCH "90a" CACHE STRING "CUDA architecture for jq-lib tests")
find_package(MLIR REQUIRED CONFIG PATHS "${JQ_LLVM_PREFIX}/lib/cmake/mlir" NO_DEFAULT_PATH)
list(APPEND CMAKE_MODULE_PATH "${MLIR_CMAKE_DIR}" "${LLVM_CMAKE_DIR}")
include(TableGen)
include(AddLLVM)
include(AddMLIR)

find_package(CUDAToolkit 12.4 REQUIRED)
find_package(Python 3.10 REQUIRED COMPONENTS Interpreter Development.Module)
execute_process(
    COMMAND "${Python_EXECUTABLE}" -c "import torch; print(torch.utils.cmake_prefix_path)"
    OUTPUT_VARIABLE JQ_TORCH_PREFIX OUTPUT_STRIP_TRAILING_WHITESPACE
    COMMAND_ERROR_IS_FATAL ANY)
# Torch config appends its detected architectures to global CUDA flags.
set(JQ_PROJECT_CUDA_FLAGS "${CMAKE_CUDA_FLAGS}")
find_package(Torch 2.6 REQUIRED CONFIG PATHS "${JQ_TORCH_PREFIX}" NO_DEFAULT_PATH)
set(CMAKE_CUDA_FLAGS "${JQ_PROJECT_CUDA_FLAGS}")
unset(JQ_PROJECT_CUDA_FLAGS)

add_subdirectory(compiler)
add_subdirectory(lib)
add_subdirectory(runtime)
add_subdirectory(tests/lit)
add_subdirectory(tests/lib)
