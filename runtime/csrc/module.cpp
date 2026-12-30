#include "jq/l1/kernel_abi.h"
#include <cuda.h>
#include <pybind11/pybind11.h>
#include <stdexcept>
namespace py = pybind11;
namespace {
void check(CUresult status) {
  if (status != CUDA_SUCCESS) {
    const char *msg = nullptr;
    cuGetErrorString(status, &msg);
    throw std::runtime_error(std::string("Jacquard CUDA: ") + (msg ? msg : "unknown error"));
  }
}
py::tuple properties(int ordinal) {
  check(cuInit(0));
  CUdevice dev;
  check(cuDeviceGet(&dev, ordinal));
  auto attr = [&](CUdevice_attribute key) {
    int value;
    check(cuDeviceGetAttribute(&value, key, dev));
    return value;
  };
  return py::make_tuple(attr(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR),
                        attr(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR),
                        attr(CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT),
                        attr(CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN),
                        attr(CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_BLOCK));
}
struct Kernel {
  CUmodule module;
  CUfunction fn;
  int sms, threads, smem;
  Kernel(py::bytes image, int blocks, int size, int shared)
      : sms(blocks), threads(size), smem(shared) {
    std::string data = image;
    check(cuModuleLoadData(&module, data.data()));
    try {
      check(cuModuleGetFunction(&fn, module, "layer"));
      check(cuFuncSetAttribute(fn, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem));
      int active;
      check(cuOccupancyMaxActiveBlocksPerMultiprocessor(&active, fn, threads, smem));
      if (active != 1)
        throw std::runtime_error("Jacquard launch: expected one resident CTA per SM, got " +
                                 std::to_string(active));
    } catch (...) {
      cuModuleUnload(module);
      throw;
    }
  }
  ~Kernel() { cuModuleUnload(module); }
  void launch(uintptr_t stream, uintptr_t x, uintptr_t ids, uintptr_t weights, uintptr_t first,
              uintptr_t second, uintptr_t y, uintptr_t windows, int tokens) {
    jq::KernelArgs args{reinterpret_cast<void *>(x),           reinterpret_cast<int32_t *>(ids),
                        reinterpret_cast<float *>(weights),    reinterpret_cast<void *>(first),
                        reinterpret_cast<void *>(second),      reinterpret_cast<void *>(y),
                        reinterpret_cast<uint8_t **>(windows), tokens};
    void *params[] = {&args};
    check(cuLaunchCooperativeKernel(fn, sms, 1, 1, threads, 1, 1, smem,
                                    reinterpret_cast<CUstream>(stream), params));
  }
};
} // namespace
PYBIND11_MODULE(_C, m) {
  m.def("properties", &properties);
  py::class_<Kernel>(m, "Kernel")
      .def(py::init<py::bytes, int, int, int>())
      .def("launch", &Kernel::launch);
}
