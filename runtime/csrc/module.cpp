#include <cstdint>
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
py::bytes tensorMap(uintptr_t ptr, int bits, int cols, int height, int stride, int rows) {
  alignas(64) CUtensorMap map;
  cuuint64_t dimensions[] = {cuuint64_t(cols), cuuint64_t(height)},
             strides[] = {cuuint64_t(stride)};
  cuuint32_t box[] = {cuuint32_t(1024 / bits), cuuint32_t(rows)}, steps[] = {1, 1};
  auto dtype = bits == 16 ? CU_TENSOR_MAP_DATA_TYPE_BFLOAT16 : CU_TENSOR_MAP_DATA_TYPE_UINT8;
  check(cuTensorMapEncodeTiled(&map, dtype, 2, reinterpret_cast<void *>(ptr), dimensions, strides,
                               box, steps, CU_TENSOR_MAP_INTERLEAVE_NONE,
                               CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                               CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
  return py::bytes(reinterpret_cast<const char *>(&map), sizeof(map));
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
  void launch(uintptr_t stream, py::bytearray args) {
    void *params[] = {PyByteArray_AsString(args.ptr())};
    check(cuLaunchCooperativeKernel(fn, sms, 1, 1, threads, 1, 1, smem,
                                    reinterpret_cast<CUstream>(stream), params));
  }
};
} // namespace
PYBIND11_MODULE(_C, m) {
  m.def("properties", &properties);
  m.def("tensor_map", &tensorMap);
  py::class_<Kernel>(m, "Kernel")
      .def(py::init<py::bytes, int, int, int>())
      .def("launch", &Kernel::launch);
}
