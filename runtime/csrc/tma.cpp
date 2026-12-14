#include "engine.h"
#include <c10/cuda/CUDAGuard.h>

namespace jq::runtime {
void Engine::encodeMap(int64_t slot, void *ptr, int64_t rows, int64_t columns, int bk, int bm) {
  alignas(64) CUtensorMap map;
  cuuint64_t dimensions[]{static_cast<cuuint64_t>(columns), static_cast<cuuint64_t>(rows)};
  cuuint64_t strides[]{dimensions[0] * c10::elementSize(dtype)};
  cuuint32_t box[]{static_cast<cuuint32_t>(bk), static_cast<cuuint32_t>(bm)}, elements[]{1, 1};
  auto type =
      dtype == at::kBFloat16 ? CU_TENSOR_MAP_DATA_TYPE_BFLOAT16 : CU_TENSOR_MAP_DATA_TYPE_FLOAT16;
  checkDriver(cuTensorMapEncodeTiled(&map, type, 2, ptr, dimensions, strides, box, elements,
                                     CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                                     CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                                     CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE),
              "cuTensorMapEncodeTiled");
  auto *dest = descriptors.data_ptr<uint8_t>() + slot * sizeof(CUtensorMap);
  checkRuntime(cudaMemcpy(dest, &map, sizeof(map), cudaMemcpyHostToDevice),
               "cudaMemcpy tensor map");
}
void Engine::setWeight(int layer, int index, const at::Tensor &tensor, int bk, int bm) {
  std::lock_guard lock(mutex);
  TORCH_CHECK(layer >= 0 && layer < layers && index >= 0 && index < numWeights,
              "jacquard set_layer_weight got layer=", layer, " weight=", index);
  TORCH_CHECK(tensor.is_cuda() && tensor.get_device() == device && tensor.is_contiguous() &&
                  tensor.scalar_type() == dtype && tensor.dim() == 2,
              "jacquard expected a packed CUDA matrix on cuda:", device, " with dtype ", dtype,
              ", got ", tensor.device(), ' ', tensor.scalar_type(), ' ', tensor.sizes());
  c10::cuda::CUDAGuard guard(device);
  checkRuntime(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
  auto slot = static_cast<int64_t>(layer) * numWeights + index;
  encodeMap(activationMaps + slot, tensor.data_ptr(), tensor.size(0), tensor.size(1), bk, bm);
  auto ptr = tensor.data_ptr();
  checkRuntime(
      cudaMemcpy(addresses.data_ptr<int64_t>() + slot, &ptr, sizeof(ptr), cudaMemcpyHostToDevice),
      "cudaMemcpy weight pointer");
  owners[slot] = tensor;
}
} // namespace jq::runtime
