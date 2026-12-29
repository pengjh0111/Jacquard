#include "engine.h"
#include <c10/cuda/CUDAFunctions.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

namespace jq::runtime {
void Engine::upload(void *dest, const void *source, size_t bytes) const {
  // Allocation reuse is ordered on the PyTorch stream. Finish the setup copy
  // before the host buffer dies or the caller can submit a graph on another stream.
  c10::cuda::memcpy_and_sync(dest, source, bytes, cudaMemcpyHostToDevice,
                             c10::cuda::getCurrentCUDAStream(device).stream());
}

void Engine::encodeMap(CUtensorMap &map, void *ptr, int64_t rows, int64_t columns, int bk,
                       int bm) const {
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
  CUtensorMap map;
  encodeMap(map, tensor.data_ptr(), tensor.size(0), tensor.size(1), bk, bm);
  upload(descriptors.data_ptr<uint8_t>() + (activationMaps + slot) * sizeof(map), &map,
         sizeof(map));
  auto ptr = tensor.data_ptr();
  upload(addresses.data_ptr<int64_t>() + slot, &ptr, sizeof(ptr));
  owners[slot] = tensor;
}
} // namespace jq::runtime
