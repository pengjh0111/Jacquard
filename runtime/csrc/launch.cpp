#include "engine.h"
#include <ATen/cuda/CUDAContext.h>
#include <algorithm>
#include <c10/cuda/CUDAGuard.h>
#include <torch/library.h>

namespace jq::runtime {
namespace {
void checkTensor(const at::Tensor &tensor, const char *name, int device, at::ScalarType dtype) {
  TORCH_CHECK(tensor.is_cuda() && tensor.get_device() == device && tensor.is_contiguous() &&
                  tensor.scalar_type() == dtype,
              "jacquard expected contiguous ", name, " on cuda:", device, " with dtype ", dtype,
              ", got ", tensor.device(), ' ', tensor.scalar_type(),
              " contiguous=", tensor.is_contiguous());
}
} // namespace

CUlaunchConfig Launch::config(CUlaunchAttribute (&attrs)[3], CUstream stream) const {
  auto &cooperative = attrs[0];
  cooperative.id = CU_LAUNCH_ATTRIBUTE_COOPERATIVE;
  cooperative.value.cooperative = 1;
  CUlaunchConfig config{};
  config.gridDimX = grid;
  config.gridDimY = config.gridDimZ = 1;
  config.blockDimX = threads;
  config.blockDimY = config.blockDimZ = 1;
  config.sharedMemBytes = smem;
  config.hStream = stream;
  config.attrs = attrs;
  config.numAttrs = 1;
  if (pdl) {
    auto &dependency = attrs[config.numAttrs++];
    dependency.id = CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION;
    dependency.value.programmaticStreamSerializationAllowed = 1;
  }
  auto &dim = attrs[config.numAttrs++];
  dim.id = CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION;
  dim.value.clusterDim = {unsigned(cluster), 1, 1};
  return config;
}

Outputs Engine::forward(int64_t layer, const at::Tensor &x, const at::Tensor &valid,
                        const at::Tensor &externalIds, const at::Tensor &externalWeights,
                        at::Tensor *plan, const at::Tensor &timestamps) {
  std::lock_guard lock(mutex);
  TORCH_CHECK(external == externalIds.defined() && external == externalWeights.defined(),
              "jacquard engine routing mode is ", external ? "external" : "internal",
              ", incompatible operator");
  TORCH_CHECK(layer >= 0 && layer < layers, "jacquard layer index ", layer, " outside [0, ", layers,
              ')');
  for (int i = 0; i < numWeights; ++i)
    TORCH_CHECK(owners[layer * numWeights + i].defined(), "jacquard layer ", layer, " weight ", i,
                " is unset");
  checkTensor(x, "hidden", device, dtype);
  TORCH_CHECK(x.dim() == 2 && x.size(1) == hidden &&
                  reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0,
              "jacquard hidden must have shape [tokens, ", hidden, "] and 16-byte alignment, got ",
              x.sizes());
  int64_t bp = x.size(0);
  auto entry = std::find_if(launches.begin(), launches.end(),
                            [bp](const auto &e) { return e.first <= bp && bp <= e.last; });
  TORCH_CHECK(!bp || entry != launches.end(), "jacquard token dimension ", bp,
              " outside entry intervals");
  checkTensor(valid, "valid_tokens", device, at::kInt);
  TORCH_CHECK(valid.numel() == 1, "jacquard valid_tokens expected one element, got ",
              valid.sizes());
  c10::cuda::CUDAGuard guard(device);
  auto current = at::cuda::getCurrentCUDAStream(device).stream();
  at::Tensor ids, weights;
  if (external) {
    checkTensor(externalIds, "topk_ids", device, at::kInt);
    checkTensor(externalWeights, "topk_weights", device, at::kFloat);
    TORCH_CHECK(externalIds.dim() == 2 && externalIds.size(0) == bp && externalIds.size(1) == k,
                "jacquard topk_ids expected [", bp, ", ", k, "], got ", externalIds.sizes());
    TORCH_CHECK(externalWeights.sizes() == externalIds.sizes(), "jacquard topk_weights expected ",
                externalIds.sizes(), ", got ", externalWeights.sizes());
    ids = externalIds;
    weights = externalWeights;
  } else {
    ids = at::empty({bp, k}, x.options().dtype(at::kInt));
    weights = at::empty({bp, k}, x.options().dtype(at::kFloat));
  }
  auto out = at::empty(x.sizes(), x.options());
  if (!bp)
    return {out, ids, weights};
  KernelParams params{x.data_ptr(),
                      out.data_ptr(),
                      ids.data_ptr<int32_t>(),
                      weights.data_ptr<float>(),
                      valid.data_ptr<int32_t>(),
                      workspace.data_ptr<uint8_t>(),
                      reinterpret_cast<const CUtensorMap *>(descriptors.data_ptr()),
                      debugDevice,
                      static_cast<int>(layer),
                      static_cast<int>(bp),
                      reinterpret_cast<const void *const *>(addresses.data_ptr()),
                      reinterpret_cast<const int32_t *>(schedule.data_ptr())};
  const auto &launch = *entry;
  if (timestamps.defined()) {
    checkTensor(timestamps, "timestamps", device, at::kLong);
    TORCH_CHECK(timestamps.dim() == 2 && timestamps.size(0) == launch.grid &&
                    timestamps.size(1) == timestampCount,
                "jacquard timestamps expected [", launch.grid, ", ", timestampCount, "], got ",
                timestamps.sizes());
    params.timestamps = reinterpret_cast<uint64_t *>(timestamps.data_ptr<int64_t>());
  }
  if (plan) {
    *plan = at::zeros({planBytes}, x.options().dtype(at::kByte));
    params.plan = plan->data_ptr<uint8_t>();
  }
  void *args[]{&params};
  CUlaunchAttribute attrs[3]{};
  auto config = launch.config(attrs, current);
  checkDriver(cuLaunchKernelEx(&config, launch.function, args, nullptr), "cuLaunchKernelEx");
  return {out, ids, weights};
}

Outputs moeForward(int64_t handle, int64_t layer, const at::Tensor &x, const at::Tensor &valid,
                   int64_t k) {
  auto engine = engineFor(handle);
  TORCH_CHECK(k == engine->k, "jacquard moe_forward top_k mismatch: ", k);
  return engine->forward(layer, x, valid);
}

at::Tensor moeForwardRouted(int64_t handle, int64_t layer, const at::Tensor &x,
                            const at::Tensor &ids, const at::Tensor &weights,
                            const at::Tensor &valid) {
  return std::get<0>(engineFor(handle)->forward(layer, x, valid, ids, weights));
}
} // namespace jq::runtime

TORCH_LIBRARY(jacquard, m) {
  m.def("moe_forward(int handle, int layer, Tensor hidden, Tensor valid_tokens, int top_k) -> "
        "(Tensor, "
        "Tensor, Tensor)");
  m.def("moe_forward_routed(int handle, int layer, Tensor hidden, Tensor topk_ids, Tensor "
        "topk_weights, "
        "Tensor valid_tokens) -> Tensor");
}

TORCH_LIBRARY_IMPL(jacquard, CUDA, m) {
  m.impl("moe_forward", jq::runtime::moeForward);
  m.impl("moe_forward_routed", jq::runtime::moeForwardRouted);
}
