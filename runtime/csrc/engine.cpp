#include "engine.h"
#include <c10/cuda/CUDAGuard.h>
#include <limits>
#include <unordered_map>

namespace jq::runtime {
namespace {
std::mutex tableMutex;
std::unordered_map<int64_t, std::shared_ptr<Engine>> table;
int64_t nextHandle = 1;
} // namespace

void checkDriver(CUresult result, const char *api) {
  if (result == CUDA_SUCCESS)
    return;
  const char *status = nullptr;
  cuGetErrorString(result, &status);
  TORCH_CHECK(false, "jacquard ", api, " failed (", int(result),
              "): ", status ? status : "unknown CUDA driver error");
}

void checkRuntime(cudaError_t result, const char *api) {
  TORCH_CHECK(result == cudaSuccess, "jacquard ", api, " failed: ", cudaGetErrorString(result));
}

Engine::Engine(const std::string &cubin, std::vector<LaunchSpec> specs, int sms, int64_t planBytes,
               int64_t bytes, std::vector<std::array<int64_t, 5>> maps, int weights, int hidden,
               int k, at::ScalarType dtype, bool external, bool debug, int layers, int device,
               std::array<int, 2> capability)
    : numWeights(weights), hidden(hidden), k(k), layers(layers), device(device), external(external),
      dtype(dtype), planBytes(planBytes) {
  TORCH_CHECK(!specs.empty() && planBytes > 0 && bytes > 0 && weights > 0 && layers > 0,
              "jacquard create_engine invalid manifest allocation parameters");
  TORCH_CHECK(dtype == at::kBFloat16 || dtype == at::kHalf, "jacquard unsupported dtype ", dtype);
  c10::cuda::CUDAGuard guard(device);
  cudaDeviceProp props{};
  checkRuntime(cudaGetDeviceProperties(&props, device), "cudaGetDeviceProperties");
  TORCH_CHECK(props.multiProcessorCount == sms, "jacquard expected ", sms, " SMs, got ",
              props.multiProcessorCount);
  TORCH_CHECK(props.major == capability[0] && props.minor == capability[1],
              "jacquard expected compute capability ", capability[0], '.', capability[1], ", got ",
              props.major, '.', props.minor);
  TORCH_CHECK(props.cooperativeLaunch, "jacquard requires cooperative launch on CUDA device ",
              device);
  auto options = at::TensorOptions().dtype(at::kByte).device(at::kCUDA, device);
  workspace = at::zeros({bytes}, options);
  for (const auto &[offset, rows, cols, bk, n] : maps) {
    TORCH_CHECK(offset >= 0 && n > 0 && bk > 0 && rows > 0 && cols > 0 && offset <= bytes &&
                    rows <= (bytes - offset) / cols / int64_t(c10::elementSize(dtype)),
                "jacquard invalid activation map at ", offset);
    activationMaps += n;
  }
  descriptors = at::empty(
      {(activationMaps + int64_t(layers) * weights) * int64_t(sizeof(CUtensorMap))}, options);
  std::vector<CUtensorMap> activation(activationMaps);
  int slot = 0;
  for (const auto &[offset, rows, cols, bk, n] : maps)
    for (int height = 1; height <= n; ++height)
      encodeMap(activation[slot++], workspace.data_ptr<uint8_t>() + offset, rows, cols, bk, height);
  if (!activation.empty())
    upload(descriptors.data_ptr(), activation.data(), activation.size() * sizeof(CUtensorMap));
  addresses = at::empty({int64_t(layers) * weights}, options.dtype(at::kLong));
  owners.resize(static_cast<size_t>(layers) * weights);
  try {
    checkDriver(cuModuleLoadData(&module, cubin.data()), "cuModuleLoadData");
    for (auto &[kernel, grid, threads, smem, pdl, cluster, nonportable, first, last] : specs) {
      TORCH_CHECK(grid > 0 && threads > 0 && smem > 0, "jacquard invalid dimensions for ", kernel);
      TORCH_CHECK(first == (launches.empty() ? 1 : launches.back().last + 1) && last >= first,
                  "invalid entry interval ", first, "..", last);
      CUfunction function = nullptr;
      checkDriver(cuModuleGetFunction(&function, module, kernel.c_str()), "cuModuleGetFunction");
      checkDriver(
          cuFuncSetAttribute(function, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem),
          "cuFuncSetAttribute");
      TORCH_CHECK(cluster > 0 && grid % cluster == 0, "jacquard invalid grid ", grid, " cluster ",
                  cluster);
      if (nonportable)
        checkDriver(
            cuFuncSetAttribute(function, CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED, 1),
            "cuFuncSetAttribute(nonportable cluster)");
      auto &launch =
          launches.emplace_back(Launch{function, grid, threads, smem, pdl, cluster, first, last});
      CUlaunchAttribute attrs[3]{};
      auto config = launch.config(attrs, nullptr);
      int active = 0;
      checkDriver(cuOccupancyMaxActiveClusters(&active, function, &config),
                  "cuOccupancyMaxActiveClusters");
      TORCH_CHECK(active >= grid / cluster, "jacquard ", kernel, " resident clusters ", active,
                  " below requested ", grid / cluster);
    }
    if (debug) {
      checkRuntime(cudaHostAlloc(reinterpret_cast<void **>(&debugHost),
                                 sizeof(*debugHost) * (sms + 1), cudaHostAllocMapped),
                   "cudaHostAlloc");
      std::fill_n(debugHost, sms + 1, DebugRecord{});
      checkRuntime(cudaHostGetDevicePointer(reinterpret_cast<void **>(&debugDevice), debugHost, 0),
                   "cudaHostGetDevicePointer");
    }
  } catch (...) {
    if (module)
      cuModuleUnload(module);
    if (debugHost)
      cudaFreeHost(debugHost);
    throw;
  }
}

Engine::~Engine() {
  c10::cuda::CUDAGuard guard(device);
  cudaDeviceSynchronize();
  if (module)
    cuModuleUnload(module);
  if (debugHost)
    cudaFreeHost(debugHost);
}

at::Tensor Engine::readTrace(int64_t offset, int64_t size) const {
  c10::cuda::CUDAGuard guard(device);
  checkRuntime(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
  return workspace.narrow(0, offset, size).cpu();
}

int64_t addEngine(std::shared_ptr<Engine> engine) {
  std::lock_guard lock(tableMutex);
  int64_t handle = nextHandle++;
  table.emplace(handle, std::move(engine));
  return handle;
}

std::shared_ptr<Engine> engineFor(int64_t handle) {
  std::lock_guard lock(tableMutex);
  auto it = table.find(handle);
  TORCH_CHECK(it != table.end(), "jacquard unknown engine handle ", handle);
  return it->second;
}

void removeEngine(int64_t handle) {
  std::shared_ptr<Engine> engine;
  {
    std::lock_guard lock(tableMutex);
    auto it = table.find(handle);
    TORCH_CHECK(it != table.end(), "jacquard unknown engine handle ", handle);
    engine = std::move(it->second);
    table.erase(it);
  }
}
} // namespace jq::runtime
