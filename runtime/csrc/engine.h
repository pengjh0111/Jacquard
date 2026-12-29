#pragma once

#include "jq/l1/kernel_abi.h"
#include <ATen/ATen.h>
#include <cuda_runtime_api.h>
#include <memory>
#include <mutex>
#include <tuple>
#include <vector>

namespace jq::runtime {
using Outputs = std::tuple<at::Tensor, at::Tensor, at::Tensor>;

using LaunchSpec = std::tuple<std::string, int, int, int, bool, int, bool, int, int>;
struct Launch {
  CUfunction function;
  int grid, threads, smem;
  bool pdl;
  int cluster, first, last;
  CUlaunchConfig config(CUlaunchAttribute (&attrs)[3], CUstream stream) const;
};
struct Engine {
  Engine(const std::string &cubin, std::vector<LaunchSpec> specs, int sms, int64_t planBytes,
         int64_t bytes, std::vector<std::array<int64_t, 5>> maps, int weights, int hidden, int k,
         at::ScalarType dtype, bool external, bool debug, int layers, int device,
         std::array<int, 2> capability);
  ~Engine();

  int64_t activationMaps = 0;
  void encodeMap(CUtensorMap &map, void *ptr, int64_t rows, int64_t columns, int bk, int bm) const;
  void upload(void *dest, const void *source, size_t bytes) const;
  void setWeight(int layer, int index, const at::Tensor &tensor, int bk, int bm);
  Outputs forward(int64_t layer, const at::Tensor &x, const at::Tensor &valid,
                  const at::Tensor &ids = {}, const at::Tensor &weights = {},
                  at::Tensor *plan = nullptr, const at::Tensor &timestamps = {});
  at::Tensor readTrace(int64_t offset, int64_t size) const;

  std::mutex mutex;
  CUmodule module = nullptr;
  std::vector<Launch> launches;
  DebugRecord *debugHost = nullptr, *debugDevice = nullptr;
  int numWeights, hidden, k, layers, device;
  bool external;
  at::ScalarType dtype;
  int64_t planBytes;
  at::Tensor workspace, descriptors, addresses, schedule;
  std::vector<at::Tensor> owners;
};

int clusterCapacity(int size, int bytes, int threads, int sms);
void checkDriver(CUresult result, const char *api);
void checkRuntime(cudaError_t result, const char *api);
int64_t addEngine(std::shared_ptr<Engine> engine);
std::shared_ptr<Engine> engineFor(int64_t handle);
void removeEngine(int64_t handle);
} // namespace jq::runtime
