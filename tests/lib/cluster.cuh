#pragma once
#include "harness.cuh"
#include "jq/l0/cluster.cuh"
template <int Threads = 32, class F, class... Args> void launchPair(F kernel, Args... args) {
  cudaLaunchAttribute a{};
  a.id = cudaLaunchAttributeClusterDimension;
  a.val.clusterDim = {2, 1, 1};
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(2);
  cfg.blockDim = dim3(Threads);
  cfg.attrs = &a;
  cfg.numAttrs = 1;
  check(cudaLaunchKernelEx(&cfg, kernel, args...));
  check(cudaDeviceSynchronize());
}

template <class T> struct Managed {
  T *ptr;
  explicit Managed(size_t size) {
    check(cudaMallocManaged(&ptr, sizeof(T) * size));
    check(cudaMemset(ptr, 0, sizeof(T) * size));
  }
  ~Managed() { check(cudaFree(ptr)); }
};
