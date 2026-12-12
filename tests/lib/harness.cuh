#pragma once

#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <string_view>
#include <utility>

using Templates = std::integer_sequence<int, 8, 24, 64, 136, 256>;

inline void check(cudaError_t status) {
  if (status != cudaSuccess) {
    std::fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(status));
    std::exit(EXIT_FAILURE);
  }
}

inline void selectDevice() {
  const char *value = std::getenv("JQ_TEST_DEVICE");
  if (!value) {
    check(cudaSetDevice(0));
    return;
  }
  std::string_view index(value);
  if (index.starts_with("cuda:"))
    index.remove_prefix(5);
  char *end = nullptr;
  long device = std::strtol(index.data(), &end, 10);
  int count = 0;
  check(cudaGetDeviceCount(&count));
  if (index.empty() || end != index.data() + index.size() || device < 0 || device >= count) {
    std::fprintf(stderr, "JQ_TEST_DEVICE=%s is outside the %d visible devices\n", value, count);
    std::exit(EXIT_FAILURE);
  }
  check(cudaSetDevice(static_cast<int>(device)));
}
