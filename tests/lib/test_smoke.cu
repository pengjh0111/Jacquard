#include "cutlass/bfloat16.h"
#include "harness.cuh"

__global__ void smoke(float *out) { *out = static_cast<float>(cutlass::bfloat16_t(3.0f)); }

int main() {
  selectDevice();
  float *device = nullptr;
  check(cudaMalloc(&device, sizeof(float)));
  smoke<<<1, 1>>>(device);
  check(cudaGetLastError());
  float host = 0.0f;
  check(cudaMemcpy(&host, device, sizeof(float), cudaMemcpyDeviceToHost));
  check(cudaFree(device));
  if (host == 3.0f)
    return EXIT_SUCCESS;
  std::fprintf(stderr, "test_smoke: expected 3, got %g\n", host);
  return EXIT_FAILURE;
}
