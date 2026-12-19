#include "harness.cuh"
#include "jq/l1/progress.cuh"

__global__ void telemetry(jq::l1::Progress *record) {
  if (!threadIdx.x)
    for (unsigned i = 1; i <= 128; ++i)
      record->publish(uint64_t(i) << 34, i, i + 1, i == 128);
  else {
    auto v = record->sample();
    if (v.cost > (uint64_t(128) << 34) || v.completed > 128 || v.issued > 129 || v.idle > 1)
      __trap();
  }
  __syncthreads();
  auto v = record->sample();
  if (v.cost != (uint64_t(128) << 34) || v.completed != 128 || v.issued != 129 || !v.time ||
      !v.idle)
    __trap();
}
int main() {
  selectDevice();
  jq::l1::Progress *record;
  check(cudaMalloc(&record, sizeof(*record)));
  check(cudaMemset(record, 0, sizeof(*record)));
  telemetry<<<1, 384>>>(record);
  check(cudaDeviceSynchronize());
  check(cudaFree(record));
}
