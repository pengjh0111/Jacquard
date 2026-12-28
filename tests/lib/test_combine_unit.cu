#include "harness.cuh"
#include "jq/l2/xform/epi_weighted_slot.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>
using T = cutlass::bfloat16_t;
constexpr int b = 8, valid = 7, k = 3, h = 96;
struct Data {
  int ids[b * k];
  float weights[b * k];
  alignas(16) T slots[b * k * h], shared[b * h];
  uint32_t events[4];
  int owners;
  alignas(16) T output[b * h];
};
template <int Width, bool Mixed = false> __global__ void combine(Data *d) {
  int j = blockIdx.x;
  __nanosleep((clock64() ^ (j * 733u)) % 1000);
  __shared__ uint32_t pairs[b], targets[2];
  if (!threadIdx.x) {
    targets[0] = 4 * (k + 1) - 1;
    targets[1] = 3 * (k + 1);
    int size = 0;
    if (j < k)
      for (int i = 0; i < valid; ++i)
        if (d->ids[i * k + j] >= 0)
          pairs[size++] = i * k + j;
  }
  __syncthreads();
  jq::l2::route::CombineUnit<T> unit{
      d->ids, d->slots, d->shared, d->output, targets, {d->events}, 0, h, k, b, valid, 4, Width};
  int owners;
  if (j < k) {
    float acc[2][4];
    for (int s = 0; s < 2; ++s)
      for (float &v : acc[s])
        v = float(j + s + 1);
    jq::l2::xform::EpiWeightedSlot<64, 2, 8>::run(acc, jq::CsrPairs{0, pairs, k}, valid - (j == 1),
                                                  0, d->weights, d->slots, h);
  } else {
    for (int i = threadIdx.x; i < valid * h; i += blockDim.x)
      d->shared[i] = T(0.5f);
  }
  __syncthreads();
  if (threadIdx.x >= jq::warpSize)
    return;
  owners = 0;
  if constexpr (Mixed) {
    if (j < k) {
      owners += unit.arriveWide(jq::CsrTokens{{0, pairs, k}}, valid - (j == 1), 0, 2);
    } else {
      owners += unit.arriveWide(jq::Dense{0}, valid, 1, 1);
      owners += unit.arriveWide(jq::Dense{0}, valid, 0, 1);
    }
  } else
    for (int p = 0; p < (h + Width - 1) / Width; ++p) {
      int tile = j % 2 ? p : (h + Width - 1) / Width - 1 - p;
      owners += j < k ? unit.arrive(jq::CsrTokens{{0, pairs, k}}, valid - (j == 1), tile)
                      : unit.arrive(jq::Dense{0}, valid, tile);
    }
  if (threadIdx.x % 32 == 0)
    atomicAdd(&d->owners, owners);
}
int main() {
  selectDevice();
  Data *d;
  check(cudaMallocManaged(&d, sizeof(Data)));
  for (int i = 0; i < b * k; i++) {
    d->ids[i] = i == 1 ? -1 : i % k;
    d->weights[i] = float(i + 1) / 19;
  }
  float peak = 0, slotError = 0, outputError = 0;
  for (int r = 0; r < 9; ++r) {
    for (auto &event : d->events)
      event = 0;
    d->owners = 0;
    for (auto &v : d->output)
      v = T(-999.f);
    if (r % 3 == 2)
      combine<64, true><<<k + 1, 128>>>(d);
    else if (r % 3 == 1)
      combine<64><<<k + 1, 128>>>(d);
    else
      combine<128><<<k + 1, 128>>>(d);
    check(cudaDeviceSynchronize());
    if (d->owners != (r % 3 == 1 ? 4 : 2))
      return EXIT_FAILURE;
    for (int t = 0; t < b; t++)
      for (int m = 0; m < h; m++) {
        float ref = 0, unrounded = 0;
        if (t < valid) {
          for (int j = 0; j < k; j++)
            if (d->ids[t * k + j] >= 0) {
              float contribution = d->weights[t * k + j] * (j + 1 + m / 64);
              ref += float(T(contribution));
              unrounded += contribution;
            }
          ref += 0.5f;
          unrounded += 0.5f;
        }
        peak = std::max(peak, std::abs(unrounded));
        slotError = std::max(slotError, std::abs(ref - unrounded));
        outputError = std::max(outputError, std::abs(float(d->output[t * h + m]) - unrounded));
        if (d->output[t * h + m].raw() != T(ref).raw())
          return EXIT_FAILURE;
      }
  }
  std::printf("BF16 combine max_abs_slots=%.9g max_abs_output=%.9g max_abs_reference=%.9g\n",
              slotError, outputError, peak);
  check(cudaFree(d));
}
