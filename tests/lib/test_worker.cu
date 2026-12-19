#include "harness.cuh"
#include "jq/l1/rows.cuh"
#include "jq/l2/ctrl/worker.cuh"
#include "jq/l2/mem/gather_rows.cuh"
#include "jq/l2/mem/tma_page.cuh"
#include "jq/l2/mma/mma_step.cuh"
#include "jq/l2/xform/epi_store_f32.cuh"
#include <vector>

namespace {
using namespace jq::l2::ctrl;
using T = cutlass::bfloat16_t;
constexpr int slots = 3, width = 16, pageK = 64, pages = 23, inner = pages * pageK;
constexpr int wBytes = 64 * pageK * sizeof(T), aBytes = width * pageK * sizeof(T);

__global__ void priority() {
  __shared__ WorkQueues<4> queues;
  queues.init();
  Item item{};
  item.kind = WorkKind::control;
  queues.publish(item);
  item.kind = WorkKind::chain;
  queues.publish(item);
  item.key = 1;
  queues.publish(item);
  item.kind = WorkKind::aload;
  queues.publish(item);
  auto ready = [](Item i, Ticket &) { return i.kind != WorkKind::chain || i.key; };
  auto result = queues.select(~0u, 2, ready);
  if (!result.found || result.item.kind != WorkKind::chain || result.item.key != 1)
    __trap();
  if (queues.select(capability(WorkKind::control), 2, ready).item.kind != WorkKind::control)
    __trap();
  if (queues.select(~0u, 2, ready).item.kind != WorkKind::aload ||
      queues.select(~0u, 2, ready).found)
    __trap();
}

__global__ void run(const CUtensorMap *map, const T *x, float *y, const unsigned *masks) {
  __shared__ __align__(1024) uint8_t weights[slots][wBytes], act[slots][aBytes];
  __shared__ jq::l1::Pool<slots> wp, ap;
  __shared__ WorkQueues<2> queues;
  __shared__ Operands<slots> ops;
  __shared__ Selection mail[8];
  __shared__ unsigned finished;
  if (!threadIdx.x) {
    wp.init(slots);
    ap.init(slots, jq::warpSize);
    ops.init();
    queues.init();
    Item it{};
    it.pages = pages;
    for (auto kind : {WorkKind::chain, WorkKind::wload, WorkKind::aload}) {
      it.kind = kind;
      queues.publish(it);
    }
    finished = 0;
  }
  __syncthreads();
  unsigned group = threadIdx.x / jq::threadsPerGroup;
  unsigned mask = masks[group];
  auto eligible = [&](const Item &i, Ticket &t) {
    switch (i.kind) {
    case WorkKind::wload:
      return ops.weights.bind(wp, i.page, slots, true, t);
    case WorkKind::aload:
      return ops.activations.bind(ap, i.page, slots, true, t);
    default:
      return ops.ready(wp, ap, i.page);
    }
  };
  auto issue = [&](Selection s) {
    auto t = s.ticket;
    auto bar = wp.expect(t, wBytes);
    jq::l2::mem::TmaPage<T, 64, pageK>::issue(weights[t.slot], map, bar, 0, s.item.page * pageK);
  };
  auto choose = [&]() { return queues.select(mask, 2, eligible); };
  if (mask & capability(WorkKind::chain)) {
    Selection s;
    do {
      s = broadcast<jq::threadsPerGroup>(mail[group * jq::warpsPerGroup], group + 1, choose);
    } while (!s.found);
    jq::l2::mma::MmaStep<T, 64, 1, width> math;
    ops.execute<2, 1>(
        math, s.item, wp, ap, weights[0], wBytes, act[0], aBytes,
        [&]() {
          auto extra = queues.select(capability(WorkKind::wload), 2, eligible);
          if (extra.found)
            issue(extra);
        },
        false);
    jq::l2::xform::EpiStoreF32<64, width>::run(math.acc[0], 0, y, 64, jq::Dense{0}, width, 0, 64);
    if (threadIdx.x % jq::threadsPerGroup == 0)
      atomicExch(&finished, 1u);
  } else {
    while (!__shfl_sync(jq::fullWarpMask, atomicAdd(&finished, 0u), 0)) {
      auto s = broadcast<jq::warpSize>(mail[threadIdx.x / jq::warpSize], 0, choose);
      if (!s.found)
        continue;
      if (s.item.kind == WorkKind::wload) {
        if (threadIdx.x % jq::warpSize == 0)
          issue(s);
      } else {
        int slot = s.ticket.slot;
        jq::l2::mem::GatherRows<T, width, pageK>::issue<1>(act[slot], x, inner, jq::Dense{0}, width,
                                                           s.item.page, ap.full + slot);
      }
    }
  }
  __syncthreads();
  if (!threadIdx.x && (wp.available != (1u << slots) - 1 || ap.available != (1u << slots) - 1))
    __trap();
}
} // namespace

int main() {
  selectDevice();
  priority<<<1, 1>>>();
  check(cudaDeviceSynchronize());
  std::vector<T> data((64 + width) * inner);
  for (int r = 0; r < 64 + width; ++r)
    for (int i = 0; i < inner; ++i)
      data[r * inner + i] = T(float((r * 7 + i * 3 + r * i % 11) % 17 - 8));
  T *w;
  float *output;
  check(cudaMalloc(&w, data.size() * sizeof(T)));
  check(cudaMalloc(&output, 64 * width * sizeof(float)));
  check(cudaMemcpy(w, data.data(), data.size() * sizeof(T), cudaMemcpyHostToDevice));
  alignas(64) CUtensorMap map;
  cuuint64_t dim[]{inner, 64}, stride[]{inner * sizeof(T)};
  cuuint32_t box[]{pageK, 64}, elem[]{1, 1};
  if (cuTensorMapEncodeTiled(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, w, dim, stride, box, elem,
                             CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                             CU_TENSOR_MAP_L2_PROMOTION_NONE,
                             CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS)
    return 1;
  CUtensorMap *desc;
  check(cudaMalloc(&desc, sizeof(map)));
  check(cudaMemcpy(desc, &map, sizeof(map), cudaMemcpyHostToDevice));
  unsigned load = capability(WorkKind::wload) | capability(WorkKind::aload),
           mma = capability(WorkKind::chain);
  unsigned *caps;
  check(cudaMalloc(&caps, sizeof(uint2)));
  for (auto masks : {uint2{load, mma}, uint2{mma, load}}) {
    check(cudaMemset(output, 0, 64 * width * sizeof(float)));
    check(cudaMemcpy(caps, &masks, sizeof(masks), cudaMemcpyHostToDevice));
    run<<<1, 256>>>(desc, w + 64 * inner, output, caps);
    check(cudaGetLastError());
    float y[width][64];
    check(cudaMemcpy(y, output, sizeof(y), cudaMemcpyDeviceToHost));
    for (int n = 0; n < width; ++n)
      for (int r = 0; r < 64; ++r) {
        float value = 0;
        for (int i = 0; i < inner; ++i)
          value += float(data[(64 + n) * inner + i]) * float(data[r * inner + i]);
        if (y[n][r] != value)
          return 1;
      }
  }
  check(cudaFree(caps));
  check(cudaFree(desc));
  check(cudaFree(output));
  check(cudaFree(w));
}
