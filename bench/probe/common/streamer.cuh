#pragma once
#include "jq/l0/policy.cuh"
#include "jq/l0/tma.cuh"
#include "jq/l0/tma_ext.cuh"
#include "probe.cuh"
namespace probe {
constexpr int pageBytes = 16 * KiB;
struct Pages {
  Buffer<unsigned> src;
  Buffer<CUtensorMap> desc{1};
  explicit Pages(size_t bytes) : src((bytes + 127) / 128 * 32) {
    flush<<<256, 256>>>(reinterpret_cast<uint4 *>(src.p), src.n / 4);
    check(cudaGetLastError());
  }
  const CUtensorMap *encode(int rows) {
    alignas(64) CUtensorMap map;
    cuuint64_t dims[] = {64, src.n / 32}, stride[] = {128};
    cuuint32_t box[] = {64, unsigned(rows)}, step[] = {1, 1};
    auto code = cuTensorMapEncodeTiled(
        &map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, src.p, dims, stride, box, step,
        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
        CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (code != CUDA_SUCCESS) {
      const char *message;
      cuGetErrorString(code, &message);
      throw Failure{Json().add("status", "error").add("error", message).add("code", int(code))};
    }
    check(cudaMemcpy(desc.p, &map, sizeof(map), cudaMemcpyHostToDevice));
    return desc.p;
  }
};

struct StreamSample {
  Tick start, end;
  unsigned pages;
};
struct Traffic {
  const CUtensorMap *map;
  StreamSample *samples;
  unsigned *control;
  int pages, workers, background;
  Watch watch;
  __device__ void stream(void *space, bool first = false) const {
    if (threadIdx.x >= 32 || !background)
      return;
    auto *ring = static_cast<char *>(space);
    auto *bars = reinterpret_cast<uint64_t *>(ring + 4 * pageBytes);
    unsigned sm = sm_id();
    if (threadIdx.x == 0) {
      for (int i = 0; i < 4; ++i)
        mbar_init(bars + i, 1);
      fence_mbar_init();
      auto start = globaltimer_ns();
      unsigned issued = 0, consumed = 0;
      do {
        while (issued - consumed < 4) {
          int i = issued % 4;
          int row = ((sm * pages / gridDim.x + issued) % pages) * 128;
          mbar_arrive_expect_tx(bars + i, pageBytes);
          if (first)
            tma_hint(ring + i * pageBytes, map, bars + i, 0, row, evict_first());
          else
            tma_load_2d(ring + i * pageBytes, map, bars + i, 0, row);
          ++issued;
        }
        if (!watch.wait(bars + consumed % 4, (consumed / 4) % 2))
          return;
        ++consumed;
        if (consumed == 4)
          atom_add_acq_rel_gpu(control, 1);
        if (watch.expired(start, 3, workers, ld_acquire_gpu(control + 1)))
          return;
      } while (consumed < 4 || ld_acquire_gpu(control + 1) < workers);
      while (consumed < issued) {
        if (!watch.wait(bars + consumed % 4, (consumed / 4) % 2))
          return;
        ++consumed;
      }
      samples[sm] = {start, globaltimer_ns(), consumed};
    }
  }
  __device__ bool ready() const { return !background || watch.flag(control, background); }
  __device__ void done() const {
    if (background)
      atom_add_acq_rel_gpu(control + 1, 1);
  }
};
struct Streamer {
  Pages pages;
  Buffer<StreamSample> stats;
  Buffer<unsigned> counters{2};
  const CUtensorMap *map;
  explicit Streamer(Device &d)
      : pages(4ull * d.prop.l2CacheSize), stats(d.limit), map(pages.encode(128)) {}
  Traffic setup(Device &d, int workers, int background) {
    return {map,     stats.p,    counters.p, int(pages.src.n * 4 / pageBytes),
            workers, background, d.watch};
  }
  void reset() {
    counters.zero();
    stats.zero();
  }
  double bandwidth() const {
    auto data = stats.read();
    double sum = 0;
    for (auto &s : data)
      if (s.pages)
        sum += double(s.pages) * pageBytes / (s.end - s.start);
    return sum;
  }
};
} // namespace probe
