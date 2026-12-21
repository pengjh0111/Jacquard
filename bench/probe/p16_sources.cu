#include "common/probe.cuh"
#include "jq/l0/bulk.cuh"
#include "jq/l2/mma/fragment.cuh"

namespace {
using namespace probe;
using namespace jq::l2::mma;
using T = cutlass::bfloat16_t;
using Shape = Tile<T, 128, 1, 128, true>;
constexpr int bytes = Shape::weightBytes, dense = Shape::actBytes;
struct Data {
  const CUtensorMap *map, *x;
  const uint8_t *packed;
  uint64_t *time;
  unsigned *counter;
  float *sum;
  int pages, source, act, rival, ld;
};
// The high bit of the linear address selects a 64-column swizzle panel.
__global__ void preblock(const uint4 *src, uint4 *dst, int ld, int pages) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < pages * bytes / 16;
       i += gridDim.x * blockDim.x) {
    int page = i / (bytes / 16), r = (i / 8) % 128, c = i % 8, panel = (i / 1024) % 2;
    int row = page / (ld / 128) * 128 + r, col = page % (ld / 128) * 16 + panel * 8 + c;
    dst[i - c + (c ^ (r & 7))] = src[row * (ld / 8) + col];
  }
}
template <int D, bool MMA> __global__ void readPages(const __grid_constant__ Data p) {
  extern __shared__ __align__(1024) uint8_t sm[];
  __shared__ jq::l1::PagePool<2 * D> pool;
  __shared__ unsigned stop;
  unsigned g = threadIdx.x / jq::threadsPerGroup;
  unsigned stride = bytes + (p.act || MMA ? dense : 0);
  unsigned frames = p.rival == 1 ? 2 : 1;
  if (!threadIdx.x)
    stop = 0;
  pool.init();
  if (!p.act && MMA)
    for (unsigned i = threadIdx.x; i < frames * D * dense / 16; i += blockDim.x)
      reinterpret_cast<uint4 *>(sm + (i / (dense / 16)) * stride + bytes)[i % (dense / 16)] = {};
  __syncthreads();
  if (g >= frames) {
    if (!(threadIdx.x % jq::warpSize))
      while (!atomicAdd(&stop, 0))
        jq::l0::atom_add_acq_rel_gpu(p.counter + blockIdx.x, 1);
    return;
  }
  int index = blockIdx.x * frames + g;
  auto supply = [&](uint8_t *slot, uint64_t *bar, unsigned page) {
    if (!(threadIdx.x % jq::warpSize)) {
      mbar_arrive_expect_tx(bar, bytes);
      int row = index * 128, col = page * 128;
      if (p.source == 0)
        jq::l2::mem::TmaPage<T, 128, 128>::issue<64>(slot, p.map, bar, row, col);
      else if (p.source == 3)
        jq::l2::mem::TmaPage<T, 128, 128>::issue<128>(slot, p.map, bar, row, col);
      else {
        auto src = p.packed + (size_t(index) * p.pages + page) * bytes;
        if (p.source == 1)
          bulk_in(slot, src, bytes, bar);
        else
          for (int i = 0; i < 4; ++i)
            bulk_in(slot + i * (bytes / 4), src + i * (bytes / 4), bytes / 4, bar);
      }
      if (!p.act)
        mbar_arrive_count<jq::warpSize>(bar);
    }
    if (p.act)
      jq::l2::mem::TmaRows<T, 64, 128>::issue(slot + bytes, p.x, bar, 0, page * 128, 64);
  };
  auto start = globaltimer_ns();
  if constexpr (MMA) {
    typename Shape::Math math;
    Pipe<D> pipe{{g * D, 1, 0}, pool.full, pool.empty, sm, stride, 0, unsigned(p.pages)};
    pipe.template run<Shape, 1, false>(math, supply, 0);
    p.sum[index * jq::threadsPerGroup + threadIdx.x % jq::threadsPerGroup] = math.acc[0][0];
  } else {
    for (int i = 0; i < p.pages + D; ++i) {
      int j = i % D;
      if (i >= D)
        mbar_wait_parity(pool.full + j, (i / D - 1) & 1);
      if (i < p.pages)
        supply(sm + j * stride, pool.full + j, i);
    }
  }
  if (!(threadIdx.x % jq::threadsPerGroup)) {
    auto end = globaltimer_ns();
    p.time[2 * index] = start;
    p.time[2 * index + 1] = end;
    if (p.rival == 2)
      atomicExch(&stop, 1);
  }
}
__global__ void reuse(const uint8_t *src, Tick *out) {
  extern __shared__ __align__(1024) uint8_t sm[];
  if (threadIdx.x)
    return;
  auto bar = reinterpret_cast<uint64_t *>(sm + 4 * bytes);
  for (int i = 0; i < 4; ++i)
    mbar_init(bar + i, 1);
  fence_mbar_init();
  for (int rep = 0; rep < 4; ++rep) {
    auto start = globaltimer_ns();
    for (int i = 0; i < MiB / bytes + 4; ++i) {
      int j = i % 4;
      if (i >= 4)
        mbar_wait_parity(bar + j, (i / 4 - 1) & 1);
      if (i < MiB / bytes) {
        mbar_arrive_expect_tx(bar + j, bytes);
        bulk_in(sm + j * bytes, src + blockIdx.x * MiB + i * bytes, bytes, bar + j);
      }
    }
    out[4 * blockIdx.x + rep] = globaltimer_ns() - start;
  }
}
void encode(CUtensorMap *dst, uint8_t *src, int rows, int ld, int box) {
  alignas(64) CUtensorMap map;
  cuuint64_t dim[] = {unsigned(ld), unsigned(rows)}, stride[] = {unsigned(ld) * 2};
  cuuint32_t shape[] = {64, unsigned(box)}, steps[] = {1, 1};
  auto rc =
      cuTensorMapEncodeTiled(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, src, dim, stride, shape,
                             steps, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                             CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (rc != CUDA_SUCCESS)
    throw std::runtime_error("p16 TMA descriptor");
  check(cudaMemcpy(dst, &map, sizeof(map), cudaMemcpyHostToDevice));
}
template <int D, bool MMA> void trial(Device &d, Data p, int sms) {
  auto kernel = readPages<D, MMA>;
  int frames = p.rival == 1 ? 2 : 1;
  unsigned need = frames * D * (bytes + (p.act || MMA ? dense : 0));
  cudaFuncAttributes attr;
  check(cudaFuncGetAttributes(&attr, kernel));
  if (need + attr.sharedSizeBytes > d.prop.sharedMemPerBlockOptin)
    return;
  int alloc = std::max<int>(need, d.one);
  opt_in(kernel, alloc);
  vector<Tick> a(sms * frames * 2);
  Samples ns, local;
  for (int i = -2; i < d.reps; ++i) {
    d.l2_flush();
    kernel<<<sms, MMA ? 128 * frames + (p.rival == 2 ? 32 : 0) : 32, alloc>>>(p);
    check(cudaGetLastError());
    check(cudaMemcpy(a.data(), p.time, a.size() * sizeof(Tick), cudaMemcpyDeviceToHost));
    if (i < 0)
      continue;
    auto first = a[0], last = a[1];
    for (int j = 0; j < sms * frames; j++) {
      first = std::min(first, a[2 * j]);
      last = std::max(last, a[2 * j + 1]);
      local.push_back(double(a[2 * j + 1] - a[2 * j]) / p.pages);
    }
    ns.push_back(double(last - first) / (p.pages * frames));
  }
  Json()
      .add("sm", sms)
      .add("depth", D)
      .add("source", p.source)
      .add("act", p.act)
      .add("mma", int(MMA))
      .add("rival", p.rival)
      .add("bytes", bytes)
      .add("page_ns", ns)
      .add("local", stats(local))
      .print();
}
} // namespace
int main(int argc, char **argv) {
  Args args(argc == 4 ? "reps=" + string(argv[3]) : "reps=15");
  Device d(argc == 4 ? std::stoi(argv[2]) : 0, args);
  constexpr int pages = 128;
  size_t size = size_t(d.sms) * 2 * pages * bytes;
  Buffer<uint8_t> w(size), packed(size), x(pages * dense);
  Buffer<CUtensorMap> map(3);
  Buffer<Tick> log(d.sms * 4);
  Buffer<unsigned> counter(d.sms);
  counter.zero();
  Buffer<float> sink(d.sms * 256);
  flush<<<d.sms * 4, 256>>>(reinterpret_cast<uint4 *>(w.p), w.n / 16);
  flush<<<d.sms * 4, 256>>>(reinterpret_cast<uint4 *>(x.p), x.n / 16);
  preblock<<<d.sms * 4, 256>>>(reinterpret_cast<uint4 *>(w.p), reinterpret_cast<uint4 *>(packed.p),
                               pages * 128, d.sms * pages * 2);
  if (argc > 1 && string(argv[1]) == "reuse") {
    int alloc = std::max(d.one, 4 * bytes + 1024);
    opt_in(reuse, alloc);
    for (int i = 0; i < d.reps; ++i) {
      d.l2_flush();
      reuse<<<d.sms, 32, alloc>>>(packed.p, log.p);
      auto data = log.read();
      for (int j = 0; j < 4; ++j) {
        Samples times;
        for (int sm = 0; sm < d.sms; ++sm)
          times.push_back(data[4 * sm + j]);
        Json().add("trial", i).add("pass", j + 1).add("ns", stats(times)).print();
      }
    }
    return 0;
  }
  encode(map.p, w.p, d.sms * 256, pages * 128, 64);
  encode(map.p + 1, w.p, d.sms * 256, pages * 128, 128);
  encode(map.p + 2, x.p, 64, pages * 128, 64);
  for (int sm : {1, std::max(1, d.sms / 16), std::max(1, d.sms / 4), std::max(1, d.sms / 2), d.sms})
    for (int source : {0, 1, 2, 3})
      for (int act : {0, 1})
        for (int rival : {0, 1, 2}) {
          if (rival && (source || !act))
            continue;
          Data p{map.p + (source == 3),
                 map.p + 2,
                 packed.p,
                 log.p,
                 counter.p,
                 sink.p,
                 pages,
                 source,
                 act,
                 rival,
                 pages * 128};
          auto measure = [&]<int D>() {
            if (!rival)
              trial<D, false>(d, p, sm);
            if constexpr (D > 1)
              trial<D, true>(d, p, sm);
          };
          measure.template operator()<1>();
          measure.template operator()<2>();
          measure.template operator()<3>();
          measure.template operator()<4>();
          measure.template operator()<5>();
          measure.template operator()<6>();
        }
}
