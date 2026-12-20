#include "common/streamer.cuh"
#include "jq/l1/page_pool.cuh"
#include "jq/l2/mem/pack_rows.cuh"
#include "jq/l2/mem/tma_page.cuh"

using namespace probe;
namespace {
using T = cutlass::bfloat16_t;
template <unsigned K>
__global__ void bandwidth(const CUtensorMap *map, unsigned depth, unsigned pages,
                          StreamSample *samples) {
  extern __shared__ __align__(1024) uint8_t sm[];
  if (threadIdx.x)
    return;
  constexpr unsigned bytes = 64 * K * sizeof(T);
  auto *full = reinterpret_cast<uint64_t *>(sm + depth * bytes);
  for (unsigned i = 0; i < depth; ++i)
    mbar_init(full + i, 1);
  fence_mbar_init();
  Tick start = globaltimer_ns();
  for (unsigned i = 0; i < pages + depth; ++i) {
    unsigned j = i % depth;
    if (i >= depth)
      mbar_wait_parity(full + j, (i / depth - 1) & 1);
    if (i < pages) {
      mbar_arrive_expect_tx(full + j, bytes);
      jq::l2::mem::TmaPage<T, 64, K>::issue(sm + j * bytes, map, full + j,
                                            (blockIdx.x * pages + i) * 64, 0);
    }
  }
  samples[blockIdx.x] = {start, globaltimer_ns(), pages};
}
__global__ void pack(T *dest, const T *x, const unsigned *ids, unsigned n, unsigned ld,
                     StreamSample *samples) {
  auto start = globaltimer_ns();
  jq::l2::mem::pack_rows(dest, x, {{0, ids, 1}}, n, ld, blockIdx.x, gridDim.x);
  __syncthreads();
  if (!threadIdx.x)
    samples[blockIdx.x] = {start, globaltimer_ns(), 1};
}
__global__ void allocate(unsigned stride, unsigned repeat, StreamSample *samples) {
  __shared__ jq::l1::PagePool<64> pool;
  pool.init();
  __syncthreads();
  if (threadIdx.x)
    return;
  auto start = globaltimer_ns();
  for (unsigned i = 0; i < repeat; ++i) {
    auto w = pool.acquire<4>(stride, 4 * stride, false);
    pool.release<4>(w, 0);
  }
  samples[blockIdx.x] = {start, globaltimer_ns(), repeat};
}
struct Services {
  Device &d;
  Buffer<StreamSample> spans;
  Buffer<T> x, out;
  Buffer<unsigned> ids{256};
  Buffer<CUtensorMap> map{1};
  static constexpr unsigned ld = 4096, span = 4 * MiB;
  Services(Device &d)
      : d(d), spans(d.sms), x(size_t(d.sms) * span / sizeof(T) + 256 * ld), out(256 * ld) {
    flush<<<d.sms * 4, 256>>>(reinterpret_cast<uint4 *>(x.p), x.n / 8);
    vector<unsigned> index(ids.n);
    for (unsigned i = 0; i < index.size(); ++i)
      index[i] = i * 73 % index.size();
    ids.put(index);
  }
  template <class F> Json measure(unsigned active, unsigned bytes, F run) {
    Samples ns;
    auto events = d.measure(
        run, []() {},
        [&](int) {
          auto a = spans.read(active);
          Tick start = a[0].start, end = a[0].end;
          for (auto &r : a) {
            start = std::min(start, r.start);
            end = std::max(end, r.end);
          }
          ns.push_back(double(end - start) / a[0].pages);
        },
        false, true);
    return Json().add("ns", ns).add("rate", bytes / quantile(ns)).add("event_us", quantile(events));
  }
  template <unsigned K> Json stream(unsigned active, unsigned depth) {
    constexpr unsigned bytes = 64 * K * sizeof(T);
    unsigned pages = span / bytes;
    unsigned smem = depth * (bytes + sizeof(uint64_t));
    if (!depth || smem > d.prop.sharedMemPerBlockOptin)
      throw Failure{Json().add("status", "infeasible")};
    alignas(64) CUtensorMap desc;
    cuuint64_t dim[]{K, active * pages * 64}, stride[]{K * sizeof(T)};
    cuuint32_t box[]{64, 64}, elem[]{1, 1};
    if (cuTensorMapEncodeTiled(&desc, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, x.p, dim, stride, box,
                               elem, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                               CU_TENSOR_MAP_L2_PROMOTION_NONE,
                               CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS)
      throw std::runtime_error("p15 descriptor");
    check(cudaMemcpy(map.p, &desc, sizeof(desc), cudaMemcpyHostToDevice));
    smem = std::max(smem, unsigned(d.one));
    opt_in(bandwidth<K>, smem);
    Launch config(active, 32, smem, 0, true);
    return measure(active, bytes,
                   [&] { check(config.launch(bandwidth<K>, map.p, depth, pages, spans.p)); });
  }
};
} // namespace
int main(int argc, char **argv) {
  return program(argc, argv, [](Device &d, auto handle) {
    Services s(d);
    handle([&](Args &args) {
      unsigned active = args.num("active", d.sms), k = args.num("k"), depth = args.num("depth");
      unsigned n = args.num("n"), stride = args.num("stride");
      if (!active || active > unsigned(d.sms) || n > s.ids.n || stride > 8)
        throw std::runtime_error("p15 invalid service grid");
      if (stride)
        return s.measure(1, 0, [&] {
          allocate<<<1, 32>>>(stride, 256, s.spans.p);
          check(cudaGetLastError());
        });
      if (n) {
        opt_in(pack, d.one);
        Launch config(active, 256, d.one, 0, true);
        return s.measure(active, n * s.ld * sizeof(T), [&] {
          check(config.launch(pack, s.out.p, s.x.p, s.ids.p, n, s.ld, s.spans.p));
        });
      }
      switch (k) {
      case 64:
        return s.stream<64>(active, depth);
      case 128:
        return s.stream<128>(active, depth);
      case 256:
        return s.stream<256>(active, depth);
      default:
        throw std::runtime_error("p15 invalid PageK");
      }
    });
  });
}
