#include "common/streamer.cuh"
#include "jq/l0/bulk.cuh"
#include "jq/l0/fence.cuh"
#include "jq/l2/mma/mma_step.cuh"
using namespace probe;
namespace {
constexpr int resident = 8, loops = 32, space = resident * pageBytes + 64 * 128;
struct Sample {
  unsigned sm, rank, cluster;
  Tick start, end, cycles, released;
};

// A lane quartet loads four contiguous 16 B chunks. Transpose the 4x4 words
// so each lane holds its adjacent column pair in both rows and both K halves.
__device__ uint4 fragment(unsigned char *a, int k, bool remote) {
  int t = threadIdx.x, lane = t % 4;
  int r = 16 * (t / 32) + (t % 32) / 4 + (lane % 2) * 8;
  auto ptr = a + jq::sw128_offset(r, 2 * k + lane / 2);
  auto q = remote ? ld_cluster(mapa(ptr, 0)) : ld_shared(ptr);
  unsigned v[] = {q.x, q.y, q.z, q.w};
#pragma unroll
  for (int bit = 1; bit <= 2; bit *= 2) {
#pragma unroll
    for (int j = 0; j < 4; j++) {
      if (j & bit)
        continue;
      auto x = __shfl_xor_sync(0xffffffff, (lane & bit) ? v[j] : v[j + bit], bit);
      if (lane & bit)
        v[j] = x;
      else
        v[j + bit] = x;
    }
  }
  return make_uint4(v[0], v[1], v[2], v[3]);
}
template <int N> __device__ void multiply(unsigned char *a, unsigned char *b, int path) {
  using T = cutlass::bfloat16_t;
  jq::l2::mma::MmaStep<T, 64, 1, N> mma;
  for (int m = 0; m < 2; m++) {
    auto half = a + m * pageBytes / 2;
    if (path == 1) {
      mma.zero();
      mma.step(half, b);
    } else {
      auto desc = desc_sw128_kmajor(b);
      uint4 buf[2];
      buf[0] = fragment(half, 0, path == 3);
      wgmma_fence();
#pragma unroll
      for (int k = 0; k < 4; k++) {
        if (k < 3)
          buf[(k + 1) % 2] = fragment(half, k + 1, path == 3);
        wgmma_rs<T, N>(buf[k % 2], desc, mma.acc[0], k != 0);
        desc.bitfield.start_address_ += 2;
      }
      wgmma_commit();
    }
    wgmma_wait<0>();
    mma.fence();
    __shared__ volatile float sink[128];
    sink[threadIdx.x] = mma.acc[0][0];
  }
}
__global__ void readPages(Sample *out, int readers, int host, int path, int n, Watch watch) {
  extern __shared__ __align__(1024) unsigned char data[];
  auto *bar = reinterpret_cast<uint64_t *>(data + space);
  unsigned t = threadIdx.x, r = cluster_rank();
  if (!t && readers) {
    mbar_init(bar, readers);
    fence_mbar_init();
  }
  int begin = (r && (!path || path == 3)) ? resident * pageBytes / 4 : 0;
  for (int i = begin + t; i < space / 4; i += 128)
    reinterpret_cast<unsigned *>(data)[i] = 0x3f803f80u + i;
  fence_proxy_async_shared();
  cluster_arrive();
  cluster_wait();
  auto &sample = out[blockIdx.x];
  auto start = globaltimer_ns();
  auto cycles = clock64();
  if (r <= readers && (r || host)) {
    for (int j = 0; j < loops * resident; j++) {
      auto *a = data + (j % resident) * pageBytes;
      auto *b = data + resident * pageBytes;
      if (!path) {
        for (int i = t * 16; i < pageBytes; i += 128 * 16) {
          __shared__ volatile unsigned sink[128];
          auto q = r ? ld_cluster(mapa(a + i, 0)) : ld_shared(a + i);
          sink[t] = q.x ^ q.y ^ q.z ^ q.w;
        }
      } else
        switch (n) {
        case 8:
          multiply<8>(a, b, path);
          break;
        case 16:
          multiply<16>(a, b, path);
          break;
        case 32:
          multiply<32>(a, b, path);
          break;
        case 64:
          multiply<64>(a, b, path);
          break;
        }
    }
  }
  __syncthreads();
  auto end = globaltimer_ns();
  if (!t) {
    Tick cost = clock64() - cycles;
    if (r && r <= readers)
      remote_arrive(mapa(bar, 0));
    if (!r && readers)
      watch.wait(bar, 0);
    sample = {sm_id(), r, cluster_id(), start, end, cost, globaltimer_ns()};
  }
  cluster_arrive();
  cluster_wait();
}
} // namespace
int main(int argc, char **argv) {
  return program(argc, argv, [](Device &d, auto handle) {
    Buffer<Sample> out(d.sms);
    opt_in(readPages, space + 8);
    handle([&](Args &a) {
      int cs = a.num("cs"), readers = a.num("readers"), host = a.num("host"), path = a.num("path"),
          n = a.num("n");
      Launch cfg(d.sms * cs, 128, space + 8, cs, true);
      int clusters;
      check(cudaOccupancyMaxActiveClusters(&clusters, readPages, &cfg.cfg));
      cfg.cfg.gridDim.x = clusters * cs;
      Samples release, cycles, hostRate, rates, perCycle;
      vector<Samples> sm(d.limit);
      auto time = d.measure(
          [&]() { check(cfg.launch(readPages, out.p, readers, host, path, n, d.watch)); }, []() {},
          [&](int) {
            auto rows = out.read(clusters * cs);
            for (int i = 0; i < clusters; i++) {
              auto h = rows[i * cs];
              Tick last = 0;
              if (host)
                hostRate.push_back(double(pageBytes) * loops * resident / (h.end - h.start));
              for (int j = 1; j <= readers; j++) {
                auto x = rows[i * cs + j];
                last = std::max(last, x.end);
                double c = double(x.cycles) / (resident * loops),
                       bw = pageBytes * d.frequency[x.sm] / c;
                sm[x.sm].push_back(bw);
                cycles.push_back(c);
                perCycle.push_back(pageBytes / c);
                rates.push_back(bw);
              }
              if (readers && !host)
                release.push_back(double(h.released) - last);
            }
          },
          true);
      Json record;
      record.add("event_us", stats(time)).add("clusters", clusters);
      if (!release.empty())
        record.add("release_ns", stats(release));
      if (host)
        record.add("host_GBs", stats(hostRate));
      if (readers) {
        Json values;
        for (unsigned i = 0; i < sm.size(); i++)
          if (!sm[i].empty())
            values.add(std::to_string(i), quantile(sm[i]));
        record.add("sm_GBs", values)
            .add("cycles_page", stats(cycles))
            .add("reader_GBs", stats(rates))
            .add("bytes_cycle", stats(perCycle))
            .add("total_GBs", std::accumulate(rates.begin(), rates.end(), 0.) / time.size());
      }
      return record;
    });
  });
}
