#include "common/background.cuh"
#include "jq/l0/async.cuh"
#include "jq/l0/bulk.cuh"
#include "jq/l0/fence.cuh"
#include "jq/l0/reduce.cuh"
#include <set>
using namespace probe;
namespace {
struct Stamp {
  Tick issued, cycles, ready;
};
struct Reduction {
  int method, p;
  int *role;
  bool epilogue;
  float *input;
  float *workspace;
  unsigned *count;
  float *result;
  Stamp *log;
  Traffic bg;
};
template <int N> __global__ void reduce(Reduction x) {
  extern __shared__ __align__(1024) float tile[];
  __shared__ uint64_t full;
  __shared__ int final;
  int t = threadIdx.x, m = x.method, p = x.p;
  constexpr int size = 64 * N, bytes = size * 4;
  bool cluster = m <= 3;
  int producer = cluster ? (cluster_id() == 0 ? int(cluster_rank()) : -1) : x.role[sm_id()];
  if (producer < 0) {
    x.bg.stream(tile);
    return;
  }
  float *inbox = tile + size;
  if (cluster && !producer) {
    if (!t) {
      mbar_init(&full, m == 2 ? p : 1);
      fence_mbar_init();
      if (m != 2)
        mbar_arrive_expect_tx(&full, p * bytes);
    }
    if (m == 2)
      for (int j = t; j < size; j += blockDim.x)
        inbox[j] = 0;
  }
  constexpr int vectors = (size + 511) / 512;
  float4 part[vectors];
#pragma unroll
  for (int i = 0; i < vectors; i++) {
    int j = t + 128 * i;
    if (j < size / 4)
      part[i] = reinterpret_cast<float4 *>(x.input + producer * size)[j];
  }
  __syncthreads();
  if (cluster) {
    cluster_arrive();
    cluster_wait();
  }
  if (!x.bg.ready())
    return;
  __syncthreads();
  auto start = globaltimer_ns();
  auto clockStart = clock64();
#pragma unroll
  for (int i = 0; i < vectors; i++) {
    int j = t + 128 * i;
    if (j >= size / 4)
      continue;
    float4 a = part[i];
    auto bits = make_uint4(__float_as_uint(a.x), __float_as_uint(a.y), __float_as_uint(a.z),
                           __float_as_uint(a.w));
    if (m == 1)
      st_async(mapa(inbox + producer * size + 4 * j, 0), bits, mapa(&full, 0));
    else if (m == 2) {
      auto dst = mapa(inbox + 4 * j, 0);
      red_cluster(dst, a.x);
      red_cluster(dst + 4, a.y);
      red_cluster(dst + 8, a.z);
      red_cluster(dst + 12, a.w);
    } else if (m == 3 || m == 4)
      st_shared(tile + 4 * j, bits);
    else if (m == 5)
      red_vector(x.workspace + 4 * j, a);
    else
      st_global(x.workspace + producer * size + 4 * j, bits);
  }
  if (m == 3 || m == 4)
    fence_proxy_async_shared();
  __syncthreads();
  if (!t) {
    final = !producer;
    if (m == 2)
      remote_arrive(mapa(&full, 0));
    if (m == 3)
      bulk_peer(mapa(inbox + producer * size, 0), tile, bytes, mapa(&full, 0));
    if (m == 4) {
      bulk_add(x.workspace, tile, bytes);
      bulk_commit();
      bulk_wait();
    }
    if (!cluster) {
      unsigned prior = atom_add_acq_rel_gpu(x.count, 1);
      if (m == 6)
        final = prior == p - 1;
    }
    auto cost = clock64() - clockStart;
    x.log[producer].issued = start;
    x.log[producer].cycles = cost;
    if (final) {
      if (cluster)
        x.bg.watch.wait(&full, 0);
      else if (m != 6)
        x.bg.watch.flag(x.count, p);
    }
  }
  __syncthreads();
  if (final) {
    for (int i = t; i < size; i += 128) {
      float y = 0;
      if (m == 1 || m == 3 || m == 6) {
        auto src = m == 6 ? x.workspace : inbox;
        for (int j = 0; j < p; j++)
          y += src[j * size + i];
      } else
        y = (m == 2 ? inbox : x.workspace)[i];
      if (x.epilogue)
        tile[i] = y;
      else
        x.result[i] = y;
    }
    if (x.epilogue) {
      __syncthreads();
      for (int i = t; i < size / 2; i += 128) {
        int j = i / (8 * N) * 16 * N + i % (8 * N);
        float gate = tile[j];
        x.result[i] = gate / (1.f + expf(-gate)) * tile[j + 8 * N];
      }
    }
    __syncthreads();
    if (!t) {
      x.log[producer].ready = globaltimer_ns();
      x.bg.done();
    }
  }
  if (cluster) {
    cluster_arrive();
    cluster_wait();
  }
}
template <int N> Json run(Device &d, Streamer &stream, Args &a) {
  int m = a.num("r"), p = a.num("p");
  bool bg = a.num("bg"), epi = a.num("epi");
  int grid = d.sms, cs = m <= 3 ? p : 0;
  constexpr int size = 64 * N;
  int smem = std::max(d.one, (1 + (cs ? p : 0)) * size * 4);
  opt_in(reduce<N>, smem);
  Launch launch(d.sms * std::max(1, cs), 128, smem, cs, true);
  if (cs) {
    int n;
    check(cudaOccupancyMaxActiveClusters(&n, reduce<N>, &launch.cfg));
    grid = n * cs;
    launch.cfg.gridDim.x = grid;
  }
  Roles roles(d);
  for (int i = 0; i < p; i++)
    roles.assign(d.ids[i], i);
  Buffer<float> input(size * p), workspace(size * p), result(size);
  vector<float> values(size * p);
  for (int j = 0; j < p; j++)
    for (int i = 0; i < size; i++) {
      int r = (j + i) % 4;
      float scale = r == 0 ? 1e8f : r == 1 ? -1e8f : r == 2 ? 1.f : -.25f;
      values[j * size + i] = scale * (1.f + float(i % 13) / 16);
    }
  input.put(values);
  Buffer<Stamp> log(p);
  Buffer<unsigned> count(1);
  Reduction x{m,           p,       roles.upload(), epi,   input.p,
              workspace.p, count.p, result.p,       log.p, stream.setup(d, 1, bg ? grid - p : 0)};
  Samples first, last, cost, traffic;
  std::set<vector<unsigned>> bits;
  auto time =
      d.measure([&]() { check(launch.launch(reduce<N>, x)); },
                [&]() {
                  count.zero();
                  log.zero();
                  workspace.zero();
                  stream.reset();
                },
                [&](int) {
                  Tick lo = ~Tick(0), hi = 0, ready = 0;
                  for (auto item : log.read()) {
                    lo = std::min(lo, item.issued);
                    hi = std::max(hi, item.issued);
                    ready = std::max(ready, item.ready);
                    cost.push_back(item.cycles);
                  }
                  first.push_back(double(ready) - lo);
                  last.push_back(double(ready) - hi);
                  vector<unsigned> raw(size / (epi ? 2 : 1));
                  check(cudaMemcpy(raw.data(), result.p, raw.size() * 4, cudaMemcpyDeviceToHost));
                  bits.insert(std::move(raw));
                  traffic.push_back(stream.bandwidth());
                },
                true);
  Json out;
  background_result(out, d, stream, x.bg.background, traffic);
  return out.add("patterns", bits.size())
      .add("first_ns", stats(first))
      .add("last_ns", stats(last))
      .add("issue_cycles", stats(cost))
      .add("event_us", stats(time));
}
} // namespace
int main(int argc, char **argv) {
  return program(argc, argv, [](Device &d, auto handle) {
    Streamer bg(d);
    handle([&](Args &a) {
      switch (a.num("n")) {
      case 1:
        return run<1>(d, bg, a);
      case 8:
        return run<8>(d, bg, a);
      case 16:
        return run<16>(d, bg, a);
      case 64:
        return run<64>(d, bg, a);
      default:
        throw std::runtime_error("invalid N");
      }
    });
  });
}
