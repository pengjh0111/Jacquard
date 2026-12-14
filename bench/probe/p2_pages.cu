#include "common/roles.cuh"
#include "common/streamer.cuh"
#include "jq/l0/bulk.cuh"
#include "jq/l0/fence.cuh"
#include "jq/l0/sync.cuh"
#include "jq/l2/mma/mma_step.cuh"
using namespace probe;
namespace {
constexpr int length = 64;
struct Log {
  Tick start, end, producer, consumer[2], issue[length], read[length], release[2][length],
      reuse[length];
  int group, rank;
};
struct Trial {
  const CUtensorMap *map;
  Log *logs;
  int *group;
  unsigned *aligned;
  int active, groups, cs, k, bytes, depth, n, delay, slow, stall, variant;
  Watch watch;
};
template <int N> __device__ void consume(void *w, void *a) {
  jq::l2::mma::MmaStep<cutlass::bfloat16_t, 64, 1, N> chain;
  {
    chain.zero();
    chain.step(w, a);
  }
  wgmma_wait<0>();
  chain.fence();
  __shared__ volatile float sink[384];
  sink[threadIdx.x] = chain.acc[0][0];
}
__global__ void pages(Trial x) {
  extern __shared__ __align__(1024) unsigned char sm[];
  int t = threadIdx.x;
  bool multi = x.variant >= 2 && x.variant <= 4, split = x.variant == 3;
  int rank = cluster_rank(), base = rank / x.k * x.k, local = rank - base;
  int parts = x.variant == 4 ? 2 : 1;
  int group = x.cs ? int(cluster_id()) * parts + rank / x.k : x.group[sm_id()];
  bool work = group >= 0 && group < x.groups;
  if (!work)
    return;
  bool issuer = !multi || split || local == 0;
  int shard = split ? x.bytes / x.k : x.bytes;
  int offset = rank / x.k * x.depth;
  auto *b = sm + parts * x.depth * x.bytes;
  auto *full = reinterpret_cast<uint64_t *>(b + x.n * 128) + offset;
  auto *empty = full + parts * x.depth;
  auto &log = x.logs[blockIdx.x];
  if (!t) {
    log.group = group;
    log.rank = local;
    for (int i = 0; i < x.depth; i++) {
      mbar_init(full + i, 1);
      mbar_init(empty + i, multi && issuer ? 2 * x.k : 2);
    }
    fence_mbar_init();
  }
  for (int i = t; i < x.n * 32; i += blockDim.x)
    reinterpret_cast<unsigned *>(b)[i] = 0x3f803f80;
  fence_proxy_async_shared();
  __syncthreads();
  if (x.cs) {
    cluster_arrive();
    cluster_wait();
  }
  if (x.variant == 5) {
    if (!t) {
      atom_add_acq_rel_gpu(x.aligned, 1);
      x.watch.flag(x.aligned, x.active);
    }
    __syncthreads();
  }
  if (!t) {
    log.start = globaltimer_ns();
    Tick waited = 0;
    for (int j = 0; j < length; j++) {
      int i = j % x.depth;
      auto start = globaltimer_ns();
      if (!x.watch.wait(empty + i, 1 - ((j / x.depth) & 1)))
        break;
      auto ready = globaltimer_ns();
      waited += ready - start;
      log.reuse[j] = ready;
      mbar_arrive_expect_tx(full + i, x.bytes);
      if (issuer) {
        int off = split ? local * shard : 0;
        auto dst = sm + (offset + i) * x.bytes + off;
        int row = ((group * length + j) * x.bytes + off) / 128;
        log.issue[j] = globaltimer_ns();
        if (multi)
          tma_multicast(dst, x.map, full + i, 0, row, ((1 << x.k) - 1) << base);
        else
          tma_load_2d(dst, x.map, full + i, 0, row);
      }
    }
    log.producer = waited;
  } else if (t >= 128) {
    int wg = t / 128 - 1;
    Tick waited = 0;
    for (int j = 0; j < length; j++) {
      int i = j % x.depth;
      auto start = globaltimer_ns();
      if (!x.watch.wait(full + i, (j / x.depth) & 1))
        break;
      auto done = globaltimer_ns();
      waited += done - start;
      if (t == 128)
        log.read[j] = done;
      auto *tile = sm + (offset + i) * x.bytes;
      if (x.n) {
        for (int m = 0; m < x.bytes; m += pageBytes) {
          auto *w = tile + m + wg * pageBytes / 2;
          if (x.n == 8)
            consume<8>(w, b);
          else
            consume<64>(w, b);
        }
      } else if (x.delay)
        delay_ns(x.delay);
      else {
        int tid = t - 128;
        __shared__ volatile unsigned sink[256];
        auto u = ld_shared(tile + tid * 32), v = ld_shared(tile + tid * 32 + 16);
        sink[tid] = u.x ^ u.y ^ u.z ^ u.w ^ v.x ^ v.y ^ v.z ^ v.w;
      }
      if (x.slow && local == x.k - 1 && (j + 1) % x.slow == 0)
        delay_ns(x.stall);
      named_bar_sync(1 + wg, 128);
      if (t % 128 == 0) {
        log.release[wg][j] = globaltimer_ns();
        if (multi) {
          for (int l = 0; l < (split ? x.k : 1); l++)
            remote_arrive(mapa(empty + i, base + l));
          if (!issuer)
            mbar_arrive(empty + i);
        } else
          mbar_arrive(empty + i);
      }
    }
    if (t % 128 == 0)
      log.consumer[wg] = waited;
  }
  __syncthreads();
  if (!t)
    log.end = globaltimer_ns();
  if (x.cs) {
    cluster_arrive();
    cluster_wait();
  }
}
} // namespace
int main(int argc, char **argv) {
  return program(argc, argv, [](Device &d, auto handle) {
    Pages src(std::max(8 * d.prop.l2CacheSize, d.sms * length * 2 * pageBytes));
    Buffer<Log> logs(d.sms);
    Buffer<unsigned> aligned(1);
    Roles roles(d);
    handle([&](Args &a) {
      string name = a.get("variant");
      int v = name == "V1g" ? 5 : name.at(1) - '0';
      int k = a.num("k"), cs = v == 4 ? 4 : (v == 5 || !v ? 0 : k);
      int bytes = a.num("kb") * KiB, depth = a.num("depth"), n = a.num("n"), delay = a.num("delay"),
          alpha = a.num("percent");
      int slow = a.num("every"), stall = a.num("stall");
      int slots = depth * (v == 4 ? 2 : 1);
      int smem = slots * (bytes + 16) + n * 128;
      if (smem > d.prop.sharedMemPerBlockOptin) {
        auto status =
            cudaFuncSetAttribute(pages, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        cudaGetLastError();
        throw Failure{error(status).add("status", "unsupported").add("smem_bytes", smem)};
      }
      opt_in(pages, std::max(smem, d.one));
      int grid = d.sms;
      Launch launch(grid, 384, std::max(smem, d.one), cs, true);
      if (cs) {
        launch.cfg.gridDim.x = grid * cs;
        int capacity;
        check(cudaOccupancyMaxActiveClusters(&capacity, pages, &launch.cfg));
        grid = capacity * cs;
        launch.cfg.gridDim.x = grid;
      }
      std::fill(roles.host.begin(), roles.host.end(), -1);
      int groups = grid / k;
      if (v == 5) {
        std::istringstream ids(a.get("order"));
        int s, j = 0;
        while (ids >> s) {
          roles.assign(s, j++ / k);
          if (ids.peek() == ',')
            ids.get();
        }
        groups = j / k;
      } else if (!cs)
        for (int i = 0; i < grid; i++)
          roles.assign(d.ids[i], i);
      if (cs)
        groups = std::max(1, grid / cs * alpha / 100) * (cs / k);
      else
        groups = std::max(1, groups * alpha / 100);
      int active = groups * k;
      Trial x{src.encode(bytes / 128 / (v == 3 ? k : 1)),
              logs.p,
              roles.upload(),
              aligned.p,
              active,
              groups,
              cs,
              k,
              bytes,
              depth,
              n,
              delay,
              slow,
              stall,
              v,
              d.watch};

      Samples rates, first;
      bool hot = a.num("hot"), firstPage = a.num("first");
      auto time = d.measure([&]() { check(launch.launch(pages, x)); },
                            [&]() {
                              aligned.zero();
                              logs.zero();
                            },
                            [&](int) {
                              if (firstPage) {
                                for (auto const &l : logs.read(grid))
                                  if (l.issue[0])
                                    first.push_back(l.read[0] - l.issue[0]);
                              }
                            },
                            false, !hot);
      if (firstPage)
        return Json().add("first_ns", stats(first));
      auto raw = logs.read(grid);
      Samples latency, release, pwait, cwait;
      vector<Tick> issues(groups * length, ~Tick(0)), last(groups * length), reuse(groups * length);
      for (auto &l : raw)
        if (l.end)
          for (int i = 0; i < length; i++) {
            int h = l.group * length + i;
            if (l.issue[i])
              issues[h] = std::min(issues[h], l.issue[i]);
            last[h] = std::max({last[h], l.release[0][i], l.release[1][i]});
            if (i + depth < length && l.issue[i + depth])
              reuse[h] = std::max(reuse[h], l.reuse[i + depth]);
          }
      for (auto &l : raw)
        if (l.end) {
          double duration = l.end - l.start;
          rates.push_back(length * 1e9 / duration);
          if (l.issue[0])
            pwait.push_back(l.producer / duration);
          cwait.push_back((l.consumer[0] + l.consumer[1]) / (2 * duration));
          for (int i = 0; i < length; i++) {
            bool multi = v >= 2 && v <= 4;
            latency.push_back(double(l.read[i]) -
                              (multi ? issues[l.group * length + i] : l.issue[i]));
            if (!multi && i + depth < length)
              release.push_back(double(l.reuse[i + depth]) -
                                std::max(l.release[0][i], l.release[1][i]));
          }
        }
      for (int i = 0; i < groups * length; i++)
        if (v >= 2 && v <= 4 && reuse[i])
          release.push_back(double(reuse[i]) - last[i]);
      double unique = double(groups) * length * bytes / quantile(time) / 1e6;
      Samples delivered;
      for (auto us : time)
        delivered.push_back(double(groups) * length * bytes * k / (us * 1000 * active));
      return Json()
          .add("per_sm", stats(delivered))
          .add("active", active)
          .add("event_us", stats(time))
          .add("unique_TBs", unique)
          .add("delivered_TBs", unique * k)
          .add("CTA_pages_s", quantile(rates))
          .add("CTA_GBs", quantile(rates) * bytes * 1e-9)
          .add("full_ns", stats(latency))
          .add("release_ns", stats(release))
          .add("empty_wait", quantile(pwait))
          .add("full_wait", quantile(cwait));
    });
  });
}
