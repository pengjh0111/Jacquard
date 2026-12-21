#include "common/probe.cuh"
#include "jq/l1/counters.cuh"
#include "jq/l2/ctrl/bootstrap.cuh"
#include "jq/l2/mem/pack_rows.cuh"
#include "jq/l2/route/combine_unit.cuh"
namespace {
using namespace probe;
using namespace jq::l2::ctrl;
using T = cutlass::bfloat16_t;
constexpr int tokens = 64;
struct BootInput {
  unsigned counts[128], load[2 * 264];
  Variant menu[tokens + 1];
};
__global__ void boot(BootInput *in, unsigned workers, unsigned experts, Tick *log) {
  __shared__ PhaseStorage<128, 264, 256> scratch;
  PhaseConfig c{in->menu, in->load, {{24, 32}, {16, 6}}, experts, workers, 1024, 7, 2, 0, 0, 0, 0,
                0,        tokens};
  Bootstrap b(scratch, c);
  b.E = experts;
  b.W = workers;
  jq::timing::init(log);
  for (int i = 0; i < 2; ++i) {
    __syncthreads();
    jq::timing::cta(1);
    b.build(c, in->counts);
    jq::timing::cta(13);
  }
}
__global__ void decode(Tick *log, Tick *out) {
  auto index = blockIdx.x * (jq::timing::capacity + 1) * 8;
  auto p = reinterpret_cast<jq::timing::Record *>(log + 9 * gridDim.x) + index;
  for (int i = 0; i < 2; ++i) {
    auto first = p + i * 13 + 1;
    out += 13;
    for (int j = 0; j < 12; ++j)
      out[blockIdx.x * 26 + j] = first[j + 1].ns - first[j].ns;
    out[blockIdx.x * 26 + 12] = first[12].ns - first[0].ns;
  }
}
void bootstrap(Device &d) {
  Buffer<Tick> log(size_t(d.sms) * (9 + 8 * (jq::timing::capacity + 1) * 2)), out(d.sms * 26 + 13);
  Buffer<BootInput> state(1);
  opt_in(boot, d.one);
  for (int grid : {1, d.sms})
    for (int e : {8, 64, 128})
      for (int skew : {0, 1})
        for (int w : {4, 33, 66, 131, 132, 264}) {
          BootInput in{};
          for (int i = 0; i < tokens; ++i)
            ++in.counts[skew ? i * i * e / (tokens * tokens) : i % e];
          for (auto &v : in.menu)
            v = {64, 1, Strategy::packed, {128, 64}, {100, 100}, 128};
          for (int i = 0; i < 2 * w; ++i)
            in.load[i] = i % 3 * 17;
          state.put({in});
          Samples samples[2][13];
          for (int rep = -2; rep < d.reps; ++rep) {
            boot<<<grid, 256, d.one>>>(state.p, w, e, log.p);
            decode<<<grid, 1>>>(log.p, out.p);
            check(cudaGetLastError());
            auto a = out.read();
            if (rep >= 0)
              for (int c = 0; c < grid; c++)
                for (int i = 0; i < 26; i++)
                  samples[i / 13][i % 13].push_back(a[13 + 26 * c + i]);
          }
          for (int i = 0; i < 2; ++i) {
            Samples mid;
            for (auto &x : samples[i])
              mid.push_back(quantile(x));
            Json()
                .add("grid", grid)
                .add("e", e)
                .add("skew", skew)
                .add("w", w)
                .add("hot", i)
                .add("steps", mid)
                .add("ns", stats(samples[i][12]))
                .print();
          }
        }
}
__global__ void publish(T *dst, const T *src, const unsigned *rows, unsigned *events, int n, int h,
                        int group, Tick *out) {
  jq::l1::Counters counts{events};
  auto begin = globaltimer_ns();
  auto base = dst + blockIdx.x * tokens * h;
  if (group) {
    jq::l2::mem::pack_rows(base, src, {{0, rows, 1}}, n, h, 0, 1);
    __syncthreads();
    if (!threadIdx.x)
      counts.notify(blockIdx.x, n);
  } else
    for (int i = 0; i < n; ++i) {
      jq::l2::mem::pack_rows(base + i * h, src, {{i, rows, 1}}, 1, h, 0, 1);
      __syncthreads();
      if (!threadIdx.x)
        counts.notify(blockIdx.x);
    }
  if (!threadIdx.x)
    out[blockIdx.x] = globaltimer_ns() - begin;
}
__global__ void arrival(jq::l2::route::CombineUnit<T> sum, int n, int mode, Tick *out) {
  auto lane = threadIdx.x;
  auto base = blockIdx.x * tokens;
  auto begin = globaltimer_ns();
  auto a = sum.counters;
  if (mode == 0 || mode == 3) {
    if (mode == 3)
      sum.width = sum.hidden;
    sum.arrive(jq::Dense{int(base)}, n, 0);
  } else if (mode == 1) {
    for (int i = lane; i < n; i += jq::warpSize)
      a.arrive_last((base + i) * (sum.hidden / 64), 1, UINT_MAX);
  } else if (mode == 2) {
    if (!lane)
      a.arrive_last(base, 1, UINT_MAX);
  } else {
    if (mode == 5)
      sum.width = sum.hidden;
    for (int i = 0; i < n; ++i)
      sum.sum(base + i, 0, threadIdx.x % jq::warpSize);
  }
  __syncwarp();
  if (!lane)
    out[blockIdx.x] = globaltimer_ns() - begin;
}
void operations(Device &d, int h, int k, bool pack) {
  Buffer<T> dst(size_t(d.sms) * tokens * h), src(dst.n * k);
  Buffer<unsigned> rows(tokens), events(dst.n / 64), target(d.sms * tokens);
  Buffer<int> ids(d.sms * tokens * k);
  Buffer<Tick> out(d.sms);
  vector<unsigned> id(tokens);
  std::iota(id.begin(), id.end(), 0);
  rows.put(id);
  events.zero();
  ids.zero();
  src.zero();
  target.put(vector<unsigned>(target.n, UINT_MAX));
  jq::l2::route::CombineUnit<T> comb{ids.p,         src.p, nullptr, dst.p, target.p,
                                     {events.p},    0,     h,       k,     int(target.n),
                                     int(target.n), 1,     64};
  opt_in(arrival, d.one);
  opt_in(publish, d.one);
  for (int mode = 0; mode < (pack ? 2 : 6); ++mode)
    for (int n = 1; n <= tokens; ++n) {
      Samples a;
      for (int rep = -3; rep < d.reps; ++rep) {
        if (pack)
          publish<<<d.sms, 256, d.one>>>(dst.p, src.p, rows.p, events.p, n, h, mode, out.p);
        else
          arrival<<<d.sms, jq::warpSize, d.one>>>(comb, n, mode, out.p);
        check(cudaGetLastError());
        auto times = out.read();
        if (rep >= 0)
          a.insert(a.end(), times.begin(), times.end());
      }
      Json().add("n", n).add("mode", mode).add("h", h).add("k", k).add("ns", stats(a)).print();
    }
}
} // namespace
int main(int argc, char **argv) {
  Args a("reps=15");
  Device d(0, a);
  if (argc == 2 && string(argv[1]) == "bootstrap")
    bootstrap(d);
  else if (argc == 4)
    operations(d, std::stoi(argv[1]), std::stoi(argv[2]), string(argv[3]) == "pack");
  else
    return 1;
}
