#include "harness.cuh"
#include "jq/l2/ctrl/bootstrap.cuh"
#include <algorithm>
#include <cstring>
#include <random>
#include <vector>

namespace {
using namespace jq::l2::ctrl;
constexpr unsigned E = 131, W = 137, threads = 128, B = 1024, replicas = 3, capacity = 20000;
struct Input {
  unsigned counts[E];
  Variant menu[B + 1];
  PhasePair loads[W];
};
struct Result {
  PhaseRange ranges[2][W];
  PhasePair limits[W], total, goals;
  unsigned n;
  Lease rows[capacity];
};
__global__ void compute(Input *in, Result *output, unsigned b, unsigned target, unsigned sigma,
                        unsigned phi) {
  __shared__ PhaseStorage<E, W, threads> storage;
  PhaseConfig c{
      in->menu, in->loads[0].v, {{4, 6}, {8, 5}}, E, W, target, 3, 4, sigma, phi, 2, 6, 16, b};
  Bootstrap line(storage, c);
  line.build(c, in->counts);
  auto &out = output[blockIdx.x];
  unsigned n = line.size(c);
  if (n > capacity)
    __trap();
  if (!threadIdx.x) {
    out.total = line.prefix[E].cost;
    out.goals = storage.goals;
    out.n = n;
  }
  for (unsigned i = threadIdx.x; i < W; i += blockDim.x) {
    for (unsigned p = 0; p < 2; ++p)
      out.ranges[p][i] = line.interval(c, p, i);
    out.limits[i] = line.limits[i];
  }
  for (unsigned i = threadIdx.x; i < n; i += blockDim.x)
    out.rows[i] = line.create(i);
}
#define REQUIRE(x)                                                                                 \
  do {                                                                                             \
    if (!(x)) {                                                                                    \
      std::fprintf(stderr, "phase_line failed at %d\n", __LINE__);                                 \
      return EXIT_FAILURE;                                                                         \
    }                                                                                              \
  } while (false)
} // namespace
int main() {
  selectDevice();
  Input *in;
  Result *results;
  check(cudaMallocManaged(&in, sizeof(Input)));
  check(cudaMallocManaged(&results, replicas * sizeof(Result)));
  std::mt19937 rng(865);
  for (unsigned n = 0; n <= B; ++n)
    in->menu[n] = {8, 1, Strategy::stream, {130, 110}, {71, 65}};
  in->menu[0] = {16, 1, Strategy::stream, {113, 117}, {70, 21}};
  for (unsigned b : {0, 1, 2, 3, 4, 8, 16, 24, 32, 64, 128, 200, 256, 512, 700, 1024}) {
    for (int dist = 0; dist < 6; ++dist) {
      for (auto &n : in->counts)
        n = 0;
      for (unsigned i = 0; i < b; ++i) {
        unsigned e = rng() % E;
        ++in->counts[dist == 0 ? 0 : dist == 1 ? e * e / E : dist == 2 ? i % E : e];
      }
      for (auto &x : in->loads)
        x = {{unsigned(rng() % 800), unsigned(rng() % 700)}};
      in->loads[0].v[0] = 900000;
      if (dist >= 4)
        for (auto &x : in->loads)
          x = {{dist == 4 ? 0u : UINT32_MAX - 10000, 19}};
      check(cudaMemset(results, 0, replicas * sizeof(Result)));
      unsigned target = dist == 3 ? 50000 : 1200;
      compute<<<replicas, threads>>>(in, results, b, target, dist == 2 ? 24000 : 0,
                                     dist == 1 ? 8000 : 0);
      check(cudaDeviceSynchronize());
      auto &out = results[0];
      for (unsigned i = 1; i < replicas; ++i)
        REQUIRE(!std::memcmp(results, results + i, sizeof(Result)));
      unsigned cursor = 0;
      for (unsigned p = 0; p < 2; ++p) {
        REQUIRE(out.limits[W - 1].v[p] == out.total.v[p]);
        for (unsigned w = 0; w < W; ++w) {
          auto a = out.ranges[p][w];
          REQUIRE(a.first <= a.end && a.end <= out.n);
          REQUIRE(!w || a.first == out.ranges[p][w - 1].end);
          REQUIRE(!w || out.limits[w].v[p] >= out.limits[w - 1].v[p]);
        }
        // Independent integer water level for arbitrary base loads.
        auto load = [&](unsigned w) -> uint64_t {
          unsigned n = (p ? 6 : 2) * ((b + 15) / 16);
          return uint64_t(in->loads[w].v[p]) + (n / W + unsigned(w < n % W)) * (p ? 723 : 974);
        };
        uint64_t lo = 0, hi = uint64_t(UINT32_MAX) * 2;
        while (lo < hi) {
          uint64_t level = (lo + hi) / 2, supplied = 0;
          for (unsigned w = 0; w < W; ++w)
            supplied += level - std::min(level, load(w));
          if (supplied >= out.total.v[p])
            hi = level;
          else
            lo = level + 1;
        }
        uint64_t prefix = 0;
        for (unsigned w = 0; w < W; ++w) {
          prefix += lo - std::min(lo, load(w));
          REQUIRE(out.limits[w].v[p] == std::min<uint64_t>(out.total.v[p], prefix));
        }
        REQUIRE(out.goals.v[p] <= target && out.goals.v[p] > 0);
        unsigned shared = 0;
        while (cursor < out.n && out.rows[cursor].projection == p && out.rows[cursor].expert == E) {
          auto l = out.rows[cursor++];
          REQUIRE(l.begin == shared && l.end == shared + 1 && l.owner < W);
          REQUIRE(l.cost == (p ? 723 : 974));
          ++shared;
        }
        REQUIRE(shared == (p ? 6 : 2) * ((b + 15) / 16));
        REQUIRE(cursor == out.ranges[p][0].first);
        unsigned price = 0;
        for (unsigned e = 0; e < E; ++e) {
          unsigned blocks = (in->counts[e] + 7) / 8;
          unsigned units = (p ? 6 : 4) * blocks, unit = 0, page = 0, part = 0, parts = 0;
          while (unit < units) {
            REQUIRE(cursor < out.n);
            auto l = out.rows[cursor];
            REQUIRE(l.id == cursor && l.expert == e && l.projection == p && l.blocks == blocks);
            REQUIRE(l.begin == unit && l.end > unit && l.end <= units);
            REQUIRE(l.page == page && l.stop > page && l.stop <= (p ? 5 : 8));
            REQUIRE(l.part.index == part && l.part.target <= 4 &&
                    (!parts || l.part.target == parts));
            parts = l.part.target;
            if (l.owner < W) {
              auto a = out.ranges[p][l.owner];
              REQUIRE(cursor >= a.first && cursor < a.end);
              REQUIRE(price < out.limits[l.owner].v[p]);
              REQUIRE(!l.owner || price >= out.limits[l.owner - 1].v[p]);
            } else
              REQUIRE(cursor >= out.ranges[p][W - 1].end);
            REQUIRE(l.cost > 0);
            price += l.cost;
            ++cursor;
            ++part;
            page = l.stop;
            if (part == parts) {
              REQUIRE(page == (p ? 5 : 8));
              unit = l.end;
              part = page = 0;
            } else
              REQUIRE(l.end == unit + 1);
          }
        }
        REQUIRE(price == out.total.v[p]);
      }
      REQUIRE(cursor == out.n);
    }
  }
  check(cudaFree(results));
  check(cudaFree(in));
}
