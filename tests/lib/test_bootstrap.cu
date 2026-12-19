#include "harness.cuh"
#include "jq/l2/ctrl/bootstrap.cuh"
#include <algorithm>
#include <array>
#include <cstring>
#include <random>
#include <vector>

namespace {
using namespace jq::l2::ctrl;
constexpr unsigned experts = 128, workers = 17, batch = 1024, replicas = 3;
constexpr unsigned maxLeases = experts * 2 * 64 * 16;
struct Inputs {
  unsigned counts[experts], load[workers];
  Variant variants[batch + 1];
};
struct Row {
  Lease lease;
  Part first, last;
};
struct Output {
  LinePrefix lines[2 * experts];
  Cost limits[workers];
  unsigned assigned;
  unsigned boundaries[workers + 1];
  Row rows[maxLeases];
};
__global__ void launch(Inputs *inputs, Output *result, unsigned target, unsigned sigma,
                       unsigned phi) {
  __shared__ LinePrefix lines[2 * experts];
  __shared__ Cost limits[workers], scratch[12];
  Bootstrap boot{
      {inputs->variants, inputs->load, {{4, 6}, {8, 5}}, experts, workers, target, sigma, phi},
      inputs->counts,
      lines,
      limits,
      scratch};
  boot.build();
  auto &out = result[blockIdx.x];
  if (!threadIdx.x)
    out.assigned = boot.assigned();
  if (threadIdx.x < workers)
    out.limits[threadIdx.x] = limits[threadIdx.x];
  if (threadIdx.x <= workers)
    out.boundaries[threadIdx.x] = boot.boundary(threadIdx.x);
  if (threadIdx.x < 2 * experts)
    out.lines[threadIdx.x] = lines[threadIdx.x];
  unsigned count = lines[2 * experts - 1].leases;
  if (count > maxLeases)
    __trap();
  for (unsigned i = threadIdx.x; i < count; i += blockDim.x) {
    auto l = boot.describe(i);
    auto c = boot.cuts(l.projection, l.variant);
    out.rows[i] = {l, c.parts(l.begin / l.pages, l.local), c.parts((l.end - 1) / l.pages, l.local)};
  }
}
#define REQUIRE(x)                                                                                 \
  do {                                                                                             \
    if (!(x)) {                                                                                    \
      std::fprintf(stderr, "test_bootstrap line %d: %s\n", __LINE__, #x);                          \
      return false;                                                                                \
    }                                                                                              \
  } while (0)

bool properties(const Inputs &in, const Output &out, unsigned n) {
  REQUIRE(out.boundaries[0] == 0 && out.boundaries[workers] == out.assigned);
  REQUIRE(out.assigned <= n);
  Cost total = 0, large = 0;
  unsigned id = 0;
  for (unsigned p = 0; p < 2; ++p) {
    unsigned offset = 0;
    for (unsigned e = 0; e < experts; ++e) {
      unsigned consumed = 0;
      for (unsigned b = 0; consumed < in.counts[e]; ++b) {
        unsigned cursor = 0, nextPart = 0, expected = 0;
        unsigned rows = 0, pages = 0, count = 0;
        do {
          REQUIRE(id < n);
          const auto &r = out.rows[id];
          auto l = r.lease;
          REQUIRE(l.id == id && l.projection == p && l.expert == e && l.block == b);
          REQUIRE(l.offset == offset + consumed && l.count && l.count <= l.variant.width);
          REQUIRE(l.begin == cursor && l.end > cursor && l.end <= l.rows * l.pages);
          REQUIRE(l.rows * l.variant.states == (p ? 6 : 4) && l.pages == (p ? 5 : 8));
          REQUIRE(l.cost > 0 && l.owner <= workers);
          if (id < out.assigned) {
            REQUIRE(l.owner < workers && out.boundaries[l.owner] <= id &&
                    out.boundaries[l.owner + 1] > id);
            REQUIRE(total < out.limits[l.owner]);
            if (l.owner)
              REQUIRE(total >= out.limits[l.owner - 1]);
            large = std::max(large, l.cost);
            total += l.cost;
          } else
            REQUIRE(l.owner == workers);
          REQUIRE(r.first.index == nextPart && r.first.target > nextPart);
          if (nextPart)
            REQUIRE(r.first.target == expected);
          if (l.begin / l.pages != (l.end - 1) / l.pages)
            REQUIRE(r.first.target == nextPart + 1 && !r.last.index);
          nextPart = r.last.index + 1;
          expected = r.last.target;
          if (l.end % l.pages == 0) {
            REQUIRE(nextPart == expected);
            nextPart = 0;
          }
          cursor = l.end;
          rows = l.rows;
          pages = l.pages;
          count = l.count;
          ++id;
        } while (cursor < rows * pages);
        REQUIRE(!nextPart);
        consumed += count;
      }
      REQUIRE(consumed == in.counts[e]);
      offset += consumed;
    }
  }
  REQUIRE(id == n && total == out.limits[workers - 1]);
  Cost before = 0;
  for (unsigned w = 0; w < workers; ++w) {
    REQUIRE(out.boundaries[w] <= out.boundaries[w + 1]);
    Cost assigned = 0;
    for (unsigned i = out.boundaries[w]; i < out.boundaries[w + 1]; ++i)
      assigned += out.rows[i].lease.cost;
    REQUIRE(before <= out.limits[w]);
    auto capacity = out.limits[w] - before;
    REQUIRE(assigned <= capacity + large && capacity <= assigned + large);
    before = out.limits[w];
  }
  return true;
}
} // namespace
int main() {
  selectDevice();
  Inputs in{}, *input;
  Output *device;
  check(cudaMalloc(&input, sizeof(in)));
  check(cudaMalloc(&device, replicas * sizeof(Output)));
  std::mt19937 gen(11);
  for (unsigned i = 1; i <= batch; ++i)
    in.variants[i] = {static_cast<unsigned short>(i < 16 ? 8 : 64),
                      static_cast<unsigned char>((i & 1) + 1),
                      Strategy(i % 4),
                      {3, 7},
                      {4, 9}};
  for (auto &x : in.load)
    x = gen() % 300;
  std::vector<Output> results(replicas);
  for (unsigned b : {1, 2, 3, 4, 8, 16, 24, 32, 64, 128, 200, 256, 512, 700, 1024}) {
    for (unsigned test = 0; test < 16; ++test) {
      std::fill_n(in.counts, experts, 0);
      if (test == 1)
        in.counts[0] = b;
      if (test == 2)
        for (unsigned e = 0; e < experts; ++e)
          in.counts[e] = b / (e + 1);
      if (test >= 3)
        for (auto &x : in.counts)
          x = gen() % (b + 1);
      if (test == 0)
        std::fill_n(in.load, workers, 0);
      if (test == 1)
        for (auto &x : in.load)
          x = gen() % 300;
      check(cudaMemcpy(input, &in, sizeof(in), cudaMemcpyHostToDevice));
      unsigned target = 1 + gen() % 300, sigma = test % 3 == 0 ? 0 : gen() % 65537,
               phi = test % 2 ? 0 : 8192;
      if (test == 4)
        target = 1;
      if (test == 5)
        sigma = 65536;
      if (test == 6)
        sigma = 32768;
      if (test == 7)
        target = 28;
      launch<<<replicas, 384>>>(input, device, target, sigma, phi);
      check(cudaGetLastError());
      size_t bytes = offsetof(Output, rows);
      check(cudaMemcpy(results.data(), device, bytes, cudaMemcpyDeviceToHost));
      auto n = results[0].lines[2 * experts - 1].leases;
      bytes += n * sizeof(Row);
      for (unsigned r = 0; r < replicas; ++r) {
        check(cudaMemcpy(&results[r], device + r, bytes, cudaMemcpyDeviceToHost));
        if (std::memcmp(&results[0], &results[r], bytes))
          return 1;
      }
      if (!properties(in, results[0], n)) {
        std::fprintf(stderr, "B=%u case=%u target=%u sigma=%u\n", b, test, target, sigma);
        return 1;
      }
    }
  }
  check(cudaFree(input));
  check(cudaFree(device));
}
