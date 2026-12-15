#include "harness.cuh"
#include "jq/l2/ctrl/plan_lines.cuh"
#define ctrl old_ctrl
#include "plan_lines.cuh"
#undef ctrl
#include <algorithm>
#include <cstring>
#include <random>
#include <vector>

using namespace jq;
using namespace jq::l1;
constexpr int workers = 7, groups = 2, capacity = 1024, k = 4, maxN = 64, tb = 8;
struct alignas(16) Trace {
  Command commands[capacity];
  Fill w[capacity], a[capacity];
  unsigned count, weights, acts;
};
struct Writer {
  Trace *out;
  __device__ void operator()(int wg, Command cmd) {
    auto &t = out[wg];
    unsigned index = t.count++;
    // The old stream encodes log2(N) and the new one encodes N/8.
    if (cmd.variant)
      cmd.variant = (1 << cmd.variant) / 8;
    t.commands[index] = cmd;
    if (cmd.opcode == 1 || cmd.opcode == 3) {
      t.w[t.weights++] = {uint16_t(index), uint8_t(wg), uint8_t(bool(cmd.flags & Reuse))};
      t.a[t.acts++] = {uint16_t(index), uint8_t(wg), 0};
    }
  }
  __device__ void batch(int wg, Command cmd, bool valid) {
    auto &t = out[wg];
    auto index = Publication<Command>{t.commands, &t.count}.append(cmd, valid, fullWarpMask);
    bool fill = valid && (cmd.opcode == 1 || cmd.opcode == 3);
    Publication<Fill>{t.w, &t.weights}.append(
        {uint16_t(index), uint8_t(wg), uint8_t(bool(cmd.flags & Reuse))}, fill, fullWarpMask);
    Publication<Fill>{t.a, &t.acts}.append({uint16_t(index), uint8_t(wg), 0}, fill, fullWarpMask);
  }
};

template <class Planner, class Line, int variants>
__global__ void plan(int *ids, int b, int e, Trace *rows) {
  __shared__ __align__(16) unsigned counts[4 * 128 + 6], offsets[129], pairs[1024 * k],
      targets[1024 / tb];
  Planner p{counts, offsets, pairs, targets};
  p.build(ids, e, k, b, b, maxN, tb, false);
  Writer publish{rows + blockIdx.x * groups};
  p.emit(Line{0, 10, 11, maxN, variants, groups, 1, 1, 2, 3, 12},
         Line{1, 16, 5, maxN, variants, groups, 1, 1, 2, 3, 12}, blockIdx.x, gridDim.x, publish);
}
int main() {
  selectDevice();
  int *ids;
  Trace *a, *b;
  constexpr int size = workers * groups * sizeof(Trace);
  check(cudaMallocManaged(&ids, 1024 * k * sizeof(int)));
  check(cudaMallocManaged(&a, size));
  check(cudaMallocManaged(&b, size));
  for (int e : {40, 128})
    for (int n : {1, 7, 64, 256, 1024})
      for (int dist = 0; dist < 4; ++dist) {
        std::mt19937 rng(13);
        std::vector<double> prob(e);
        for (int i = 0; i < e; ++i)
          prob[i] = dist == 1 ? pow(i + 1, -1.2) : 1;
        std::discrete_distribution<int> pick(prob.begin(), prob.end());
        for (int t = 0; t < n; ++t)
          for (int j = 0; j < k; ++j) {
            int *row = ids + t * k, id;
            do {
              id = dist == 3 ? j : dist == 2 && !j ? 0 : pick(rng);
            } while (std::find(row, row + j, id) != row + j);
            row[j] = dist == 0 && j == k - 1 && !(t % 5) ? -1 : id;
          }
        check(cudaMemset(a, 0, size));
        check(cudaMemset(b, 0, size));
        constexpr int widths = (1 << 3) | (1 << 5) | (1 << 6);
        plan<l2::old_ctrl::PlanLines, l2::old_ctrl::Line, widths>
            <<<workers, jq::warpSize>>>(ids, n, e, a);
        plan<l2::ctrl::PlanLines, l2::ctrl::Line, 1 | (1 << 3) | (1 << 7)>
            <<<workers, threadsPerGroup>>>(ids, n, e, b);
        check(cudaDeviceSynchronize());
        int mismatch = 0, commands = 0, fills = 0;
        for (int w = 0; w < workers * groups; ++w) {
          mismatch += std::memcmp(a + w, b + w, sizeof(Trace)) != 0;
          commands += a[w].count;
          fills += a[w].acts + a[w].weights;
        }
        std::printf("%d %d %d %d %d %d\n", n, e, dist, commands, fills, mismatch);
      }
  check(cudaFree(a));
  check(cudaFree(b));
  check(cudaFree(ids));
}
