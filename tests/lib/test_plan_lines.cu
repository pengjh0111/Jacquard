#include "harness.cuh"
#include "jq/l2/ctrl/plan_lines.cuh"
#include <algorithm>
#include <array>
#include <random>
#include <vector>
using namespace jq::l2::ctrl;
using jq::l1::Command;
namespace {
constexpr int grid = 7, k = 4, tb = 8, slots = (128 + 1024 * k / 64) * (10 + 16) + 128 + 1,
              groups = 2;
constexpr int maxN = 64, variants = 1 | (1 << 2) | (1 << 7);
constexpr int run = 1, wait = 2, stop = 3;
struct Record {
  int count[groups];
  unsigned summary[4], workers[4 * groups * grid];
  int bounds[2 * (groups * grid + 1)];
  Command entries[groups][slots];
  unsigned pairs[1024 * k], targets[1024 / tb];
};
struct Writer {
  Record *out;
  __device__ void batch(int wg, Command c, bool live) const {
    unsigned mask = __ballot_sync(jq::fullWarpMask, live);
    int lane = threadIdx.x % jq::warpSize;
    int base = __shfl_sync(jq::fullWarpMask, lane ? 0 : out->count[wg], 0);
    int at = base + __popc(mask & jq::l0::lanemask_lt());
    if (live && at < slots)
      out->entries[wg][at] = c;
    __syncwarp();
    if (!lane)
      out->count[wg] = base + __popc(mask);
    __syncwarp();
  }
  __device__ void operator()(int wg, Command c) const {
    int i = out->count[wg]++;
    if (i < slots)
      out->entries[wg][i] = c;
  }
};
__global__ void plan(const int *ids, int b, int experts, int pair, Record *records) {
  __shared__ __align__(16) uint32_t scratch[4 * 128 + 6], offsets[129], pairs[1024 * k],
      targets[1024 / tb];
  __shared__ int edges[2 * (groups * grid + 1)];
  PlanLines planner{scratch, offsets, pairs, targets};
  planner.build(ids, experts, k, b, b, maxN, tb, false);
  Record *out = records + blockIdx.x;
  for (int i = threadIdx.x; i < offsets[experts]; i += blockDim.x)
    out->pairs[i] = pairs[i];
  for (int i = threadIdx.x; i * tb < b; i += blockDim.x)
    out->targets[i] = targets[i];
  Writer emit{out};
  if (pair >= 3) {
    constexpr int n = groups * grid;
    __shared__ unsigned prefix[129], position[n + 1], load[n], prices[24], cut[3];
    __shared__ unsigned long long reduction[4];
    int t = threadIdx.x;
    if (t < n)
      load[t] = t * t * 3;
    if (t < 24)
      prices[t] = t + 1;
    if (t < 3)
      cut[t] = 0;
    Line up{0, 10, 11, maxN, variants, groups, 1, run, wait, stop, 12};
    Line down{1, 16, 5, maxN, variants, groups, 1, run, wait, stop, 12};
    up.temporal = down.temporal = pair == 4;
    up.fit = down.fit = true;
    PlanLines::sync();
    planner.emit(up, down, blockIdx.x, grid, edges, emit,
                 {load, cut, prefix, out->workers, position, out->summary, reduction}, {prices, 4},
                 {prices, 9});
    if (t < 2 * (n + 1))
      out->bounds[t] = edges[t];
    return;
  }
  if (pair < 0) {
    __shared__ int ends[129];
    planner.ends = ends;
    Line up{0, 10, 11, maxN, variants, groups, 1, run, wait, stop, 12, 1, 0, 0, 0, 2, 4, true};
    if (!threadIdx.x) {
      planner.compact(up);
      for (int e = blockIdx.x; e < experts; e += grid)
        if (offsets[e + 1] == offsets[e])
          emit(0, planner.seed(up, e));
    }
    PlanLines::sync();
    planner.partition(up, grid, edges);
    PlanLines::sync();
    int wg = threadIdx.x / jq::warpSize;
    if (wg < groups)
      planner.segment(up, 0, blockIdx.x, grid, wg, edges, emit);
    return;
  }
  if (pair == 0) {
    planner.emit({0, 10, 11, maxN, variants, groups, 1, run, wait, stop, 12, 1, 0, 0, 0},
                 {1, 16, 5, maxN, variants, groups, 1, run, wait, stop, 12, 1, 0, 0, 0}, blockIdx.x,
                 grid, edges, emit);
    return;
  }
  planner.emit({0, 10, 11, maxN, variants, groups, pair, run, wait, stop, 12},
               {1, 16, 5, maxN, variants, groups, pair, run, wait, stop, 12}, blockIdx.x, grid,
               edges, emit);
}

bool test(int *ids, Record *records, int b, int experts, int dist) {
  std::mt19937 rng(13);
  std::vector<double> prob(experts);
  for (int i = 0; i < experts; ++i)
    prob[i] = dist == 1 ? pow(i + 1, -1.2) : 1;
  std::discrete_distribution<int> sample(prob.begin(), prob.end());
  std::vector<std::vector<unsigned>> csr(experts);
  std::vector<unsigned> targets((b + tb - 1) / tb);
  for (int t = 0; t < b; ++t)
    for (int j = 0; j < k; ++j) {
      auto *first = ids + t * k;
      int id;
      do {
        id = dist == 3 ? j : dist == 2 && !j ? 0 : sample(rng);
      } while (std::find(first, first + j, id) != first + j);
      if (dist == 0 && j == k - 1 && !(t % 5))
        id = -1;
      first[j] = id;
      if (id >= 0) {
        csr[id].push_back(t * k + j);
        ++targets[t / tb];
      }
    }
  std::vector<unsigned> ordered;
  struct Block {
    int e, index, offset, len, variant, nb;
  };
  std::vector<Block> blocks;
  for (int e = 0; e < experts; ++e) {
    int size = csr[e].size();
    for (int i = 0; i < size; i += maxN) {
      int v = (std::min(size, maxN) + 7) / 8;
      while (!(variants & (1 << (v - 1))))
        ++v;
      blocks.push_back({e, i / maxN, int(ordered.size()) + i, std::min(maxN, size - i), v,
                        (size + maxN - 1) / maxN});
    }
    ordered.insert(ordered.end(), csr[e].begin(), csr[e].end());
  }
  check(cudaMemset(records, 0, sizeof(Record) * grid));
  plan<<<grid, jq::threadsPerGroup>>>(ids, b, experts, 0, records);
  check(cudaDeviceSynchronize());
  for (int line : {0, 1}) {
    int rows = line ? 16 : 10, pages = line ? 5 : 11, at = 0;
    int total = blocks.size() * rows * pages;
    for (int rank = 0; rank < grid; ++rank) {

      for (int wg = 0; wg < groups; ++wg) {
        auto &r = records[rank];
        if (r.count[wg] > slots)
          return false;
        for (int j = 0; j < r.count[wg]; ++j) {
          auto cmd = r.entries[wg][j];
          if (cmd.line != line || cmd.opcode != run)
            continue;
          if (at >= total || cmd.page != at % pages || cmd.row != at / pages % rows ||
              cmd.expert != blocks[at / pages / rows].e ||
              cmd.block != blocks[at / pages / rows].index ||
              bool(cmd.flags & jq::l1::First) != (cmd.page == 0) ||
              bool(cmd.flags & jq::l1::Last) != (cmd.page + cmd.pages == pages) ||
              (!line && (cmd.notify != jq::kNoEvent) != bool(cmd.flags & jq::l1::Last)))
            return false;
          at += cmd.pages;
        }
      }
    }
    if (at != total)
      return false;
  }
  check(cudaMemset(records, 0, sizeof(Record) * grid));
  plan<<<grid, jq::threadsPerGroup>>>(ids, b, experts, -1, records);
  check(cudaDeviceSynchronize());
  std::vector<int> pages, seeds(experts, -1), owners(experts, -1);
  for (int rank = 0; rank < grid; ++rank) {
    int pos = 0;
    for (int e = rank; e < experts; e += grid) {
      if (!csr[e].empty())
        continue;
      auto c = records[rank].entries[0][pos++];
      if (c.expert != e || c.pages != 2 || c.opcode != (csr[e].empty() ? 4 : run))
        return false;
    }
    for (int wg = 0; wg < groups; ++wg) {
      if (records[rank].count[wg] > slots)
        return false;
      for (int j = wg ? 0 : pos; j < records[rank].count[wg]; ++j) {
        auto c = records[rank].entries[wg][j];
        if (c.flags & jq::l1::Prefix) {
          if (c.expert % grid != rank || (c.expert / grid) % groups != wg || seeds[c.expert] != -1)
            return false;
          seeds[c.expert] = c.target;
          continue;
        }
        if ((c.flags & jq::l1::Head) && (c.flags & jq::l1::Last))
          owners[c.expert] = rank * groups + wg;
        for (int page = c.page; page < c.page + c.pages; ++page)
          pages.push_back(((c.expert * 10 + c.row) * b + c.block) * 11 + page);
      }
    }
  }
  if (seeds != owners)
    return false;
  size_t cursor = 0;
  for (int e = 0; e < experts; ++e)
    for (int row = 0; row < 10; ++row)
      for (int block = 0; block * maxN < csr[e].size(); ++block)
        for (int page = !row && !block ? 2 : 0; page < 11; ++page)
          if (cursor >= pages.size() || pages[cursor++] != ((e * 10 + row) * b + block) * 11 + page)
            return false;
  if (cursor != pages.size())
    return false;
  for (int mode : {3, 4}) {
    check(cudaMemset(records, 0, sizeof(Record) * grid));
    plan<<<grid, jq::threadsPerGroup>>>(ids, b, experts, mode, records);
    check(cudaDeviceSynchronize());
    constexpr int n = groups * grid;
    for (int line : {0, 1}) {
      unsigned level = records->summary[2 * line], total = records->summary[2 * line + 1];
      auto *edges = records->bounds + line * (n + 1);
      int rows = line ? 16 : 10, pages = line ? 5 : 11;
      if (edges[0] || edges[n] != int(blocks.size()) * rows * pages ||
          !std::is_sorted(edges, edges + n + 1))
        return false;
      unsigned offer = 0, less = 0, assigned = 0;
      for (int w = 0; w < n; ++w) {
        auto &r = records[w / groups];
        if (!std::equal(edges, edges + n + 1, r.bounds + line * (n + 1)))
          return false;
        unsigned base = r.workers[2 * n * line + w], end = r.workers[2 * n * line + n + w];
        if (base != (line ? r.workers[n + w] : unsigned(w * w * 3)))
          return false;
        unsigned room = level - std::min(base, level);
        offer += room;
        less += room ? room - 1 : 0;
        unsigned actual = 0;
        if (r.count[w % groups] > slots)
          return false;
        for (int j = 0; j < r.count[w % groups]; ++j) {
          auto c = r.entries[w % groups][j];
          if (c.opcode != run || c.line != line)
            continue;
          if (c.page || c.pages != pages)
            return false;
          unsigned v = 3 * (c.variant - 1);
          actual += (line ? 9 : 4) + pages * (v + (c.block ? 1 : 2)) + v + 3;
        }
        if (end != base + actual || abs(int(actual) - int(room)) > 24 * (pages + 1) + 9 + n) {
          fprintf(stderr, "mode %d line %d w %d base %u end %u actual %u room %u\n", mode, line, w,
                  base, end, actual, room);
          return false;
        }
        assigned += actual;
      }
      if (assigned != total || offer < total || (level && less >= total))
        return false;
    }
  }
  for (int pair : {1, 2}) {
    check(cudaMemset(records, 0, sizeof(Record) * grid));
    plan<<<grid, jq::threadsPerGroup>>>(ids, b, experts, pair, records);
    check(cudaDeviceSynchronize());
    int seen[2]{};
    for (int rank = 0; rank < grid; ++rank) {
      auto &r = records[rank];
      if (!std::equal(ordered.begin(), ordered.end(), r.pairs) ||
          !std::equal(targets.begin(), targets.end(), r.targets))
        return false;
      for (int wg = 0; wg < groups; ++wg) {
        if (!r.count[wg] || r.count[wg] > slots || r.entries[wg][r.count[wg] - 1].opcode != stop)
          return false;
        int prior = -1, line = 0;
        for (int i = 0; i < r.count[wg] - 1; ++i) {
          auto &cmd = r.entries[wg][i];
          if (cmd.line < line || cmd.line > 1)
            return false;
          line = cmd.line;
          int rows = line ? 16 : 10, pages = line ? 5 : 11;
          int index = seen[line];
          if (pair == 2 && wg == 1) {
            auto &peer = r.entries[0][i];
            if (cmd.opcode != peer.opcode || cmd.line != peer.line || cmd.expert != peer.expert ||
                cmd.block != peer.block || (cmd.opcode == run && cmd.row != peer.row + 1))
              return false;
            continue;
          }
          if (index / rows >= blocks.size())
            return false;
          auto &block = blocks[index / rows];
          if (line && prior != block.e) {
            if (cmd.opcode != wait || cmd.target != block.nb * 10 || cmd.wait != 12 + block.e)
              return false;
            prior = block.e;
            continue;
          }
          if (cmd.opcode != run || cmd.expert != block.e || cmd.row != index % rows ||
              cmd.pages != pages || cmd.page || cmd.block != block.index || cmd.len != block.len ||
              cmd.variant != block.variant || cmd.offset != block.offset ||
              (!line && cmd.notify != 12 + block.e))
            return false;
          seen[line] += pair;
        }
      }
      if (pair == 2 && r.count[0] != r.count[1])
        return false;
    }
    if (seen[0] != 10 * blocks.size() || seen[1] != 16 * blocks.size())
      return false;
  }
  return true;
}
} // namespace
int main() {
  selectDevice();
  Record *records;
  int *ids;
  check(cudaMallocManaged(&records, grid * sizeof(Record)));
  check(cudaMallocManaged(&ids, k * 1024 * sizeof(int)));
  for (int experts : {40, 128})
    for (int b : {1, 7, 64, 256, 1024})
      for (int dist = 0; dist < 4; ++dist)
        if (!test(ids, records, b, experts, dist)) {
          std::fprintf(stderr, "plan_lines E=%d B=%d distribution=%d\n", experts, b, dist);
          return EXIT_FAILURE;
        }
  check(cudaFree(records));
  check(cudaFree(ids));
}
