// Shorten the chain at fixed TMA addresses. This never implements a layer.
#include "common/probe.cuh"
#include "jq/l2/ctrl/expert.cuh"

namespace {
using namespace probe;
using namespace jq::l2;
using T = cutlass::bfloat16_t;
constexpr unsigned frames = 2, depth = 3, stride = 24576;
struct Job {
  unsigned projection, weightRow, row, first, pages, length, offset;
  unsigned part, parts, counter, scratch;
};
struct Data {
  CUtensorMap *weights, *dense;
  Job *jobs;
  unsigned *bounds, *counts;
  float *parts, *check, *scores;
  T *out[2];
  unsigned ld[2];
};

using Shape = mma::Tile<T, 128, 1, 64, true>;
struct SupplyOnly : Shape {
  __device__ static void step(Math &, const uint8_t *, const uint8_t *, unsigned) {}
};
static_assert(Shape::pageBytes == stride);

template <int Stage> __global__ void run(Data data) {
  extern __shared__ __align__(1024) uint8_t sm[];
  auto &pool = *reinterpret_cast<jq::l1::PagePool<depth * frames> *>(sm + depth * frames * stride);
  auto winner = reinterpret_cast<unsigned *>(&pool + 1);
  pool.init();
  __syncthreads();
  unsigned group = threadIdx.x / jq::threadsPerGroup;
  if (group >= frames || blockIdx.x + 1 == gridDim.x)
    return;
  auto stream = blockIdx.x * frames + group;
  unsigned phases = 0;
  for (unsigned i = data.bounds[stream]; i < data.bounds[stream + 1]; ++i) {
    auto job = data.jobs[i];
    auto phase = job.projection;
    Shape::Supply<mma::Input::dense, jq::Dense> supply{data.weights + phase,
                                                       nullptr,
                                                       data.dense + phase * 64 + job.length - 1,
                                                       {},
                                                       job.weightRow,
                                                       job.offset,
                                                       job.length,
                                                       data.ld[1]};
    mma::Pipe<depth> pipe{
        {group * depth, 1, phases}, pool.full, pool.empty, sm, stride, job.first, job.pages};
    Shape::Math math;
    using Step = std::conditional_t<Stage == 0, SupplyOnly, Shape>;
    pipe.run<Step, 1, false>(math, supply, 0);
    if constexpr (Stage == 2) {
      bool tail = true;
      if (job.parts > 1) {
        xform::LastArrival m{
            data.parts + job.scratch, {data.counts}, job.counter, int(group + 1), winner + group};
        tail = m.merge<1, true>(job.part, job.parts, math.acc, job.length);
      }
      if (tail) {
        jq::Dense rows{int(job.offset)};
        if (phase)
          xform::TokenM<T, 128>::store(math.acc[0], data.out[1], data.ld[1], rows, job.length,
                                       job.row, data.scores);
        else
          xform::TokenM<T, 128>::finish(math.acc[0], data.out[0], data.ld[0], rows, job.length,
                                        job.row);
      }
    }
    if (!(threadIdx.x % jq::threadsPerGroup))
      data.check[i] = math.acc[0][0];
#pragma unroll
    for (unsigned j = 0; j < depth; j++)
      if (job.pages > j) {
        unsigned uses = 1 + (job.pages - j - 1) / depth;
        phases ^= (uses & 1) << j;
        mbar_wait_parity(pool.empty + group * depth + j, ((phases >> j) & 1) ^ 1);
      }
    jq::l0::named_bar_sync(group + 1, jq::threadsPerGroup);
  }
}

void encode(CUtensorMap *map, T *src, unsigned ld, unsigned height, unsigned box) {
  alignas(64) CUtensorMap host;
  cuuint64_t dims[]{ld, height}, pitch[]{ld * sizeof(T)};
  cuuint32_t tile[]{64, box}, step[]{1, 1};
  auto rc =
      cuTensorMapEncodeTiled(&host, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, src, dims, pitch, tile,
                             step, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                             CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (rc != CUDA_SUCCESS)
    throw std::runtime_error("descriptor");
  check(cudaMemcpy(map, &host, sizeof(host), cudaMemcpyHostToDevice));
}

void experiment() {
  unsigned workers, threads, smem, e, h, n, pairs, count, scratch;
  std::cin >> workers >> threads >> smem >> e >> h >> n >> pairs >> count >> scratch;
  vector<unsigned> bounds(workers * frames + 1);
  for (auto &x : bounds)
    std::cin >> x;
  vector<Job> jobs(count);
  for (auto &x : jobs)
    std::cin >> x.projection >> x.weightRow >> x.row >> x.first >> x.pages >> x.length >>
        x.offset >> x.part >> x.parts >> x.counter >> x.scratch;
  if (!std::cin || smem < stride * frames * depth + 1024)
    throw std::runtime_error("shape");
  Buffer<Job> jr(count);
  Buffer<unsigned> br(bounds.size()), counters(count);
  jr.put(jobs);
  br.put(bounds);
  Buffer<float> partial(std::max(1u, scratch)), scores(pairs), sink(count);
  Buffer<CUtensorMap> maps(2 + 128);
  Buffer<T> w(size_t(3) * e * n * h), a(size_t(pairs) * (n + h)), out(a.n);
  w.zero();
  a.zero();
  scores.zero();
  encode(maps.p, w.p, h, e * 2 * n, 64);
  encode(maps.p + 1, w.p + size_t(2) * e * n * h, n, e * h, 64);
  for (int j = 0; j < 64; ++j) {
    encode(maps.p + 2 + j, a.p, h, pairs, j + 1);
    encode(maps.p + 2 + 64 + j, a.p + size_t(h) * pairs, n, pairs, j + 1);
  }
  Data data{maps.p, maps.p + 2, jr.p,
            br.p,   counters.p, partial.p,
            sink.p, scores.p,   {out.p, out.p + size_t(pairs) * n},
            {n, h}};
  Launch launch(workers + 1, threads, smem, 0, true);
  cudaEvent_t start, end;
  check(cudaEventCreate(&start));
  check(cudaEventCreate(&end));
  for (int stage : {0, 1, 2, 2, 1, 0}) {
    auto kernel = stage == 0 ? run<0> : stage == 1 ? run<1> : run<2>;
    opt_in(kernel, smem);
    cudaFuncAttributes attr;
    check(cudaFuncGetAttributes(&attr, kernel));
    vector<double> samples;
    for (int r = -5; r < 50; r++) {
      counters.zero();
      check(cudaEventRecord(start));
      check(launch.launch(kernel, data));
      check(cudaEventRecord(end));
      check(cudaEventSynchronize(end));
      float ms;
      check(cudaEventElapsedTime(&ms, start, end));
      if (r >= 0)
        samples.push_back(ms * 1000);
    }
    if (stage == 2) {
      auto values = counters.read();
      for (auto &job : jobs)
        if (job.parts > 1 && values[job.counter] != job.parts)
          throw std::runtime_error("missing part");
    }
    Json()
        .add("stage", stage)
        .add("registers", attr.numRegs)
        .add("local", attr.localSizeBytes)
        .add("us", samples)
        .print();
  }
}
} // namespace

int main() {
  try {
    experiment();
  } catch (probe::Failure &f) {
    f.record.print();
    return 1;
  }
}
