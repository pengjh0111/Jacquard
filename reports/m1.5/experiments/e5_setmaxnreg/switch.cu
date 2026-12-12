#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <vector>

constexpr int Threads = 384, Phases = 64, Group = 128;

void check(cudaError_t status) {
  if (status != cudaSuccess) {
    std::fprintf(stderr, "setmaxnreg experiment failed with %s\n", cudaGetErrorString(status));
    std::exit(1);
  }
}

template <int Allocation> __device__ __forceinline__ float work(float seed) {
  // Leave space for loop, pointer and timing state.
  float values[Allocation - 24];
#pragma unroll
  for (int i = 0; i < Allocation - 24; ++i)
    values[i] = seed + i * 0.125f;
#pragma unroll 1
  for (int round = 0; round < 5; ++round) {
#pragma unroll
    for (int i = 0; i < Allocation - 24; ++i)
      values[i] = fmaf(values[i], 0.875f, 0.25f);
  }
  float sum = 0;
#pragma unroll
  for (int i = 0; i < Allocation - 24; ++i)
    sum += values[i];
  return sum;
}

template <bool A, bool First> __device__ __forceinline__ void configure() {
  if constexpr (First && A)
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;" ::: "memory");
  else if constexpr (!First && !A)
    asm volatile("setmaxnreg.dec.sync.aligned.u32 136;" ::: "memory");
  else
    asm volatile("setmaxnreg.inc.sync.aligned.u32 232;" ::: "memory");
}

template <int Role, bool A, bool Switch> __device__ __forceinline__ void change() {
  if constexpr (Switch) {
    if constexpr (Role == -1) {
      if (threadIdx.x < Group)
        configure<A, true>();
      else
        configure<A, false>();
    } else {
      configure<A, Role == 0>();
    }
  }
}

template <int Role, bool Switch>
__device__ __forceinline__ void loop(float *output, unsigned *timings) {
  unsigned sm;
  asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
  const int index = blockIdx.x * Threads + threadIdx.x;
  const int role = Role == -1 ? int(threadIdx.x) / Group : Role;
  float sum = 0;
  change<Role, true, Switch>();
  __syncthreads();
#pragma unroll 1
  for (int phase = 0; phase < Phases; ++phase) {
    float seed = (index % 127 + phase) * 0.0625f;
    if ((phase & 1) == 0)
      sum += role == 0 ? work<40>(seed) : work<232>(seed);
    else
      sum += role == 0 ? work<232>(seed) : work<136>(seed);
    __syncthreads();
    auto start = clock64();
    if ((phase & 1) == 0)
      change<Role, false, Switch>();
    else
      change<Role, true, Switch>();
    __syncthreads();
    unsigned cycles = clock64() - start;
    if (threadIdx.x % Group == 0)
      timings[(blockIdx.x * Phases + phase) * 3 + role] = cycles;
  }
  if (threadIdx.x == 0)
    timings[gridDim.x * Phases * 3 + blockIdx.x] = sm;
  output[index] = sum;
}

template <int Version, bool Switch>
__global__ void __launch_bounds__(Threads, 1) phases(float *output, unsigned *timings) {
  if constexpr (Version == 1) {
    loop<-1, Switch>(output, timings);
  } else {
    if (threadIdx.x < Group)
      loop<0, Switch>(output, timings);
    else if (threadIdx.x < 2 * Group)
      loop<1, Switch>(output, timings);
    else
      loop<2, Switch>(output, timings);
  }
}

float reference(int index) {
  float total = 0;
  for (int phase = 0; phase < Phases; ++phase) {
    bool first = (index % Threads) < Group;
    int allocation = (phase & 1) ? (first ? 232 : 136) : (first ? 40 : 232);
    float sum = 0;
    for (int i = 0; i < allocation - 24; ++i) {
      float x = (index % 127 + phase) * 0.0625f + i * 0.125f;
      for (int round = 0; round < 5; ++round)
        x = std::fma(x, 0.875f, 0.25f);
      sum += x;
    }
    total += sum;
  }
  return total;
}

template <int Version, bool Switch> std::vector<int> run(cudaDeviceProp prop, int &errors) {
  int grid = prop.multiProcessorCount;
  int bytes = prop.sharedMemPerMultiprocessor / 2 + 16;
  check(cudaFuncSetAttribute(phases<Version, Switch>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             bytes));
  float *output;
  unsigned *timings;
  check(cudaMalloc(&output, grid * Threads * sizeof(float)));
  check(cudaMalloc(&timings, grid * (Phases * 3 + 1) * sizeof(unsigned)));
  void *args[] = {&output, &timings};
  check(cudaLaunchCooperativeKernel((void *)phases<Version, Switch>, grid, Threads, args, bytes));
  check(cudaDeviceSynchronize());
  std::vector<float> values(grid * Threads);
  std::vector<unsigned> times(grid * (Phases * 3 + 1));
  check(cudaMemcpy(values.data(), output, values.size() * sizeof(float), cudaMemcpyDeviceToHost));
  check(cudaMemcpy(times.data(), timings, times.size() * sizeof(unsigned), cudaMemcpyDeviceToHost));
  check(cudaFree(output));
  check(cudaFree(timings));
  float expected[3][127];
  for (int group = 0; group < 3; ++group)
    for (int i = 0; i < 127; ++i) {
      int index = group * Group + i;
      expected[group][index % 127] = reference(index);
    }
  for (int i = 0; i < grid * Threads; ++i)
    errors += values[i] != expected[i % Threads / Group][i % 127];
  std::vector<int> samples(grid * Phases);
  std::vector<int> blocks;
  for (int b = 0; b < grid; ++b)
    blocks.push_back(b);
  const auto *sm = times.data() + grid * Phases * 3;
  std::sort(blocks.begin(), blocks.end(), [&](int a, int b) { return sm[a] < sm[b]; });
  for (int b = 0; b < grid; ++b) {
    if (b && sm[blocks[b - 1]] == sm[blocks[b]]) {
      std::fprintf(stderr, "multiple CTAs per SM in setmaxnreg experiment\n");
      std::exit(1);
    }
    for (int phase = 0; phase < Phases; ++phase) {
      int i = (blocks[b] * Phases + phase) * 3;
      samples[b * Phases + phase] = std::max({times[i], times[i + 1], times[i + 2]});
    }
  }
  return samples;
}

template <int Version> void compare(cudaDeviceProp prop) {
  int errors = 0, controlErrors = 0;
  auto control = run<Version, false>(prop, controlErrors);
  auto experiment = run<Version, true>(prop, errors);
  for (size_t i = 0; i < control.size(); ++i)
    experiment[i] -= control[i];
  std::sort(experiment.begin(), experiment.end());
  auto middle = experiment.size() / 2;
  std::printf("{\"version\":%d,\"threads\":%d,\"samples\":%zu,\"errors\":%d,"
              "\"control_errors\":%d,\"cycles\":%.1f}\n",
              Version, prop.multiProcessorCount * Threads, experiment.size(), errors, controlErrors,
              (experiment[middle - 1] + experiment[middle]) * 0.5);
}

int main(int argc, char **argv) {
  if (argc != 2)
    return 1;
  int device = std::atoi(argv[1]);
  check(cudaSetDevice(device));
  cudaDeviceProp prop;
  check(cudaGetDeviceProperties(&prop, device));
  compare<1>(prop);
  compare<2>(prop);
}
