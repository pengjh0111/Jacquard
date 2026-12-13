#pragma once
#include "jq/l0/atomic.cuh"
#include "jq/l0/cluster.cuh"
#include "jq/l0/mbarrier.cuh"
#include "jq/l0/remote.cuh"
#include "jq/l0/time.cuh"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cuda.h>
#include <cuda_runtime.h>
#include <iomanip>
#include <iostream>
#include <map>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace probe {
using namespace jq::l0;
using std::string;
using std::vector;
using Tick = uint64_t;
constexpr int KiB = 1024, MiB = 1024 * KiB;
struct Json {
  string fields;
  template <class T> Json &add(const string &key, const T &v) {
    std::ostringstream s;
    s << std::setprecision(8) << std::quoted(key) << ":";
    write(s, v);
    fields += (fields.empty() ? "" : ",") + s.str();
    return *this;
  }
  static void write(std::ostream &s, const string &v) { s << std::quoted(v); }
  static void write(std::ostream &s, const char *v) { s << std::quoted(v); }
  static void write(std::ostream &s, const Json &v) { s << "{" << v.fields << "}"; }
  template <class T> static void write(std::ostream &s, const vector<T> &v) {
    s << "[";
    bool next = false;
    for (auto &x : v) {
      if (next)
        s << ",";
      write(s, x);
      next = true;
    }
    s << "]";
  }
  template <class T>
  static void write(std::ostream &s, T v)
    requires std::is_arithmetic_v<T>
  {
    if (std::isfinite(double(v)))
      s << +v;
    else
      s << "null";
  }
  void print() const {
    write(std::cout, *this);
    std::cout << std::endl;
  }
};
struct Args {
  std::map<string, string> fields;
  explicit Args(const string &line) {
    std::istringstream in(line);
    for (string token; in >> token;) {
      auto pos = token.find('=');
      if (!pos || pos == string::npos ||
          !fields.emplace(token.substr(0, pos), token.substr(pos + 1)).second)
        throw std::runtime_error("invalid argument " + token);
    }
  }
  string get(const string &key, string def = "") {
    auto entry = fields.extract(key);
    return entry.empty() ? def : entry.mapped();
  }
  int num(const string &key, int def = 0) {
    auto value = get(key, std::to_string(def));
    size_t end;
    int n = std::stoi(value, &end);
    if (end != value.size())
      throw std::runtime_error("invalid " + key + "=" + value);
    return n;
  }
  void finish() const {
    if (!fields.empty())
      throw std::runtime_error("unknown key " + fields.begin()->first);
  }
};
struct Failure {
  Json record;
};
Json error(cudaError_t e) {
  return Json()
      .add("code", int(e))
      .add("error", string(cudaGetErrorName(e)) + " / " + cudaGetErrorString(e));
}
void check(cudaError_t e) {
  if (e != cudaSuccess) {
    cudaGetLastError();
    throw Failure{error(e).add("status", "error")};
  }
}
template <class T> struct Buffer {
  T *p = nullptr;
  size_t n;
  explicit Buffer(size_t n) : n(n) { check(cudaMalloc(&p, n * sizeof(T))); }
  Buffer(const Buffer &) = delete;
  ~Buffer() { cudaFree(p); }
  void zero() { check(cudaMemset(p, 0, n * sizeof(T))); }
  void put(const vector<T> &v) {
    if (v.size() > n)
      throw std::length_error("upload");
    check(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
  }
  vector<T> read(size_t count = 0) const {
    if (count > n)
      throw std::length_error("download");
    vector<T> v(count ? count : n);
    check(cudaMemcpy(v.data(), p, v.size() * sizeof(T), cudaMemcpyDeviceToHost));
    return v;
  }
};
struct Launch {
  cudaLaunchConfig_t cfg{};
  cudaLaunchAttribute attrs[4]{};
  Launch(int grid, int block, int bytes = 0, int cluster = 0, bool cooperative = false,
         int policy = 0, bool pdl = false, cudaStream_t stream = nullptr) {
    cfg.gridDim = dim3(grid);
    cfg.blockDim = dim3(block);
    cfg.dynamicSmemBytes = bytes;
    cfg.stream = stream;
    cfg.attrs = attrs;
    if (cluster) {
      auto &a = attrs[cfg.numAttrs++];
      a.id = cudaLaunchAttributeClusterDimension;
      a.val.clusterDim = {unsigned(cluster), 1, 1};
      auto &b = attrs[cfg.numAttrs++];
      b.id = cudaLaunchAttributeClusterSchedulingPolicyPreference;
      b.val.clusterSchedulingPolicyPreference = cudaClusterSchedulingPolicy(policy);
    }
    if (cooperative) {
      auto &a = attrs[cfg.numAttrs++];
      a.id = cudaLaunchAttributeCooperative;
      a.val.cooperative = 1;
    }
    if (pdl) {
      auto &a = attrs[cfg.numAttrs++];
      a.id = cudaLaunchAttributeProgrammaticStreamSerialization;
      a.val.programmaticStreamSerializationAllowed = 1;
    }
  }
  Launch(const Launch &) = delete;
  template <class F, class... A> cudaError_t launch(F f, A... args) {
    return cudaLaunchKernelEx(&cfg, f, args...);
  }
};
template <class F> void opt_in(F f, int bytes, bool nonportable = false) {
  if (nonportable)
    check(cudaFuncSetAttribute(f, cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
  check(cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
}
struct Timeout {
  unsigned sm, object, target, observed;
};
struct Watch {
  Timeout *info;
  Tick limit;
  __device__ bool expired(Tick begin, unsigned obj, unsigned target, unsigned observed) const {
    if (globaltimer_ns() - begin < limit)
      return false;
    if (!atomicCAS(&info->object, 0u, obj)) {
      info->sm = sm_id();
      info->target = target;
      info->observed = observed;
    }
    return true;
  }
  __device__ bool wait(uint64_t *b, unsigned phase) const {
    auto t = globaltimer_ns();
    while (!cluster_try_wait(b, phase))
      if (expired(t, 1, phase ^ 1, phase))
        return false;
    return true;
  }
  __device__ bool flag(const unsigned *f, unsigned target, unsigned sleep = 0) const {
    auto t = globaltimer_ns();
    unsigned v;
    while ((v = ld_acquire_gpu(f)) < target) {
      if (expired(t, 2, target, v))
        return false;
      if (sleep)
        __nanosleep(sleep);
    }
    return true;
  }
};
__device__ __forceinline__ void delay_ns(Tick ns) {
  auto t = globaltimer_ns();
  while (globaltimer_ns() - t < ns) {
  }
}
using Samples = vector<double>;
double quantile(Samples v, double q = .5) {
  if (v.empty())
    throw std::runtime_error("no samples");
  std::sort(v.begin(), v.end());
  double p = q * (v.size() - 1);
  size_t i = p;
  return v[i] + (v[std::ceil(p)] - v[i]) * (p - i);
}
Json stats(const Samples &v) {
  return Json()
      .add("min", quantile(v, 0))
      .add("p10", quantile(v, .1))
      .add("median", quantile(v))
      .add("p90", quantile(v, .9));
}

struct Calibration {
  unsigned sm, limit;
  Tick ns, cycles, resolution;
};
__global__ void calibrate(Calibration *out) {
  if (threadIdx.x == 0) {
    auto start = globaltimer_ns(), prev = start, step = ~Tick(0);
    auto c = clock64();
    do {
      auto t = globaltimer_ns();
      if (t != prev && t - prev < step)
        step = t - prev;
      prev = t;
    } while (prev - start < 250000);
    Tick delta = clock64() - c;
    out[blockIdx.x] = {sm_id(), sm_id_limit(), prev - start, delta, step};
  }
}
__global__ void flush(uint4 *p, size_t n) {
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
    p[i] = make_uint4(i, i + 1, i + 2, i + 3);
}
struct Device {
  cudaDeviceProp prop{};
  int id, sms, limit, one;
  vector<unsigned> ids;
  Samples frequency;
  Buffer<Timeout> timeout{1};
  Buffer<uint4> cache;
  Watch watch;
  int warm, reps;
  cudaEvent_t begin, end;
  static cudaDeviceProp properties(int id) {
    cudaDeviceProp p;
    check(cudaGetDeviceProperties(&p, id));
    return p;
  }
  Device(int device, Args &options)
      : prop(properties(device)), id(device), sms(prop.multiProcessorCount),
        one(prop.sharedMemPerMultiprocessor / 2 + 128), cache((2 * prop.l2CacheSize + 15) / 16) {
    watch = {timeout.p, Tick(options.num("timeout_us", 1000000)) * 1000};
    warm = options.num("warmup", 5);
    reps = options.num("reps");
    options.finish();
    check(cudaEventCreate(&begin));
    check(cudaEventCreate(&end));
    Buffer<Calibration> cal(sms);
    opt_in(calibrate, one);
    for (int i = 0; i < 5; ++i)
      check(Launch(sms, 32, one, 0, true).launch(calibrate, cal.p));
    auto raw = cal.read();
    limit = raw.front().limit;
    frequency.resize(limit);
    Tick resolution = ~Tick(0);
    for (auto s : raw) {
      ids.push_back(s.sm);
      frequency.at(s.sm) = double(s.cycles) / s.ns;
      resolution = std::min(resolution, s.resolution);
    }
    std::sort(ids.begin(), ids.end());
    if (std::unique(ids.begin(), ids.end()) != ids.end())
      throw std::runtime_error("calibration missed an SM");
    std::ostringstream uuid;
    uuid << "GPU-" << std::hex << std::setfill('0');
    for (int i = 0; i < 16; i++) {
      if (i == 4 || i == 6 || i == 8 || i == 10)
        uuid << "-";
      uuid << std::setw(2) << int((unsigned char)prop.uuid.bytes[i]);
    }
    Json()
        .add("record", "device")
        .add("name", prop.name)
        .add("uuid", uuid.str())
        .add("sms", sms)
        .add("nsmid", limit)
        .add("sm_ids", ids)
        .add("smem_sm", prop.sharedMemPerMultiprocessor)
        .add("smem_optin", prop.sharedMemPerBlockOptin)
        .add("l2", prop.l2CacheSize)
        .add("sm_kHz", prop.clockRate)
        .add("mem_kHz", prop.memoryClockRate)
        .add("cycles_per_ns", frequency)
        .add("timer_step_ns", resolution)
        .print();
  }
  ~Device() {
    cudaEventDestroy(begin);
    cudaEventDestroy(end);
  }
  void l2_flush() {
    flush<<<sms * 4, 256>>>(cache.p, cache.n);
    check(cudaGetLastError());
  }
  void validate() {
    auto t = timeout.read()[0];
    if (t.object)
      throw Failure{Json()
                        .add("status", "timeout")
                        .add("sm", t.sm)
                        .add("object", t.object == 1   ? "mbarrier"
                                       : t.object == 2 ? "flag"
                                                       : "stream")
                        .add("target", t.target)
                        .add("observed", t.observed)};
  }
  template <class F, class Prep, class Read>
  Samples measure(F run, Prep prepare, Read collect, bool latency = false, bool cold = false,
                  cudaStream_t stream = nullptr) {
    Samples samples;
    int count = reps ? reps : (latency ? 100 : 50);
    for (int i = -warm; i < count; i++) {
      prepare();
      if (cold)
        l2_flush();
      check(cudaEventRecord(begin, stream));
      run();
      check(cudaEventRecord(end, stream));
      check(cudaEventSynchronize(end));
      validate();
      if (i >= 0) {
        float ms;
        check(cudaEventElapsedTime(&ms, begin, end));
        samples.push_back(ms * 1000.);
        collect(i);
      }
    }
    return samples;
  }
};
template <class F> int program(int argc, char **argv, F setup) {
  try {
    string options, line;
    for (int i = 1; i < argc; ++i) {
      string a = argv[i];
      auto k = a.substr(0, a.find('='));
      (k == "device" || k == "timeout_us" || k == "warmup" || k == "reps" || k == "batch" ? options
                                                                                          : line) +=
          a + " ";
    }
    Args opts(options);
    int id = opts.num("device"), batch = opts.num("batch");
    check(cudaSetDevice(id));
    Device d(id, opts);
    auto handle = [&](auto process) {
      do {
        if (batch && !std::getline(std::cin, line))
          break;
        Args args(line);
        try {
          d.timeout.zero();
          auto result = process(args);
          args.finish();
          d.validate();
          result.add("status", "ok").print();
        } catch (Failure &e) {
          e.record.print();
        }
      } while (batch);
    };
    setup(d, handle);
    return 0;
  } catch (Failure &e) {
    e.record.print();
    return 1;
  } catch (std::exception &e) {
    std::cerr << e.what() << std::endl;
    return 2;
  }
}
} // namespace probe
