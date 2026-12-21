#include "common/probe.cuh"
#include "jq/l1/rows.cuh"
#include "jq/l2/route/combine_unit.cuh"

namespace {
using namespace probe;
using T = cutlass::bfloat16_t;
constexpr unsigned rows = 64;
using Sum = jq::l2::route::CombineUnit<T>;

__global__ void reduce(Sum sum, unsigned n, Tick *times) {
  auto begin = globaltimer_ns();
  sum.arrive(jq::Dense{int(blockIdx.x * rows)}, n, 0);
  __syncwarp();
  if (!threadIdx.x)
    times[blockIdx.x] = globaltimer_ns() - begin;
}

__global__ void depart(unsigned *storage, unsigned count, unsigned *generation, Tick *times) {
  auto counters = jq::l1::Counters::active(storage, count, generation);
  auto start = globaltimer_ns();
  counters.depart(count, generation, nullptr, 0);
  if (!threadIdx.x)
    times[blockIdx.x] = globaltimer_ns() - start;
}

Json trial(Device &d, Args &a) {
  unsigned active = a.num("active");
  if (!active || active > d.sms)
    throw std::runtime_error("p19 invalid active SM count");
  Buffer<Tick> times(active);
  Samples ns;
  auto collect = [&](int) {
    auto t = times.read();
    ns.push_back(*std::max_element(t.begin(), t.end()));
  };
  unsigned count = a.num("counters", 0);
  if (count) {
    Buffer<unsigned> storage(2 * (count + 1)), epoch(2);
    storage.zero();
    epoch.zero();
    opt_in(depart, d.one);
    Launch launch(active, 256, d.one, 0, true);
    d.measure([&] { check(launch.launch(depart, storage.p, count, epoch.p, times.p)); }, [] {},
              collect);
  } else {
    int n = a.num("n"), k = a.num("k"), width = a.num("width"), winner = a.num("winner");
    if (n < 1 || n > rows || k < 1 || k > 32 || (width != 64 && width != 128))
      throw std::runtime_error("p19 invalid combine shape");
    int total = active * rows;
    Buffer<int> ids(total * k);
    Buffer<T> slots(size_t(total) * k * width), out(total * width);
    Buffer<unsigned> target(total), counters(total);
    ids.zero();
    slots.zero();
    target.put(vector<unsigned>(total, winner ? 1 : 2));
    Sum sum{ids.p, slots.p, nullptr, out.p, target.p, {counters.p}, 0,
            width, k,       total,   total, 1,        width};
    opt_in(reduce, d.one);
    Launch launch(active, jq::warpSize, d.one, 0, true);
    d.measure([&] { check(launch.launch(reduce, sum, n, times.p)); }, [&] { counters.zero(); },
              collect);
  }
  return Json().add("ns", ns);
}
} // namespace

int main(int argc, char **argv) {
  return probe::program(argc, argv, [](probe::Device &d, auto handle) {
    handle([&](auto &a) { return trial(d, a); });
  });
}
