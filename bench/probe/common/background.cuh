#pragma once
#include "roles.cuh"
#include "streamer.cuh"
namespace probe {
// Isolate the offered load with the same number of streaming SMs.
__global__ void background(Traffic traffic, int *roles) {
  extern __shared__ __align__(1024) unsigned char data[];
  int role = roles[sm_id()];
  if (role < 0)
    traffic.stream(data);
  if (!role && !threadIdx.x && traffic.ready()) {
    delay_ns(50000);
    traffic.done();
  }
}
double reference(Device &d, Streamer &stream, int count) {
  static std::map<int, double> reference;
  if (reference.count(count))
    return reference.at(count);
  opt_in(background, d.one);
  Roles roles(d);
  for (int i = 0; i < d.sms - count; i++)
    roles.assign(d.ids[i], i);
  auto *index = roles.upload();
  auto traffic = stream.setup(d, 1, count);
  Samples rates;
  d.measure([&]() { check(Launch(d.sms, 256, d.one, 0, true).launch(background, traffic, index)); },
            [&]() { stream.reset(); }, [&](int) { rates.push_back(stream.bandwidth()); });
  return reference[count] = quantile(rates);
}
void background_result(Json &out, Device &d, Streamer &stream, int count, const Samples &rates) {
  double bw = quantile(rates);
  out.add("bg_GBs", bw).add("background_sms", count);
  if (count) {
    auto control = reference(d, stream, count);
    out.add("control_GBs", control).add("bg_loss", 1 - bw / control);
  }
}
} // namespace probe
