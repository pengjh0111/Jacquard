#pragma once
#include "probe.cuh"
namespace probe {
struct Roles {
  vector<int> host;
  Buffer<int> device;
  explicit Roles(const Device &d) : host(d.limit, -1), device(d.limit) {}
  int *upload() {
    device.put(host);
    return device.p;
  }
  void assign(int sm, int role) { host.at(sm) = role; }
};
} // namespace probe
