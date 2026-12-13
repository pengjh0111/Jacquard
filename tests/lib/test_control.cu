#include "cluster.cuh"
#include "jq/l0/control.cuh"
using namespace jq::l0;
__global__ void first(unsigned *x) {
  launch_dependents();
  if (elect(0xffffffff))
    atomicAdd(x, 1u);
}
__global__ void second(unsigned *x) {
  wait_dependency();
  if (!threadIdx.x)
    x[1] = *x;
}
int main() {
  selectDevice();
  Managed<unsigned> x(2);
  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(1);
  cfg.blockDim = dim3(32);
  cfg.attrs = &attr;
  cfg.numAttrs = 1;
  first<<<4, 64>>>(x.ptr);
  check(cudaLaunchKernelEx(&cfg, second, x.ptr));
  check(cudaDeviceSynchronize());
  return x.ptr[1] != 8;
}
