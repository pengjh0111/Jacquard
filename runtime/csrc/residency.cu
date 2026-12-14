#include <cuda_runtime.h>

namespace jq::runtime {
void checkRuntime(cudaError_t result, const char *api);

namespace {
__global__ void residencyProbe() {}
} // namespace

int clusterCapacity(int size, int bytes, int threads, int sms) {
  checkRuntime(
      cudaFuncSetAttribute(residencyProbe, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes),
      "set probe dynamic shared memory");
  checkRuntime(
      cudaFuncSetAttribute(residencyProbe, cudaFuncAttributeNonPortableClusterSizeAllowed, 1),
      "allow nonportable probe clusters");
  cudaLaunchAttribute attribute{};
  attribute.id = cudaLaunchAttributeClusterDimension;
  attribute.val.clusterDim = {unsigned(size), 1, 1};
  cudaLaunchConfig_t config{};
  // Use a multiple of the cluster size large enough to expose device capacity.
  config.gridDim = dim3(sms * size);
  config.blockDim = dim3(threads);
  config.dynamicSmemBytes = bytes;
  config.attrs = &attribute;
  config.numAttrs = 1;
  int clusters;
  checkRuntime(cudaOccupancyMaxActiveClusters(&clusters, residencyProbe, &config),
               "cudaOccupancyMaxActiveClusters");
  return clusters;
}
} // namespace jq::runtime
