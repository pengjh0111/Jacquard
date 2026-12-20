#include "engine.h"
#include <c10/cuda/CUDAGuard.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <torch/csrc/utils/pybind.h>

namespace py = pybind11;
using namespace jq::runtime;

PYBIND11_MODULE(_C, module) {
  module.doc() = "Jacquard CUDA runtime";
  module.def(
      "query_clusters",
      [](int device, int cluster, int bytes, int threads) {
        c10::cuda::CUDAGuard guard(device);
        int sms;
        checkRuntime(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device),
                     "cudaDevAttrMultiProcessorCount");
        TORCH_CHECK(cluster > 0 && (cluster & (cluster - 1)) == 0 && cluster <= sms,
                    "jacquard query_clusters invalid cluster size ", cluster, " for ", sms, " SMs");
        TORCH_CHECK(threads > 0 && bytes >= 0, "jacquard query_clusters invalid threads ", threads,
                    " or shared bytes ", bytes);
        return clusterCapacity(cluster, bytes, threads, sms);
      },
      py::arg("device"), py::arg("cluster_size"), py::arg("smem_bytes"), py::arg("threads"));
  module.def("device_attributes", [](int device) {
    c10::cuda::CUDAGuard guard(device);
    cudaDeviceProp props{};
    checkRuntime(cudaGetDeviceProperties(&props, device), "cudaGetDeviceProperties");
    int driver;
    checkRuntime(cudaDriverGetVersion(&driver), "cudaDriverGetVersion");
    py::dict values;
    values["sm_clock_khz"] = props.clockRate;
    values["mem_clock_khz"] = props.memoryClockRate;
    values["cooperative_launch"] = bool(props.cooperativeLaunch);
    values["driver_version"] = std::to_string(driver);
    return values;
  });
  module.def("create_engine",
             [](const py::bytes &cubin, std::vector<LaunchSpec> specs, int sms, int64_t planBytes,
                int64_t bytes, std::vector<std::array<int64_t, 5>> maps, int weights, int hidden,
                int k, at::ScalarType dtype, bool external, bool debug, int layers, int device,
                std::array<int, 2> capability, const at::Tensor &schedule, int64_t epochOffset) {
               auto engine = std::make_shared<Engine>(
                   std::string(cubin), std::move(specs), sms, planBytes, bytes, std::move(maps),
                   weights, hidden, k, dtype, external, debug, layers, device, capability);
               TORCH_CHECK(schedule.is_cuda() && schedule.get_device() == device &&
                               schedule.is_contiguous() && schedule.scalar_type() == at::kByte,
                           "invalid schedule tensor");
               if (debug) {
                 TORCH_CHECK(epochOffset >= 0 && epochOffset % 4 == 0 && epochOffset <= bytes - 4,
                             "invalid generation offset ", epochOffset);
                 // Exercise rollover on the first debug graph replay.
                 engine->workspace.narrow(0, epochOffset, 4).view(at::kInt).fill_(-3);
               }
               engine->schedule = schedule;
               return addEngine(std::move(engine));
             });
  module.def("set_layer_weight",
             [](int64_t handle, int layer, int index, const at::Tensor &tensor, int bk, int bm) {
               engineFor(handle)->setWeight(layer, index, tensor, bk, bm);
             });
  module.def(
      "read_debug",
      [](int64_t handle, bool snapshotOnly) -> py::object {
        auto engine = engineFor(handle);
        auto *record = engine->debugHost;
        if (!record || (!snapshotOnly && !record->magic))
          return py::none();
        py::dict result;
        auto failure = static_cast<jq::FailureKind>(record->kind);
        const char *kind = "unknown";
        switch (failure) {
        case jq::FailureKind::barrier:
          kind = "mbarrier";
          break;
        case jq::FailureKind::event:
          kind = "event";
          break;
        case jq::FailureKind::routeId:
          kind = "route_id";
          break;
        case jq::FailureKind::validTokens:
          kind = "valid_tokens";
          break;
        }
        result["kind"] = kind;
        result["sm"] = record->sm;
        result["warp"] = record->warp;
        result["task_kind"] = record->task_kind;
        result["task_seq"] = record->task_seq;
        result["index"] = record->index;
        result["target"] = record->target;
        if (failure == jq::FailureKind::routeId || failure == jq::FailureKind::validTokens)
          result["observed"] = static_cast<int32_t>(record->observed);
        else
          result["observed"] = record->observed;
        result["time_ns"] = record->time_ns;
        py::list workers;
        for (int i = 0; i < engine->launches.front().grid; ++i) {
          auto &s = record[1 + i];
          if (!s.magic)
            continue;
          py::dict snapshot;
          snapshot["sm"] = i;
          snapshot["cursor"] = py::make_tuple(s.next, s.end);
          snapshot["free_units"] = s.freeUnits;
          py::list ranges, incoming, frames;
          for (auto &r : s.ranges)
            ranges.append(py::make_tuple(r[0], r[1], r[2], r[3]));
          for (unsigned j = 0; j < s.incoming && j <= jq::DebugRecord::capacity; ++j)
            incoming.append(s.keys[j]);
          for (unsigned j = 0; j < s.tail - s.head && j < jq::DebugRecord::capacity; ++j) {
            auto &f = s.frames[j];
            frames.append(py::make_tuple(f[0], f[1], f[2], f[3], f[4]));
          }
          snapshot["ranges"] = ranges;
          snapshot["incoming"] = incoming;
          snapshot["frames"] = frames;
          snapshot["issued"] = s.issued;
          snapshot["completed"] = s.completed;
          workers.append(snapshot);
        }
        result["workers"] = workers;
        return result;
      },
      py::arg("handle"), py::arg("snapshot_only") = false);
  module.def("observe", [](int64_t handle, int64_t layer, const at::Tensor &x,
                           const at::Tensor &valid, const at::Tensor &times,
                           std::optional<at::Tensor> ids, std::optional<at::Tensor> weights) {
    return engineFor(handle)->forward(layer, x, valid, ids.value_or(at::Tensor{}),
                                      weights.value_or(at::Tensor{}), nullptr, times);
  });
  module.def("dump_plan",
             [](int64_t handle, int64_t layer, const at::Tensor &x, const at::Tensor &valid,
                const at::Tensor &ids, const at::Tensor &weights) {
               auto engine = engineFor(handle);
               at::Tensor plan;
               auto [output, chosen, scores] =
                   engine->forward(layer, x, valid, engine->external ? ids : at::Tensor{},
                                   engine->external ? weights : at::Tensor{}, &plan);
               return std::make_tuple(plan, output, chosen);
             });
  module.def("read_trace", [](int64_t handle, int64_t offset, int64_t size) {
    return engineFor(handle)->readTrace(offset, size);
  });
  module.def("destroy_engine", &removeEngine);
}
