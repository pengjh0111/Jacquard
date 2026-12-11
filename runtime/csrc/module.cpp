#include "engine.h"
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <torch/csrc/utils/pybind.h>

namespace py = pybind11;
using namespace jq::runtime;

PYBIND11_MODULE(_C, module) {
  module.doc() = "Jacquard CUDA runtime";
  module.def("create_engine", [](const py::bytes &cubin, const std::string &kernel, int grid,
                                 int threads, int smem, std::vector<int64_t> buckets, int64_t bytes,
                                 int weights, int hidden, int k, at::ScalarType dtype,
                                 bool external, bool debug, int layers, int device,
                                 std::array<int, 2> capability) {
    return addEngine(std::make_shared<Engine>(std::string(cubin), kernel, grid, threads, smem,
                                              std::move(buckets), bytes, weights, hidden, k, dtype,
                                              external, debug, layers, device, capability));
  });
  module.def("set_layer_weight",
             [](int64_t handle, int layer, int index, const at::Tensor &tensor, int bk, int bm) {
               engineFor(handle)->setWeight(layer, index, tensor, bk, bm);
             });
  module.def("read_debug", [](int64_t handle) -> py::object {
    auto engine = engineFor(handle);
    auto *record = engine->debugHost;
    if (!record || !record->magic)
      return py::none();
    py::dict result;
    result["kind"] = record->kind;
    result["sm"] = record->sm;
    result["warp"] = record->warp;
    result["task_kind"] = record->task_kind;
    result["task_seq"] = record->task_seq;
    result["index"] = record->index;
    result["target"] = record->target;
    result["observed"] = record->observed;
    result["time_ns"] = record->time_ns;
    return result;
  });
  module.def("read_trace", [](int64_t handle, int64_t offset, int64_t size) {
    return engineFor(handle)->readTrace(offset, size);
  });
  module.def("destroy_engine", &removeEngine);
}
