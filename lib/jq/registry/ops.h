#pragma once
#include <string_view>
namespace jq::reg {
// A leaf without rows and cols works for every tile. read and write name the proxy of the data, or
// both.
struct Leaf {
  std::string_view action, input, output, from, to, header, cpp;
  int registers;
  int rows = 0, cols = 0;
  std::string_view transport = "", read = "generic", write = "generic";
  int scratch = 0, barriers = 0, arrivals = 0;
  int slots = 0; // rows kept in shared memory on their way
  std::string_view arch = "sm_90a";
};
inline constexpr Leaf ops[] = {
    {"encode", "bf16", "e4m3", "self", "self", "jq/l2/xform/quantize.cuh",
     "jq::l2::xform::Quantize", 40},
    {"count", "i32", "i32", "self", "self", "jq/l2/route/rows_by_expert.cuh",
     "jq::l2::route::Count", 40},
    {"count", "i32", "i32", "self", "peer", "jq/l2/route/rows_by_expert.cuh",
     "jq::l2::route::Count", 40},
    {"copy", "i32", "i32", "self", "self", "jq/l2/route/rows_by_expert.cuh",
     "jq::l2::route::Publish", 40},
    {"copy", "i32", "i32", "self", "peer", "jq/l2/route/rows_by_expert.cuh",
     "jq::l2::route::Publish", 40},
    {"copy", "e4m3", "e4m3", "self", "self", "jq/l2/mem/pull.cuh", "jq::l2::mem::Pull", 48, 0, 0,
     "", "async", "async", 0, 0, 0, 8},
    {"copy", "e4m3", "e4m3", "peer", "self", "jq/l2/mem/pull.cuh", "jq::l2::mem::Pull", 48, 0, 0,
     "", "async", "async", 0, 0, 0, 8},
    {"copy", "bf16", "bf16", "self", "smem", "jq/l2/mem/load.cuh", "jq::l2::mem::Gather", 48, 0, 0,
     "cp_async", "generic", "generic", 0, 0, 32},
    {"copy", "bf16", "bf16", "self", "smem", "jq/l2/mem/load.cuh", "jq::l2::mem::Load", 48, 0, 0,
     "tma", "async", "async", 0, 0, 32},
    {"copy", "e4m3", "e4m3", "self", "smem", "jq/l2/mem/load.cuh", "jq::l2::mem::Gather", 48, 0, 0,
     "cp_async", "generic", "generic", 0, 0, 32},
    {"copy", "e4m3", "e4m3", "self", "smem", "jq/l2/mem/load.cuh", "jq::l2::mem::Load", 48, 0, 0,
     "tma", "both", "async", 0, 0, 32},
    {"mma", "bf16", "f32", "smem", "acc", "jq/l2/mma/mma_step.cuh", "jq::l2::mma::Multiply", 128,
     64, 128, "", "async"},
    {"mma", "e4m3", "f32", "smem", "acc", "jq/l2/mma/mma_step.cuh", "jq::l2::mma::MultiplyScaled",
     168, 64, 256, "", "async"},
    {"mma", "e4m3", "f32", "smem", "acc", "jq/l2/mma/mma_step.cuh", "jq::l2::mma::MultiplyScaled",
     216, 128, 256, "", "async"},
    {"finish", "f32", "bf16", "acc", "self", "jq/l2/xform/finish.cuh", "jq::l2::xform::Finish", 128,
     64, 128, "", "generic", "generic", 8192},
    {"finish", "f32", "bf16", "acc", "self", "jq/l2/xform/finish.cuh", "jq::l2::xform::Finish", 168,
     64, 256, "", "generic", "generic", 8192},
    {"finish", "f32", "bf16", "acc", "peer", "jq/l2/xform/finish.cuh", "jq::l2::xform::Finish", 168,
     64, 256, "", "generic", "generic", 8192},
    {"finish", "f32", "bf16", "acc", "self", "jq/l2/xform/finish.cuh", "jq::l2::xform::Finish", 216,
     128, 256, "", "generic", "generic", 16384},
    {"finish", "f32", "bf16", "acc", "peer", "jq/l2/xform/finish.cuh", "jq::l2::xform::Finish", 216,
     128, 256, "", "generic", "generic", 16384},
    {"finish", "f32", "e4m3", "acc", "self", "jq/l2/xform/finish.cuh", "jq::l2::xform::Finish", 168,
     64, 256, "", "generic", "generic", 8192, 1},
    {"finish", "f32", "e4m3", "acc", "self", "jq/l2/xform/finish.cuh", "jq::l2::xform::Finish", 216,
     128, 256, "", "generic", "generic", 16384},
    {"combine", "bf16", "bf16", "self", "self", "jq/l2/route/combine_rows.cuh",
     "jq::l2::route::Combine", 48}};
} // namespace jq::reg
