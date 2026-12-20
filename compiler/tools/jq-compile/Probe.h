#pragma once
#include "llvm/Support/JSON.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/raw_ostream.h"

namespace jq {
inline llvm::Error emitProbe(llvm::StringRef path) {
  auto source = llvm::MemoryBuffer::getFile(path);
  if (!source)
    return llvm::createFileError(path, source.getError());
  auto input = llvm::json::parse((*source)->getBuffer());
  if (!input)
    return input.takeError();
  auto *menu = input->getAsArray();
  if (!menu || menu->empty())
    return llvm::createStringError("expected nonempty probe array");
  auto &out = llvm::outs();
  out << R"cuda(#include "jq/l2/ctrl/region.cuh"
using namespace jq::l2::ctrl;
)cuda";
  unsigned i = 0;
  for (auto &entry : *menu) {
    auto *item = entry.getAsObject();
    if (!item)
      return llvm::createStringError("expected probe object at %u", i);
    auto n = item->getInteger("n").value_or(0), s = item->getInteger("s").value_or(0),
         cap = item->getInteger("cap").value_or(0), launch = item->getInteger("launch").value_or(0);
    auto token = item->getBoolean("token");
    if (n <= 0 || n % 8 || s < 1 || s > 2 || !token || (*token && (s != 1 || n % 64 || n < 128)) ||
        n > 256 || cap <= 0 || cap % 8 || launch <= 0 || launch % 8)
      return llvm::createStringError("invalid probe shape at %u", i);
    auto kind = item->getString("kind");
    auto share = item->getString("share");
    auto threads = item->getInteger("threads");
    if (!kind ||
        (*kind != "chain" && *kind != "control" && *kind != "combine" && *kind != "feed") ||
        !share || (*share != "none" && *share != "activation" && *share != "weight") ||
        (*share != "none" && (*token || s != 1 || *kind != "chain")) || !threads ||
        *threads < 128 || *threads > 1024 || *threads % 128)
      return llvm::createStringError("invalid probe handler at %u", i);
    out << "extern \"C\" __global__ __launch_bounds__(" << *threads << ",1) void candidate_" << i++
        << "(const __grid_constant__ Trial p) {\n"
        << "extern __shared__ __align__(1024) unsigned char bytes[];\n"
        << "trial<" << n << "," << s << "," << int(*token) << "," << cap << "," << launch
        << ",WorkKind::" << *kind << ",jq::l2::mma::Share::" << *share << ">(p,bytes);\n}\n";
  }
  return llvm::Error::success();
}
} // namespace jq
