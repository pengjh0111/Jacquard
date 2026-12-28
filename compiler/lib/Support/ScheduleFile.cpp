#include "jq/Support/ScheduleFile.h"
#include "jq/Emit/CudaEmitter.h"
#include "jq/Support/Capabilities.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/MemoryBuffer.h"
namespace jq {
std::string scheduleSchema() {
  llvm::json::Array fields;
  for (auto key : {"compile.trace_records",
                   "compile.kernel.warpgroups",
                   "compile.combine_groups",
                   "compile.kernel.threads",
                   "compile.pool.page_k",
                   "compile.kernel.max_parts",
                   "compile.modes",
                   "compile.pool.window",
                   "compile.pool.unit_bytes",
                   "compile.pool.slot_bytes",
                   "compile.variants",
                   "compile.strategies",
                   "compile.entries",
                   "compile.controllers",
                   "compile.inbox.capacity",
                   "runtime.ablation.migrate",
                   "runtime.ablation.borrow",
                   "runtime.control.alpha",
                   "runtime.control.move_limit",
                   "runtime.control.horizon",
                   "runtime.control.pool_threshold",
                   "runtime.control.spin",
                   "runtime.control.initial_rate",
                   "runtime.control.min_time",
                   "runtime.control.hysteresis",
                   "compile.cluster",
                   "compile.pdl",
                   "compile.route",
                   "compile.hidden",
                   "compile.dispatch",
                   "compile.static.placement",
                   "compile.prefix.pages",
                   "compile.fragments.capacity",
                   "compile.fragments.scan_limit",
                   "runtime.tables.mode",
                   "runtime.tables.feed",
                   "runtime.tables.reconf",
                   "runtime.mode_hysteresis",
                   "runtime.mode_lookahead",
                   "runtime.ablation.mode",
                   "runtime.tables.page_cost",
                   "runtime.tables.up_source_cost",
                   "runtime.tables.chain_fixed",
                   "runtime.tables.merge_cost",
                   "runtime.tables.strategy",
                   "runtime.tables.lease_target",
                   "runtime.tables.sigma",
                   "runtime.tables.static_load",
                   "runtime.phi",
                   "runtime.worker.spin",
                   "runtime.worker.poll",
                   "runtime.pool.preissue.depth",
                   "runtime.pool.preissue.fragments",
                   "runtime.lease.min_per_worker",
                   "runtime.prefetch.w2_pages",
                   "runtime.debug.timeout_ms",
                   "runtime.debug.delay_ns",
                   "runtime.fragments.scan_limit",
                   "runtime.ablation.strategy",
                   "runtime.ablation.capability_masks"})
    fields.push_back(key);
  return llvm::formatv("{0:2}\n", llvm::json::Value(llvm::json::Object{
                                      {"schema", 8}, {"fields", std::move(fields)}}))
      .str();
}
llvm::Error updateRuntime(llvm::StringRef directory, llvm::StringRef overrides) {
  auto path = (directory + "/schedule.json").str();
  auto buf = llvm::MemoryBuffer::getFile(path);
  if (!buf)
    return llvm::createFileError(path, buf.getError());
  auto cfg = Capabilities::read((*buf)->getBuffer());
  if (!cfg)
    return cfg.takeError();
  if (auto err = cfg->patch(overrides, true))
    return err;
  return writeArtifacts(directory,
                        {{"schedule.json", cfg->dump()}, {"runtime.bin", cfg->binary()}});
}
} // namespace jq
