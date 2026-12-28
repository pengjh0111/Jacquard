#include "jq/Support/ScheduleFile.h"
#include "jq/Emit/CudaEmitter.h"
#include "jq/Support/Capabilities.h"
#include "jq/Support/RuntimeTables.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/MemoryBuffer.h"
#include <filesystem>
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
                                      {"schema", 9}, {"fields", std::move(fields)}}))
      .str();
}
namespace {
llvm::Error publish(llvm::StringRef directory, const Capabilities &cfg, llvm::json::Object report) {
  namespace fs = std::filesystem;
  const fs::path root(directory.str());
  const auto pending = root / ".jq-update";
  std::error_code ec;
  if (!fs::create_directory(pending, ec))
    return llvm::createStringError("runtime update: unavailable staging directory %s: %s",
                                   pending.c_str(),
                                   ec ? ec.message().c_str() : "concurrent or interrupted update");
  llvm::scope_exit cleanup([&] {
    std::error_code ignored;
    fs::remove_all(pending, ignored);
  });
  auto text = llvm::formatv("{0:2}\n", llvm::json::Value(std::move(report))).str();
  if (auto err = writeArtifacts(pending.string(), {{"schedule.json", cfg.dump()},
                                                   {"runtime.bin", cfg.binary()},
                                                   {"compile_report.json", text}}))
    return err;
  // Keep old inodes until all replacements have succeeded. Publication
  // requires exclusive access to the artifact directory.
  const char *files[] = {"runtime.bin", "compile_report.json", "schedule.json"};
  for (auto name : files) {
    auto to = root / name;
    if (fs::exists(to, ec)) {
      if (!fs::is_regular_file(fs::symlink_status(to, ec)))
        return llvm::createStringError("runtime update: non-regular destination %s", to.c_str());
      fs::create_hard_link(to, pending / (std::string(name) + ".previous"), ec);
    }
    if (ec)
      return llvm::createFileError(to.string(), ec);
  }
  unsigned done = 0;
  for (auto name : files) {
    fs::rename(pending / name, root / name, ec);
    if (ec) {
      auto error = llvm::createFileError((root / name).string(), ec);
      while (done) {
        auto file = files[--done];
        auto backup = pending / (std::string(file) + ".previous");
        if (fs::exists(backup, ec))
          fs::rename(backup, root / file, ec);
        else if (!ec)
          fs::remove(root / file, ec);
        if (ec) {
          cleanup.release();
          return llvm::joinErrors(std::move(error), llvm::createFileError(backup.string(), ec));
        }
      }
      return error;
    }
    ++done;
  }
  return llvm::Error::success();
}
} // namespace
llvm::Error updateRuntime(llvm::StringRef directory, llvm::StringRef overrides) {
  auto path = (directory + "/schedule.json").str();
  auto buf = llvm::MemoryBuffer::getFile(path);
  if (!buf)
    return llvm::createFileError(path, buf.getError());
  auto cfg = Capabilities::read((*buf)->getBuffer());
  if (!cfg)
    return cfg.takeError();
  RuntimeTables original;
  if (auto err = original.resolve(*cfg, true))
    return err;
  if (auto err = cfg->patch(overrides, true))
    return err;
  RuntimeTables resolved;
  if (cfg->reprice || !cfg->declaredPrices.empty()) {
    if (auto err = resolved.resolve(*cfg))
      return err;
  } else
    resolved = std::move(original);
  llvm::json::Object report;
  auto output = (directory + "/compile_report.json").str();
  auto existing = llvm::MemoryBuffer::getFile(output);
  if (existing) {
    auto doc = llvm::json::parse((*existing)->getBuffer());
    if (!doc)
      return doc.takeError();
    if (!doc->getAsObject())
      return llvm::createStringError("runtime update: malformed compile_report.json");
    report = std::move(*doc->getAsObject());
  } else if (existing.getError() != std::errc::no_such_file_or_directory)
    return llvm::createFileError(output, existing.getError());
  report["tables"] = *cfg->document.getObject("runtime")->get("tables");
  report["predictions"] = std::move(resolved.predictions);
  report["services"] = std::move(resolved.lookups);
  return publish(directory, *cfg, std::move(report));
}
} // namespace jq
