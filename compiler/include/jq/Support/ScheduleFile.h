#pragma once
#include "jq/Support/Schedule.h"
#include "llvm/Support/JSON.h"
namespace jq {
struct DeviceInfo;
std::string scheduleSchema();
llvm::Expected<std::string> runtimeTable(llvm::StringRef schedule);
llvm::Error updateRuntime(llvm::StringRef directory, llvm::StringRef overrides);
struct ScheduleFile {
  llvm::json::Object input;
  std::string device, spec;
  static llvm::Expected<ScheduleFile> load(llvm::StringRef, tile::Layer, const DeviceInfo &);
  llvm::Error apply(Schedule &) const;
  llvm::Expected<std::string> dump(tile::Layer layer) const;
};
} // namespace jq
