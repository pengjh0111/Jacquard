#include "jq/Support/Calibration.h"
#include "jq/Support/DeviceInfo.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/MemoryBuffer.h"

using namespace llvm;

namespace jq {
Expected<std::string> loadCalibration(StringRef path, const DeviceInfo &device,
                                      ArrayRef<StringRef> groups) {
  auto key = device.key();
  std::string command = "PYTHONPATH=bench python -m jqcalibrate --device 0 --groups ";
  for (auto [i, name] : enumerate(groups)) {
    if (i)
      command += ",";
    command += name.str();
  }
  command += " --out calibration/" + key + ".json";
  auto data = MemoryBuffer::getFile(path);
  if (!data)
    return createStringError("calibration '%s' unavailable for %s. Run %s", path.str().c_str(),
                             key.c_str(), command.c_str());
  auto doc = json::parse((*data)->getBuffer());
  if (!doc)
    return createStringError("calibration %s: %s", path.str().c_str(),
                             toString(doc.takeError()).c_str());
  auto *object = doc->getAsObject();
  if (!object || object->getInteger("schema") != 1)
    return createStringError("calibration %s: expected schema 1", path.str().c_str());
  auto *info = object->getObject("device");
  if (!info || !info->getString("key"))
    return createStringError("calibration %s: missing device.key", path.str().c_str());
  auto actual = *info->getString("key");
  if (actual != key)
    return createStringError("calibration %s: device.key %s does not match %s", path.str().c_str(),
                             actual.str().c_str(), key.c_str());
  auto *values = object->getObject("groups");
  for (auto group : groups)
    if (!values || !values->getObject(group) || values->getObject(group)->empty())
      return createStringError("calibration %s: missing group %s. Run %s", path.str().c_str(),
                               group.str().c_str(), command.c_str());
  // The raw samples and stamp have no effect on selection.
  return formatv("{0}", json::Value(std::move(*values))).str();
}
} // namespace jq
