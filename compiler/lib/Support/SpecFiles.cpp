#include "jq/Support/SpecFiles.h"
#include "mlir/IR/Builders.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Support/YAMLParser.h"

using namespace mlir;

namespace {
llvm::Expected<Attribute> yamlValue(Builder &builder, llvm::yaml::Node &node,
                                    llvm::StringRef path) {
  if (auto *mapping = llvm::dyn_cast<llvm::yaml::MappingNode>(&node)) {
    NamedAttrList attrs;
    llvm::StringSet<> seen;
    for (auto &entry : *mapping) {
      auto *key = llvm::dyn_cast_or_null<llvm::yaml::ScalarNode>(entry.getKey());
      if (!key || !entry.getValue())
        return llvm::createStringError("%s: expected scalar YAML key and value",
                                       path.str().c_str());
      llvm::SmallString<32> scratch;
      auto name = key->getValue(scratch);
      if (name.empty() || !seen.insert(name).second)
        return llvm::createStringError("%s: empty or duplicate YAML key '%s'", path.str().c_str(),
                                       name.str().c_str());
      auto value = yamlValue(builder, *entry.getValue(), (path + "." + name).str());
      if (!value)
        return value.takeError();
      attrs.append(name, *value);
    }
    return attrs.getDictionary(builder.getContext());
  }
  if (auto *sequence = llvm::dyn_cast<llvm::yaml::SequenceNode>(&node)) {
    llvm::SmallVector<Attribute> attrs;
    for (auto &entry : *sequence) {
      auto value = yamlValue(builder, entry, path);
      if (!value)
        return value.takeError();
      attrs.push_back(*value);
    }
    return builder.getArrayAttr(attrs);
  }
  if (auto *scalar = llvm::dyn_cast<llvm::yaml::ScalarNode>(&node)) {
    llvm::SmallString<32> scratch;
    auto value = scalar->getValue(scratch);
    auto raw = scalar->getRawValue();
    if (!raw.starts_with("\"") && !raw.starts_with("'")) {
      if (value == "true" || value == "false")
        return builder.getBoolAttr(value == "true");
      int64_t integer;
      if (!value.getAsInteger(10, integer))
        return builder.getI64IntegerAttr(integer);
      double real;
      if (value.contains('.') && !value.getAsDouble(real))
        return builder.getF64FloatAttr(real);
    }
    return builder.getStringAttr(value);
  }
  return llvm::createStringError("%s: unsupported YAML value", path.str().c_str());
}

llvm::Expected<Attribute> jsonValue(Builder &builder, const llvm::json::Value &node,
                                    llvm::StringRef path) {
  if (auto *object = node.getAsObject()) {
    NamedAttrList attrs;
    for (const auto &[name, entry] : *object) {
      auto value = jsonValue(builder, entry, (path + "." + llvm::StringRef(name)).str());
      if (!value)
        return value.takeError();
      attrs.append(llvm::StringRef(name), *value);
    }
    return attrs.getDictionary(builder.getContext());
  }
  if (auto *array = node.getAsArray()) {
    llvm::SmallVector<Attribute> attrs;
    for (const auto &entry : *array) {
      auto value = jsonValue(builder, entry, path);
      if (!value)
        return value.takeError();
      attrs.push_back(*value);
    }
    return builder.getArrayAttr(attrs);
  }
  if (auto value = node.getAsBoolean())
    return builder.getBoolAttr(*value);
  if (auto value = node.getAsInteger())
    return builder.getI64IntegerAttr(*value);
  if (auto value = node.getAsString())
    return builder.getStringAttr(*value);
  return llvm::createStringError("%s: unsupported JSON value", path.str().c_str());
}

llvm::Expected<std::unique_ptr<llvm::MemoryBuffer>> open(llvm::StringRef path) {
  auto file = llvm::MemoryBuffer::getFile(path);
  if (!file)
    return llvm::createStringError(file.getError(), "%s: cannot read file", path.str().c_str());
  return std::move(*file);
}

llvm::Expected<DictionaryAttr> requireMapping(llvm::Expected<Attribute> value,
                                              llvm::StringRef path) {
  if (!value)
    return value.takeError();
  if (auto dict = llvm::dyn_cast<DictionaryAttr>(*value))
    return dict;
  return llvm::createStringError("%s: expected a top-level mapping", path.str().c_str());
}
} // namespace

llvm::Expected<DictionaryAttr> jq::readYaml(MLIRContext *context, llvm::StringRef path) {
  auto file = open(path);
  if (!file)
    return file.takeError();
  llvm::SourceMgr source;
  llvm::yaml::Stream stream((*file)->getMemBufferRef(), source);
  auto current = stream.begin();
  if (current == stream.end() || !current->getRoot())
    return llvm::createStringError("%s: expected a YAML document", path.str().c_str());
  Builder builder(context);
  auto value = requireMapping(yamlValue(builder, *current->getRoot(), path), path);
  if (!value)
    return value.takeError();
  ++current;
  if (stream.failed() || current != stream.end())
    return llvm::createStringError("%s: expected exactly one valid YAML document",
                                   path.str().c_str());
  return *value;
}

llvm::Expected<DictionaryAttr> jq::readJson(MLIRContext *context, llvm::StringRef path) {
  auto file = open(path);
  if (!file)
    return file.takeError();
  auto node = llvm::json::parse((*file)->getBuffer());
  if (!node)
    return llvm::createStringError("%s: %s", path.str().c_str(),
                                   llvm::toString(node.takeError()).c_str());
  Builder builder(context);
  return requireMapping(jsonValue(builder, *node, path), path);
}
