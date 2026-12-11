#include "jq/Dialect/Tile/Tile.h"
#include "jq/Dialect/Graph/Graph.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/DialectImplementation.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/ADT/TypeSwitch.h"

using namespace mlir;

#include "jq/Dialect/Tile/TileDialect.cpp.inc"

namespace jq::tile {
static ParseResult parseDimensions(AsmParser &parser, llvm::SmallVectorImpl<int64_t> &dimensions,
                                   Type &element) {
  return failure(parser.parseDimensionList(dimensions, false) || parser.parseType(element));
}

static void printDimensions(AsmPrinter &printer, llvm::ArrayRef<int64_t> dimensions, Type element) {
  for (auto size : dimensions)
    printer << size << 'x';
  printer << element;
}
} // namespace jq::tile

#define GET_ATTRDEF_CLASSES
#include "jq/Dialect/Tile/TileAttrs.cpp.inc"
#define GET_TYPEDEF_CLASSES
#include "jq/Dialect/Tile/TileTypes.cpp.inc"
#define GET_OP_CLASSES
#include "jq/Dialect/Tile/TileOps.cpp.inc"

namespace jq::tile {
void JqTileDialect::initialize() {
  addAttributes<
#define GET_ATTRDEF_LIST
#include "jq/Dialect/Tile/TileAttrs.cpp.inc"
      >();
  addTypes<
#define GET_TYPEDEF_LIST
#include "jq/Dialect/Tile/TileTypes.cpp.inc"
      >();
  addOperations<
#define GET_OP_LIST
#include "jq/Dialect/Tile/TileOps.cpp.inc"
      >();
}

LogicalResult CountAttr::verify(llvm::function_ref<InFlightDiagnostic()> emitError,
                                llvm::StringRef kind, int64_t value,
                                std::optional<int64_t> shared) {
  if (kind != "const" && kind != "token_tasks" && kind != "per_chain" && kind != "per_pair")
    return emitError() << "jq_tile.count: invalid kind " << kind;
  if (value < 1 || (shared && (kind != "per_pair" || *shared < 1)))
    return emitError() << "jq_tile.count: invalid count " << value << " for " << kind;
  return success();
}

LogicalResult RowsAttr::verify(llvm::function_ref<InFlightDiagnostic()> emitError,
                               llvm::StringRef kind, llvm::ArrayRef<StringAttr> indices) {
  bool csr = kind == "csr_tokens" || kind == "csr_slots" || kind == "csr_pairs";
  bool single = kind == "dense" || kind == "shared_rows" || kind == "expert";
  bool tokens = kind == "tokens" || kind == "block_of";
  if ((!csr && !single && !tokens) || indices.size() != (single ? 1u : 2u))
    return emitError() << "jq_tile.rows: invalid index arity for " << kind << ": "
                       << indices.size();
  return success();
}

LogicalResult Layer::verify() {
  if (!llvm::isa<graph::ModeAttr>(getMode()))
    return emitOpError("invalid routing mode: ") << getMode();
  if (getBuckets().empty() || getTemplates().empty())
    return emitOpError("buckets and templates must be nonempty");
  llvm::StringSet<> familyNames;
  for (auto &op : getBody().front())
    if (auto name = op.getAttrOfType<StringAttr>("family_name");
        name && !familyNames.insert(name.getValue()).second)
      return op.emitOpError("duplicate task family @") << name.getValue();
  return success();
}

LogicalResult Buffer::verify() {
  auto kind = getKind();
  if (kind != "input" && kind != "output" && kind != "weight" && kind != "workspace")
    return emitOpError("invalid buffer kind: ") << kind;
  if (kind == "weight" && (!getParam() || !getLayout()))
    return emitOpError("weight buffer requires param and layout");
  for (auto dim : getDims()) {
    if (auto integer = llvm::dyn_cast<IntegerAttr>(dim); integer && integer.getInt() > 0)
      continue;
    if (auto symbolic = llvm::dyn_cast<StringAttr>(dim);
        symbolic && llvm::is_contained({llvm::StringRef("tokens"), llvm::StringRef("pairs"),
                                        llvm::StringRef("pairs + tokens")},
                                       symbolic.getValue()))
      continue;
    return emitOpError("invalid dimension: ") << dim;
  }
  return success();
}

LogicalResult Event::verify() {
  if (getIndices().size() > 1)
    return emitOpError("event expects zero or one index coordinates: ") << getIndices();
  return success();
}

LogicalResult RoutePlan::verify() {
  if (static_cast<bool>(getAfter()) != static_cast<bool>(getTarget()))
    return emitOpError("after and target must be specified together");
  return success();
}

LogicalResult Family::verify() {
  if (getDomain().empty())
    return emitOpError("expected an iteration domain");
  for (auto entry : getDomain()) {
    auto dim = llvm::dyn_cast<DictionaryAttr>(entry);
    if (!dim || !dim.getAs<StringAttr>("var") || !dim.get("extent"))
      return emitOpError("invalid iteration dimension: ") << entry;
  }
  return success();
}

LogicalResult Mma::verify() {
  auto w = llvm::cast<WeightStreamType>(getWeights().getType());
  auto a = llvm::cast<ActStreamType>(getActs().getType());
  auto c = llvm::cast<AccumulatorType>(getAcc().getType());
  if (w.getDimensions().size() != 2 || a.getDimensions().size() != 1 ||
      c.getDimensions().size() != 1 || w.getDimensions()[1] != a.getDimensions()[0] ||
      w.getDimensions()[0] != c.getDimensions()[0] || w.getElementType() != a.getElementType() ||
      !c.getElementType().isF32())
    return emitOpError("incompatible MMA stream and accumulator types: ")
           << w << ", " << a << ", " << c;
  return success();
}

LogicalResult Epilogue::verify() {
  auto acc = llvm::cast<AccumulatorType>(getAcc().getType());
  auto out = llvm::cast<OutputType>(getOutput().getType());
  auto kind = getKind();
  if (kind != "identity" && kind != "swiglu")
    return emitOpError("invalid epilogue kind: ") << kind;
  if (acc.getDimensions().size() != 1 || out.getDimensions().size() != 1 ||
      acc.getDimensions()[0] != out.getDimensions()[0] * (kind == "swiglu" ? 2 : 1) ||
      (kind == "identity" ? !out.getElementType().isF32()
                          : !(out.getElementType().isBF16() || out.getElementType().isF16())))
    return emitOpError("incompatible epilogue output type: ") << out;
  return success();
}
} // namespace jq::tile
