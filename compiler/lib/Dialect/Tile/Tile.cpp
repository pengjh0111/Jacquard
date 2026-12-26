#include "jq/Dialect/Tile/Tile.h"
#include "jq/Support/IR.h"
#include "jq/Support/Schema.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/DialectImplementation.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/ADT/TypeSwitch.h"

using namespace mlir;

#include "jq/Dialect/Tile/TileDialect.cpp.inc"

#include "jq/Dialect/Tile/TileEnums.cpp.inc"
namespace heddle::tileview {
using Diagnostic = llvm::function_ref<InFlightDiagnostic()>;

template <class Enum> static ParseResult parseEnum(AsmParser &p, Enum &out) {
  auto kind = FieldParser<Enum>::parse(p);
  if (failed(kind))
    return failure();
  out = *kind;
  return success();
}

template <typename Symbol> static ParseResult parseDims(AsmParser &p, ArrayAttr &dims) {
  llvm::SmallVector<Attribute> values;
  if (p.parseCommaSeparatedList(AsmParser::Delimiter::Square, [&]() -> ParseResult {
        int64_t value;
        auto integer = p.parseOptionalInteger(value);
        if (integer.has_value()) {
          if (failed(*integer))
            return failure();
          values.push_back(p.getBuilder().getI64IntegerAttr(value));
        } else {
          decltype(std::declval<Symbol>().getValue()) kind;
          if (parseEnum(p, kind))
            return failure();
          values.push_back(Symbol::get(p.getContext(), kind));
        }
        return success();
      }))
    return failure();
  dims = p.getBuilder().getArrayAttr(values);
  return success();
}

template <typename Symbol> static void printDims(AsmPrinter &p, ArrayAttr dims) {
  p << "[";
  llvm::interleaveComma(dims, p, [&](Attribute attr) {
    if (auto integer = llvm::dyn_cast<IntegerAttr>(attr))
      p << integer.getInt();
    else
      p.printStrippedAttrOrType(llvm::cast<Symbol>(attr));
  });
  p << "]";
}

static ParseResult parseBufferDims(AsmParser &p, ArrayAttr &dims) {
  return parseDims<SymDimAttr>(p, dims);
}
static void printBufferDims(AsmPrinter &p, Operation *, ArrayAttr dims) {
  printDims<SymDimAttr>(p, dims);
}
} // namespace heddle::tileview

#define GET_ATTRDEF_CLASSES
#include "jq/Dialect/Tile/TileAttrs.cpp.inc"
#define GET_OP_CLASSES
#include "jq/Dialect/Tile/TileOps.cpp.inc"

namespace heddle::tileview {
void TileViewDialect::initialize() {
  addAttributes<
#define GET_ATTRDEF_LIST
#include "jq/Dialect/Tile/TileAttrs.cpp.inc"
      >();
  addOperations<
#define GET_OP_LIST
#include "jq/Dialect/Tile/TileOps.cpp.inc"
      >();
}

LogicalResult Layer::verify() {
  using namespace jq::schema;
  auto dims = getDims();
  for (auto key : {H, I, E, K, Bmax})
    if (!dims.getAs<IntegerAttr>(key) || jq::integer(dims, key) < 1)
      return emitOpError("missing or invalid dimension ") << key;
  if (getBuckets().empty() || getBuckets().back() != jq::integer(dims, Bmax) ||
      llvm::any_of(getBuckets(), [](int64_t b) { return b <= 0; }) ||
      std::adjacent_find(getBuckets().begin(), getBuckets().end(), std::greater_equal<>()) !=
          getBuckets().end())
    return emitOpError("expected increasing positive buckets ending at Bmax");
  llvm::SmallDenseSet<Attribute> bindings;
  for (auto &op : getBody().front()) {
    if (auto buffer = llvm::dyn_cast<Buffer>(op))
      if (auto abi = buffer.getAbiAttr(); abi && !bindings.insert(abi).second)
        return buffer.emitOpError("duplicate ABI binding ") << stringifyAbi(abi.getValue());
  }
  return success();
}

LogicalResult Buffer::verify() {
  bool io = getKind() == BufferKind::input || getKind() == BufferKind::output;
  if (io != bool(getAbiAttr()))
    return emitOpError("abi required exactly for input or output, got ")
           << stringifyBufferKind(getKind());
  if (getKind() == BufferKind::partials &&
      (!getDtype().isF32() || getDims().size() != 1 || !isa<IntegerAttr>(getDims()[0])))
    return emitOpError("expected flat static f32 partial storage");
  bool weight = getKind() == BufferKind::weight;
  if (weight && (!getLayoutAttr() || !getParamAttr()))
    return emitOpError("weight requires layout and param");
  for (auto dim : getDims()) {
    if (auto n = llvm::dyn_cast<IntegerAttr>(dim); n && n.getInt() > 0)
      continue;
    if (!weight && llvm::isa<SymDimAttr>(dim))
      continue;
    return emitOpError("invalid dimension for ") << stringifyBufferKind(getKind()) << ": " << dim;
  }
  return success();
}
LogicalResult Event::verify() {
  if (getGranularity() == Granularity::local)
    return emitOpError("local dependencies cannot allocate counters");
  return success();
}
} // namespace heddle::tileview
namespace heddle::tileview {
static Buffer bufferAt(Operation *op, StringRef name) {
  return dyn_cast_or_null<Buffer>(SymbolTable::lookupSymbolIn(op->getParentOp(), name));
}
LogicalResult ViewAttr::verify(Diagnostic emit, RowMap, Effect, int64_t version, int64_t offset,
                               int64_t stride, int64_t alignment) {
  if (version < 0 || version > 1 || offset != 0 || alignment != 16 || stride < 1)
    return emit() << "unsupported global view version " << version << ", element offset " << offset
                  << ", stride " << stride << ", vector alignment " << alignment;
  return success();
}
static bool matches(ViewAttr view, Buffer storage, RowMap map, Effect effect, int64_t version) {
  if (!storage || storage.getDims().empty())
    return false;
  auto pitch = dyn_cast<IntegerAttr>(storage.getDims().getValue().back());
  return pitch && view.getStride() == pitch.getInt() && view.getMap() == map &&
         view.getEffect() == effect && view.getVersion() == version;
}
LogicalResult Contract::verify() {
  if (auto options = getMenuAttr();
      options &&
      (options.empty() || !llvm::all_of(options, [](Attribute a) { return isa<OptionAttr>(a); })))
    return emitOpError("expected nonempty typed menu");
  auto w = bufferAt(*this, getWeights()), a = bufferAt(*this, getActs()),
       dest = bufferAt(*this, getDest());
  bool routed = getExperts() == Experts::routed;
  if (getMenuAttr() && (routed != bool(getChannelsAttr()) || routed != bool(getOrdersAttr()) ||
                        (routed && getEpilogue() == Finish::swiglu) != bool(getPrefixesAttr())))
    return emitOpError("decomposition axes inconsistent with contract");
  if (!w || !a || !dest || w.getKind() != BufferKind::weight)
    return emitOpError("unknown weight, activation or destination buffer");
  auto wd = w.getDims();
  if (getRowsAttr().getInt() < 1 || getDepthAttr().getInt() < 1 || wd.size() != (routed ? 3 : 2) ||
      wd[wd.size() - 2] != getRowsAttr() || wd[wd.size() - 1] != getDepthAttr() ||
      a.getDims().empty() || a.getDims()[a.getDims().size() - 1] != getDepthAttr())
    return emitOpError("rows or depth inconsistent with buffers");
  if (routed != (getTokens() == Tokens::routed) ||
      (getActsIndex() == ActsIndex::pair) != (getEpilogue() == Finish::weighted_slot))
    return emitOpError("inconsistent expert, token or activation indexing");
  auto kind = dest.getKind();
  if ((getEpilogue() == Finish::swiglu && kind != BufferKind::h) ||
      (getEpilogue() == Finish::weighted_slot && (!routed || kind != BufferKind::slots)) ||
      (getEpilogue() == Finish::logits && (routed || kind != BufferKind::logits)) ||
      (getEpilogue() == Finish::shared_slot && (routed || kind != BufferKind::shared_out)))
    return emitOpError("incompatible epilogue and destination");
  auto layer = (*this)->getParentOfType<Layer>();
  auto elements = dest.getDims();
  auto outputRows = getEpilogue() == Finish::swiglu ? getRows() / 2 : getRows();
  if (!layer || elements.size() != 2 ||
      elements[1] != IntegerAttr::get(getRowsAttr().getType(), outputRows) ||
      (routed && wd[0] != layer.getDims().get(jq::schema::E)))
    return emitOpError("incompatible output width or expert count");
  bool down = getEpilogue() == Finish::weighted_slot || getEpilogue() == Finish::shared_slot;
  if (routed != bool(getRecords()) || (routed && !layer.lookupSymbol<Plan>(*getRecords())))
    return emitOpError("expected a common routed record source");
  if (a == dest || w == dest ||
      !matches(getInputView(), a,
               routed ? (down ? RowMap::grouped : RowMap::gather) : RowMap::dense, Effect::read,
               down) ||
      !matches(getOutputView(), dest,
               routed ? (down ? RowMap::scatter : RowMap::grouped) : RowMap::dense,
               Effect::exclusive, 1) ||
      !matches(getWeightView(), w, RowMap::weights, Effect::read, 0))
    return emitOpError("incompatible view map, stride, version, alias or access effect");
  if (w.getLayout().value().getKind() != (getEpilogue() == Finish::swiglu
                                              ? dynamic_graph::LayoutKind::gate_up_interleave
                                              : dynamic_graph::LayoutKind::row_major))
    return emitOpError("weight view layout disagrees with epilogue");
  return success();
}
LogicalResult Select::verify() {
  auto logits = bufferAt(*this, getLogits());
  if (!logits || logits.getKind() != BufferKind::logits || !bufferAt(*this, getIds()) ||
      !bufferAt(*this, getWeights()) || getKAttr().getInt() < 1)
    return emitOpError("expected logits, output buffers and positive top-k");
  return success();
}
LogicalResult Plan::verify() {
  if (!bufferAt(*this, getIds()) || !bufferAt(*this, getWeights()) || getLines().empty())
    return emitOpError("expected routes and nonempty lines");
  auto layer = (*this)->getParentOfType<Layer>();
  auto ids = bufferAt(*this, getIds()), weights = bufferAt(*this, getWeights());
  auto packed = bufferAt(*this, getPacked());
  auto capacity = jq::integer(layer.getDims(), jq::schema::Bmax);
  auto k = jq::integer(layer.getDims(), jq::schema::K);
  if (ids.getAbi() != Abi::topk_ids || weights.getAbi() != Abi::topk_weights ||
      ids.getDims() != weights.getDims() || !ids.getDtype().isInteger(32) ||
      !weights.getDtype().isF32() || !packed || packed.getKind() != BufferKind::packed ||
      packed.getDtype() != layer.getDtype() ||
      !matches(getPackedView(), packed, RowMap::grouped, Effect::exclusive, 1) ||
      getRecordStrideAttr().getInt() !=
          capacity * (layer.getMode() == dynamic_graph::Mode::internal ? 1 : k))
    return emitOpError("incompatible record columns, grouped stride or packed view");
  llvm::SmallDenseSet<Attribute> seen;
  for (auto value : getLines()) {
    auto line = dyn_cast_or_null<Contract>(
        SymbolTable::lookupSymbolIn((*this)->getParentOp(), cast<FlatSymbolRefAttr>(value)));
    if (!line || line.getTokens() != Tokens::routed || line.getRecords() != getSymName() ||
        !seen.insert(value).second)
      return emitOpError("expected routed contract ") << value;
  }
  return success();
}
LogicalResult Combine::verify() {
  auto slots = bufferAt(*this, getSlots());
  if (!slots || slots.getKind() != BufferKind::slots || !bufferAt(*this, getIds()) ||
      !bufferAt(*this, getOut()) || (getSharedOut() && !bufferAt(*this, *getSharedOut())) ||
      getKAttr().getInt() < 1)
    return emitOpError("expected valid combine bindings and top-k");
  auto dtype = bufferAt(*this, getOut()).getDtype();
  if (slots.getDtype() != dtype ||
      (getSharedOut() && bufferAt(*this, *getSharedOut()).getDtype() != dtype))
    return emitOpError("expected slots with output dtype ") << dtype;
  auto layer = (*this)->getParentOfType<Layer>();
  auto plan = layer.lookupSymbol<Plan>(getRecords());
  if (!plan || plan.getIds() != getIds() ||
      getKAttr().getInt() != jq::integer(layer.getDims(), jq::schema::K) ||
      !matches(getReduction(), slots, RowMap::reduce_slots, Effect::ordered, 1))
    return emitOpError("ordered slot reduction requires the matching record source and stride");
  return success();
}
} // namespace heddle::tileview

namespace heddle::tileview {
LogicalResult Dep::verify() {
  auto *parent = (*this)->getParentOp();
  if (!SymbolTable::lookupSymbolIn(parent, getSource()) ||
      !SymbolTable::lookupSymbolIn(parent, getSink()) || !bufferAt(*this, getBuffer()) ||
      getSource() == getSink())
    return emitOpError("invalid dependency bindings");
  auto expected = Granularity::global;
  switch (getGoal()) {
  case Goal::local:
    expected = Granularity::local;
    break;
  case Goal::expert_rows:
    expected = Granularity::expert;
    break;
  case Goal::valid_pairs:
  case Goal::valid_tokens:
    expected = Granularity::token_row;
    break;
  default:
    break;
  }
  if (getGranularity() != expected || bool(getEvent()) != (expected != Granularity::local))
    return emitOpError("goal and event scope disagree");
  if (auto name = getEvent()) {
    auto event = dyn_cast_or_null<Event>(SymbolTable::lookupSymbolIn(parent, *name));
    if (!event || event.getGranularity() != expected)
      return emitOpError("invalid counter ") << *name;
  }
  return success();
}
} // namespace heddle::tileview

namespace heddle::tileview {
LogicalResult OptionAttr::verify(Diagnostic emit, Form form, int64_t states, int64_t maxN,
                                 int64_t actGroup, Cut cut) {
  if (form == Form::token_m) {
    if (states != 1 || maxN < 128 || maxN > 256 || maxN % 64 || actGroup != 1)
      return emit() << "invalid token_m option at N=" << maxN;
    return success();
  }
  if (cut == Cut::page && form != Form::line)
    return emit() << "page cuts require a routed line";
  if ((states != 1 && states != 2) || maxN < 1 || !llvm::isPowerOf2_64(maxN) ||
      (actGroup != 1 && actGroup != 2))
    return emit() << "invalid states, width or consumer count";
  return success();
}
} // namespace heddle::tileview
