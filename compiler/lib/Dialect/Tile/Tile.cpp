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
namespace jq::tile {
using Diagnostic = llvm::function_ref<InFlightDiagnostic()>;

static ParseResult parseIdentifier(AsmParser &p, StringAttr &name) {
  llvm::StringRef word;
  if (p.parseKeyword(&word))
    return failure();
  name = StringAttr::get(p.getContext(), word);
  return success();
}
static void printIdentifier(AsmPrinter &p, Operation *, StringAttr name) { p << name.getValue(); }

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
static ParseResult parseEventDims(AsmParser &p, ArrayAttr &dims) {
  return parseDims<EventSpaceAttr>(p, dims);
}
static void printBufferDims(AsmPrinter &p, Operation *, ArrayAttr dims) {
  printDims<SymDimAttr>(p, dims);
}
static void printEventDims(AsmPrinter &p, Operation *, ArrayAttr dims) {
  printDims<EventSpaceAttr>(p, dims);
}

static ParseResult parseVar(AsmParser &p, VarAttr &out) {
  auto loc = p.getCurrentLocation();
  StringAttr name, of;
  if (parseIdentifier(p, name) || p.parseColon())
    return failure();
  int64_t n;
  std::optional<int64_t> value;
  ExtentKind kind = ExtentKind::static_;
  auto number = p.parseOptionalInteger(n);
  if (number.has_value()) {
    if (failed(*number))
      return failure();
    value = n;
  } else {
    if (parseEnum(p, kind))
      return failure();
    if (kind == ExtentKind::chains) {
      if (p.parseLParen() || parseIdentifier(p, of) || p.parseRParen())
        return failure();
    } else if (kind == ExtentKind::token_tasks) {
      if (p.parseLParen() || p.parseInteger(n) || p.parseRParen())
        return failure();
      value = n;
    }
  }
  out = p.getChecked<VarAttr>(loc, p.getContext(), name, kind, value, of);
  return success(bool(out));
}
static void printVar(AsmPrinter &p, VarAttr v) {
  p << v.getName().getValue() << " : ";
  if (v.getKind() == ExtentKind::static_)
    p << *v.getValue();
  else {
    p << stringifyExtentKind(v.getKind());
    if (v.getValue())
      p << "(" << *v.getValue() << ")";
    if (v.getOf())
      p << "(" << v.getOf().getValue() << ")";
  }
}

ParseResult parseDomain(AsmParser &p, ArrayAttr &domain) {
  llvm::SmallVector<Attribute> vars;
  if (p.parseCommaSeparatedList(AsmParser::Delimiter::Paren, [&]() -> ParseResult {
        VarAttr v;
        if (parseVar(p, v))
          return failure();
        vars.push_back(v);
        return success();
      }))
    return failure();
  domain = p.getBuilder().getArrayAttr(vars);
  return success();
}
void printDomain(AsmPrinter &p, Operation *, ArrayAttr domain) {
  p << "(";
  llvm::interleaveComma(domain.getAsRange<VarAttr>(), p, [&](VarAttr v) { printVar(p, v); });
  p << ")";
}

static ParseResult parseRows(AsmParser &p, RowsAttr &rows) {
  auto loc = p.getCurrentLocation();
  RowsKind kind;
  llvm::SmallVector<StringAttr> indices;
  if (parseEnum(p, kind) || p.parseCommaSeparatedList(AsmParser::Delimiter::Square, [&]() {
        return parseIdentifier(p, indices.emplace_back());
      }))
    return failure();
  rows = p.getChecked<RowsAttr>(loc, p.getContext(), kind, indices);
  return success(bool(rows));
}
static void printRows(AsmPrinter &p, Operation *, RowsAttr rows) {
  p << stringifyRowsKind(rows.getKind()) << "[";
  llvm::interleaveComma(rows.getIndices(), p, [&](StringAttr name) { p << name.getValue(); });
  p << "]";
}

ParseResult parseIndex(AsmParser &p, IndexAttr &index) {
  auto loc = p.getCurrentLocation();
  IndexKind kind;
  StringAttr var;
  RowsAttr rows;
  if (parseEnum(p, kind) || p.parseLParen() ||
      (kind == IndexKind::rows ? parseRows(p, rows) : parseIdentifier(p, var)) || p.parseRParen())
    return failure();
  index = p.getChecked<IndexAttr>(loc, p.getContext(), kind, var, rows);
  return success(bool(index));
}
void printIndex(AsmPrinter &p, Operation *, IndexAttr index) {
  p << stringifyIndexKind(index.getKind()) << "(";
  if (index.getRows())
    printRows(p, nullptr, index.getRows());
  else
    p << index.getVar().getValue();
  p << ")";
}
ParseResult parseKRange(AsmParser &p, KRangeAttr &range) {
  auto loc = p.getCurrentLocation();
  KRangeKind kind;
  StringAttr var;
  std::optional<int64_t> size;
  if (parseEnum(p, kind))
    return failure();
  if (kind == KRangeKind::split) {
    int64_t n;
    if (p.parseLParen() || parseIdentifier(p, var) || p.parseComma() || p.parseInteger(n) ||
        p.parseRParen())
      return failure();
    size = n;
  }
  range = p.getChecked<KRangeAttr>(loc, p.getContext(), kind, var, size);
  return success(bool(range));
}
void printKRange(AsmPrinter &p, Operation *, KRangeAttr range) {
  p << stringifyKRangeKind(range.getKind());
  if (range.getVar())
    p << "(" << range.getVar().getValue() << ", " << *range.getSize() << ")";
}

Attribute VarAttr::parse(AsmParser &p, Type) {
  VarAttr result;
  if (p.parseLess() || parseVar(p, result) || p.parseGreater())
    return {};
  return result;
}
void VarAttr::print(AsmPrinter &p) const {
  p << "<";
  printVar(p, *this);
  p << ">";
}

Attribute RowsAttr::parse(AsmParser &p, Type) {
  RowsAttr result;
  if (p.parseLess() || parseRows(p, result) || p.parseGreater())
    return {};
  return result;
}
void RowsAttr::print(AsmPrinter &p) const {
  p << "<";
  printRows(p, nullptr, *this);
  p << ">";
}

Attribute IndexAttr::parse(AsmParser &p, Type) {
  IndexAttr result;
  if (p.parseLess() || parseIndex(p, result) || p.parseGreater())
    return {};
  return result;
}
void IndexAttr::print(AsmPrinter &p) const {
  p << "<";
  printIndex(p, nullptr, *this);
  p << ">";
}

Attribute KRangeAttr::parse(AsmParser &p, Type) {
  KRangeAttr result;
  if (p.parseLess() || parseKRange(p, result) || p.parseGreater())
    return {};
  return result;
}
void KRangeAttr::print(AsmPrinter &p) const {
  p << "<";
  printKRange(p, nullptr, *this);
  p << ">";
}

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

LogicalResult CountAttr::verify(Diagnostic emit, CountKind kind, int64_t value,
                                std::optional<int64_t> shared) {
  if (value < 1 || (shared && (kind != CountKind::per_pair || *shared < 1)))
    return emit() << "jq_tile.count: invalid value " << value << " or shared " << shared.value_or(0)
                  << " for " << stringifyCountKind(kind);
  return success();
}

LogicalResult VarAttr::verify(Diagnostic emit, StringAttr name, ExtentKind kind,
                              std::optional<int64_t> value, StringAttr of) {
  bool needsValue = kind == ExtentKind::static_ || kind == ExtentKind::token_tasks;
  if (needsValue != value.has_value() || value.value_or(1) < 1 ||
      (kind == ExtentKind::chains) != bool(of))
    return emit() << "jq_tile.var: invalid " << stringifyExtentKind(kind) << " extent "
                  << value.value_or(0) << " for " << name;
  return success();
}

LogicalResult RowsAttr::verify(Diagnostic emit, RowsKind kind, ArrayRef<StringAttr> indices) {
  bool dense = kind == RowsKind::dense || kind == RowsKind::shared_rows;
  if (indices.size() != (dense ? 1u : 2u))
    return emit() << "jq_tile.rows: invalid index arity for " << stringifyRowsKind(kind) << ": "
                  << indices.size();
  return success();
}

LogicalResult IndexAttr::verify(Diagnostic emit, IndexKind kind, StringAttr var, RowsAttr rows) {
  if ((kind == IndexKind::rows) != bool(rows) || bool(rows) == bool(var))
    return emit() << "jq_tile.index: invalid operands for " << stringifyIndexKind(kind);
  return success();
}
LogicalResult KRangeAttr::verify(Diagnostic emit, KRangeKind kind, StringAttr var,
                                 std::optional<int64_t> size) {
  if ((kind == KRangeKind::split) != bool(var) || bool(var) != size.has_value() ||
      size.value_or(1) < 1)
    return emit() << "jq_tile.krange: invalid " << stringifyKRangeKind(kind) << " size "
                  << size.value_or(0);
  return success();
}

LogicalResult Layer::verify() {
  using namespace schema;
  auto dims = getDims();
  for (auto key : {H, I, E, K, BM, BK, Nmax, Bmax, G13, G2})
    if (!dims.getAs<IntegerAttr>(key) || integer(dims, key) < 1)
      return emitOpError("missing or invalid dimension ") << key;
  for (auto key : {R, S})
    if ((getMode() == graph::Mode::internal) != bool(dims.get(key)))
      return emitOpError("dimension required only for internal routing: ") << key;
  if (bool(dims.get(Is)) != bool(dims.get(G13s)))
    return emitOpError("Is and G13s must occur together");
  if (getBuckets().empty() || getTemplates().empty())
    return emitOpError("buckets and templates must be nonempty");
  llvm::StringSet<> families;
  llvm::SmallDenseSet<Attribute> bindings;
  for (auto &op : getBody().front()) {
    if (auto name = op.getAttrOfType<StringAttr>("family_name");
        name && !families.insert(name.getValue()).second)
      return op.emitOpError("duplicate task family @") << name.getValue();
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
  if (getIndices().size() > 1)
    return emitOpError("expected at most one event index: ") << getIndices();
  for (auto idx : getIndices()) {
    if (llvm::isa<EventSpaceAttr>(idx))
      continue;
    auto n = llvm::dyn_cast<IntegerAttr>(idx);
    if (!n || n.getInt() < 1)
      return emitOpError("invalid event extent ") << idx;
  }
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
  llvm::DenseMap<StringAttr, VarAttr> vars;
  llvm::SmallDenseSet<ExtentKind> kinds;
  auto has = [&](StringAttr name, ExtentKind kind) {
    VarAttr v = vars.lookup(name);
    return v && v.getKind() == kind;
  };
  for (auto entry : getDomain()) {
    auto v = llvm::dyn_cast<VarAttr>(entry);
    if (!v)
      return emitOpError("expected domain variable, got ") << entry;
    if (v.getOf() && !has(v.getOf(), ExtentKind::static_))
      return emitOpError("chains requires a preceding static variable: ") << v.getOf();
    if (!vars.try_emplace(v.getName(), v).second)
      return emitOpError("duplicate variable ") << v.getName();
    if (v.getKind() != ExtentKind::static_ && !kinds.insert(v.getKind()).second)
      return emitOpError("duplicate extent ") << stringifyExtentKind(v.getKind());
  }
  if (kinds.contains(ExtentKind::chains) && kinds.size() > 1)
    return emitOpError("chains permits only static companion variables");
  auto validRows = [&](RowsAttr rows) {
    auto idx = rows.getIndices();
    if (idx.size() == 1)
      return has(idx[0], ExtentKind::token_blocks);
    return has(idx[1], ExtentKind::chains) && vars.lookup(idx[1]).getOf() == idx[0];
  };
  KRangeAttr range;
  for (auto &op : getBody().front()) {
    if (kinds.contains(ExtentKind::token_tasks) && llvm::isa<LoadW, Gather, Mma>(op))
      return op.emitOpError("incompatible with token_tasks");
    for (auto key : {"row_tile", "expert", "col_tile", "split"})
      if (auto ref = op.getAttrOfType<StringAttr>(key); ref && !vars.contains(ref))
        return op.emitOpError("unknown variable ") << ref;
    if (auto k = op.getAttrOfType<KRangeAttr>("k_range")) {
      if (k.getVar() && !has(k.getVar(), ExtentKind::static_))
        return op.emitOpError("split requires static variable ") << k.getVar();
      if (range && range != k)
        return op.emitOpError("inconsistent k range ") << k;
      range = k;
    }
    if (auto rows = op.getAttrOfType<RowsAttr>("rows")) {
      auto kind = rows.getKind();
      if (!validRows(rows) ||
          (llvm::isa<Gather>(op) &&
           (kind == RowsKind::csr_pairs || kind == RowsKind::shared_rows)) ||
          (llvm::isa<Store>(op) && kind == RowsKind::csr_tokens))
        return op.emitOpError("invalid rows ") << rows;
    }
    if (auto index = op.getAttrOfType<IndexAttr>("index")) {
      auto kind = index.getKind();
      bool notify = llvm::isa<Notify>(op);
      if (kind == IndexKind::rows) {
        auto rows = index.getRows();
        if (!notify || !validRows(rows) ||
            (rows.getKind() != RowsKind::dense && rows.getKind() != RowsKind::csr_tokens))
          return op.emitOpError("invalid rows index ") << index;
      } else if (kind == IndexKind::var) {
        if (!vars.contains(index.getVar()))
          return op.emitOpError("unknown variable ") << index.getVar();
      } else if (notify || !has(index.getVar(), ExtentKind::token_tasks)) {
        return op.emitOpError("expected token_tasks wait index, got ") << index;
      }
    }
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
  if (acc.getDimensions().size() != 1 || out.getDimensions().size() != 1 ||
      acc.getDimensions()[0] != out.getDimensions()[0] * (kind == EpilogueKind::swiglu ? 2 : 1) ||
      (kind == EpilogueKind::identity
           ? !out.getElementType().isF32()
           : !(out.getElementType().isBF16() || out.getElementType().isF16())))
    return emitOpError("incompatible epilogue output type: ") << out;
  return success();
}
} // namespace jq::tile

namespace jq::tile {
static Buffer bufferAt(Operation *op, StringRef name) {
  return dyn_cast_or_null<Buffer>(SymbolTable::lookupSymbolIn(op->getParentOp(), name));
}
LogicalResult Contract::verify() {
  if (auto options = getMenuAttr();
      options &&
      (options.empty() || !llvm::all_of(options, [](Attribute a) { return isa<OptionAttr>(a); })))
    return emitOpError("expected nonempty typed menu");
  auto w = bufferAt(*this, getWeights()), a = bufferAt(*this, getActs()),
       dest = bufferAt(*this, getDest());
  bool routed = getExperts() == Experts::routed;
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
      (getEpilogue() == Finish::store_f32 && (routed || kind != BufferKind::shared_out)))
    return emitOpError("incompatible epilogue and destination");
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
  for (auto value : getLines()) {
    auto line = dyn_cast_or_null<Contract>(
        SymbolTable::lookupSymbolIn((*this)->getParentOp(), cast<FlatSymbolRefAttr>(value)));
    if (!line || line.getTokens() != Tokens::routed)
      return emitOpError("expected routed contract ") << value;
  }
  return success();
}
LogicalResult Join::verify() {
  auto slots = bufferAt(*this, getSlots());
  if (!slots || slots.getKind() != BufferKind::slots || !bufferAt(*this, getIds()) ||
      !bufferAt(*this, getOut()) || (getSharedOut() && !bufferAt(*this, *getSharedOut())) ||
      getTokenBlockAttr().getInt() < 1 || getKAttr().getInt() < 1)
    return emitOpError("expected valid combine bindings, token block and top-k");
  return success();
}
} // namespace jq::tile

namespace jq::tile {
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
} // namespace jq::tile

namespace jq::tile {
LogicalResult OptionAttr::verify(Diagnostic emit, Form form, int64_t states, int64_t maxN,
                                 int64_t actGroup, Cut cut) {
  if ((states != 1 && states != 2) || maxN < 1 || !llvm::isPowerOf2_64(maxN) ||
      (actGroup != 1 && actGroup != 2))
    return emit() << "invalid states, width or consumer count";
  return success();
}
} // namespace jq::tile
