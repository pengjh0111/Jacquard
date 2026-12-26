#include "jq/Dialect/Graph/Graph.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/DialectImplementation.h"
#include "llvm/ADT/StringSwitch.h"
#include "llvm/ADT/TypeSwitch.h"

using namespace mlir;

#include "jq/Dialect/Graph/GraphDialect.cpp.inc"
#include "jq/Dialect/Graph/GraphEnums.cpp.inc"

namespace heddle::dynamic_graph {
static ParseResult parseWeightShape(AsmParser &parser, llvm::SmallVectorImpl<int64_t> &shape,
                                    Type &element) {
  return failure(parser.parseDimensionList(shape, /*allowDynamic=*/false) ||
                 parser.parseType(element));
}

static void printWeightShape(AsmPrinter &printer, llvm::ArrayRef<int64_t> shape, Type element) {
  for (auto dim : shape)
    printer << dim << 'x';
  printer << element;
}
} // namespace heddle::dynamic_graph

#define GET_ATTRDEF_CLASSES
#include "jq/Dialect/Graph/GraphAttrs.cpp.inc"
#define GET_TYPEDEF_CLASSES
#include "jq/Dialect/Graph/GraphTypes.cpp.inc"
#define GET_OP_CLASSES
#include "jq/Dialect/Graph/GraphOps.cpp.inc"

namespace heddle::dynamic_graph {
void DynamicGraphDialect::initialize() {
  addAttributes<
#define GET_ATTRDEF_LIST
#include "jq/Dialect/Graph/GraphAttrs.cpp.inc"
      >();
  addTypes<
#define GET_TYPEDEF_LIST
#include "jq/Dialect/Graph/GraphTypes.cpp.inc"
      >();
  addOperations<
#define GET_OP_LIST
#include "jq/Dialect/Graph/GraphOps.cpp.inc"
      >();
}

Attribute RoutingAttr::parse(AsmParser &parser, Type) {
  auto loc = parser.getCurrentLocation();
  llvm::StringRef spelling;
  int64_t k;
  if (parser.parseLess() || parser.parseKeyword("mode") || parser.parseEqual() ||
      parser.parseKeyword(&spelling))
    return {};
  auto mode = symbolizeMode(spelling);
  if (!mode) {
    parser.emitError(loc) << "dynamic_graph.routing: invalid mode " << spelling;
    return {};
  }
  if (parser.parseComma() || parser.parseKeyword("top_k") || parser.parseEqual() ||
      parser.parseInteger(k))
    return {};
  std::optional<Score> score;
  std::optional<bool> renorm;
  Type logits;
  if (*mode == Mode::internal) {
    if (parser.parseComma() || parser.parseKeyword("score") || parser.parseEqual() ||
        parser.parseKeyword(&spelling))
      return {};
    score = symbolizeScore(spelling);
    if (!score) {
      parser.emitError(loc) << "dynamic_graph.routing: invalid score " << spelling;
      return {};
    }
    if (parser.parseComma() || parser.parseKeyword("renorm") || parser.parseEqual() ||
        parser.parseKeyword(&spelling))
      return {};
    renorm = llvm::StringSwitch<std::optional<bool>>(spelling)
                 .Case("true", true)
                 .Case("false", false)
                 .Default(std::nullopt);
    if (!renorm) {
      parser.emitError(loc) << "dynamic_graph.routing: invalid renorm " << spelling;
      return {};
    }
    if (parser.parseComma() || parser.parseKeyword("logits") || parser.parseEqual() ||
        parser.parseType(logits))
      return {};
  }
  if (parser.parseGreater())
    return {};
  return parser.getChecked<RoutingAttr>(loc, parser.getContext(), *mode, k, score, renorm, logits);
}

void RoutingAttr::print(AsmPrinter &printer) const {
  printer << "<mode = " << stringifyMode(getMode()) << ", top_k = " << getTopK();
  if (getMode() == Mode::internal)
    printer << ", score = " << stringifyScore(*getScore())
            << ", renorm = " << (*getRenorm() ? "true" : "false") << ", logits = " << getLogits();
  printer << '>';
}

LogicalResult RoutingAttr::verify(llvm::function_ref<InFlightDiagnostic()> emitError, Mode mode,
                                  int64_t topK, std::optional<Score> score,
                                  std::optional<bool> renorm, Type logits) {
  if (topK < 1)
    return emitError() << "dynamic_graph.routing: expected top_k >= 1, got " << topK;
  if (mode == Mode::internal && (!score || !renorm || !logits))
    return emitError() << "dynamic_graph.routing: internal mode requires score, renorm and logits";
  if (mode == Mode::external && (score || renorm || logits))
    return emitError() << "dynamic_graph.routing: external mode accepts only mode and top_k";
  return success();
}

LogicalResult LayoutAttr::verify(llvm::function_ref<InFlightDiagnostic()> emitError,
                                 LayoutKind kind, std::optional<int64_t> group) {
  if (kind == LayoutKind::gate_up_interleave && (!group || *group < 1))
    return emitError() << "dynamic_graph.layout: gate_up_interleave requires a positive group size";
  if (kind == LayoutKind::row_major && group)
    return emitError() << "dynamic_graph.layout: row_major group is invalid: " << *group;
  return success();
}

static bool isStorageType(Type type) { return type.isBF16() || type.isF16(); }

LogicalResult WeightType::verify(llvm::function_ref<InFlightDiagnostic()> emitError,
                                 llvm::ArrayRef<int64_t> shape, Type type, LayoutAttr) {
  if ((shape.size() != 2 && shape.size() != 3) ||
      llvm::any_of(shape, [](int64_t dim) { return dim < 1; }))
    return emitError() << "dynamic_graph.weight: expected positive rank-2 or rank-3 dimensions";
  if (!isStorageType(type))
    return emitError() << "dynamic_graph.weight: expected bf16 or f16 element type, got " << type;
  return success();
}

namespace {
LogicalResult checkX(Operation *op, Value x) {
  auto tensor = llvm::cast<RankedTensorType>(x.getType());
  if (tensor.getRank() != 2 || !tensor.isDynamicDim(0) || tensor.getDimSize(1) < 1 ||
      !isStorageType(tensor.getElementType()))
    return op->emitOpError("x must have type tensor<?xHxbf16> or tensor<?xHxf16>: ") << tensor;
  return success();
}

LogicalResult checkWeight(Operation *op, llvm::StringRef name, Value value,
                          llvm::ArrayRef<int64_t> shape, Type dtype) {
  auto weight = llvm::cast<WeightType>(value.getType());
  if (weight.getShape() != shape || weight.getElementType() != dtype)
    return op->emitOpError() << name << " shape or element type does not match layer: " << weight;
  return success();
}

LogicalResult checkRoute(Operation *op, Type ids, Type weights, int64_t k, int64_t experts) {
  auto idsExpected =
      RankedTensorType::get({ShapedType::kDynamic, k}, IntegerType::get(op->getContext(), 32));
  auto weightsExpected =
      RankedTensorType::get({ShapedType::kDynamic, k}, Float32Type::get(op->getContext()));
  if (k < 1 || k > experts)
    return op->emitOpError("top_k must be between 1 and num_experts: ") << k << " vs " << experts;
  if (ids != idsExpected)
    return op->emitOpError("invalid topk_ids type: ") << ids << ", expected " << idsExpected;
  if (weights != weightsExpected)
    return op->emitOpError("invalid topk_weights type: ")
           << weights << ", expected " << weightsExpected;
  return success();
}

LogicalResult checkLogits(Operation *op, Type dtype, Type logits) {
  if (logits != dtype && !logits.isF32())
    return op->emitOpError("logits_type must equal the activation type or f32: ") << logits;
  return success();
}

LogicalResult checkExperts(Operation *op, Value x, Value w13, Value w2, Value ws13, Value ws2,
                           Type out) {
  if (failed(checkX(op, x)))
    return failure();
  auto xType = llvm::cast<RankedTensorType>(x.getType());
  auto shape = llvm::cast<WeightType>(w13.getType()).getShape();
  if (shape.size() != 3 || shape[1] % 2)
    return op->emitOpError("w13 must have shape [E, 2I, H]: ") << w13.getType();
  int64_t hidden = xType.getDimSize(1), experts = shape[0], intermediate = shape[1] / 2;
  Type dtype = xType.getElementType();
  if (failed(checkWeight(op, "w13", w13, {experts, 2 * intermediate, hidden}, dtype)) ||
      failed(checkWeight(op, "w2", w2, {experts, hidden, intermediate}, dtype)))
    return failure();
  if (static_cast<bool>(ws13) != static_cast<bool>(ws2))
    return op->emitOpError("shared expert requires both ws13 and ws2");
  if (ws13) {
    auto shared = llvm::cast<WeightType>(ws13.getType()).getShape();
    if (shared.size() != 2 || shared[0] % 2)
      return op->emitOpError("ws13 must have shape [2Is, H]: ") << ws13.getType();
    if (failed(checkWeight(op, "ws13", ws13, {shared[0], hidden}, dtype)) ||
        failed(checkWeight(op, "ws2", ws2, {hidden, shared[0] / 2}, dtype)))
      return failure();
  }
  if (out != xType)
    return op->emitOpError("out type must match x: ") << out << ", expected " << xType;
  return success();
}
} // namespace

LogicalResult RouterTopk::verify() {
  if (failed(checkX(*this, getX())))
    return failure();
  auto x = llvm::cast<RankedTensorType>(getX().getType());
  auto router = llvm::cast<WeightType>(getRouter().getType());
  int64_t experts = router.getShape().front();
  return failure(failed(checkWeight(*this, "router", getRouter(), {experts, x.getDimSize(1)},
                                    x.getElementType())) ||
                 failed(checkRoute(*this, getIds().getType(), getWeights().getType(),
                                   getTopKAttr().getInt(), experts)) ||
                 failed(checkLogits(*this, x.getElementType(), getLogitsType())));
}

LogicalResult MoeExperts::verify() {
  if (failed(
          checkExperts(*this, getX(), getW13(), getW2(), getWs13(), getWs2(), getOut().getType())))
    return failure();
  auto ids = llvm::cast<RankedTensorType>(getIds().getType());
  int64_t k = ids.getRank() == 2 ? ids.getDimSize(1) : 0;
  auto w13 = llvm::cast<WeightType>(getW13().getType());
  return checkRoute(*this, ids, getWeights().getType(), k, w13.getShape().front());
}

LogicalResult MoeLayer::verify() {
  auto routing = getRouting();
  bool internal = routing.getMode() == Mode::internal;
  if (internal ? (!getRouter() || getIds() || getWeights())
               : (getRouter() || !getIds() || !getWeights()))
    return emitOpError("router and routed operand groups must match routing mode: ") << routing;
  if (getNumResults() != (internal ? 3u : 1u))
    return emitOpError("invalid result count for routing mode: ") << getNumResults();
  if (failed(checkExperts(*this, getX(), getW13(), getW2(), getWs13(), getWs2(),
                          getResult(0).getType())))
    return failure();
  auto w13 = llvm::cast<WeightType>(getW13().getType());
  int64_t experts = w13.getShape().front();
  if (internal) {
    auto x = llvm::cast<RankedTensorType>(getX().getType());
    if (failed(checkWeight(*this, "router", getRouter(), {experts, x.getDimSize(1)},
                           x.getElementType())) ||
        failed(checkLogits(*this, x.getElementType(), routing.getLogits())))
      return failure();
  }
  return checkRoute(*this, internal ? getResult(1).getType() : getIds().getType(),
                    internal ? getResult(2).getType() : getWeights().getType(), routing.getTopK(),
                    experts);
}
} // namespace heddle::dynamic_graph
