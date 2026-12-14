#include "jq/Dialect/Warp/Warp.h"
#include "jq/Support/Derived.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/DialectImplementation.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/TypeSwitch.h"

using namespace mlir;

#include "jq/Dialect/Warp/WarpDialect.cpp.inc"
#include "jq/Dialect/Warp/WarpEnums.cpp.inc"
#define GET_ATTRDEF_CLASSES
#include "jq/Dialect/Warp/WarpAttrs.cpp.inc"
namespace jq::warp {
using tile::parseDomain;
using tile::parseIndex;
using tile::parseKRange;
using tile::printDomain;
using tile::printIndex;
using tile::printKRange;

LogicalResult ArgAttr::verify(llvm::function_ref<InFlightDiagnostic()> emit, ArgKind kind,
                              StringAttr var) {
  if ((kind == ArgKind::var) != bool(var))
    return emit() << "jq_warp.arg: variable required only for var, got " << stringifyArgKind(kind);
  return success();
}

static ParseResult parseArgs(AsmParser &p, ArrayAttr &args) {
  SmallVector<Attribute> values;
  if (p.parseCommaSeparatedList(AsmParser::Delimiter::Paren, [&]() -> ParseResult {
        auto kind = FieldParser<ArgKind>::parse(p);
        if (failed(kind))
          return failure();
        StringAttr name;
        if (*kind == ArgKind::var) {
          StringRef word;
          if (p.parseLParen() || p.parseKeyword(&word) || p.parseRParen())
            return failure();
          name = p.getBuilder().getStringAttr(word);
        }
        values.push_back(ArgAttr::get(p.getContext(), *kind, name));
        return success();
      }))
    return failure();
  args = p.getBuilder().getArrayAttr(values);
  return success();
}
static void printArgs(AsmPrinter &p, Operation *, ArrayAttr args) {
  p << "(";
  llvm::interleaveComma(args.getAsRange<ArgAttr>(), p, [&](ArgAttr arg) {
    p << stringifyArgKind(arg.getKind());
    if (arg.getVar())
      p << "(" << arg.getVar().getValue() << ")";
  });
  p << ")";
}
} // namespace jq::warp
#define GET_OP_CLASSES
#include "jq/Dialect/Warp/WarpOps.cpp.inc"

namespace jq::warp {
void JqWarpDialect::initialize() {
  addAttributes<
#define GET_ATTRDEF_LIST
#include "jq/Dialect/Warp/WarpAttrs.cpp.inc"
      >();
  addOperations<
#define GET_OP_LIST
#include "jq/Dialect/Warp/WarpOps.cpp.inc"
      >();
}

LogicalResult Config::verify() {
  auto module = (*this)->getParentOfType<ModuleOp>();
  auto target = TargetSpec::read(module->getAttrOfType<DictionaryAttr>("jq.target"), "jq.target");
  if (!target)
    return emitOpError() << llvm::toString(target.takeError());
  int64_t covered = 0, total = 0;
  llvm::SmallVector<int64_t> perWarp;
  unsigned controllers = 0, computes = 0;
  llvm::StringMap<unsigned> counts;
  for (auto role : getBody().front().getOps<Role>()) {
    auto kind = role.getKind();
    if (role.getBegin() != covered || role.getEnd() <= role.getBegin() ||
        role.getEnd() > getWarps())
      return role.emitOpError("invalid warp interval: ")
             << role.getBegin() << ", " << role.getEnd();
    auto count = role.getEnd() - role.getBegin();
    counts[role.getSymName()] = count;
    if (kind == RoleKind::controller)
      ++controllers;
    if (kind == RoleKind::compute) {
      ++computes;
      if (role.getBegin() % warpsPerGroup || count % warpsPerGroup)
        return role.emitOpError("compute requires whole aligned warpgroups, got ")
               << role.getBegin() << ", " << role.getEnd();
    }
    if ((kind == RoleKind::controller || kind == RoleKind::memory) && count != 1)
      return role.emitOpError("expected one warp for ")
             << stringifyRoleKind(kind) << ", got " << count;
    auto regs = static_cast<int64_t>(role.getRegs());
    if (regs < 1 || (target->has({"regs.realloc"}) && !target->regs.realloc->contains(regs)))
      return role.emitOpError("invalid register allocation: ") << regs;
    for (auto warp = role.getBegin(); warp < role.getEnd(); ++warp) {
      if (warp % warpsPerGroup && !perWarp.empty() && regs != perWarp.back())
        return role.emitOpError("warpgroup has inconsistent register allocation: ") << regs;
      perWarp.push_back(regs);
    }
    total += regs * warpSize * (role.getEnd() - role.getBegin());
    covered = role.getEnd();
  }
  if (controllers != 1 || computes != 1)
    return emitOpError("expected one controller and one compute role, got ")
           << controllers << ", " << computes;
  for (auto channel : (*this)->getBlock()->getOps<Channel>()) {
    if (!counts.contains(channel.getProducer()))
      return channel.emitOpError("unknown producer @") << channel.getProducer();
    unsigned expected = 0;
    for (auto entry : channel.getConsumers()) {
      auto ref = llvm::dyn_cast<FlatSymbolRefAttr>(entry);
      if (!ref || !counts.contains(ref.getValue()))
        return channel.emitOpError("unknown consumer ") << entry;
      expected += counts.lookup(ref.getValue());
    }
    if (expected != channel.getArrivals())
      return channel.emitOpError("expected arrivals ")
             << expected << ", got " << channel.getArrivals();
  }
  if (covered != getWarps() || covered % warpsPerGroup != 0 || total > target->regs.filePerSm)
    return emitOpError("invalid configuration: ") << covered << " warps, " << total << " registers";
  return success();
}

LogicalResult Channel::verify() {
  if (getStages() < 1 || getSlotBytes() < 1 || getArrivals() < 1 || getConsumers().empty())
    return emitOpError("invalid channel capacity or arrivals");
  return success();
}
} // namespace jq::warp
