#include "jq/Dialect/Sched/Sched.h"
#include "jq/Dialect/Warp/Warp.h"
#include "jq/Transforms/Passes.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassManager.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/JSON.h"
using namespace mlir;
namespace cl = llvm::cl;
static llvm::json::Value json(Attribute attr) {
  if (auto i = dyn_cast<IntegerAttr>(attr))
    return i.getInt();
  if (auto s = dyn_cast<StringAttr>(attr))
    return s.str();
  if (auto list = dyn_cast<ArrayAttr>(attr)) {
    llvm::json::Array a;
    for (auto v : list)
      a.push_back(json(v));
    return a;
  }
  llvm::json::Object d;
  for (auto field : cast<DictionaryAttr>(attr))
    d[field.getName().strref()] = json(field.getValue());
  return d;
}
int main(int argc, char **argv) {
  cl::opt<std::string> input(cl::Positional, cl::Required), gpu("gpu", cl::Required), link("link"),
      tile("tile"), schedule("schedule"), ops("ops", cl::Required), out("output", cl::Required);
  cl::opt<int> sms("sms", cl::Required), ranks("ranks", cl::init(1));
  cl::ParseCommandLineOptions(argc, argv, "Jacquard layer compiler\n");
  DialectRegistry registry;
  registry.insert<heddle::tileview::TileViewDialect, heddle::dynamic_graph::DynamicGraphDialect,
                  heddle::warp::WarpDialect, heddle::execplan::ExecPlanDialect, func::FuncDialect,
                  arith::ArithDialect, math::MathDialect>();
  MLIRContext ctx(registry);
  auto m = parseSourceFile<ModuleOp>(input, &ctx);
  if (!m)
    return 1;
  PassManager pm(&ctx);
  pm.addPass(jq::createAttachSpecs({gpu, link, sms, ranks}));
  pm.addPass(jq::createGraphToTile());
  pm.addPass(jq::createTileDecompose({ops, tile}));
  pm.addPass(jq::createTileEvents());
  pm.addPass(jq::createTileToWarp({schedule}));
  pm.addPass(jq::createCheckSchedule({ops}));
  pm.addPass(jq::createWarpToSched());
  pm.addPass(jq::createEmitCuda({out}));
  if (failed(pm.run(*m)))
    return 1;
  auto plan = *m->getOps<heddle::execplan::Plan>().begin();
  llvm::outs() << json(plan.getLayout()) << "\n";
}
