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
  pm.addPass(jq::createTileDecompose({tile}));
  pm.addPass(jq::createTileEvents());
  pm.addPass(jq::createTileToWarp({schedule}));
  pm.addPass(jq::createCheckSchedule({ops}));
  pm.addPass(jq::createWarpToSched());
  pm.addPass(jq::createEmitCuda({out}));
  if (failed(pm.run(*m)))
    return 1;
  llvm::json::Object layout;
  auto plan = *m->getOps<heddle::execplan::Plan>().begin();
  for (auto field : plan.getLayout())
    layout[field.getName().strref()] = cast<IntegerAttr>(field.getValue()).getInt();
  llvm::outs() << llvm::json::Value(std::move(layout)) << "\n";
}
