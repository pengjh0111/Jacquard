#include "Probe.h"
#include "jq/Dialect/Graph/Graph.h"
#include "jq/Dialect/Sched/Sched.h"
#include "jq/Dialect/Tile/Tile.h"
#include "jq/Dialect/Warp/Warp.h"
#include "jq/Emit/CudaEmitter.h"
#include "jq/Support/ScheduleFile.h"
#include "jq/Transforms/Passes.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassManager.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/Path.h"

using namespace mlir;

namespace {
namespace cl = llvm::cl;
cl::opt<std::string> source(cl::Positional, cl::Required, cl::desc("INPUT.mlir"));
cl::opt<std::string> target("target", cl::Required, cl::desc("Target YAML file"));
cl::opt<std::string> device("device", cl::Required, cl::desc("Device JSON file"));
cl::opt<std::string> calibration("calibration", cl::Required, cl::desc("Device calibration file"));
cl::opt<std::string> probes("probes", cl::Required, cl::desc("Assembled capability probes"));
cl::opt<std::string> policy("policy", cl::Required, cl::desc("Policy YAML file"));
cl::opt<std::string> ops("ops", cl::Required, cl::desc("Operation registry JSON file"));
cl::opt<std::string> output("out-dir", cl::Required, cl::desc("Output directory"));
cl::opt<bool> runtimeOnly("runtime-only",
                          cl::desc("Update runtime fields of an existing artifact"));
cl::opt<bool> sampleOpening("sample-opening",
                            cl::desc("Build a fixed jq-calibrate opening measurement"));
cl::opt<unsigned> probeSingleRow("probe-single-row", cl::init(0),
                                 cl::desc("Diagnostic frozen-plan single-row phase mask"));
cl::opt<bool> trace("trace", cl::desc("Allocate and emit trace records"));
cl::opt<std::string> schedule("schedule", cl::desc("Schedule overrides"));
cl::opt<bool> dumpIr("dump-ir", cl::desc("Write the IR after each pass"));

} // namespace

int main(int argc, char **argv) {
  if (argc == 3 && llvm::StringRef(argv[1]) == "--probe-kernels") {
    if (auto error = jq::emitProbe(argv[2])) {
      llvm::errs() << "jq-compile: " << llvm::toString(std::move(error)) << "\n";
      return 1;
    }
    return 0;
  }
  if (argc == 2 && llvm::StringRef(argv[1]) == "--print-schedule-schema") {
    llvm::outs() << jq::scheduleSchema();
    return 0;
  }
  if (llvm::is_contained(llvm::ArrayRef(argv + 1, argc - 1), StringRef("--runtime-only"))) {
    for (auto *arg : {&source, &target, &device, &calibration, &probes, &policy, &ops})
      arg->setNumOccurrencesFlag(cl::Optional);
  }
  cl::getRegisteredOptions().erase("debug");
  cl::opt<bool> debug("debug", cl::desc("Emit the debug configuration"));
  cl::ParseCommandLineOptions(argc, argv, "Jacquard MoE compiler\n");
  if (runtimeOnly && probeSingleRow) {
    llvm::errs() << "jq-compile: --probe-single-row=" << probeSingleRow
                 << " requires full compilation\n";
    return 1;
  }
  if (runtimeOnly) {
    if (auto err = jq::updateRuntime(output, schedule)) {
      llvm::errs() << "jq-compile: " << llvm::toString(std::move(err)) << "\n";
      return 1;
    }
    return 0;
  }
  DialectRegistry registry;
  registry.insert<func::FuncDialect, heddle::dynamic_graph::DynamicGraphDialect,
                  heddle::tileview::TileViewDialect, heddle::warp::WarpDialect,
                  heddle::execplan::ExecPlanDialect>();
  MLIRContext context(registry);
  context.loadAllAvailableDialects();
  auto input = parseSourceFile<ModuleOp>(source.getValue(), &context);
  if (!input)
    return 1;

  if (sampleOpening)
    (*input)->setAttr("jq.sample_opening", UnitAttr::get(&context));
  if (!schedule.empty())
    (*input)->setAttr("jq.schedule_file", StringAttr::get(&context, schedule));
  llvm::SmallVector<std::unique_ptr<Pass>> passes;
  jq::AttachSpecsOptions specs;
  specs.target = target;
  specs.device = device;
  specs.policy = policy;
  specs.ops = ops;
  specs.calibration = calibration;
  specs.probes = probes;
  passes.push_back(jq::createAttachSpecs(specs));
  passes.push_back(jq::createGraphNormalize());
  passes.push_back(jq::createGraphLayout());
  passes.push_back(jq::createGraphToTile());
  passes.push_back(jq::createTileEvents());
  passes.push_back(jq::createTileDecompose());
  passes.push_back(jq::createChooseCapabilities());
  jq::TileToWarpOptions lowering;
  lowering.probeSingleRow = probeSingleRow;
  passes.push_back(jq::createTileToWarp(lowering));
  passes.push_back(jq::createWarpWorkers());
  jq::WarpToSchedOptions scheduling;
  scheduling.trace = trace;
  passes.push_back(jq::createWarpToSched(scheduling));
  jq::EmitCudaOptions emission;
  emission.debug = debug;
  emission.outDir = output;
  passes.push_back(jq::createEmitCuda(emission));
  llvm::SmallVector<std::pair<std::string, std::string>> snapshots;
  for (auto [index, pass] : llvm::enumerate(passes)) {
    std::string name = llvm::formatv("{0:02}-{1}.mlir", index + 1, pass->getArgument()).str();
    PassManager manager(&context);
    manager.enableVerifier(true);
    manager.addPass(std::move(pass));
    if (failed(manager.run(*input)))
      return 1;
    if (dumpIr && index + 1 < passes.size()) {
      std::string text;
      llvm::raw_string_ostream stream(text);
      input->print(stream);
      snapshots.emplace_back(std::move(name), std::move(text));
    }
  }
  if (dumpIr) {
    llvm::SmallString<256> dir(output.getValue());
    llvm::sys::path::append(dir, "ir");
    if (auto error = jq::writeArtifacts(dir, snapshots)) {
      llvm::errs() << "jq-compile: " << llvm::toString(std::move(error)) << '\n';
      return 1;
    }
  }
  return 0;
}
