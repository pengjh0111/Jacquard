#include "jq/Emit/CudaEmitter.h"
#include "jq/Dialect/Graph/Graph.h"
#include "jq/Dialect/Sched/Sched.h"
#include "jq/Dialect/Tile/Tile.h"
#include "jq/Dialect/Warp/Warp.h"
#include "jq/Support/IR.h"
#include "jq/Support/Policy.h"
#include "jq/Support/Schema.h"
#include "jq/Transforms/Passes.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/ToolOutputFile.h"
#include <map>

using namespace mlir;
using llvm::StringRef;
namespace json = llvm::json;

namespace jq {
namespace {
using warp::ArgKind;
using Index = std::array<int64_t, 2>;
constexpr int64_t noEvent = 0xffffffff;

struct Task {
  int kind = 0;
  int64_t wait = noEvent, target = 0, notify = noEvent;
  llvm::SmallVector<int64_t> args;
};
struct Family {
  warp::Family ir;
  sched::Phase phase;
  unsigned firstKind;
  int staticIndex;
  bool dynamic() { return phase.getPlacement() == sched::Placement::tile_rr; }
  StringRef name() { return ir.getFamilyName(); }
};

Index range(DictionaryAttr attrs, StringRef name) {
  auto values = attrs.getAs<DenseI64ArrayAttr>(name);
  return {values[0], values[1]};
}

json::Array array(ArrayRef<int64_t> values) {
  json::Array result;
  for (auto value : values)
    result.push_back(value);
  return result;
}

StringRef symbol(DictionaryAttr args, StringRef field) {
  return args.getAs<FlatSymbolRefAttr>(field).getValue();
}

llvm::Expected<std::string> instance(DictionaryAttr op, DictionaryAttr params) {
  auto templ = op.getAs<ArrayAttr>("template");
  std::string type = string(op, "cpp").str();
  if (templ.empty())
    return type;
  type += '<';
  for (auto [i, entry] : llvm::enumerate(templ)) {
    if (i)
      type += ", ";
    auto name = llvm::cast<StringAttr>(entry).getValue();
    if (llvm::is_contained(ArrayRef<StringRef>{"T", schema::BM, schema::BK, "BMw", "N"}, name))
      type += name.str();
    else if (auto value = params ? params.getAs<IntegerAttr>(name) : IntegerAttr{})
      type += std::to_string(value.getInt());
    else
      return llvm::createStringError("jq-emit-cuda: @%s unknown template parameter %s",
                                     string(op, "name").str().c_str(), name.str().c_str());
  }
  return type + ">";
}
StringRef ctype(Type type) {
  if (type.isBF16())
    return "cutlass::bfloat16_t";
  if (type.isF16())
    return "cutlass::half_t";
  return "float";
}

class Emitter {
public:
  Emitter(tile::Layer layer, sched::Kernel kernel, const Policy &policy, bool debug)
      : layer(layer), kernel(kernel), policy(policy), debug(debug), out(artifacts.source),
        dims(layer.getDims()) {}

  llvm::Expected<CudaArtifacts> emit() {
    Block &body = layer.getBody().front();
    auto &schedule = kernel.getBody().front();
    events = (*schedule.getOps<sched::Events>().begin()).getRanges();
    auto work = *schedule.getOps<sched::Workspace>().begin();
    workspace = work.getRanges();
    trace = bool(workspace.get(schema::trace));
    workspaceBytes = work->getAttrOfType<IntegerAttr>("bytes").getInt();
    smem = (*schedule.getOps<sched::Smem>().begin()).getRanges();
    plan = *schedule.getOps<sched::Plan>().begin();
    config = *body.getOps<warp::Config>().begin();
    for (auto role : config.getBody().front().getOps<warp::Role>()) {
      roles.emplace(role.getSymName(), role);
      switch (role.getKind()) {
      case warp::RoleKind::controller:
        controller = role;
        break;
      case warp::RoleKind::compute:
        computeRole = role;
        break;
      case warp::RoleKind::memory:
        loaders.push_back(role);
        break;
      case warp::RoleKind::idle:
        break;
      }
    }
    for (auto channel : body.getOps<warp::Channel>()) {
      channels.emplace(channel.getSymName(), channel);
      if (channel.getFill() == warp::Fill::st_shared)
        taskChannel = channel.getSymName();
      else
        operands.push_back(channel.getSymName());
    }
    if (taskChannel.empty())
      return llvm::createStringError("jq-emit-cuda: missing task channel");
    for (auto buffer : body.getOps<tile::Buffer>()) {
      buffers.emplace(buffer.getSymName(), buffer);
      if (buffer.getKind() == tile::BufferKind::weight)
        weightIndex.emplace(buffer.getSymName(), weightIndex.size());
    }
    for (auto phase : schedule.getOps<sched::Phase>()) {
      auto choices = body.getOps<warp::Family>();
      auto it =
          llvm::find_if(choices, [&](auto f) { return f.getFamilyName() == phase.getFamily(); });
      if (it == choices.end())
        return llvm::createStringError("jq-emit: missing warp family @%s",
                                       phase.getFamily().str().c_str());
      Family family{*it, phase, kindCount,
                    phase.getPlacement() == sched::Placement::static_ ? staticPhases++ : -1};
      kindCount += std::max<size_t>(1, family.ir.getVariants().size());
      families.push_back(family);
    }
    if (kindCount >= UINT16_MAX)
      return llvm::createStringError("jq-emit: task kind count %u exceeds TaskDesc capacity",
                                     kindCount);
    emitPreamble();
    staticTables();
    for (auto &f : families) {
      if (f.dynamic())
        ownerTable(f);
      for (auto program : f.ir.getBody().front().getOps<warp::RoleBody>())
        if (auto error = roleProgram(f, program))
          return error;
    }
    if (trace)
      emitTracePhases();
    emitPut();
    if (auto error = controlLoop())
      return error;
    for (auto role : loaders)
      consumerLoop(role.getSymName());
    consumerLoop(computeRole.getSymName());
    entry();
    makeManifest();
    return std::move(artifacts);
  }

private:
  int64_t dim(StringRef key) { return dims.get(key) ? integer(dims, key) : 0; }
  int64_t index(StringRef event) { return range(events, event)[0]; }
  int64_t offset(StringRef region) { return range(smem, region)[0]; }
  std::string kind(Family &family, int64_t n = 0) {
    auto name = family.name().str();
    return n ? name + "_n" + std::to_string(n) : name;
  }
  unsigned kindFor(Family &family, int64_t len) {
    auto variants = family.ir.getVariants();
    return family.firstKind +
           (variants.empty() ? 0 : llvm::lower_bound(variants, len) - variants.begin());
  }
  std::string arg(Family &f, ArgKind kind, StringRef var = {}) {
    auto args = f.ir.getArgs();
    auto it = llvm::find_if(args, [&](Attribute value) {
      auto a = llvm::cast<warp::ArgAttr>(value);
      return a.getKind() == kind && (kind != ArgKind::var || a.getVar().getValue() == var);
    });
    assert(it != args.end());
    return "d.a[" + std::to_string(it - args.begin()) + "]";
  }

  void emitPreamble() {
    out << "#include \"jq/l1/task_ring.cuh\"\n#include \"jq/l1/counters.cuh\"\n"
           "#include \"jq/l1/rows.cuh\"\n#include \"jq/l0/regs.cuh\"\n#include "
           "\"jq/l0/sync.cuh\"\n";
    if (debug)
      out << "#include \"jq/common/debug.cuh\"\n";
    if (trace)
      out << "#include \"jq/common/trace.cuh\"\n";
    llvm::SetVector<StringRef> headers;
    layer.walk([&](Operation *op) {
      if (llvm::isa<warp::Call, warp::ChainBegin, sched::Plan>(op))
        headers.insert(string(op->getAttrOfType<DictionaryAttr>("registry"), "header"));
    });
    for (const auto &header : headers)
      out << "#include \"" << header << "\"\n";
    out << "\nnamespace jqk {\nusing namespace jq;\nusing T = " << ctype(layer.getDtype()) << ";\n"
        << "constexpr int Threads = " << kernel.getThreads() << ", Grid = " << kernel.getGrid()
        << ";\n";
    for (auto key :
         {schema::H, schema::I, schema::E, schema::K, schema::BM, schema::BK, schema::Nmax,
          schema::Bmax, schema::R, schema::S, schema::G13, schema::G2, schema::G13s, schema::Is})
      out << "constexpr int " << key << " = " << dim(key) << ";\n";
    out << "constexpr int BMw = BM / " << policy.warps.computeWgs << ";\n"
        << "constexpr int ComputeThreads = " << (computeRole.getEnd() - computeRole.getBegin()) * 32
        << ";\n"
        << "constexpr int ComputeStart = " << computeRole.getBegin() * 32 << ";\n"
        << "enum Kind : uint16_t {\n";
    for (auto &f : families) {
      if (f.ir.getVariants().empty())
        out << "  " << kind(f) << " = " << f.firstKind << ",\n";
      for (auto [i, n] : llvm::enumerate(f.ir.getVariants()))
        out << "  " << kind(f, n) << " = " << f.firstKind + i << ",\n";
    }
    out << "  end = " << kindCount << "\n};\n"
        << "__device__ const int kBuckets[] = {";
    llvm::interleaveComma(kernel.getBuckets(), out);
    out << "};\n";

    int64_t barrier = offset(schema::barriers);
    for (auto channel : layer.getBody().front().getOps<warp::Channel>()) {
      auto name = channel.getSymName();
      out << "constexpr int " << name << "Stages = " << channel.getStages() << ";\n"
          << "__device__ __forceinline__ l1::WgRing<" << name << "Stages> " << name
          << "(uint8_t* s) {\n"
          << "  return {s + " << offset(name) << ", " << range(smem, name)[1] / channel.getStages()
          << ", reinterpret_cast<uint64_t*>(s + " << barrier
          << "), reinterpret_cast<uint64_t*>(s + " << barrier + channel.getStages() * 8
          << ")};\n}\n";
      barrier += channel.getStages() * 16;
    }
    out << "struct Context {\n  const KernelParams& p;\n  uint8_t* smem;\n  l1::Counters events;\n"
           "  int lane, warp, wg, batch, valid;\n  const uint32_t* pairs;\n";
    for (auto name : operands)
      out << "  l1::WgRing<" << name << "Stages> " << name << ";\n  PipeState<" << name
          << "Stages> state_" << name << ";\n";
    if (debug)
      out << "  DebugState debug;\n";
    if (trace)
      out << "  TraceWriter trace;\n";
    if (debug || trace)
      out << "  uint32_t seq = 0;\n";
    out << "};\n"
           "__device__ __forceinline__ int min_i(int a, int b) { return a < b ? a : b; }\n"
           "__device__ __forceinline__ int div_up(int a, int b) { return (a + b - 1) / b; }\n";
  }

  void emitTracePhases() {
    out << "__device__ const uint16_t kKindPhase[] = {";
    int phase = 0;
    unsigned index = 0;
    for (auto &node : kernel.getBody().front()) {
      if (llvm::isa<sched::Phase>(node)) {
        auto &family = families[index++];
        for (size_t i = 0; i < std::max<size_t>(1, family.ir.getVariants().size()); ++i)
          out << phase << ", ";
        ++phase;
      } else if (llvm::isa<sched::Plan>(node)) {
        ++phase;
      }
    }
    out << phase << "};\n";
  }

  void emitPut() {
    out << "__device__ __forceinline__ void submit(Context& c, TaskRing<" << taskChannel
        << "Stages>& ring, const "
           "TaskDesc& d) {\n";
    if (debug)
      out << "  c.debug.task = d.kind; c.debug.seq = c.seq;\n";
    out << "  ring.put(d);\n";
    if (debug)
      out << "  ++c.seq;\n";
    out << "}\n";
  }

  template <class Callback>
  void enumerate(Family &f, int64_t bp, unsigned dimension, std::map<StringRef, int64_t> &coord,
                 const Callback &action) {
    if (dimension == f.ir.getDomain().size()) {
      action();
      return;
    }
    auto domain = llvm::cast<tile::VarAttr>(f.ir.getDomain()[dimension]);
    int64_t count;
    switch (domain.getKind()) {
    case tile::ExtentKind::static_:
      count = *domain.getValue();
      break;
    case tile::ExtentKind::token_tasks:
      count = llvm::divideCeil(bp, *domain.getValue());
      break;
    case tile::ExtentKind::token_blocks:
      count = llvm::divideCeil(bp, dim(schema::Nmax));
      break;
    case tile::ExtentKind::chains:
      llvm_unreachable("dynamic domain in static task");
    }
    auto key = domain.getName().getValue();
    for (int64_t i = 0; i < count; ++i) {
      coord[key] = i;
      enumerate(f, bp, dimension + 1, coord, action);
    }
  }

  int64_t staticOffset(tile::IndexAttr rows, const std::map<StringRef, int64_t> &coord,
                       int64_t t0) {
    if (!rows)
      return 0;
    if (rows.getKind() == tile::IndexKind::block_of)
      return t0 / dim(schema::Nmax);
    return coord.at(rows.getVar().getValue());
  }

  Task staticTask(Family &f, int64_t bp, std::map<StringRef, int64_t> &coord) {
    Task task;
    int64_t t0 = 0, len = 0, count = 0, kb0 = 0, nkb = 0;
    for (auto var : f.ir.getDomain().getAsRange<tile::VarAttr>()) {
      auto value = coord.at(var.getName().getValue());
      if (var.getKind() == tile::ExtentKind::token_tasks) {
        t0 = value * *var.getValue();
        count = std::min(*var.getValue(), bp - t0);
      } else if (var.getKind() == tile::ExtentKind::token_blocks)
        len = std::min(dim(schema::Nmax), bp - value * dim(schema::Nmax));
    }
    f.ir.walk([&](warp::ForK loop) {
      auto range = loop.getKRange();
      if (range.getKind() == tile::KRangeKind::split) {
        kb0 = coord.at(range.getVar().getValue()) * *range.getSize();
        nkb = std::min(*range.getSize(), int64_t(loop.getBlocks()) - kb0);
      }
      return WalkResult::interrupt();
    });
    task.kind = kindFor(f, len);
    for (auto a : f.ir.getArgs().getAsRange<warp::ArgAttr>()) {
      switch (a.getKind()) {
      case ArgKind::var:
        task.args.push_back(coord.at(a.getVar().getValue()));
        break;
      case ArgKind::len:
        task.args.push_back(len);
        break;
      case ArgKind::t0:
        task.args.push_back(t0);
        break;
      case ArgKind::count:
        task.args.push_back(count);
        break;
      case ArgKind::kb0:
        task.args.push_back(kb0);
        break;
      case ArgKind::nkb:
        task.args.push_back(nkb);
        break;
      case ArgKind::slot0:
        llvm_unreachable("CSR argument in static domain");
      }
    }
    f.ir.walk([&](warp::WaitEvent wait) {
      auto target = wait.getTarget();
      if (target.getKind() == tile::CountKind::per_pair)
        return;
      auto rows = wait.getIndexAttr();
      task.wait = index(wait.getEvent()) + staticOffset(rows, coord, t0);
      task.target = target.getKind() == tile::CountKind::token_tasks
                        ? llvm::divideCeil(bp, target.getValue())
                        : target.getValue();
    });
    f.ir.walk([&](warp::Notify notify) {
      auto rows = notify.getIndexAttr();
      if (!rows || rows.getKind() == tile::IndexKind::var)
        task.notify = index(notify.getEvent()) + staticOffset(rows, coord, t0);
    });
    return task;
  }

  void staticTables() {
    int64_t grid = kernel.getGrid();
    out << "__device__ const TaskDesc kStaticTasks[] = {\n";
    std::vector<std::vector<std::vector<Index>>> indices;
    int64_t position = 0;
    for (auto bp : kernel.getBuckets()) {
      auto &phases = indices.emplace_back();
      int64_t id = 0;
      for (auto &f : families) {
        if (f.dynamic())
          continue;
        std::vector<std::vector<Task>> buckets(grid);
        std::map<StringRef, int64_t> coord;
        enumerate(f, bp, 0, coord,
                  [&] { buckets[id++ % grid].push_back(staticTask(f, bp, coord)); });
        auto &ranges = phases.emplace_back();
        for (const auto &local : buckets) {
          ranges.push_back({position, static_cast<int64_t>(local.size())});
          for (const auto &task : local) {
            out << "  {" << task.kind << ", 0, " << task.wait << "u, " << task.target << ", "
                << task.notify << "u, {";
            llvm::interleaveComma(task.args, out);
            out << "}},\n";
            ++position;
          }
        }
      }
    }
    out << "};\n__device__ const int kStaticIndex[" << kernel.getBuckets().size() << "]["
        << staticPhases << "][Grid][2] = {\n";
    for (const auto &bucket : indices) {
      out << "  {\n";
      for (const auto &phase : bucket) {
        out << "    {";
        llvm::interleaveComma(phase, out,
                              [&](Index x) { out << '{' << x[0] << ',' << x[1] << '}'; });
        out << "},\n";
      }
      out << "  },\n";
    }
    out << "};\n";
  }

  static SmallVector<tile::VarAttr> staticVars(Family &f) {
    SmallVector<tile::VarAttr> vars;
    for (auto var : f.ir.getDomain().getAsRange<tile::VarAttr>())
      if (var.getKind() == tile::ExtentKind::static_)
        vars.push_back(var);
    return vars;
  }
  void ownerTable(Family &f) {
    int64_t grid = kernel.getGrid(), total = 1;
    auto vars = staticVars(f);
    for (auto v : vars)
      total *= *v.getValue();
    std::vector<std::vector<uint32_t>> tiles(grid);
    for (int64_t id = 0; id < total; ++id) {
      auto remaining = id;
      uint32_t packed = 0;
      for (auto [i, v] : llvm::enumerate(llvm::reverse(vars))) {
        packed |= uint32_t(remaining % *v.getValue()) << (16 * i);
        remaining /= *v.getValue();
      }
      tiles[id % grid].push_back(packed);
    }
    out << "__device__ const uint32_t kOwner_" << f.name() << "[] = {\n";
    std::vector<Index> indices;
    int64_t position = 0;
    for (const auto &local : tiles) {
      indices.push_back({position, static_cast<int64_t>(local.size())});
      for (auto packed : local) {
        out << packed << "u, ";
        ++position;
      }
      if (!local.empty())
        out << '\n';
    }
    out << "};\n__device__ const int kOwnerIndex_" << f.name() << "[Grid][2] = {";
    llvm::interleaveComma(indices, out, [&](Index x) { out << '{' << x[0] << ',' << x[1] << '}'; });
    out << "};\n";
  }

  std::string data(StringRef name, StringRef type) {
    if (auto abi = buffers.at(name).getAbi()) {
      auto qualifier = buffers.at(name).getKind() == tile::BufferKind::input ? "const " : "";
      return (llvm::Twine("static_cast<") + qualifier + type + "*>(c.p." +
              tile::stringifyAbi(*abi) + ")")
          .str();
    }
    return ("reinterpret_cast<" + type + "*>(c.p.workspace + " +
            llvm::Twine(range(workspace, name)[0]) + ")")
        .str();
  }
  std::string rows(Family &f, tile::RowsAttr row) {
    auto name = row.getKind();
    if (name == tile::RowsKind::csr_slots)
      return "CsrSlots{" + arg(f, ArgKind::slot0) + "}";
    if (name == tile::RowsKind::csr_pairs || name == tile::RowsKind::csr_tokens) {
      auto pairs = "CsrPairs{" + arg(f, ArgKind::slot0) + ", c.pairs, K}";
      return name == tile::RowsKind::csr_pairs ? pairs : "CsrTokens{" + pairs + "}";
    }
    auto base = arg(f, ArgKind::var, row.getIndices().front().getValue()) + " * Nmax";
    return name == tile::RowsKind::shared_rows ? "SharedRows{Bmax * K, " + base + "}"
                                               : "Dense{" + base + "}";
  }
  int64_t leading(StringRef buffer) {
    auto dims = buffers.at(buffer).getDims();
    return llvm::cast<IntegerAttr>(dims[dims.size() - 1]).getInt();
  }

  void computeWait(warp::RoleBody body) {
    bool needed = llvm::any_of(body.getBody().front().getOps<warp::WaitEvent>(), [](auto wait) {
      return wait.getTarget().getKind() != tile::CountKind::per_pair;
    });
    if (!needed)
      return;
    if (roles.at(body.getRole()).getKind() == warp::RoleKind::memory)
      out << "  if (c.lane == 0) c.events.wait(d.wait_event, d.wait_target);\n  __syncwarp();\n";
    else
      out << "  if (threadIdx.x == ComputeStart) c.events.wait(d.wait_event, d.wait_target);\n"
             "  l0::named_bar_sync(1, ComputeThreads);\n";
  }

  llvm::Error roleProgram(Family &f, warp::RoleBody body) {
    const auto role = body.getRole();
    if (!f.ir.getVariants().empty())
      out << "template <int N> ";
    out << "__device__ __forceinline__ void " << role << '_' << f.name()
        << "(Context& c, const TaskDesc& d) {\n";
    computeWait(body);
    if (roles.at(role).getKind() == warp::RoleKind::memory) {
      auto &block = body.getBody().front();
      auto k = *block.getOps<warp::ForK>().begin();
      auto call = *k.getBody().front().getOps<warp::Call>().begin();
      auto impl = instance(call.getRegistry(), call.getParams());
      if (!impl)
        return impl.takeError();
      auto args = call.getArgs();
      int64_t blocks = k.getBlocks();
      auto kb0 = k.getKRange().getKind() == tile::KRangeKind::split ? arg(f, ArgKind::kb0) : "0";
      auto count = k.getKRange().getKind() == tile::KRangeKind::split ? arg(f, ArgKind::nkb)
                                                                      : std::to_string(blocks);
      auto exit = *k.getBody().front().getOps<warp::PutExit>().begin();
      auto channel = exit.getChannel();
      auto fill = channels.at(channel).getFill();
      auto micro = string(call.getRegistry(), "implements");
      if (fill == warp::Fill::tma && micro == tile::LoadW::getOperationName()) {
        auto name = symbol(args, "buffer");
        auto row = arg(f, ArgKind::var, string(args, "row_tile")) + " * BM";
        if (auto expert = args.getAs<StringAttr>("expert")) {
          auto shape = buffers.at(name).getDims();
          row += " + " + arg(f, ArgKind::var, expert.getValue()) + " * " +
                 std::to_string(llvm::cast<IntegerAttr>(shape[1]).getInt());
        }
        out << "  if (c.lane != 0) return;\n"
            << "  auto map = c.p.tmaps + c.p.layer * " << weightIndex.size() << " + "
            << weightIndex.at(name) << ";\n"
            << "  for (int i = 0; i < " << count
            << "; ++i) {\n"
               "    c."
            << channel << ".put_enter(c.state_" << channel
            << ");\n"
               "    c."
            << channel << ".put_exit_tx(c.state_" << channel << ", " << *exit.getTxBytes() << ");\n"
            << "    " << *impl << "::issue(c." << channel << ".slot(c.state_" << channel
            << "), map, "
               "c."
            << channel << ".full + c.state_" << channel << ".index, " << row << ", " << kb0
            << " + i);\n"
               "    c.state_"
            << channel << ".advance();\n  }\n";
      } else if (fill == warp::Fill::cp_async && micro == tile::Gather::getOperationName()) {
        auto src = symbol(args, "buffer");
        out << "  CpAsyncPublisher<" << channel << "Stages> publisher{c." << channel << ", {}};\n"
            << "  for (int i = 0; i < " << count
            << "; ++i) {\n"
               "    c."
            << channel << ".put_enter(c.state_" << channel << ");\n"
            << "    " << *impl << "::issue(c." << channel << ".slot(c.state_" << channel << "), "
            << data(src, "T") << ", " << leading(src) << ", "
            << rows(f, args.getAs<tile::RowsAttr>("rows")) << ", " << arg(f, ArgKind::len) << ", "
            << kb0
            << " + i);\n"
               "    publisher.commit(c.state_"
            << channel << ", i == 0, c.lane);\n    c.state_" << channel
            << ".advance();\n  }\n"
               "  publisher.finish(c.lane);\n";
      } else
        return llvm::createStringError("jq-emit-cuda: invalid fill for @%s", channel.str().c_str());
    } else if (roles.at(role).getKind() == warp::RoleKind::compute) {
      if (auto error = compute(f, body))
        return error;
    } else {
      return llvm::createStringError("jq-emit: unsupported role @%s", role.str().c_str());
    }
    out << "}\n";
    return llvm::Error::success();
  }

  llvm::Error compute(Family &f, warp::RoleBody body) {
    auto &ops = body.getBody().front();
    if (!f.ir.getVariants().empty()) {
      auto chain = *ops.getOps<warp::ChainBegin>().begin();
      auto &callRange = body.getBody().front();
      auto call = *callRange.getOps<warp::Call>().begin();
      auto range = *ops.getOps<warp::ForK>().begin();
      auto count = range.getKRange().getKind() == tile::KRangeKind::split
                       ? arg(f, ArgKind::nkb)
                       : std::to_string(range.getBlocks());
      auto mma = instance(chain.getRegistry(), chain.getParams());
      if (!mma)
        return mma.takeError();
      auto step = *range.getBody().front().getOps<warp::ChainStep>().begin();
      auto w = step.getWeights(), a = step.getActs();
      out << "  " << *mma
          << " mma;\n"
             "  PipeState<"
          << w << "Stages> wp;\n  PipeState<" << a << "Stages> ap;\n"
          << "  for (int i = 0; i < " << count
          << "; ++i) {\n"
             "    c."
          << w << ".get_enter(c.state_" << w << ");\n    c." << a << ".get_enter(c.state_" << a
          << ");\n"
             "    mma.step(c."
          << w << ".slot(c.state_" << w
          << ") + c.wg * BMw * BK * sizeof(T), "
             "c."
          << a << ".slot(c.state_" << a
          << "), i == 0);\n"
             "    l0::wgmma_wait<1>();\n    if (i && c.lane == 0) {\n"
             "      c."
          << w << ".get_exit(wp); c." << a
          << ".get_exit(ap);\n    }\n"
             "    wp = c.state_"
          << w << "; ap = c.state_" << a << "; c.state_" << w << ".advance(); c.state_" << a
          << ".advance();\n  }\n"
             "  l0::wgmma_wait<0>();\n  mma.fence_accumulator();\n"
             "  if (c.lane == 0) { c."
          << w << ".get_exit(wp); c." << a << ".get_exit(ap); }\n";
      auto impl = instance(call.getRegistry(), call.getParams());
      if (!impl)
        return impl.takeError();
      auto args = call.getArgs();
      auto dst = symbol(args, "buffer");
      auto micro = string(call.getRegistry(), "implements");
      bool swiglu = micro == schema::swiglu;
      if (!swiglu && micro != schema::identity)
        return llvm::createStringError("jq-emit-cuda: invalid epilogue %s", micro.str().c_str());
      auto ld = leading(dst);
      out << "  " << *impl << "::run(mma.acc, c.wg, " << data(dst, swiglu ? "T" : "float");
      if (auto split = args.getAs<StringAttr>("split"))
        out << " + static_cast<int64_t>(" << arg(f, ArgKind::var, split.getValue()) << ") * Bmax * "
            << ld;
      out << ", " << ld << ", " << rows(f, args.getAs<tile::RowsAttr>("rows")) << ", "
          << arg(f, ArgKind::len) << ", " << arg(f, ArgKind::var, string(args, "col_tile"))
          << (swiglu ? " * (BM / 2)" : " * BM");
      if (!swiglu)
        out << ", " << ld;
      out << ");\n";
    } else {
      auto call = *ops.getOps<warp::Call>().begin();
      auto impl = instance(call.getRegistry(), call.getParams());
      if (!impl)
        return impl.takeError();
      auto args = call.getArgs();
      auto micro = string(call.getRegistry(), "implements");
      out << "  for (int t = c.warp - ComputeStart / jq::warpSize; t < " << arg(f, ArgKind::count)
          << "; t += ComputeThreads / jq::warpSize) {\n    int b = " << arg(f, ArgKind::t0)
          << " + t;\n";
      if (micro == tile::TopkSelect::getOperationName()) {
        out << "    " << *impl << "::run<" << ctype(args.getAs<TypeAttr>("logits_type").getValue())
            << ">(" << data(symbol(args, "partials"), "float") << ", "
            << data(symbol(args, "ids"), "int32_t") << ", "
            << data(symbol(args, "weights"), "float") << ", b, c.batch, c.valid, Bmax, E, K, "
            << integer(args, "splits")
            << (args.getAs<BoolAttr>("renorm").getValue() ? ", true);\n" : ", false);\n");
      } else if (micro == tile::Combine::getOperationName()) {
        auto waits = ops.getOps<warp::WaitEvent>();
        auto tokens = llvm::find_if(waits, [](auto wait) {
          auto idx = wait.getIndexAttr();
          return idx && idx.getKind() == tile::IndexKind::tokens;
        });
        if (tokens == waits.end())
          return llvm::createStringError("jq-emit: missing tokens wait in @%s",
                                         f.name().str().c_str());
        out << "    " << *impl << "::run(" << data(symbol(args, "staging"), "float") << ", "
            << data(symbol(args, "ids"), "int32_t") << ", "
            << data(symbol(args, "weights"), "float") << ", " << data(symbol(args, "out"), "T")
            << ", b, c.batch, c.valid, H, K, G2, " << (args.get("shared") ? "Bmax * K" : "-1")
            << ", c.events, " << index((*tokens).getEvent()) << ");\n";
      } else {
        return llvm::createStringError("jq-emit: unsupported compute call @%s",
                                       call.getCallee().str().c_str());
      }
      out << "  }\n";
    }
    for (auto notify : ops.getOps<warp::Notify>()) {
      out << "  l0::named_bar_sync(1, ComputeThreads);\n";
      auto row = notify.getIndexAttr();
      if (row && row.getKind() == tile::IndexKind::rows) {
        out << "  for (int i = int(threadIdx.x) - ComputeStart; i < " << arg(f, ArgKind::len)
            << "; i += ComputeThreads) {\n"
            << "    int token = " << rows(f, row.getRows()) << ".row(i);\n"
            << "    if (token < c.valid) c.events.notify(" << index(notify.getEvent())
            << " + token);\n  }\n";
      } else {
        out << "  if (threadIdx.x == ComputeStart) c.events.notify(d.notify_event);\n";
      }
    }
    return llvm::Error::success();
  }

  llvm::Error controlLoop() {
    out << "__device__ __forceinline__ void run_" << controller.getSymName() << "(Context& c) {\n"
        << "  TaskRing<" << taskChannel << "Stages> ring{" << taskChannel << "(c.smem), {}};\n"
        << "  const int sm = blockIdx.x;\n"
        << "  auto counts = reinterpret_cast<uint32_t*>(c.smem + " << offset(schema::plan_counts)
        << ");\n"
        << "  auto offsets = reinterpret_cast<uint32_t*>(c.smem + " << offset(schema::plan_offsets)
        << ");\n";
    if (debug)
      out << "  ring.channel.debug = &c.debug;\n"
             "  if (c.valid < 0 || c.valid > c.batch)\n"
             "    c.debug.fail(FailureKind::validTokens, c.p.bucket, c.batch, c.valid, "
             "l0::globaltimer_ns());\n";
    if (trace)
      out << "  ring.channel.waitCycles = &c.trace.waitChannel;\n";
    unsigned realPhase = 0, phaseIndex = 0;
    for (auto &op : kernel.getBody().front()) {
      if (!llvm::isa<sched::Phase, sched::Plan>(op))
        continue;
      if (trace)
        out << "  if (c.lane == 0) c.trace.start();\n";
      if (auto p = llvm::dyn_cast<sched::Plan>(op)) {
        auto ids = data(p.getBuffer(), "int32_t");
        if (auto wait = p.getEventAttr()) {
          auto count = llvm::cast<tile::CountAttr>(*p.getTarget());
          out << "  if (c.lane == 0) c.events.wait(" << index(wait.getValue())
              << ", div_up(c.batch, " << count.getValue() << "));\n  __syncwarp();\n";
        }
        if (debug)
          out << "  for (int pair = c.lane; pair < c.valid * K; pair += jq::warpSize) {\n"
                 "    int id = "
              << ids
              << "[pair];\n"
                 "    if (id < -1 || id >= E)\n"
                 "      c.debug.fail(FailureKind::routeId, pair, E, id, l0::globaltimer_ns());\n  "
                 "}\n";
        auto impl = instance(p.getRegistry(), {});
        if (!impl)
          return impl.takeError();
        out << "  " << *impl << "::run(" << ids << ", c.valid, E, K, counts, offsets, "
            << "reinterpret_cast<uint32_t*>(c.smem + " << offset(schema::plan_pairs) << "));\n";
      } else if (llvm::isa<sched::Phase>(op)) {
        auto &f = families[realPhase++];
        if (!f.dynamic()) {
          out << "  if (c.lane == 0) {\n    auto r = kStaticIndex[c.p.bucket][" << f.staticIndex
              << "][sm];\n    for (int i = 0; i < r[1]; ++i) submit(c, ring, kStaticTasks[r[0] + "
                 "i]);\n  "
                 "}\n";
        } else {
          out << "  if (c.lane == 0) {\n    auto r = kOwnerIndex_" << f.name() << "[sm];\n"
              << "    for (int i = 0; i < r[1]; ++i) {\n      auto tile = kOwner_" << f.name()
              << "[r[0] + i];\n";
          auto vars = staticVars(f);
          for (auto [i, v] : llvm::enumerate(vars))
            out << "      int coord_" << v.getName().getValue() << " = (tile >> "
                << 16 * (vars.size() - 1 - i) << ") & 65535;\n";
          StringRef expert;
          for (auto v : f.ir.getDomain().getAsRange<tile::VarAttr>())
            if (v.getKind() == tile::ExtentKind::chains)
              expert = v.getOf().getValue();
          out << "      int base = offsets[coord_" << expert << "];\n"
              << "      int count = offsets[coord_" << expert
              << " + 1] - base;\n"
                 "      int chains = div_up(count, Nmax);\n      for (int j = 0; j < chains; ++j) "
                 "{\n"
                 "        int len = min_i(Nmax, count - j * Nmax);\n        uint16_t kind;\n";
          for (auto [i, n] : llvm::enumerate(f.ir.getVariants())) {
            if (i + 1 == f.ir.getVariants().size())
              out << (i ? "        else " : "        ") << "kind = " << kind(f, n) << ";\n";
            else
              out << (i ? "        else if" : "        if") << " (len <= " << n
                  << ") kind = " << kind(f, n) << ";\n";
          }
          std::string wait = "kNoEvent", wanted = "0", notify = "kNoEvent";
          f.ir.walk([&](warp::WaitEvent w) {
            wait = std::to_string(index(w.getEvent())) + "u + coord_" +
                   w.getIndexAttr().getVar().getValue().str();
            wanted = std::to_string(w.getTarget().getValue()) + "u * chains";
          });
          f.ir.walk([&](warp::Notify n) {
            auto row = n.getIndexAttr();
            if (row && row.getKind() == tile::IndexKind::var)
              notify = std::to_string(index(n.getEvent())) + "u + coord_" +
                       row.getVar().getValue().str();
          });
          out << "        submit(c, ring, {kind, 0, " << wait << ", " << wanted << ", " << notify
              << ", {";
          llvm::interleaveComma(f.ir.getArgs().getAsRange<warp::ArgAttr>(), out, [&](auto a) {
            switch (a.getKind()) {
            case ArgKind::var:
              out << "coord_" << a.getVar().getValue();
              break;
            case ArgKind::slot0:
              out << "base + j * Nmax";
              break;
            case ArgKind::len:
              out << "len";
              break;
            default:
              llvm_unreachable("static argument in routed task");
            }
          });
          out << "}});\n      }\n    }\n  }\n";
        }
      }
      if (trace)
        out << "  if (c.lane == 0) c.trace.emit(c.warp, 0xffff, " << phaseIndex << ", "
            << phaseIndex << ");\n";
      ++phaseIndex;
    }
    out << "  if (c.lane == 0) submit(c, ring, {Kind::end, kEnd, kNoEvent, 0, kNoEvent, {}});\n}\n";
    return llvm::Error::success();
  }

  void consumerLoop(StringRef role) {
    out << "__device__ __forceinline__ void run_" << role
        << "(Context& c) {\n"
           "  TaskRing<"
        << taskChannel << "Stages> ring{" << taskChannel << "(c.smem), {}};\n";
    if (debug)
      out << "  ring.channel.debug = &c.debug;\n";
    out << "  while (true) {\n    auto d = ring.get(c.lane);\n    if (d.flags & kEnd) return;\n";
    if (debug)
      out << "    c.debug.task = d.kind; c.debug.seq = c.seq;\n";
    if (trace)
      out << "    if (c.lane == 0) c.trace.start();\n";
    out << "    switch (d.kind) {\n";
    for (auto &f : families) {
      if (!llvm::any_of(f.ir.getBody().front().getOps<warp::RoleBody>(),
                        [&](auto body) { return body.getRole() == role; }))
        continue;
      if (f.ir.getVariants().empty())
        out << "    case " << kind(f) << ": " << role << '_' << f.name() << "(c, d); break;\n";
      for (auto n : f.ir.getVariants())
        out << "    case " << kind(f, n) << ": " << role << '_' << f.name() << '<' << n
            << ">(c, d); break;\n";
    }
    out << "    default: break;\n    }\n";
    if (trace)
      out << "    if (c.lane == 0) c.trace.emit(c.warp, d.kind, kKindPhase[d.kind], "
             "c.seq);\n";
    if (debug || trace)
      out << "    ++c.seq;\n";
    out << "  }\n}\n";
  }

  void entry() {
    out << "__device__ __forceinline__ Context makeContext(const KernelParams& p, uint8_t* smem) "
           "{\n"
           "  return {p, smem, {reinterpret_cast<uint32_t*>(p.workspace + "
        << range(workspace, schema::events)[0]
        << ")}, int(threadIdx.x) % jq::warpSize, int(threadIdx.x) / jq::warpSize, "
           "(int(threadIdx.x) - ComputeStart) / threadsPerGroup, kBuckets[p.bucket], "
           "*p.valid_tokens, "
        << "reinterpret_cast<const uint32_t*>(smem + " << offset(schema::plan_pairs) << ")";
    for (auto name : operands)
      out << ", " << name << "(smem), {}";
    out << "};\n}\n"
           "} // namespace jqk\n\nextern \"C\" __global__ void __launch_bounds__(jqk::Threads, 1) "
        << kernel.getSymName()
        << "(const __grid_constant__ jq::KernelParams p) {\n"
           "  using namespace jqk;\n"
        << "  extern __shared__ __align__(" << policy.align.smem
        << ") uint8_t smem[];\n"
           "  if (threadIdx.x == 0) {\n";
    for (auto ch : layer.getBody().front().getOps<warp::Channel>())
      out << "    " << ch.getSymName() << "(smem).init(" << ch.getArrivals() << ");\n";
    out << "    l0::fence_mbar_init();\n  }\n  __syncthreads();\n"
           "  if (threadIdx.x < ComputeStart) {\n";
    auto initializeContext = [&] {
      out << "    auto c = makeContext(p, smem);\n";
      if (debug) {
        out << "    c.debug = {p.debug, " << policy.timeoutMs
            << "ULL * 1000000};\n"
               "    c.events.debug = &c.debug;\n";
        for (auto name : operands)
          out << "    c." << name << ".debug = &c.debug;\n";
      }
      if (trace) {
        out << "    c.trace = {reinterpret_cast<TraceRecord*>(p.workspace + "
            << range(workspace, schema::trace)[0] << ") + (blockIdx.x * "
            << kernel.getThreads() / 32 << " + c.warp) * " << policy.recordsPerWarp + 1 << ", "
            << policy.recordsPerWarp
            << "};\n"
               "    if (c.lane == 0) c.trace.reset();\n"
               "    c.events.waitCycles = &c.trace.waitEvent;\n";
        for (auto name : operands)
          out << "    c." << name << ".waitCycles = &c.trace.waitChannel;\n";
      }
    };
    if (config.getRealloc())
      out << "    l0::regs_dec<" << controller.getRegs() << ">();\n";
    initializeContext();
    out << "    if (c.warp == " << controller.getBegin() << ") run_" << controller.getSymName()
        << "(c);\n";
    for (auto role : loaders)
      out << "    else if (c.warp == " << role.getBegin() << ") run_" << role.getSymName()
          << "(c);\n";
    out << "  } else {\n";
    if (config.getRealloc())
      out << "    l0::regs_inc<" << computeRole.getRegs() << ">();\n";
    initializeContext();
    out << "    run_" << computeRole.getSymName()
        << "(c);\n  }\n"
           "  l1::Counters{reinterpret_cast<uint32_t*>(p.workspace + "
        << range(workspace, schema::events)[0] << ")}.resetLastCTA(" << index(schema::cta_done)
        << ", Grid);\n}\n";
  }

  void makeManifest() {
    json::Array weights, inputs, outputs;
    for (auto buffer : layer.getBody().front().getOps<tile::Buffer>()) {
      if (auto abi = buffer.getAbi())
        (buffer.getKind() == tile::BufferKind::input ? inputs : outputs)
            .push_back(tile::stringifyAbi(*abi));
      if (buffer.getKind() != tile::BufferKind::weight)
        continue;
      llvm::SmallVector<int64_t> shape;
      for (auto size : buffer.getDims())
        shape.push_back(llvm::cast<IntegerAttr>(size).getInt());
      auto layout = llvm::cast<graph::LayoutAttr>(*buffer.getLayout());
      int64_t rows = shape[0] * (shape.size() == 3 ? shape[1] : 1);
      json::Object entry{{"name", buffer.getSymName()},
                         {"param", *buffer.getParam()},
                         {"shape", array(shape)},
                         {"layout", graph::stringifyLayoutKind(layout.getKind())},
                         {"tma", json::Object{{"rows", rows},
                                              {"cols", shape.back()},
                                              {"box", array({dim(schema::BK), dim(schema::BM)})}}}};
      if (auto group = layout.getGroup())
        entry["group"] = *group;
      weights.push_back(std::move(entry));
    }
    auto eventRange = range(workspace, schema::events);
    json::Value traceRange = nullptr;
    if (trace) {
      auto layout = range(workspace, schema::trace);
      traceRange = json::Array{layout[0], layout[1]};
    }
    json::Array taskKinds;
    for (auto &f : families) {
      if (f.ir.getVariants().empty())
        taskKinds.push_back(
            json::Object{{"id", f.firstKind}, {"family", f.name()}, {"n", nullptr}});
      for (auto [i, n] : llvm::enumerate(f.ir.getVariants()))
        taskKinds.push_back(json::Object{{"id", f.firstKind + i}, {"family", f.name()}, {"n", n}});
    }
    taskKinds.push_back(json::Object{{"id", kindCount}, {"family", "end"}, {"n", nullptr}});

    json::Array roleTable, phases;
    for (auto role : config.getBody().front().getOps<warp::Role>())
      roleTable.push_back(json::Object{{"name", role.getSymName()},
                                       {"kind", warp::stringifyRoleKind(role.getKind())},
                                       {"warps", json::Array{role.getBegin(), role.getEnd()}},
                                       {"regs", role.getRegs()}});
    for (auto &node : kernel.getBody().front()) {
      if (auto phase = llvm::dyn_cast<sched::Phase>(node))
        phases.push_back(
            json::Object{{"index", phases.size()},
                         {"kind", "family"},
                         {"family", phase.getFamily()},
                         {"placement", sched::stringifyPlacement(phase.getPlacement())}});
      else if (llvm::isa<sched::Plan>(node))
        phases.push_back(json::Object{{"index", phases.size()},
                                      {"kind", "plan"},
                                      {"family", nullptr},
                                      {"placement", nullptr}});
    }
    json::Object manifest{
        {"kernel", json::Object{{"name", kernel.getSymName()},
                                {"cubin", "kernel.cubin"},
                                {"grid", kernel.getGrid()},
                                {"threads", kernel.getThreads()},
                                {"smem_bytes", kernel.getSmemBytes()},
                                {"cooperative", true}}},
        {"target",
         json::Object{{"name", kernel.getTargetName()}, {"nvcc_arch", kernel.getNvccArch()}}},
        {"device", json::Object{{"compute_capability", array(kernel.getComputeCapability())},
                                {"num_sms", kernel.getGrid()}}},
        {"layer",
         json::Object{{"hidden", dim(schema::H)},
                      {"intermediate", dim(schema::I)},
                      {"experts", dim(schema::E)},
                      {"top_k", dim(schema::K)},
                      {"dtype", layer.getDtype().isBF16() ? "bf16" : "f16"},
                      {"mode", graph::stringifyMode(layer.getMode())},
                      {"shared_intermediate",
                       dim(schema::Is) ? json::Value(dim(schema::Is)) : json::Value(nullptr)}}},
        {"buckets", array(kernel.getBuckets())},
        {"inputs", std::move(inputs)},
        {"outputs", std::move(outputs)},
        {"weights", std::move(weights)},
        {"task_kinds", std::move(taskKinds)},
        {"roles", std::move(roleTable)},
        {"phases", std::move(phases)},
        {"debug", debug},
        {schema::trace, trace}};
    llvm::raw_string_ostream text(artifacts.manifest);
    json::OStream writer(text, 2);
    writer.object([&] {
      for (auto key : {"kernel", "target", "device", "layer", "buckets", "inputs", "outputs",
                       "weights", "task_kinds", "roles", "phases", "debug", schema::trace.data()})
        writer.attribute(key, *manifest.get(key));
      writer.attributeObject("workspace", [&] {
        writer.attribute("bytes", workspaceBytes);
        writer.attributeObject("buffers", [&] {
          for (auto buffer : layer.getBody().front().getOps<tile::Buffer>())
            if (buffer.getKind() == tile::BufferKind::workspace)
              writer.attribute(buffer.getSymName(), array(range(workspace, buffer.getSymName())));
        });
        writer.attribute(schema::events, json::Array{eventRange[0], eventRange[1] / 4});
        writer.attribute(schema::trace, traceRange);
      });
    });
    text << "\n";
  }

  tile::Layer layer;
  sched::Kernel kernel;
  const Policy &policy;
  bool debug, trace;
  CudaArtifacts artifacts;
  llvm::raw_string_ostream out;
  DictionaryAttr dims, smem, workspace, events;
  sched::Plan plan;
  int64_t workspaceBytes;
  warp::Config config;
  warp::Role controller, computeRole;
  SmallVector<warp::Role> loaders;
  StringRef taskChannel;
  SmallVector<StringRef> operands;
  std::map<StringRef, warp::Role> roles;
  std::map<StringRef, warp::Channel> channels;
  std::map<StringRef, tile::Buffer> buffers;
  std::map<StringRef, unsigned> weightIndex;
  llvm::SmallVector<Family> families;
  unsigned kindCount = 0;
  int staticPhases = 0;
};
} // namespace

llvm::Expected<CudaArtifacts> emitObjects(tile::Layer, const Policy &, bool);
llvm::Expected<CudaArtifacts> emitCuda(ModuleOp module, bool debug) {
  auto policy = Policy::read(module->getAttrOfType<DictionaryAttr>("jq.policy"), "jq.policy");
  if (!policy)
    return policy.takeError();
  auto layers = module.getOps<tile::Layer>();
  if (!llvm::hasSingleElement(layers))
    return llvm::createStringError("jq-emit: expected a single jq_tile.layer");
  auto layer = *layers.begin();
  if (!layer.getOps<tile::Contract>().empty())
    return emitObjects(layer, *policy, debug);
  auto kernels = layer.getBody().front().getOps<sched::Kernel>();
  if (!llvm::hasSingleElement(kernels))
    return llvm::createStringError("jq-emit: expected a single jq_sched.kernel");
  return Emitter(layer, *kernels.begin(), *policy, debug).emit();
}
llvm::Error writeArtifacts(llvm::StringRef directory,
                           llvm::ArrayRef<std::pair<std::string, std::string>> files) {
  if (auto error = llvm::sys::fs::create_directories(directory))
    return llvm::createFileError(directory, error);
  llvm::SmallVector<std::unique_ptr<llvm::ToolOutputFile>> pending;
  for (const auto &[name, text] : files) {
    llvm::SmallString<256> path(directory);
    llvm::sys::path::append(path, name);
    std::error_code error;
    auto &file = pending.emplace_back(
        std::make_unique<llvm::ToolOutputFile>(path, error, llvm::sys::fs::OF_Text));
    if (error)
      return llvm::createFileError(path, error);
    file->os() << text;
    file->os().flush();
    if (file->os().has_error()) {
      error = file->os().error();
      file->os().clear_error();
      return llvm::createFileError(path, error);
    }
  }
  for (auto &file : pending)
    file->keep();
  return llvm::Error::success();
}

#define GEN_PASS_DEF_EMITCUDA
#include "jq/Transforms/Passes.h.inc"
namespace {
struct EmitCuda : impl::EmitCudaBase<EmitCuda> {
  using Base::Base;
  void runOnOperation() override {
    if (outDir.getValue().empty()) {
      getOperation().emitError("jq-emit-cuda: missing required out-dir");
      return signalPassFailure();
    }
    auto artifacts = emitCuda(getOperation(), debug);
    if (!artifacts) {
      getOperation().emitError() << llvm::toString(artifacts.takeError());
      return signalPassFailure();
    }
    if (auto error = writeArtifacts(outDir.getValue(),
                                    {{"kernel.cu", std::move(artifacts->source)},
                                     {"manifest.json", std::move(artifacts->manifest)}})) {
      getOperation().emitError() << "jq-emit-cuda: " << llvm::toString(std::move(error));
      signalPassFailure();
    }
  }
};
} // namespace
} // namespace jq
