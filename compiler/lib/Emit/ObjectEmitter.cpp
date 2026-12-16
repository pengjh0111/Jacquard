#include "RoleLoops.h"
#include "jq/Dialect/Sched/Sched.h"
#include "jq/Dialect/Warp/Warp.h"
#include "jq/Emit/CudaEmitter.h"
#include "jq/Support/Schedule.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/raw_ostream.h"

using namespace mlir;
namespace json = llvm::json;
namespace jq {
namespace {
using namespace warp;
constexpr StringLiteral markers[] = {
    "x_ready",  "logits_done", "ids_visible",     "plan_done",    "first_weight",
    "last_w13", "h_ready",     "first_w2_weight", "last_w2",      "combine_done",
    "entry",    "plan_start",  "claim_start",     "claim_ticket", "worker_forecast"};
StringRef typeName(Type t) {
  if (t.isBF16())
    return "cutlass::bfloat16_t";
  if (t.isF16())
    return "cutlass::half_t";
  return "float";
}
json::Array array(ArrayRef<int64_t> v) {
  json::Array a;
  for (auto x : v)
    a.push_back(x);
  return a;
}
int64_t offset(DictionaryAttr ranges, StringRef field) {
  auto attr = ranges.getAs<DenseI64ArrayAttr>(field);
  return attr ? attr[0] : -1;
}
struct Generator {
  tile::Layer layer;
  Schedule common;
  CudaArtifacts result;
  llvm::raw_string_ostream out;
  llvm::StringMap<DictionaryAttr> ops;
  llvm::StringMap<int> weights;
  json::Array launches;
  int64_t mapHeights = 0;
  int64_t bytes = 0;
  DictionaryAttr workspace;
  Generator(tile::Layer layer)
      : layer(layer),
        common(Schedule::read((*layer.getOps<warp::Config>().begin()).getChoicesAttr())),
        out(result.source) {
    auto entries = layer->getParentOfType<ModuleOp>()->getAttrOfType<ArrayAttr>("jq.ops");
    for (auto entry : entries.getAsRange<DictionaryAttr>())
      ops[string(entry, "name")] = entry;
    int i = 0;
    for (auto buf : layer.getOps<tile::Buffer>())
      if (buf.getKind() == tile::BufferKind::weight)
        weights[buf.getSymName()] = i++;
  }
  int64_t dim(StringRef key) {
    auto v = layer.getDims().getAs<IntegerAttr>(key);
    return v ? v.getInt() : 0;
  }
  int id(tile::Contract c) {
    return std::distance(layer.getBody().front().begin(), c->getIterator());
  }
  void constant(StringRef key, int64_t value) {
    out << "inline constexpr int " << key << " = " << value << ";\n";
  }
  void integers(StringRef name, ArrayRef<int64_t> v) {
    out << "__device__ const int " << name << "[] = {";
    llvm::interleaveComma(v, out);
    out << "};\n";
  }
  llvm::Error preamble() {
    llvm::SetVector<StringRef> headers;
    for (auto config : layer.getOps<Config>()) {
      for (auto &op : config.getBody().front()) {
        if (auto impl = op.getAttrOfType<FlatSymbolRefAttr>("impl")) {
          auto item = ops.lookup(impl.getValue());
          if (!item)
            return llvm::createStringError("unknown implementation @%s",
                                           impl.getValue().str().c_str());
          headers.insert(string(item, "header"));
        }
      }
    }
    out << "#include <jq/common/trace.cuh>\n#include <jq/l0/regs.cuh>\n#include "
           "<jq/l0/control.cuh>\n"
           "#include <jq/l0/cluster.cuh>\n#include <jq/l0/bulk.cuh>\n#include <jq/l0/policy.cuh>\n";
    for (auto header : headers)
      out << "#include <" << header << ">\n";
    out << "#define JQ_DEVICE __device__ __forceinline__\nnamespace jq::generated {\n";
    out << "using T = " << typeName(layer.getDtype()) << ";\n";
    for (auto key : {schema::H, schema::I, schema::E, schema::K, schema::Is})
      constant(key, dim(key));
    constant("BMax", dim(schema::Bmax));
    constant("Internal", layer.getMode() == graph::Mode::internal);
    constant("Shared", dim(schema::Is) > 0);
    constant("NumWeights", weights.size());
    for (auto cfg : layer.getOps<Config>())
      mapHeights = std::max(mapHeights, Schedule::read(cfg.getChoicesAttr()).width);
    constant("MapHeights", mapHeights);
    constant("WeightBase", mapHeights * (1 + (dim(schema::Is) > 0)));
    constant("Marker", 0xff00);
    constant("TraceCapacity", common.recordsPerWarp);
    out << "inline constexpr uint64_t Timeout = " << common.timeoutMs * 1000000 << "ull;\n";
    out << "struct Entry {int wg; l1::Command cmd;};\n";
    out << "JQ_DEVICE int weightIndex(int line){switch(line){\n";
    for (auto c : layer.getOps<tile::Contract>())
      out << "case " << id(c) << ":return " << weights.lookup(c.getWeights()) << ";\n";
    out << "default:__builtin_unreachable();}}\n";
    return llvm::Error::success();
  }
  llvm::Error bind(StringRef name, StringRef impl, DictionaryAttr params = {}) {
    auto op = ops.lookup(impl);
    auto names = op.getAs<ArrayAttr>("template");
    std::string arguments;
    llvm::raw_string_ostream s(arguments);
    bool width = false, stages = false;
    for (auto [i, entry] : llvm::enumerate(names)) {
      if (i)
        s << ", ";
      auto key = cast<StringAttr>(entry).getValue();
      if (llvm::is_contained(
              ArrayRef<StringRef>{"T", "M", "S", "N", "Rows", "PageK", "BK", "BMw", "Stages"},
              key)) {
        s << key;
        width |= key == StringRef("N");
        stages |= key == StringRef("Stages");
      } else if (auto v = params ? params.getAs<IntegerAttr>(key) : IntegerAttr{})
        s << v.getInt();
      else
        return llvm::createStringError("unknown template parameter %s for @%s", key.str().c_str(),
                                       impl.str().c_str());
    }
    if (width)
      out << "template<int N> ";
    if (stages)
      out << "template<int Stages> ";
    out << "using " << name << " = " << string(op, "cpp");
    if (!names.empty())
      out << "<" << arguments << ">";
    out << ";\n";
    return llvm::Error::success();
  }
  int64_t runtimeStart = 0;
  llvm::Error variant(sched::Kernel kernel, Config cfg) {
    auto g = Schedule::read(cfg.getChoicesAttr());
    auto layout = *kernel.getOps<sched::Workspace>().begin();
    workspace = layout.getRanges();
    bytes = std::max(bytes, layout->getAttrOfType<IntegerAttr>("bytes").getInt());
    auto smem = (*kernel.getOps<sched::Smem>().begin()).getRanges();
    auto events = (*kernel.getOps<sched::Events>().begin()).getRanges();
    auto planning = *kernel.getOps<sched::Planning>().begin();
    auto table = *kernel.getOps<sched::Table>().begin();
    out << "namespace b" << g.batch << " {\n";
    constant("B", g.batch);
    constant("Grid", g.grid);
    constant("ClusterSize", g.cluster);
    constant("Width", g.width);
    constant("M", g.m);
    constant("BMw", g.m);
    constant("S", g.states);
    constant("Rows", g.rows());
    constant("BK", g.panel);
    constant("PageK", g.pageK);
    constant("Pair", g.pair);
    constant("Groups", g.groups);
    constant("ActRings", g.actRings());
    constant("Depth", g.depth);
    constant("Inflight", g.inflight);
    constant("ResidentUp", offset(smem, "resident_up"));
    constant("ResidentDown", offset(smem, "resident_down"));
    constant("ActDepth", g.actDepth);
    constant("WeightBytes", g.weightBytes());
    constant("ActBytes", g.actBytes());
    constant("Capacity", g.capacity);
    constant("CommandBase", offset(workspace, "commands"));
    constant("WeightFillBase", offset(workspace, "weight_fills"));
    constant("ActFillBase", offset(workspace, "act_fills"));
    constant("PlanStride", kernel.getSmemBytes());
    constant("SelectTokens", g.selectTokens);
    constant("CombineTokens", g.combineTokens);
    constant("Replica", g.replica);
    constant("Splits", g.splits);
    constant("Warps", cfg.getWarps());
    constant("Events", offset(workspace, schema::events));
    constant("Trace", offset(workspace, schema::trace));
    constant("Cuts", g.cuts);
    constant("RuntimeWords", g.runtimeBytes() / 4);
    constant("RuntimeStart", runtimeStart);
    runtimeStart += g.runtimeBytes() / 4;
    constant("RtMerged", Schedule::Merged);
    constant("ClaimCounter", offset(events, "claim_counter"));
    constant("Tickets", offset(workspace, "tickets"));
    constant("Estimates", offset(workspace, "estimates"));
    constant("Pool", offset(smem, "pool"));
    constant("RtPhi", Schedule::PhiUp);
    constant("RtLookahead", Schedule::Lookahead);
    if (!g.claims)
      constant("Claim", -1);
    constant("RtCache", Schedule::Cache);
    constant("RtCost", Schedule::CostRule);
    constant("RtChannels", Schedule::Channels);
    constant("RtCut", Schedule::CutCosts);
    constant("RtCommands", Schedule::UpCommand);
    constant("RtUp", Schedule::UpPrices);
    constant("RtDown", Schedule::DownPrices);
    constant("RtLoad", Schedule::StaticLoad);
    constant("RtCta", Schedule::CtaSnap);
    constant("RtCluster", Schedule::ClusterSnap);
    constant("RtGlobal", Schedule::GlobalSnap);
    constant("RtPush", Schedule::PushLimit);
    constant("RtTemporal", Schedule::Temporal);
    constant("RtFit", Schedule::Fit);
    constant("RtCountDesc", Schedule::CountDesc);
    constant("PrefixPages", g.prefix);
    constant("Seeded", g.seed);
    constant("Ends", offset(smem, "ends"));
    constant("SeedBase", offset(smem, "seeds"));
    constant("SeedBars", offset(smem, "seed_bars"));
    auto assignments = g.seedCount(dim(schema::E));
    if (!g.prefixOwners.empty() && g.seed) {
      integers("seedOwners", g.prefixOwners);
      SmallVector<int64_t> index(dim(schema::E));
      for (auto [i, e] : llvm::enumerate(table.getPrefixTableAttr().asArrayRef()))
        if (e >= 0)
          index[e] = i % assignments;
      integers("seedIndex", index);
      out << "JQ_DEVICE int seedSlot(int e){return seedIndex[e];}\n"
             "JQ_DEVICE const int *seedMap(){return seedOwners;}\n";
    } else {
      out << "JQ_DEVICE int seedSlot(int e){return e/Grid;}\n"
             "JQ_DEVICE const int *seedMap(){return nullptr;}\n";
    }
    constant("SeedDepth", g.seed ? assignments * g.pair * g.prefix : 1);
    constant("Assignments", assignments);
    if (g.prefix)
      integers("seedExperts", table.getPrefixTableAttr().asArrayRef());
    else
      out << "extern __device__ const int seedExperts[];\n";
    if (g.cuts) {
      for (auto buf : layer.getOps<tile::Buffer>())
        if (buf.getKind() == tile::BufferKind::partials)
          constant("PartialBytes", offset(workspace, buf.getSymName()));
      constant("PartialReady", offset(events, schema::partials));

      constant("ReceiveSlots", g.receive);
      constant("ReceiveData", offset(smem, "partial_slots"));
      constant("ReceiveSignals", offset(smem, "signals"));
      if (!g.receive)
        constant("MoveLocal", -1);
      if (!g.receive || g.cluster == 1)
        constant("MoveRemote", -1);
    }
    constant("Done", offset(events, schema::cta_done));
    constant("RouterUnits", planning.getRouterUnits());
    constant("ActWarps", g.actWarps);
    auto event = [&](tile::Goal goal) -> int64_t {
      for (auto d : layer.getOps<tile::Dep>())
        if (d.getGoal() == goal && d.getEventAttr())
          return offset(events, d.getEventAttr().getValue());
      return -1;
    };
    constant("IdsReady", event(tile::Goal::valid_tasks));
    constant("LogitsDone", event(tile::Goal::router_units));
    constant("CombineBase", event(tile::Goal::valid_pairs));
    for (auto item : smem)
      constant(("sh_" + item.getName().strref()).str(),
               cast<DenseI64ArrayAttr>(item.getValue())[0]);
    constant("ReplicaIds", offset(smem, "replica_ids"));
    constant("ReplicaWeights", offset(smem, "replica_weights"));
    json::Array lines;
    int router = -1, sharedUp = -1, sharedDown = -1;
    int64_t logits = -1, sharedHidden = -1, sharedOut = -1;
    for (auto c : layer.getOps<tile::Contract>()) {
      int line = id(c);
      lines.push_back(json::Object{{"id", line},
                                   {"contract", c.getSymName()},
                                   {"rows", llvm::divideCeil(c.getRows(), g.rows())},
                                   {"pages", c.getDepth() / g.pageK},
                                   {"finish", tile::stringifyFinish(c.getEpilogue())},
                                   {"experts", tile::stringifyExperts(c.getExperts())}});
      auto dest = offset(workspace, c.getDest());
      switch (c.getEpilogue()) {
      case tile::Finish::logits:
        router = line;
        logits = dest;
        break;
      case tile::Finish::swiglu:
        if (c.getExperts() == tile::Experts::routed) {
          constant("Up", line);
          constant("Hidden", dest);
        } else {
          sharedUp = line;
          sharedHidden = dest;
        }
        break;
      case tile::Finish::weighted_slot:
        constant("Down", line);
        constant("Slots", dest);
        break;
      case tile::Finish::store_f32:
        sharedDown = line;
        sharedOut = dest;
        break;
      }
    }
    constant("SharedUp", sharedUp);
    constant("SharedDown", sharedDown);
    constant("Router", router);
    constant("SharedOut", sharedOut);
    constant("SharedHidden", sharedHidden);
    constant("Logits", logits);
    for (auto s : layer.getOps<tile::Select>()) {
      out << "using Logit = " << typeName(s.getLogitsDtype()) << ";\n";
      constant("Renorm", s.getRenorm());
    }
    json::Array roles, codes;
    int64_t producers = 0, compute = 0;
    for (auto role : cfg.getOps<Role>()) {
      auto kind = stringifyRoleKind(role.getKind());
      roles.push_back(json::Object{{"name", role.getSymName()},
                                   {"kind", kind},
                                   {"warps", json::Array{role.getBegin(), role.getEnd()}},
                                   {"regs", role.getRegs()}});
      constant(kind.substr(0, 1).upper() + kind.drop_front().str() + "Warp", role.getBegin());
      if (role.getKind() == RoleKind::compute)
        compute = role.getRegs();
      else
        producers = role.getRegs();
    }
    auto ring = *cfg.getOps<Ring>().begin();
    if (auto e = bind("Ring", ring.getImpl()))
      return e;
    bool command = false, fill = false;
    for (auto q : cfg.getOps<Queue>()) {
      bool isCmd = q.getKind() == QueueKind::command;
      bool &seen = isCmd ? command : fill;
      if (!seen)
        if (auto e = bind(isCmd ? "Commands" : "Fills", q.getImpl()))
          return e;
      seen = true;
    }
    ArrayRef<int64_t> widths;
    llvm::SmallDenseSet<StringRef> bound;
    for (auto op : cfg.getOps<Opcode>()) {
      auto kind = op.getAction();
      StringRef label, alias;
      switch (kind) {
      case Action::fill: {
        bool weight = cfg.lookupSymbol<Role>(op.getRole()).getKind() == RoleKind::weight;
        bool rows = !weight && op.getParams().getAs<tile::ActsIndexAttr>("index").getValue() ==
                                   tile::ActsIndex::pair;
        label = weight ? "Load" : rows ? "Contiguous" : "Act";
        alias = weight ? "WeightPage" : rows ? "TmaRows" : "Gather";
        break;
      }
      case Action::step:
        label = "Step";
        alias = "Math";
        widths = op.getVariantsAttr().asArrayRef();
        break;
      case Action::drop:
        label = "Drop";
        break;
      case Action::claim:
        label = "Claim";
        break;
      case Action::end:
        label = "End";
        break;
      case Action::router:
        label = "Dot";
        alias = "Dots";
        break;
      case Action::select:
        label = "Choose";
        alias = "ChooseOp";
        break;
      case Action::plan:
        label = "Plan";
        alias = "Planner";
        break;
      case Action::wait:
        label = "Wait";
        alias = "Counter";
        break;
      case Action::move:
        label = op.getScope() == Scope::cta       ? "MoveLocal"
                : op.getScope() == Scope::cluster ? "MoveRemote"
                                                  : "MoveGlobal";
        break;
      case Action::reduce:
        alias = op.getParams().get("partial") ? "Fixup" : "Combine";
        break;
      case Action::finish:
        for (auto line : cfg.getOps<Line>()) {
          if (line.getFinish() != op.getSymName())
            continue;
          switch (layer.lookupSymbol<tile::Contract>(line.getContract()).getEpilogue()) {
          case tile::Finish::swiglu:
            alias = "Gate";
            break;
          case tile::Finish::weighted_slot:
            alias = "Slot";
            break;
          default:
            alias = "Store";
            break;
          }
        }
        break;
      default:
        return llvm::createStringError("unsupported object action %s",
                                       stringifyAction(kind).str().c_str());
      }
      if (!label.empty())
        constant(label, op.getCode());
      if (!alias.empty() && bound.insert(alias).second)
        if (auto e = bind(alias, op.getImpl(), op.getParams()))
          return e;
      codes.push_back(json::Object{{"id", op.getCode()},
                                   {"name", op.getSymName()},
                                   {"action", stringifyAction(kind)},
                                   {"implementation", op.getImpl()}});
    }
    for (auto line : cfg.getOps<Line>()) {
      auto c = layer.lookupSymbol<tile::Contract>(line.getContract());
      if (c.getExperts() != tile::Experts::routed)
        continue;
      out << "inline constexpr l2::ctrl::Line "
          << (c.getEpilogue() == tile::Finish::swiglu ? "upLine" : "downLine") << "{" << id(c)
          << "," << llvm::divideCeil(c.getRows(), line.getRows()) << "," << line.getPages()
          << ",Width," << planning.getVariants() << "u,Groups,Pair,Step,Wait,End,"
          << event(tile::Goal::expert_rows) << ",ClusterSize,0,0,0,"
          << (g.seed && c.getEpilogue() == tile::Finish::swiglu ? g.prefix : 0)
          << (g.seed ? ",Drop,false," : ",0,false,")
          << (c.getEpilogue() == tile::Finish::swiglu ? g.residentUp : g.residentDown) << ","
          << "false};\n";
    }
    integers("offsets", table.getOffsets());
    out << "__device__ const Entry table[] = {\n";
    auto records = table.getCommands();
    if (records.empty())
      out << "{}";
    while (!records.empty()) {
      out << "{" << records[0] << ",{";
      llvm::interleaveComma(records.slice(1, 14), out);
      out << "}},\n";
      records = records.drop_front(15);
    }
    out << "};\n" << emit::context;
    out << emit::producer;
    for (auto n : widths)
      out << "case " << (n / 8) << ": gather<" << n
          << ">(c,cmd,dst,page,bar,l0::priority(item.policy)); break;\n";
    out << emit::afterGather << emit::compute;
    if (g.cuts)
      out << emit::merge;
    out << emit::finish;
    if (sharedUp >= 0)
      out << emit::staticFinish;
    if (router >= 0 && !g.gemv)
      out << emit::logitsFinish;
    out << emit::interpreter;
    for (auto n : widths)
      out << "case " << (n / 8) << ": execute<" << n << ">(c,wg,cmd,ws,as); break;\n";
    out << "}\nbreak;\n";
    if (router >= 0)
      out << emit::select;
    if (g.gemv)
      out << emit::dot;
    if (g.claims)
      out << emit::claim;
    if (g.seed)
      out << emit::drop;
    out << emit::afterDispatch;
    if (g.seed)
      out << "c.seeds().init(1);\n";
    if (g.receive)
      out << "for(int "
             "i=0;i<2*Groups+(Seeded?E*Pair:0);++i)c.sm<l1::Signals>(sh_signals)[i].init();\n";
    out << emit::initialized;
    if (g.cuts && g.cluster > 1)
      out << "l0::cluster_arrive();l0::cluster_wait();\n";
    if (g.pdl)
      out << "if(threadIdx.x==0)l0::launch_dependents();\n";
    if (router >= 0)
      out << "if(c.warp==WeightWarp)for(int i=c.rank*warpSize+c.lane;i<E;i+=Grid*warpSize)"
             "l0::prefetch_l2(static_cast<const "
             "T*>(p.weights[p.layer*NumWeights+weightIndex(Router)])+i*H,H*sizeof(T));\n";
    if (g.seed)
      out << "__syncthreads();\n";
    if (g.prefix)
      out << emit::seed;
    if (g.pdl)
      out << "l0::wait_dependency();\n";
    out << emit::afterPrefetch << "if(c.warp<ComputeWarp){\n";
    if (cfg.getRealloc())
      out << "l0::regs_dec<" << producers << ">();\n";
    out << emit::nonCompute;
    out << "}else{\n";
    if (cfg.getRealloc())
      out << "l0::regs_inc<" << compute << ">();\n";
    out << "compute(c,(c.warp-ComputeWarp)/warpsPerGroup);\n}\n";
    if (g.cuts && g.cluster > 1)
      out << "l0::cluster_arrive();l0::cluster_wait();\n";
    out << "c.events.resetLastCTA(Done,Grid);\n}\n}\n";
    out << "extern \"C\" __global__ __launch_bounds__(" << kernel.getThreads() << ", 1) void "
        << kernel.getSymName()
        << "(const __grid_constant__ KernelParams p){\n"
           "extern __shared__ __align__("
        << common.smemAlign
        << ") uint8_t storage[];\n"
           "b"
        << g.batch << "::run(p,storage);\n}\n";
    launches.push_back(json::Object{
        {"name", kernel.getSymName()},
        {"bucket", g.batch},
        {"grid", g.grid},
        {"cluster", g.cluster},
        {"nonportable", g.cluster > integer(layer->getParentOfType<ModuleOp>()
                                                ->getAttrOfType<DictionaryAttr>("jq.target")
                                                .getAs<DictionaryAttr>("cluster"),
                                            "max_portable")},
        {"threads", kernel.getThreads()},
        {"smem_bytes", kernel.getSmemBytes()},
        {"cooperative", true},
        {"pdl", g.pdl},
        {"roles", std::move(roles)},
        {"lines", std::move(lines)},
        {"opcodes", std::move(codes)},
        {"variants", array(widths)},

        {"page_cuts", g.cuts},
        {"receive_slots", int(g.receive)},
        {"prefix_pages", g.prefix},
        {"prefix_ring", g.seed},

        {"states", g.states},
        {"groups", g.groups},
        {"act_group", g.pair},
        {"router_splits", g.splits},
        {"router_gemv", g.gemv},
        {"page_k", g.pageK},
        {"resident_up", g.residentUp},
        {"resident_down", g.residentDown},
        {"act_warps", g.actWarps},
        {"act_depth", g.actDepth},
        {"mma_inflight", g.inflight},
        {"depth", g.depth}});
    return llvm::Error::success();
  }
  llvm::Expected<CudaArtifacts> emitAll(bool debug) {
    if (auto error = preamble())
      return std::move(error);
    auto kernels = layer.getOps<sched::Kernel>();
    if (kernels.empty())
      return llvm::createStringError("missing scheduled variants");
    auto first = *kernels.begin();
    auto firstConfig = layer.lookupSymbol<Config>(first.getConfig());
    auto geometry = Schedule::read(firstConfig.getChoicesAttr());
    for (auto kernel : kernels) {
      auto config = layer.lookupSymbol<Config>(kernel.getConfig());
      if (auto error = variant(kernel, config))
        return std::move(error);
    }
    out << "} // namespace jq::generated\n";
    json::Array inputs, outputs, params, marks;
    for (auto buf : layer.getOps<tile::Buffer>()) {
      if (auto abi = buf.getAbi())
        (buf.getKind() == tile::BufferKind::input ? inputs : outputs)
            .push_back(tile::stringifyAbi(*abi));
      if (buf.getKind() != tile::BufferKind::weight)
        continue;
      SmallVector<int64_t> shape;
      for (auto size : buf.getDims())
        shape.push_back(cast<IntegerAttr>(size).getInt());
      auto layout = cast<graph::LayoutAttr>(*buf.getLayout());
      auto rows = shape[0] * (shape.size() == 3 ? shape[1] : 1);
      json::Object item{{"name", buf.getSymName()},
                        {"param", *buf.getParam()},
                        {"shape", array(shape)},
                        {"layout", graph::stringifyLayoutKind(layout.getKind())},
                        {"tma", json::Object{{"rows", rows},
                                             {"cols", shape.back()},
                                             {"box", array({geometry.panel, geometry.m})}}}};
      if (auto group = layout.getGroup())
        item["group"] = *group;
      params.push_back(std::move(item));
    }
    for (auto [i, m] : llvm::enumerate(markers))
      marks.push_back(json::Object{{"id", 0xff00 + i}, {"name", m}});
    llvm::raw_string_ostream text(result.manifest);
    json::OStream writer(text, 2);
    auto trace = workspace.getAs<DenseI64ArrayAttr>(schema::trace);
    writer.object([&] {
      writer.attribute("cubin", "kernel.cubin");
      writer.attribute("kernels", std::move(launches));
      writer.attribute("target", json::Object{{"name", first.getTargetName()},
                                              {"nvcc_arch", first.getNvccArch()}});
      writer.attribute(
          "device",
          json::Object{
              {"compute_capability", array(first.getComputeCapability())},
              {"num_sms", integer(layer->getParentOfType<ModuleOp>()->getAttrOfType<DictionaryAttr>(
                                      "jq.device"),
                                  "num_sms")}});
      writer.attribute("layer", json::Object{{"hidden", dim(schema::H)},
                                             {"intermediate", dim(schema::I)},
                                             {"experts", dim(schema::E)},
                                             {"top_k", dim(schema::K)},
                                             {"dtype", layer.getDtype().isBF16() ? "bf16" : "f16"},
                                             {"mode", graph::stringifyMode(layer.getMode())},
                                             {"shared_intermediate",
                                              dim(schema::Is) ? json::Value(dim(schema::Is))
                                                              : json::Value(nullptr)}});
      writer.attribute("buckets", array(layer.getBuckets()));
      writer.attribute("inputs", std::move(inputs));
      writer.attribute("outputs", std::move(outputs));
      writer.attribute("weights", std::move(params));
      json::Array activationMaps;
      for (auto experts : {tile::Experts::routed, tile::Experts::none})
        for (auto c : layer.getOps<tile::Contract>())
          if (c.getEpilogue() == tile::Finish::swiglu && c.getExperts() == experts)
            activationMaps.push_back(
                array({offset(workspace, c.getDest()),
                       dim(schema::Bmax) * (experts == tile::Experts::routed ? dim(schema::K) : 1),
                       int64_t(c.getRows() / 2), geometry.panel, mapHeights}));
      writer.attribute("activation_maps", std::move(activationMaps));
      writer.attribute("markers", std::move(marks));
      writer.attribute("debug", debug);
      writer.attribute(schema::trace, bool(trace));
      writer.attribute("records_per_warp", common.recordsPerWarp);
      writer.attributeObject("workspace", [&] {
        writer.attribute("bytes", bytes);
        writer.attributeObject("buffers", [&] {
          for (auto buf : layer.getOps<tile::Buffer>())
            if (auto r = workspace.getAs<DenseI64ArrayAttr>(buf.getSymName()))
              writer.attribute(buf.getSymName(), array(r.asArrayRef()));
        });
        auto r = workspace.getAs<DenseI64ArrayAttr>(schema::events);
        writer.attribute(schema::events, json::Array{r[0], r[1] / 4});
        writer.attribute(schema::trace,
                         trace ? json::Value(array(trace.asArrayRef())) : json::Value(nullptr));
      });
    });
    text << "\n";
    return std::move(result);
  }
};
} // namespace
llvm::Expected<CudaArtifacts> emitObjects(tile::Layer layer, bool debug) {
  return Generator(layer).emitAll(debug);
}
} // namespace jq
