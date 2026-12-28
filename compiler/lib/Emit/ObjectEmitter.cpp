#include "WorkerLoop.h"
#include "jq/Dialect/Sched/Sched.h"
#include "jq/Dialect/Warp/Warp.h"
#include "jq/Emit/CudaEmitter.h"
#include "jq/Support/Capabilities.h"
#include "jq/Support/IR.h"
#include "jq/Support/RuntimeTables.h"
#include "jq/Support/Schema.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/raw_ostream.h"

using namespace mlir;
namespace json = llvm::json;
namespace jq {
namespace {
using namespace heddle::warp;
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
  heddle::tileview::Layer layer;
  CudaArtifacts result;
  llvm::raw_string_ostream out;
  llvm::StringMap<DictionaryAttr> ops;
  llvm::StringMap<int> weights;
  json::Array launches;
  int64_t bytes = 0;
  DictionaryAttr workspace;
  Generator(heddle::tileview::Layer layer) : layer(layer), out(result.source) {
    auto entries = layer->getParentOfType<ModuleOp>()->getAttrOfType<ArrayAttr>("jq.ops");
    for (auto entry : entries.getAsRange<DictionaryAttr>())
      ops[string(entry, "name")] = entry;
    int i = 0;
    for (auto buf : layer.getOps<heddle::tileview::Buffer>())
      if (buf.getKind() == heddle::tileview::BufferKind::weight)
        weights[buf.getSymName()] = i++;
  }
  int64_t dim(StringRef key) {
    auto v = layer.getDims().getAs<IntegerAttr>(key);
    return v ? v.getInt() : 0;
  }
  llvm::Expected<CudaArtifacts> emitAll(bool debug) {
    auto cfg = Capabilities::from(layer->getParentOfType<ModuleOp>());
    if (!cfg)
      return cfg.takeError();
    auto &c = *cfg;
    RuntimeTables resolved;
    if (auto error = resolved.resolve(c, true))
      return std::move(error);
    auto kernels = layer.getOps<heddle::execplan::Kernel>();
    if (std::distance(kernels.begin(), kernels.end()) != int64_t(c.entries.size()))
      return llvm::createStringError("jq-emit: entry count disagrees with schedule");

    auto first = *kernels.begin();
    auto config = layer.lookupSymbol<Config>(first.getConfig());
    if (auto err = c.bindWorkers(config, false))
      return std::move(err);
    auto pool = *config.getBody().front().getOps<Pool>().begin();
    auto layout = *first.getOps<heddle::execplan::Workspace>().begin();
    workspace = layout.getRanges();
    bytes = layout->getAttrOfType<IntegerAttr>("bytes").getInt();
    auto events = (*first.getOps<heddle::execplan::Events>().begin()).getRanges();
    auto hidden = workspace.getAs<DenseI64ArrayAttr>("hidden");
    auto prefix = heddle::tileview::routedHiddenOffsetBytes(layer);
    auto size = dim(schema::Bmax) * dim(schema::K) * dim(schema::I) *
                (layer.getDtype().getIntOrFloatBitWidth() / 8);
    if (!hidden || hidden[0] % 128 || hidden[1] != prefix + size)
      return llvm::createStringError(
          "jq-emit: hidden view does not fit aligned storage, prefix %lld bytes",
          (long long)prefix);
    int64_t hiddenAddress = hidden[0] + prefix;
    for (auto kernel : kernels) {
      auto entry = *kernel.getOps<heddle::execplan::Workspace>().begin();
      auto signals = *kernel.getOps<heddle::execplan::Events>().begin();
      if (entry.getRanges() != workspace || entry->getAttr("bytes") != layout->getAttr("bytes") ||
          signals.getRanges() != events || kernel.getConfig() != first.getConfig() ||
          kernel.getBands() != first.getBands())
        return llvm::createStringError(
            "jq-emit: entries must share one compatible workspace, event and worker layout");
    }
    std::string executor;
    SmallVector<std::pair<int64_t, int64_t>> widths;
    json::Array types;
    for (auto code : config.getBody().front().getOps<Opcode>()) {
      auto type = config.lookupSymbol<WorkType>(code.getWorktype());
      auto impl = ops.lookup(type.getImpl());
      if (!impl)
        return llvm::createStringError("unknown registry impl %s", type.getImpl().str().c_str());
      if (type.getKind() == WorkKind::control)
        executor = string(impl, "cpp").str();
      if (type.getKind() == WorkKind::chain &&
          type.getParams().getAs<ChainShapeAttr>("shape").getValue() == ChainShape::row)
        widths.emplace_back(integer(type.getParams(), "N"), integer(type.getParams(), "S"));
      types.push_back(json::Object{{"name", stringifyWorkKind(type.getKind())},
                                   {"id", int64_t(code.getCode())},
                                   {"executor", stringifyExecutor(type.getExecutor())}});
    }
    if (executor.empty() || widths.empty())
      return llvm::createStringError("jq-emit: missing worker dispatch binding");
    auto lcount = workspace.getAs<DenseI64ArrayAttr>("leases")[1] / 8;
    constexpr int64_t logWords = 36, transferWords = 8;
    auto bands = first.getBandsAttr().getInt();
    auto logStride = std::max<int64_t>(1, bands);
    // Separate merged-band records retain the winning lease and epoch even
    // when the readiness protocol uses one counter for the entire block.
    const int64_t marks =
        c.maxTokens * (dim(schema::K) * (dim(schema::I) / 32) + dim(schema::Is) / 32);
    const int64_t headerWords = 3 + 2 * c.workers + dim(schema::E) + 2 * marks +
                                logStride * c.maxTokens * (dim(schema::K) + bool(dim(schema::Is)));
    for (auto [idx, kernel] : llvm::enumerate(kernels)) {
      auto &entry = c.entries[idx];
      out << "#include <jq/l2/ctrl/controller.cuh>\n#include <jq/l2/ctrl/opening.cuh>\nnamespace "
             "jq::generated"
          << idx
          << " {\nusing namespace "
             "l2;\nusing namespace l2::ctrl;\nusing T = "
          << typeName(layer.getDtype()) << ";\n__constant__ unsigned streamCaps[]={";
      for (auto cap : c.streamCaps.empty() ? c.caps : c.streamCaps)
        out << cap << ",";
      out << "};\nstruct Config {\nusing Element=T;\n";
      auto constant = [&](StringRef name, int64_t value) {
        out << "static constexpr " << (value > INT32_MAX ? "uint64_t" : "int") << " " << name << "="
            << value << ";\n";
      };
      bool direct = kernel.getDispatch() == heddle::execplan::Dispatch::direct;
      if (direct != c.direct)
        return llvm::createStringError("execplan.kernel dispatch disagrees with compile.dispatch");
      constant("direct", direct);
      constant("singleRowPhases", c.singleRowPhases);
      constant("hidden", dim(schema::H));
      constant("intermediate", dim(schema::I));
      constant("experts", dim(schema::E));
      constant("topK", dim(schema::K));
      constant("upRows", 2 * dim(schema::I) / 64);
      constant("downRows", dim(schema::H) / 64);
      constant("internal", layer.getMode() == heddle::dynamic_graph::Mode::internal);
      constant("numWeights", weights.size());
      int router = 0, sharedUp = 0, sharedDown = 0;
      bool renorm = false;
      StringRef logit = "float";
      for (auto s : layer.getOps<heddle::tileview::Select>()) {
        renorm = s.getRenorm();
        logit = s.getLogitsDtype().isBF16() ? "cutlass::bfloat16_t" : "float";
      }
      out << "using Logit=" << logit << ";\n";
      constant("renorm", renorm);
      for (auto contract : layer.getOps<heddle::tileview::Contract>()) {
        int index = weights.lookup(contract.getWeights());
        if (contract.getEpilogue() == heddle::tileview::Finish::logits)
          router = index;
        else if (contract.getExperts() == heddle::tileview::Experts::routed)
          constant(contract.getEpilogue() == heddle::tileview::Finish::swiglu ? "up" : "down",
                   index);
        else if (contract.getEpilogue() == heddle::tileview::Finish::swiglu)
          sharedUp = index;
        else
          sharedDown = index;
      }
      constant("sharedIntermediate", dim(schema::Is));
      constant("sharedUp", sharedUp);
      constant("sharedDown", sharedDown);
      constant("sharedH", std::max<int64_t>(0, offset(workspace, "shared_h")));
      constant("sharedOut", std::max<int64_t>(0, offset(workspace, "shared_out")));
      constant("router", router);
      constant("routeMma", c.routeMma);
      out << "struct Route {bool mma;unsigned splits;};\n";
      out << "__device__ static Route route(unsigned valid){\n";
      for (auto &r : *c.document.getObject("compile")->getArray("route")) {
        auto *v = r.getAsObject();
        auto end = *v->getInteger("end");
        if (end != c.maxTokens)
          out << "if(valid<=" << end << ") ";
        out << "return {" << int(v->getString("form") == "mma") << "," << *v->getInteger("splits")
            << "};\n";
      }
      out << "}\n";
      if (kernel.getRecordStride() != uint64_t(c.recordStride) ||
          kernel.getBands() != uint64_t(c.sliced ? dim(schema::I) / 32 : 0))
        return llvm::createStringError(
            "execplan.kernel record stride or bands disagree with schedule");
      constant("pairStride", kernel.getRecordStride());
      constant("bandWords", (bands + 31) / 32);
      constant("logStride", logStride);
      constant("markCount", marks);
      constant("readParts", kernel.getReadParts());
      constant("maxTokens", c.maxTokens);
      constant("maxParts", c.maxParts);
      constant("maxWidth", c.maxWidth);
      constant("inflight", c.inflight);
      constant("slots", c.slots);
      constant("actSlots", c.actSlots);
      constant("actBytes", pool.getPageActivation());
      constant("weightBytes", pool.getSlotBytes());
      constant("threads", c.threads);
      constant("workers", c.workers);
      constant("controllers", c.controllers);
      constant("controlParams", c.controlOffset());
      constant("inboxCapacity", c.inbox);
      constant("credits", std::max<int64_t>(0, offset(workspace, "credits")));
      constant("workersReady", offset(events, "workers_ready"));
      constant("mail", std::max<int64_t>(0, offset(events, "mail")));
      constant("inboxes", std::max<int64_t>(0, offset(workspace, "inboxes")));
      constant("reserve", c.reserve);
      constant("reserveAct", c.reserveAct);
      constant("pageK", pool.getPageK()[0]);
      constant("downK", pool.getPageK()[1]);
      constant("unitBytes", pool.getUnitBytes());
      constant("depth", pool.getDepth());
      constant("fullArrivals", pool.getFullArrivals());
      constant("emptyArrivals", pool.getEmptyArrivals());
      constant("initialPhase", pool.getInitialPhase());
      constant("capacity", c.active);
      constant("initialCap", c.registers);
      constant("lowCap", c.lowCap);
      constant("highCap", c.highCap);
      constant("dual", !c.streamCaps.empty());
      constant("paired", c.paired());
      constant("switchBarrier", 15);
      constant("modeTable", c.modesOffset());
      if (kernel.getFeedOffset() != uint64_t(c.feedOffset()))
        return llvm::createStringError("execplan.kernel: inconsistent feed_offset");
      constant("feed", kernel.getFeedOffset());
      constant("smem", c.smem);
      constant("pdl", c.pdl);
      constant("prefix", c.prefix);
      constant("sharedWidth", entry.widths.back());
      constant("logWords", logWords);
      constant("transferWords", transferWords);
      constant("headerWords", headerWords);
      constant("leaseCount", lcount);
      constant("spin", Capabilities::Spin);
      constant("minimum", Capabilities::Minimum);
      constant("poll", Capabilities::Poll);
      constant("future", Capabilities::Future);
      constant("preissue", Capabilities::Preissue);
      constant("successors", Capabilities::PreissueCount);
      constant("timeout", Capabilities::Timeout);
      constant("delay", Capabilities::Delay);
      constant("trace", std::max<int64_t>(0, offset(workspace, schema::trace)));
      constant("traceRecords", c.traceRecords);
      constant("scan", Capabilities::Scan);
      constant("borrow", Capabilities::Borrow);
      constant("masks", Capabilities::Masks);
      constant("sigma", Capabilities::Sigma);
      constant("phi", Capabilities::Phi);
      constant("variants", c.variantOffset() + idx * (c.recordStride + 1) * 6);
      constant("loads", c.loadsOffset());
      constant("leaseTarget", c.targetOffset());
      for (auto key : {"counts", "combine", "departure", "cut"})
        constant(key, offset(events, key));
      constant("logitsDone", offset(events, "logits_done"));
      constant("selectDone", offset(events, "select_done"));
      constant("globalDone", offset(events, "global_done"));
      constant("hDone", offset(events, "h"));
      for (auto key :
           {"generation", "leases", "progress", "pairs", "targets", "partials", "events"})
        constant(key, offset(workspace, key));
      constant("logits", std::max<int64_t>(0, offset(workspace, "logits")));
      constant("packed", offset(workspace, "packed"));
      constant("packDone", offset(events, "pack_done"));
      constant("residentBytes", c.residentBytes);
      constant("h", hiddenAddress);
      constant("slotsBase", offset(workspace, "slots"));
      out << "template<class F> __device__ __forceinline__ static void visit(unsigned code,F "
             "fn){switch(code){\n";
      for (auto [n, states] : widths)
        if (llvm::is_contained(entry.widths, n))
          out << "case " << n / 8 + 64 * (states - 1) << ":fn.template operator()<" << n << ","
              << states << ">();break;\n";
      for (auto n : c.tokenRows)
        out << "case " << 128 + n / 64 << ":fn.template operator()<" << n << ",1,true>();break;\n";
      for (auto n : c.weightPairs)
        out << "case " << 160 + n / 8 << ":fn.template operator()<" << n
            << ",1,false,mma::Share::weight>();break;\n";
      for (auto n : c.activationPairs)
        out << "case " << 192 + n / 8 << ":fn.template operator()<" << n
            << ",1,false,mma::Share::activation>();break;\n";
      out << "default:__trap();}}\n};\nusing Executor=" << executor << "<Config>;\n"
          << workerLoop << kernel.getSymName() << workerBody;
      launches.push_back(json::Object{{"name", kernel.getSymName()},
                                      {"grid", c.workers + c.controllers},
                                      {"workers", c.workers},
                                      {"inbox_capacity", c.inbox},
                                      {"threads", c.threads},
                                      {"smem_bytes", c.smem},
                                      {"pdl", c.pdl},
                                      {"interval", array(kernel.getInterval())},
                                      {"cluster", 1},
                                      {"nonportable", false},
                                      {"opcodes", json::Array(types)}});
      if (c.singleRowPhases)
        (*launches.back().getAsObject())["probe_single_row"] = int64_t(c.singleRowPhases);
    }
    json::Array inputs, outputs, params;
    for (auto buf : layer.getOps<heddle::tileview::Buffer>()) {
      if (auto abi = buf.getAbi())
        (buf.getKind() == heddle::tileview::BufferKind::input ? inputs : outputs)
            .push_back(heddle::tileview::stringifyAbi(*abi));
      if (buf.getKind() != heddle::tileview::BufferKind::weight)
        continue;
      SmallVector<int64_t> shape;
      for (auto size : buf.getDims())
        shape.push_back(cast<IntegerAttr>(size).getInt());
      auto layout = cast<heddle::dynamic_graph::LayoutAttr>(*buf.getLayout());
      auto rows = shape[0] * (shape.size() == 3 ? shape[1] : 1);
      json::Object item{
          {"name", buf.getSymName()},
          {"param", *buf.getParam()},
          {"shape", array(shape)},
          {"layout", heddle::dynamic_graph::stringifyLayoutKind(layout.getKind())},
          {"tma", json::Object{{"rows", rows}, {"cols", shape.back()}, {"box", array({64, 64})}}}};
      if (auto group = layout.getGroup())
        item["group"] = *group;
      params.push_back(std::move(item));
    }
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
      writer.attribute(
          "layer",
          json::Object{{"hidden", dim(schema::H)},
                       {"intermediate", dim(schema::I)},
                       {"experts", dim(schema::E)},
                       {"top_k", dim(schema::K)},
                       {"dtype", layer.getDtype().isBF16() ? "bf16" : "f16"},
                       {"mode", heddle::dynamic_graph::stringifyMode(layer.getMode())},
                       {"shared_intermediate",
                        dim(schema::Is) ? json::Value(dim(schema::Is)) : json::Value(nullptr)}});
      writer.attribute("runtime_bytes", c.binary().size());
      writer.attribute("hidden_log_stride", logStride);
      writer.attribute("publication_capacity", marks);
      writer.attribute("plan_tokens", c.maxTokens);
      writer.attribute("plan_header_words", headerWords);
      writer.attribute("plan_bytes", 8 * (headerWords + (logWords + transferWords) * lcount));
      writer.attribute("lease_words", logWords);
      writer.attribute("transfer_words", transferWords);
      writer.attribute("plan_capacity", lcount);
      writer.attribute("page_k", array({c.pageK, c.downK}));
      writer.attribute("inputs", std::move(inputs));
      writer.attribute("outputs", std::move(outputs));
      writer.attribute("weights", std::move(params));
      json::Array activationMaps;
      for (auto experts : {heddle::tileview::Experts::routed, heddle::tileview::Experts::none})
        for (auto contract : layer.getOps<heddle::tileview::Contract>())
          if (contract.getEpilogue() == heddle::tileview::Finish::swiglu &&
              contract.getExperts() == experts)
            activationMaps.push_back(
                array({experts == heddle::tileview::Experts::routed ? hiddenAddress
                                                                    : offset(workspace, "shared_h"),
                       dim(schema::Bmax) *
                           (experts == heddle::tileview::Experts::routed ? dim(schema::K) : 1),
                       int64_t(contract.getRows() / 2), 64, c.maxWidth}));
      activationMaps.push_back(
          array({offset(workspace, "packed"), dim(schema::Bmax) * dim(schema::K), dim(schema::H),
                 64, c.maxWidth}));
      writer.attribute("activation_maps", std::move(activationMaps));
      writer.attribute("debug", debug);
      writer.attribute(schema::trace, bool(trace));
      if (trace)
        writer.attribute("records_per_warp", c.traceRecords);
      writer.attributeObject("workspace", [&] {
        writer.attribute("bytes", bytes);
        writer.attributeObject("buffers", [&] {
          for (auto field : workspace)
            writer.attribute(field.getName().getValue(),
                             array(cast<DenseI64ArrayAttr>(field.getValue()).asArrayRef()));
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
llvm::Expected<CudaArtifacts> emitObjects(heddle::tileview::Layer layer, bool debug) {
  return Generator(layer).emitAll(debug);
}
} // namespace jq
