#include "jq/Emit/CudaEmitter.h"
#include "jq/Dialect/Warp/Warp.h"
#include "jq/Support/OpRegistry.h"
#include "jq/Transforms/Passes.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "llvm/Support/FileSystem.h"
#include <set>
using namespace mlir;
using namespace heddle::warp;
using namespace heddle::tileview;
using heddle::execplan::Plan;
namespace jq {
#define GEN_PASS_DEF_EMITCUDA
#include "jq/Transforms/Passes.h.inc"
namespace {
struct Projection {
  Action x, w, mma, finish;
  int64_t k, n, split;
};
struct Emitter {
  Plan plan;
  ModuleOp m;
  Schedule schedule;
  llvm::raw_ostream &os;
  DictionaryAttr layout, tile;
  TargetSpec gpu;
  int64_t rows, cols, groups, slice, stages, lanes, groupSize;
  SmallVector<Projection> projections;
  DenseMap<Attribute, Action> actions;
  DenseMap<Attribute, Role> roles;
  DenseMap<Attribute, ArrayAttr> bindings;
  Emitter(Plan p, llvm::raw_ostream &out)
      : plan(p), m(p->getParentOfType<ModuleOp>()),
        schedule(*p.getBody().getOps<Schedule>().begin()), os(out), layout(p.getLayout()),
        tile(m->getAttrOfType<DictionaryAttr>("jq.tile")), gpu(m), rows(integer(tile, "rows")),
        cols(integer(tile, "cols")), groups(integer(tile, "groups")), slice(cols / groups),
        stages(integer(tile, "stages")), lanes(gpu.get("warp", "lanes")),
        groupSize(gpu.get("mma", "issue_warps") * lanes) {}
  int64_t get(StringRef key) { return integer(layout, key); }
  int64_t start(Role role) { return role->getAttrOfType<IntegerAttr>("start").getInt() * lanes; }
  StringRef leaf(Action a) { return string(a->getAttrOfType<DictionaryAttr>("leaf"), "cpp"); }
  bool owns(Role r, Action a) {
    return llvm::is_contained(bindings.lookup(a.getId()), r.getIdAttr());
  }
  int64_t offset(Action a) {
    auto buf = m.lookupSymbol<Buffer>(view(a.getWrites()).getBuffer().getValue());
    return buf->getAttrOfType<IntegerAttr>("offset").getInt();
  }
  LogicalResult scalar(Action a) {
    auto &block = a.getScalar().front();
    DenseMap<Value, std::string> vars;
    os << "struct Activation { __device__ __forceinline__ float operator()(float gate,float up) "
          "const {\n";
    vars[block.getArgument(0)] = "gate";
    vars[block.getArgument(1)] = "up";
    for (auto &op : block) {
      if (auto y = dyn_cast<heddle::dynamic_graph::Yield>(op)) {
        os << "return " << vars[y->getOperand(0)] << "; }};\n";
        continue;
      }
      if (op.getNumResults() != 1)
        return op.emitError("jq-emit-cuda: unsupported scalar instruction");
      auto name = "v" + std::to_string(vars.size());
      vars[op.getResult(0)] = name;
      os << "float " << name << " = ";
      auto arg = [&](int i) { return vars[op.getOperand(i)]; };
      if (auto c = dyn_cast<arith::ConstantFloatOp>(op))
        os << c.value().convertToFloat() << "f";
      else if (isa<arith::NegFOp>(op))
        os << "-" << arg(0);
      else if (isa<math::ExpOp>(op))
        os << "expf(" << arg(0) << ")";
      else if (isa<arith::AddFOp, arith::MulFOp, arith::DivFOp>(op))
        os << arg(0)
           << (isa<arith::AddFOp>(op)   ? "+"
               : isa<arith::MulFOp>(op) ? "*"
                                        : "/")
           << arg(1);
      else
        return op.emitError("jq-emit-cuda: unsupported scalar operation");
      os << ";\n";
    }
    return success();
  }
  LogicalResult collect() {
    std::set<std::string> missing, headers;
    for (auto a : m.getOps<Action>()) {
      actions[a.getId()] = a;
      if (auto d = a->getAttrOfType<DictionaryAttr>("leaf"))
        headers.insert(string(d, "header").str());
      else
        missing.insert(missingLeaf(a));
    }
    if (!missing.empty())
      return plan.emitError("missing leaf ops for ")
             << string(gpu.gpu, "name") << ": " << llvm::join(missing, "; ");
    for (auto role : schedule.getBody().getOps<Role>())
      roles[role.getIdAttr()] = role;
    for (auto phase : schedule.getBody().getOps<Phase>())
      for (auto d : phase.getBody().getOps<Do>())
        for (auto id : d.getActions())
          bindings[id] = d.getRoles();
    for (auto a : m.getOps<Action>()) {
      if (!a.getStage())
        continue;
      if (a.getStage() > 2)
        return a.emitError("jq-emit-cuda: missing shared projection leaves");
      if (a.getStage() > projections.size())
        projections.resize(a.getStage());
      auto &p = projections[a.getStage() - 1];
      auto ids = bindings.lookup(a.getId());
      if (!ids || ids.size() != 1)
        return a.emitError("jq-emit-cuda: expected a single role for ") << a.getId();
      auto role = roles.lookup(ids[0]);
      switch (a.getKind()) {
      case Kind::copy:
        if (stages % role.getWarps())
          return a.emitError("jq-emit-cuda: producer warps must divide ring depth for ")
                 << a.getId();
        (view(a.getReads()).getRows() == Rows::range ? p.w : p.x) = a;
        break;
      case Kind::mma:
        if (role.getWarps() * lanes != groups * groupSize)
          return a.emitError("jq-emit-cuda: missing MMA leaf for ") << role.getWarps() << " warps";
        p.mma = a;
        p.k = a->getAttrOfType<IntegerAttr>("k").getInt();
        p.n = a->getAttrOfType<IntegerAttr>("n").getInt();
        break;
      case Kind::finish: {
        p.finish = a;
        auto split = a->getAttrOfType<IntegerAttr>("split");
        p.split = split ? split.getInt() : 1;
        break;
      }
      default:
        return a.emitError("jq-emit-cuda: unsupported projection action ") << a.getId();
      }
    }
    if (projections.size() != 2 || get("windows") != 1)
      return plan.emitError("jq-emit-cuda: missing runtime for this projection or window count");
    for (auto &p : projections) {
      if (!p.x || !p.w || !p.mma || !p.finish ||
          p.split != (p.finish.getScalar().empty() ? 1 : 2) ||
          bindings[p.x.getId()] == bindings[p.mma.getId()] ||
          bindings[p.w.getId()] == bindings[p.mma.getId()])
        return plan.emitError("jq-emit-cuda: missing separate producer and consumer roles");
    }
    if (bindings[projections[0].x.getId()] != bindings[projections[1].x.getId()] ||
        bindings[projections[0].w.getId()] != bindings[projections[1].w.getId()] ||
        bindings[projections[0].mma.getId()] != bindings[projections[1].mma.getId()])
      return plan.emitError("jq-emit-cuda: missing ring handoff for a role change within steady");
    if (projections[0].split != 2 || projections[1].split != 1)
      return plan.emitError("jq-emit-cuda: missing map or slot epilogue");
    for (auto &header : headers)
      os << "#include \"" << header << "\"\n";
    return success();
  }
  void copy(Projection &p, Role r, bool weight) {
    auto a = weight ? p.w : p.x;
    if (!owns(r, a))
      return;
    bool mapped = p.split > 1;
    os << "if(seq%" << r.getWarps() << "==local/" << lanes << "){\n";
    if (!weight && !mapped) {
      auto arrival = view(a.getReads()).getArrival();
      os << "while(!ready.ready(t.event(" << get("blocks") << "," << p.k / page << ",k),"
         << integer(arrival, "count") << ")){}\n";
    }
    os << "auto *full=ring.reserve(seq);\n";
    auto width = weight ? cols : rows;
    os << leaf(a) << "<T," << width << "," << page / 2 << ">::issue<2>(slot";
    if (weight) {
      os << "+" << rows * page * 2 << ",static_cast<const T*>(a." << (mapped ? "first" : "second")
         << ")+int64_t(t.expert)*" << p.n * p.k << "," << p.k << ",jq::l1::PackedRows<" << slice
         << "," << p.split << ">{t.col*" << cols * p.split << ",part}," << cols;
    } else {
      if (mapped)
        os << ",static_cast<const T*>(a.x)," << p.k << ",jq::CsrTokens{pairs}";
      else
        os << ",hidden," << p.k << ",pairs";
      os << ",t.len";
    }
    os << ",k,full);}\n";
  }
  void mma(Projection &p) {
    os << "ring.wait(seq);\n";
    os << "chain.step<2," << cols << "," << rows << ">(slot+" << rows * page * 2 << "+group*"
       << slice * page << ",slot);\n";
    os << "jq::l0::wgmma_wait<0>(); chain.fence(); ring.release(seq);\n";
  }
  void finish(Projection &p) {
    auto a = p.finish;
    os << leaf(a) << "<";
    if (p.split > 1)
      os << "T," << slice << "," << rows << ",Activation>::run(chain.acc[0],part,hidden,"
         << p.n / p.split << ",pairs,t.len,t.col*" << cols << "+group*" << slice << ");\n";
    else
      os << slice << ",1," << rows << ">::run(chain.acc,pairs,t.len,t.col*" << groups
         << "+group,slots," << p.n << ");\n";
  }
  void steady(Role r) {
    auto &first = projections[0], &last = projections[1];
    os << "unsigned seq=0; jq::l1::Tiles<" << get("experts") << "," << rows << "> t(blockIdx.x);\n";
    if (owns(r, first.finish) || owns(r, last.x))
      os << "auto hidden=reinterpret_cast<T*>(base+" << offset(first.finish) << ");\n";
    if (owns(r, last.finish))
      os << "auto slots=reinterpret_cast<float*>(base+" << offset(last.finish) << ");\n";
    if (owns(r, first.finish) || owns(r, last.x))
      os << "jq::l1::Counters ready{reinterpret_cast<uint32_t*>(base+"
         << first.finish->getAttrOfType<IntegerAttr>("counter").getInt() << ")};\n";
    for (auto &p : projections) {
      bool compute = owns(r, p.mma);
      if (!compute && !owns(r, p.x) && !owns(r, p.w))
        continue;
      os << "while(t.next<" << p.n / p.split / cols << ">(counts,gridDim.x)){\n";
      os << "auto pairs=t.pairs(table,a.tokens*" << get("top_k") << "," << get("top_k") << ");\n";
      if (compute)
        os << "int group=local/" << groupSize << ";\n";
      os << "#pragma unroll 1\nfor(int part=0;part<" << p.split << ";++part){\n";
      if (compute)
        os << leaf(p.mma) << "<T," << slice << ",1," << rows << "> chain;chain.zero();\n";
      os << "#pragma unroll 1\nfor(int k=0;k<" << p.k / page << ";++k,++seq){\n";
      os << "auto *slot=smem+seq%" << stages << "*" << get("ring_bytes") / stages << ";\n";
      if (compute)
        mma(p);
      else {
        copy(p, r, false);
        copy(p, r, true);
      }
      os << "}\n";
      if (compute)
        finish(p);
      os << "}\n";
      if (compute && p.split > 1) {
        for (int i = 0; i < groups; ++i)
          os << "if(group==" << i << ")jq::l0::named_bar_sync(" << get("barrier_base") + i << ","
             << groupSize << ");\n";
        os << "if(local%" << groupSize << "==0) ready.notify(t.event(" << get("blocks") << ","
           << p.n / p.split / cols << ",t.col));\n";
      }
      os << "}\n";
    }
  }
  void phaseRole(Phase phase, Role r, unsigned index) {
    os << "__device__ __forceinline__ void phase" << index << "_" << start(r)
       << "(jq::KernelArgs a,uint8_t *smem){\n";
    os << "int local=threadIdx.x-" << start(r) << "; auto *base=a.windows[0];\n";
    if (index != 2) {
      os << "auto table=reinterpret_cast<uint32_t*>(base+" << get("table") << ");\n";
      os << "auto counts=reinterpret_cast<uint32_t*>(base+" << get("counts") << ");\n";
    }
    if (phase.getOverAttr()) {
      os << "auto &ring=*reinterpret_cast<Ring*>(smem+" << get("ring_bytes") << ");\n";
      steady(r);
    } else
      for (auto d : phase.getBody().getOps<Do>()) {
        if (!llvm::is_contained(d.getRoles(), r.getIdAttr()))
          continue;
        int64_t index = 0, workers = 0;
        for (auto rid : d.getRoles()) {
          auto role = roles.lookup(rid);
          if (role == r)
            index = workers;
          workers += role.getWarps() * lanes;
        }
        for (auto id : d.getActions()) {
          auto a = actions.lookup(id);
          if (a.getKind() == Kind::count)
            os << leaf(a) << "<" << get("experts") << ">::run(a.ids,a.tokens*" << get("top_k")
               << ",table,counts,";
          else if (a.getKind() == Kind::combine)
            os << leaf(a) << "<T," << projections.back().n << "," << get("top_k")
               << ">::run(reinterpret_cast<float*>(base+" << offset(projections.back().finish)
               << "),a.weights,static_cast<T*>(a.y),a.tokens,";
          os << "local+" << index << "," << workers << ");\n";
        }
      }
    os << "}\n";
  }
  LogicalResult run() {
    if (failed(collect()))
      return failure();
    os << "#include \"jq/l1/kernel_abi.h\"\n#include \"jq/l1/tiles.cuh\"\n#include "
          "\"jq/l1/ring.cuh\"\n#include \"jq/l0/regs.cuh\"\n#include \"jq/l0/sync.cuh\"\n";
    os << "using T=cutlass::bfloat16_t;using Ring=jq::l1::Ring<" << stages << ">;\n";
    for (auto &p : projections)
      if (!p.finish.getScalar().empty() && failed(scalar(p.finish)))
        return failure();
    auto phases = schedule.getBody().getOps<Phase>();
    for (auto [i, p] : llvm::enumerate(phases))
      for (auto role : schedule.getBody().getOps<Role>())
        phaseRole(p, role, i);
    os << "extern \"C\" __global__ __maxnreg__(" << get("launch_regs")
       << ") void layer(jq::KernelArgs a){\n";
    os << "extern __shared__ __align__(128) uint8_t smem[];\n";
    os << "if(!threadIdx.x)reinterpret_cast<Ring*>(smem+" << get("ring_bytes") << ")->init("
       << 2 * lanes << "," << groups * groupSize << ");\n";
    for (auto [i, p] : llvm::enumerate(phases)) {
      if (i)
        os << "jq::l1::phaseBarrier(reinterpret_cast<uint32_t*>(a.windows[0]+"
           << get("phase_counters") << ")+" << i - 1 << ");\n";
      for (auto r : schedule.getBody().getOps<Role>()) {
        os << "if(";
        if (start(r))
          os << "threadIdx.x>=" << start(r) << "&&";
        os << "threadIdx.x<" << start(r) + r.getWarps() * lanes << "){\n";
        if (p.getOverAttr() && r.getRegs() != schedule.getLaunchRegs())
          os << "jq::l0::regs_" << (r.getRegs() > schedule.getLaunchRegs() ? "inc" : "dec") << "<"
             << r.getRegs() << ">();\n";
        os << "phase" << i << "_" << start(r) << "(a,smem);}\n";
      }
    }
    os << "}\n";
    return success();
  }
};
class EmitCuda : public impl::EmitCudaBase<EmitCuda> {
public:
  using impl::EmitCudaBase<EmitCuda>::EmitCudaBase;
  void runOnOperation() override {
    auto m = getOperation();
    if (!llvm::hasSingleElement(m.getOps<Plan>())) {
      m.emitError("jq-emit-cuda: missing verified execplan");
      return signalPassFailure();
    }
    auto plan = *m.getOps<Plan>().begin();
    if (!llvm::hasSingleElement(plan.getBody().getOps<Schedule>()) ||
        !(*plan.getBody().getOps<Schedule>().begin())->hasAttr("verified")) {
      plan.emitError("jq-emit-cuda: jq-check-schedule required");
      return signalPassFailure();
    }
    std::string source;
    llvm::raw_string_ostream os(source);
    if (failed(emitCuda(plan, os)))
      return signalPassFailure();
    std::error_code ec;
    llvm::raw_fd_ostream file(output.getValue(), ec, llvm::sys::fs::OF_Text);
    if (ec) {
      m.emitError("jq-emit-cuda: ") << ec.message();
      return signalPassFailure();
    }
    file << source;
  }
};
} // namespace
LogicalResult emitCuda(Plan plan, llvm::raw_ostream &os) { return Emitter(plan, os).run(); }
} // namespace jq
