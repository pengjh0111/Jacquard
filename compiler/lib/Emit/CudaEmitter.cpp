#include "jq/Dialect/Sched/Sched.h"
#include "jq/Support/IR.h"
#include "jq/Transforms/Passes.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/SaveAndRestore.h"
#include <set>

using namespace mlir;
namespace ep = heddle::execplan;
namespace jq {
#define GEN_PASS_DEF_EMITCUDA
#include "jq/Transforms/Passes.h.inc"
namespace {
struct Printer {
  llvm::raw_ostream &os;
  DictionaryAttr layout;
  int64_t first = 0, last = get("threads"); // threads that reach the current statement
  int64_t get(StringRef k) { return integer(layout, k); }
  LogicalResult scalar(ep::Scalar f) {
    DenseMap<Value, std::string> vars;
    auto &body = f.getBody().front();
    os << "struct Map" << f.getIndex() << " { __device__ __forceinline__ float operator()(";
    for (auto [i, arg] : llvm::enumerate(body.getArguments())) {
      vars[arg] = "x" + std::to_string(i);
      os << (i ? "," : "") << "float " << vars[arg];
    }
    os << ") const {\n";
    for (auto &op : body) {
      if (auto ret = dyn_cast<ep::Return>(op)) {
        os << "return " << vars[ret.getValue()] << "; }};\n";
        continue;
      }
      if (op.getNumResults() != 1)
        return op.emitError("jq-emit-cuda: unsupported scalar operation");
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
  void page(DictionaryAttr d) {
    auto ref = [](int64_t p) { return p < 0 ? std::string("nullptr") : "a.v" + std::to_string(p); };
    auto addr = string(d, "base");
    os << "auto p" << integer(d, "id") << "=jq::Page<Config";
    for (auto key : {"columns", "height", "stride", "bits", "scale_rows", "scale_cols", "pack",
                     "expert", "peer", "returning", "width", "offset"})
      os << "," << integer(d, key);
    os << ",jq::Rows::" << string(d, "rows") << ",jq::Rows::" << string(d, "storage") << ">{";
    if (addr == "param")
      os << ref(integer(d, "param"));
    else
      os << "c." << addr << "Base()+" << integer(d, "offset");
    os << "," << ref(integer(d, "scale")) << "," << (integer(d, "map") < 0 ? "" : "&")
       << ref(integer(d, "map")) << ",";
    auto axis = string(d, "axis");
    os << integer(d, "start");
    if (axis == "k")
      os << "+c.k*" << integer(d, "width");
    else if (axis == "out")
      os << "+c.col*int(Config::cols)";
    os << "};\n";
  }
  void callee(DictionaryAttr d) {
    os << string(d, "cpp") << "<Config,Map" << integer(d, "map") << "," << integer(d, "split")
       << ">";
  }
  void call(DictionaryAttr d) {
    callee(d);
    os << "::run(c";
    for (auto p : d.getAs<ArrayAttr>("args").getAsRange<IntegerAttr>())
      if (p.getInt() < 0)
        os << ",acc";
      else
        os << ",p" << p.getInt();
    os << ");\n";
  }
  void zero(DictionaryAttr d) {
    callee(d);
    os << "::State acc; acc.zero();\n";
  }
  void wait(DictionaryAttr d) {
    if (string(d, "scope") == "mbarrier") {
      os << "c.ring()." << (string(d, "side") == "empty" ? "reserve" : "wait") << "(c.seq);\n";
      return;
    }
    if (integer(d, "whole")) {
      os << "c.waitAll<" << integer(d, "ranks") << ">(" << integer(d, "offset") << ","
         << integer(d, "flags") << ");\n";
      return;
    }
    os << "c.waitPage(" << integer(d, "offset") << "," << integer(d, "columns") << ",";
    if (integer(d, "columns") == 1)
      os << 0;
    else
      os << "(" << integer(d, "start") << "+c.k*Config::page)/" << integer(d, "unit");
    os << "," << integer(d, "count") << ");\n";
  }
  void signal(DictionaryAttr d) {
    if (string(d, "scope") == "mbarrier") {
      os << "c." << (string(d, "side") == "empty" ? "release" : "publish") << "();\n";
      return;
    }
    if (integer(d, "whole")) {
      if (integer(d, "boundary"))
        os << "c.raise<" << integer(d, "ranks") << ">(" << integer(d, "offset") << ","
           << integer(d, "flags") << ");\n";
      else
        os << "c.arriveAll(" << integer(d, "offset") << ");\n";
      return;
    }
    os << "c.signalPage(" << integer(d, "offset") << "," << integer(d, "columns") << ","
       << integer(d, "start") << "/" << integer(d, "unit") << "+c.col*" << integer(d, "span") << "/"
       << integer(d, "unit") << ");\n";
  }
  void sync(DictionaryAttr d) {
    auto scope = string(d, "scope");
    if (scope == "block")
      os << "__syncthreads();\n";
    else if (scope == "group") {
      for (int i = 0; i < integer(d, "threads"); ++i)
        os << "if(c.group==" << i << ")jq::l0::named_bar_sync(" << integer(d, "id") + i
           << ",Config::group_size);\n";
    } else
      os << "jq::l0::named_bar_sync(" << integer(d, "id") << "," << integer(d, "threads") << ");\n";
  }
  void fence(DictionaryAttr d) {
    os << "asm volatile(\"fence.proxy.async."
       << (string(d, "space") == "shared" ? "shared::cta" : "global") << ";\" ::: \"memory\");\n";
  }
  void regs(DictionaryAttr d) {
    os << "jq::l0::regs_" << (integer(d, "increase") ? "inc" : "dec") << "<" << integer(d, "quota")
       << ">();\n";
  }
  LogicalResult loop(ep::Loop l) {
    auto d = l.getInfo();
    auto domain = string(d, "domain");
    if (domain == "pages") {
      os << "#pragma unroll 1\nfor(c.k=0;c.k<" << integer(d, "limit") << ";++c.k,++c.seq)";
      if (integer(d, "producer"))
        os << "if(c.producer())";
    } else {
      os << "c.worker=c.local+" << integer(d, "base") << "; c.workers=" << integer(d, "workers")
         << ";\n";
      if (domain == "tokens" || domain == "experts")
        os << "for(c.token=jq::l0::block_index();c.token<"
           << (domain == "tokens" ? "c.tokens" : "int(Config::experts)") << ";c.token+=gridDim.x)";
      else if (domain == "blocks" || domain == "tiles")
        os << "while(c.next<" << std::max<int64_t>(1, integer(d, "columns")) << ","
           << integer(d, "routed") << "," << (domain == "blocks" ? 1 : 0) << ">())";
      else
        return l.emitError("jq-emit-cuda: invalid domain ") << domain;
    }
    os << "{\n";
    if (failed(body(l.getBody())))
      return failure();
    os << "}\n";
    return success();
  }
  LogicalResult func(ep::Func f) {
    auto d = f.getInfo();
    os << "__device__ __forceinline__ void f" << integer(d, "index")
       << "(const Args &a,uint8_t *smem){\nContext c(smem";
    for (auto k : {"local", "own", "windows", "tokens", "rank", "round"})
      os << ",a.v" << get(k);
    os << ");\nc.setRole(" << integer(d, "start") << "," << integer(d, "threads") << ");\n";
    if (failed(body(f.getBody())))
      return failure();
    os << "}\n";
    return success();
  }
  LogicalResult entry(ep::Entry e) {
    os << "extern \"C\" __global__ __maxnreg__(" << integer(e.getInfo(), "launch")
       << ") void layer(const __grid_constant__ Args a){\n"
       << "extern __shared__ __align__(1024) uint8_t smem[];\n";
    if (failed(body(e.getBody())))
      return failure();
    os << "}\n";
    return success();
  }
  void init(DictionaryAttr d) {
    os << "if(!threadIdx.x)Context::ring(smem).init(" << integer(d, "full") << ","
       << integer(d, "empty") << ");\n";
  }
  // Warps are picked in one chain. Separate ifs would keep every role's state alive through all the
  // others.
  void select(DictionaryAttr d) {
    if (integer(d, "start") > first)
      os << "else ";
    if (auto end = integer(d, "start") + integer(d, "threads"); end < last)
      os << "if(threadIdx.x<" << end << ") ";
  }
  LogicalResult warps(ep::Warps w) {
    auto d = w.getInfo();
    select(d);
    os << "{\n";
    llvm::SaveAndRestore begin(first, integer(d, "start"));
    llvm::SaveAndRestore end(last, integer(d, "start") + integer(d, "threads"));
    if (failed(body(w.getBody())))
      return failure();
    os << "}\n";
    return success();
  }
  void invoke(DictionaryAttr d) {
    select(d);
    os << "f" << integer(d, "index") << "(a,smem);\n";
  }
  LogicalResult body(Region &region) {
    for (auto &op : region.front()) {
      if (auto x = dyn_cast<ep::Func>(op)) {
        if (failed(func(x)))
          return failure();
      } else if (auto x = dyn_cast<ep::Entry>(op)) {
        if (failed(entry(x)))
          return failure();
      } else if (auto x = dyn_cast<ep::Warps>(op)) {
        if (failed(warps(x)))
          return failure();
      } else if (auto x = dyn_cast<ep::Loop>(op)) {
        if (failed(loop(x)))
          return failure();
      } else if (auto x = dyn_cast<ep::Scalar>(op)) {
        if (failed(scalar(x)))
          return failure();
      } else if (auto x = dyn_cast<ep::Call>(op))
        call(x.getInfo());
      else if (auto x = dyn_cast<ep::Page>(op))
        page(x.getInfo());
      else if (auto x = dyn_cast<ep::Zero>(op))
        zero(x.getInfo());
      else if (auto x = dyn_cast<ep::Wait>(op))
        wait(x.getInfo());
      else if (auto x = dyn_cast<ep::Signal>(op))
        signal(x.getInfo());
      else if (auto x = dyn_cast<ep::Regs>(op))
        regs(x.getInfo());
      else if (auto x = dyn_cast<ep::Fence>(op))
        fence(x.getInfo());
      else if (auto x = dyn_cast<ep::Sync>(op))
        sync(x.getInfo());
      else if (auto x = dyn_cast<ep::Init>(op))
        init(x.getInfo());
      else if (auto x = dyn_cast<ep::Invoke>(op))
        invoke(x.getInfo());
      else
        return op.emitError("jq-emit-cuda: unsupported instruction");
    }
    return success();
  }
  LogicalResult run(ep::Plan plan) {
    auto missing = layout.getAs<ArrayAttr>("missing");
    if (!missing.empty()) {
      SmallVector<StringRef> names;
      for (auto k : missing.getAsRange<StringAttr>())
        names.push_back(k.getValue());
      return plan.emitError("missing leaf ops for ")
             << string(layout, "gpu") << ": " << llvm::join(names, "; ");
    }
    std::set<std::string> headers;
    plan.walk([&](ep::Call c) { headers.insert(string(c.getInfo(), "header").str()); });
    os << "#include \"jq/l1/program.cuh\"\n";
    for (auto &h : headers)
      os << "#include \"" << h << "\"\n";
    os << "struct Args {\n";
    int i = 0;
    for (auto d : layout.getAs<ArrayAttr>("params").getAsRange<DictionaryAttr>()) {
      os << string(d, "type") << " v" << i++ << ";\n";
    }
    os << "}; static_assert(sizeof(Args)==" << get("arg_bytes") << ");\n";
    for (auto field : layout)
      if (auto list = dyn_cast<ArrayAttr>(field.getValue());
          list && !list.empty() && isa<IntegerAttr>(list[0])) {
        os << "__constant__ int layer_" << field.getName().getValue() << "[]={";
        for (auto n : list.getAsRange<IntegerAttr>())
          os << n.getInt() << ",";
        os << "};\n";
      }
    os << "struct Config {\n";
    for (auto field : layout)
      if (auto list = dyn_cast<ArrayAttr>(field.getValue());
          list && !list.empty() && isa<IntegerAttr>(list[0]))
        os << "__device__ static int " << field.getName().getValue() << "(int i){return layer_"
           << field.getName().getValue() << "[i];}\n";
    for (auto field : layout)
      if (auto n = dyn_cast<IntegerAttr>(field.getValue()))
        os << "static constexpr long long " << field.getName().getValue() << "=" << n.getInt()
           << ";\n";
    os << "}; using Context=jq::Context<Config>;using Map0=jq::Identity;\n";
    return body(plan.getBody());
  }
};
class EmitCuda : public impl::EmitCudaBase<EmitCuda> {
public:
  using impl::EmitCudaBase<EmitCuda>::EmitCudaBase;
  void runOnOperation() override {
    auto m = getOperation();
    if (!llvm::hasSingleElement(m.getOps<ep::Plan>())) {
      m.emitError("jq-emit-cuda: missing execplan");
      return signalPassFailure();
    }
    auto plan = *m.getOps<ep::Plan>().begin();
    std::string source;
    llvm::raw_string_ostream os(source);
    if (failed(Printer{os, plan.getLayout()}.run(plan)))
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
} // namespace jq
