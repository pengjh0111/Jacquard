#include "jq/Dialect/Sched/Sched.h"
#include "jq/Dialect/Warp/Warp.h"
#include "jq/Support/OpRegistry.h"
#include "jq/Transforms/Passes.h"
#include "mlir/IR/IRMapping.h"
#include "llvm/ADT/SetVector.h"
#include <set>

using namespace mlir;
using namespace heddle::tileview;
using namespace heddle::warp;
namespace ep = heddle::execplan;
namespace jq {
#define GEN_PASS_DEF_WARPTOSCHED
#include "jq/Transforms/Passes.h.inc"
namespace {
struct Binding {
  int64_t param = -1, scale = -1, map = -1, offset = 0, height = 0;
  StringRef base = "local";
};
struct Event {
  DictionaryAttr arrival;
  int64_t offset = 0, columns = 1;
  bool whole = false;
};
class Lowering {
  ModuleOp m;
  Schedule s;
  OpBuilder b;
  Location loc;
  DictionaryAttr tile;
  NamedAttrList layout;
  SmallVector<Attribute> params;
  DenseMap<Attribute, Binding> storage;
  DenseMap<Attribute, Event> events;
  DenseMap<Attribute, Action> actions;
  DenseMap<Attribute, ArrayAttr> assigned;
  DenseMap<Attribute, int64_t> maps;
  DenseMap<Attribute, SmallVector<Action>> groups;
  SmallVector<Role> roles;
  int64_t rows, cols, lanes, localExperts, ranks, limit, top, blocks;
  int64_t localBytes = 0, windowBytes = 0, paramBytes = 0;
  int value = 0;
  IntegerAttr num(int64_t n) { return b.getI64IntegerAttr(n); }
  StringAttr str(StringRef v) { return b.getStringAttr(v); }
  NamedAttribute field(StringRef k, Attribute v) { return b.getNamedAttr(k, v); }
  NamedAttribute field(StringRef k, int64_t n) { return field(k, num(n)); }
  NamedAttribute field(StringRef k, StringRef v) { return field(k, str(v)); }
  template <class T> T emit(ArrayRef<NamedAttribute> attrs) {
    return T::create(b, loc, b.getDictionaryAttr(attrs));
  }
  void set(StringRef k, int64_t n) { layout.set(k, num(n)); }
  Buffer buffer(ViewAttr v) { return m.lookupSymbol<Buffer>(v.getBuffer().getValue()); }
  int64_t attr(Operation *op, StringRef key, int64_t def = 0) {
    auto i = op->getAttrOfType<IntegerAttr>(key);
    return i ? i.getInt() : def;
  }
  int64_t alloc(int64_t bytes, bool window = false) {
    auto &cursor = window ? windowBytes : localBytes;
    auto start = cursor;
    cursor += llvm::alignTo(bytes, 128);
    return start;
  }
  int64_t param(StringRef source, StringRef type, int64_t bytes,
                ArrayRef<NamedAttribute> extra = {}) {
    paramBytes = llvm::alignTo(paramBytes, std::min<int64_t>(bytes, 64));
    NamedAttrList list;
    list.set("source", str(source));
    list.set("type", str(type));
    list.set("offset", num(paramBytes));
    list.append(extra.begin(), extra.end());
    paramBytes += bytes;
    params.push_back(list.getDictionary(m.getContext()));
    return params.size() - 1;
  }
  DictionaryAttr leaf(Action a) { return a->getAttrOfType<DictionaryAttr>("leaf"); }
  void allocate() {
    set("page", page);
    auto placement = m->getAttrOfType<ArrayAttr>("jq.placement");
    SmallVector<int64_t> sizes(ranks, 0);
    SmallVector<Attribute> owners, indices;
    for (auto list : placement.getAsRange<ArrayAttr>()) {
      auto owner = cast<IntegerAttr>(list[0]).getInt();
      owners.push_back(num(owner));
      indices.push_back(num(sizes[owner]++));
    }
    localExperts = *llvm::max_element(sizes);
    auto capacity = limit * ranks * std::min(top, localExperts) + localExperts * (rows - 1);
    blocks = llvm::divideCeil(capacity, rows);
    set("experts", placement.size());
    set("local_experts", localExperts);
    set("blocks", blocks);
    set("ranks", ranks);
    set("limit", limit);
    set("top", top);
    set("sms", attr(m, "jq.sms"));
    set("threads", s.getThreads());
    set("launch", s.getLaunchRegs());
    set("smem", attr(s, "smem"));
    set("lanes", lanes);
    set("rows", rows);
    set("cols", cols);
    set("stages", integer(tile, "stages"));
    set("groups", integer(tile, "groups"));
    set("slice", integer(tile, "slice"));
    set("ring_bytes", integer(tile, "smem"));
    set("scratch", integer(tile, "scratch"));
    set("by_rows", string(tile, "partition") == "rows");
    set("group_size", TargetSpec(m).get("mma", "issue_warps") * lanes);
    layout.set("owners", b.getArrayAttr(owners));
    layout.set("indices", b.getArrayAttr(indices));
    for (auto role : s.getBody().getOps<Role>())
      roles.push_back(role);
    for (auto p : s.getBody().getOps<Phase>())
      for (auto d : p.getBody().getOps<Do>())
        for (auto id : d.getActions())
          assigned[id] = d.getRoles();
    set("leaf_barrier",1+integer(tile,"groups")+roles.size());
    int64_t full = 0;
    DenseMap<Attribute, int64_t> arrivals;
    for (auto a : m.getOps<Action>()) {
      actions[a.getId()] = a;
      groups[a.getGroupAttr()].push_back(a);
      auto out = view(a.getWrites());
      if (out.getPlace() == Place::smem) {
        auto &off = storage[out.getBuffer()];
        off.base = "smem";
        off.offset = out.getRows() == Rows::range
                         ? rows * page * out.getElement().getIntOrFloatBitWidth() / 8
                         : 0;
        if (leaf(a))
          arrivals[a.getGroupAttr()] += integer(leaf(a), "arrivals");
      }
      for (auto v : a.getReads().getAsRange<ViewAttr>()) {
        auto info = v.getArrival();
        if (!info || v.getPlace() == Place::acc || v.getPlace() == Place::smem ||
            events.count(v.getBuffer()))
          continue;
        bool whole = isa<StringAttr>(info.get("count"));
        int64_t width =
            llvm::divideCeil(buffer(v).getColumns(), std::max(page, integer(info, "cols")));
        int64_t off = alloc(whole ? 4 : 4 * blocks * width);
        events[v.getBuffer()] = {info, off, width, whole};
      }
    }
    for (auto [_, n] : arrivals)
      full = std::max(full, n);
    set("full", full);
    set("empty", integer(tile, "groups") * TargetSpec(m).get("mma", "issue_warps") * lanes);
    set("clear", localBytes);
    for (auto buf : m.getOps<Buffer>()) {
      auto id = FlatSymbolRefAttr::get(buf.getSymNameAttr());
      auto &x = storage[id];
      auto height = attr(buf, "height");
      auto scale = buf->getAttrOfType<DenseI64ArrayAttr>("scale");
      auto width = buf.getColumns();
      auto bits = attr(buf, "bits");
      bool expert = height && buf->getAttrOfType<BoolAttr>("expert").getValue();
      bool token = buf->getAttrOfType<StringAttr>("storage").getValue() == "token";
      bool returning = buf->hasAttr("returning") && !token;
      x.height = height      ? height * (expert ? localExperts : 1)
                 : token     ? limit
                 : returning ? limit * top
                             : blocks * rows;
      if (buf->hasAttr("counts") || buf->hasAttr("table")) {
        bool count = buf->hasAttr("counts");
        x.base = "window";
        x.offset = alloc(4 * localExperts * ranks * (count ? 1 : limit), true);
        set(count ? "counts" : "table", x.offset);
      } else if (buf.getArgument() || buf->hasAttr("result")) {
        x.base = "param";
        auto key = buf->getAttrOfType<StringAttr>("key");
        StringRef source = height ? "weight" : buf->hasAttr("result") ? "output" : "input";
        x.param = param(source, "uint8_t*", 8,
                        {field("key", key ? key.getValue() : ""), field("columns", width),
                         field("height", height), field("index", attr(buf, "argument", -1)),
                         field("expert", int64_t(expert)), field("pack", attr(buf, "pack")),
                         field("bits", bits)});
        if (height && !scale.empty())
          x.scale = param("scale", "uint8_t*", 8,
                          {field("key", str(key.str() + "_scale")), field("parent", x.param),
                           field("rows", scale[0]), field("cols", scale[1])});
      } else if (x.base != "smem") {
        bool acc = false, window = returning;
        for (auto a : m.getOps<Action>()) {
          for (auto v : a.getWrites().getAsRange<ViewAttr>())
            if (v.getBuffer() == id)
              acc = v.getPlace() == Place::acc;
          for (auto v : a.getReads().getAsRange<ViewAttr>())
            if (v.getBuffer() == id && v.getPlace() == Place::peer)
              window = true;
        }
        if (!acc) {
          x.base = window ? "window" : "local";
          x.offset = alloc(x.height * attr(buf, "stride"), window);
        }
      }
    }
    for (auto a : m.getOps<Action>())
      if (leaf(a) && string(leaf(a), "transport") == "tma") {
        auto v = view(a.getReads());
        auto &x = storage[v.getBuffer()];
        auto buf = buffer(v);
        if (x.map < 0)
          x.map = param("tma", "CUtensorMap", 128,
                        {field("parent", x.param), field("base", x.base),
                         field("address", x.offset), field("height", x.height),
                         field("rows", v.getRows() == Rows::range ? cols : rows),
                         field("columns", buf.getColumns()), field("bits", attr(buf, "bits")),
                         field("stride", attr(buf, "stride"))});
      }
    for (auto key : {"local", "windows"})
      set(key, param(key, StringRef(key) == "local" ? "uint8_t*" : "uint8_t**", 8));
    for (auto key : {"tokens", "rank", "round"})
      set(key, param(key, "unsigned", 4));
    set("workspace", localBytes);
    set("window", windowBytes);
    set("arg_bytes", llvm::alignTo(paramBytes, 64));
    layout.set("params", b.getArrayAttr(params));
  }
  void scalar(Action a) {
    auto id = maps.size() + 1;
    maps[a.getId()] = id;
    auto f = ep::Scalar::create(b, loc, id);
    IRMapping mapping;
    a.getScalar().cloneInto(&f.getBody(), mapping);
    auto *end = f.getBody().front().getTerminator();
    OpBuilder at(end);
    ep::Return::create(at, loc, end->getOperand(0));
    end->erase();
  }
  int addPage(ViewAttr v) {
    auto buf = buffer(v);
    auto &x = storage[v.getBuffer()];
    auto sc = v.getScale();
    bool expert = buf->hasAttr("expert") && buf->getAttrOfType<BoolAttr>("expert").getValue();
    auto id = ++value;
    emit<ep::Page>(
        {field("id", id),
         field("base", x.base),
         field("offset", x.offset),
         field("param", x.param),
         field("scale", x.scale),
         field("map", x.map),
         field("columns", buf.getColumns()),
         field("height", attr(buf, "height")),
         field("stride", attr(buf, "stride")),
         field("rows", stringifyRows(v.getRows())),
         field("storage", stringifyRows(v.getStorage())),
         field("axis", stringifyAxis(v.getAxis())),
         field("start", v.getStart()),
         field("width", v.getWidth()),
         field("bits", attr(buf, "bits")),
         field("pack", attr(buf, "pack")),
         field("expert", int64_t(expert)),
         field("peer", int64_t(v.getPlace() == Place::peer)),
         field("returning", int64_t(buf->hasAttr("returning") && v.getRows() == Rows::routed)),
         field("scale_rows", sc.empty() ? 0 : sc[0]),
         field("scale_cols", sc.empty() ? 0 : sc[1])});
    return id;
  }
  SmallVector<NamedAttribute> binding(Action a) {
    return {field("cpp", leaf(a).get("cpp")), field("header", leaf(a).get("header")),
            field("map", maps.lookup(a.getId())), field("split", split(a))};
  }
  void call(Action a) {
    SmallVector<Attribute> args;
    for (auto pages : {a.getReads(), a.getWrites()})
      for (auto v : pages.getAsRange<ViewAttr>())
        args.push_back(num(v.getPlace() == Place::acc ? -1 : addPage(v)));
    auto attrs = binding(a);
    attrs.push_back(field("args", b.getArrayAttr(args)));
    emit<ep::Call>(attrs);
  }
  void sync(StringRef scope, int id = 0, int threads = 0) {
    emit<ep::Sync>({field("scope", scope), field("id", id), field("threads", threads)});
  }
  void event(ViewAttr v, bool signal) {
    auto e = events.lookup(v.getBuffer());
    SmallVector<NamedAttribute> attrs = {
        field("scope", e.arrival.get("scope")),
        field("count", signal ? num(1) : v.getArrival().get("count")),
        field("ranks", e.arrival.get("ranks")),
        field("offset", e.offset),
        field("columns", e.columns),
        field("unit", std::max(page, integer(e.arrival, "cols"))),
        field("span", integer(e.arrival, "cols")),
        field("start", v.getStart()),
        field("whole", int64_t(e.whole))};
    if (signal)
      emit<ep::Signal>(attrs);
    else
      emit<ep::Wait>(attrs);
  }
  void fence(ViewAttr v, Action a) {
    if (!v.getArrival() || string(leaf(a), "read") != "async")
      return;
    for (auto writer : v.getArrival().getAs<ArrayAttr>("writers"))
      if (string(leaf(actions.lookup(writer)), "write") == "generic") {
        emit<ep::Fence>({field("space", v.getPlace() == Place::smem ? "shared" : "global")});
        return;
      }
  }
  void pageLoop(ArrayRef<Action> work, int64_t pages) {
    OpBuilder::InsertionGuard guard(b);
    Action first = work.front();
    auto loop = emit<ep::Loop>(
        {field("domain", "pages"), field("limit", pages),
         field("producer", int64_t(view(first.getWrites()).getPlace() == Place::smem))});
    b.setInsertionPointToEnd(&loop.getBody().emplaceBlock());
    bool producer = view(first.getWrites()).getPlace() == Place::smem;
    if (!producer)
      emit<ep::Wait>({field("scope", "mbarrier"), field("side", "full")});
    for (auto a : work) {
      if (producer)
        emit<ep::Wait>({field("scope", "mbarrier"), field("side", "empty")});
      for (auto v : a.getReads().getAsRange<ViewAttr>()) {
        auto e = events.lookup(v.getBuffer());
        if (e.arrival && !e.whole)
          event(v, false);
        if (v.getPlace() == Place::smem || !e.whole || v.getAxis()==Axis::k)
          fence(v, a);
      }
      call(a);
      if (producer)
        emit<ep::Signal>({field("scope", "mbarrier"), field("side", "full")});
    }
    if (!producer)
      emit<ep::Signal>({field("scope", "mbarrier"), field("side", "empty")});
  }
  void group(FlatSymbolRefAttr id, Role role, SmallVector<Action> &work,
             DenseSet<Attribute> &waited, int barrier) {
    auto domain = work.front().getDomain();
    int64_t n = 0, k = 0;
    bool routed = false;
    for (auto a : groups[id]) {
      n = std::max(n, attr(a, "n"));
      k = std::max(k, attr(a, "k"));
      for (auto v : a.getReads().getAsRange<ViewAttr>()) {
        if (v.getRows() == Rows::routed)
          routed = true;
        auto e = events.lookup(v.getBuffer());
        if (e.whole && waited.insert(v.getBuffer()).second)
          event(v, false);
      }
    }
    auto ids = assigned.lookup(work.front().getId());
    int64_t workers = 0, base = 0;
    for (auto r : roles)
      if (llvm::is_contained(ids, r.getIdAttr())) {
        if (r == role)
          base = workers;
        workers += lanes * r.getWarps();
      }
    {
      OpBuilder::InsertionGuard guard(b);
      auto loop = emit<ep::Loop>({field("group", id), field("domain", stringifyDomain(domain)),
                                  field("columns", n / cols), field("routed", int64_t(routed)),
                                  field("workers", workers), field("base", base)});
      b.setInsertionPointToEnd(&loop.getBody().emplaceBlock());
      SmallVector<Action> paged;
      for (auto a : work) {
        auto x = view(a.getReads()), y = view(a.getWrites());
        if (y.getPlace() == Place::acc)
          emit<ep::Zero>(binding(a));
        if (x.getPlace() == Place::smem || y.getPlace() == Place::smem)
          paged.push_back(a);
      }
      if (!paged.empty())
        pageLoop(paged, k / page);
      for (auto a : work) {
        if (!llvm::is_contained(paged, a))
          call(a);
        for (auto v : a.getWrites().getAsRange<ViewAttr>()) {
          auto e = events.lookup(v.getBuffer());
          if (e.arrival && !e.whole) {
            if (domain == Domain::tiles)
              sync("group", 1, integer(tile, "groups"));
            else
              sync("role", barrier, workers);
            event(v, true);
          }
        }
      }
    }
    for (auto a : work)
      for (auto v : a.getWrites().getAsRange<ViewAttr>()) {
        auto e = events.lookup(v.getBuffer());
        if (e.whole) {
          if (workers == int64_t(s.getThreads()))
            sync("block");
          else
            sync("role", barrier, workers);
          event(v, true);
        }
      }
  }
  void program(ep::Plan plan) {
    auto &body = plan.getBody().emplaceBlock();
    b.setInsertionPointToEnd(&body);
    for (auto a : m.getOps<Action>())
      if (!a.getScalar().empty())
        scalar(a);
    SmallVector<DictionaryAttr> invocations;
    int index = 0;
    bool adjusted = false;
    for (auto phase : s.getBody().getOps<Phase>()) {
      if (index)
        invocations.push_back({});
      for (auto [rid, r] : llvm::enumerate(roles)) {
        auto info = b.getDictionaryAttr({field("index", index++), field("role", r.getIdAttr()),
                                         field("phase", phase.getIdAttr()),
                                         field("start", attr(r, "start") * lanes),
                                         field("threads", r.getWarps() * lanes)});
        auto f = ep::Func::create(b, loc, info);
        invocations.push_back(info);
        OpBuilder::InsertionGuard guard(b);
        b.setInsertionPointToEnd(&f.getBody().emplaceBlock());
        if (!adjusted && phase->hasAttr("specialized") && s.getLaunchRegs() != r.getRegs())
          emit<ep::Regs>({field("quota", r.getRegs()),
                          field("increase", int64_t(r.getRegs() > s.getLaunchRegs()))});
        DenseSet<Attribute> waited;
        for (auto id : phase.getOverAttr().getAsRange<FlatSymbolRefAttr>()) {
          SmallVector<Action> work;
          for (auto d : phase.getBody().getOps<Do>())
            if (llvm::is_contained(d.getRoles(), r.getIdAttr()))
              for (auto ref : d.getActions())
                if (actions[ref].getGroupAttr() == id)
                  work.push_back(actions[ref]);
          if (!work.empty())
            group(id, r, work, waited, 1 + integer(tile, "groups") + rid);
        }
      }
      adjusted |= phase->hasAttr("specialized");
    }
    emit<ep::Init>({field("full", layout.get("full")), field("empty", layout.get("empty"))});
    sync("block");
    for (auto info : invocations)
      if (info)
        ep::Invoke::create(b, loc, info);
      else
        sync("block");
  }

public:
  Lowering(ModuleOp module, Schedule schedule)
      : m(module), s(schedule), b(s), loc(s.getLoc()),
        tile(m->getAttrOfType<DictionaryAttr>("jq.tile")), rows(integer(tile, "rows")),
        cols(integer(tile, "cols")), lanes(TargetSpec(m).get("warp", "lanes")),
        ranks(attr(m, "jq.ranks")), limit(attr(m, "jq.max_tokens")), top(attr(m, "jq.top_k")) {}
  void run() {
    std::set<std::string> missing;
    for (auto a : m.getOps<Action>())
      if (!leaf(a))
        missing.insert(missingLeaf(a));
    allocate();
    SmallVector<Attribute> errors;
    for (auto &error : missing)
      errors.push_back(str(error));
    layout.set("missing", b.getArrayAttr(errors));
    layout.set("gpu", TargetSpec(m).gpu.get("name"));
    auto plan = ep::Plan::create(b, loc, layout.getDictionary(m.getContext()));
    if (missing.empty())
      program(plan);
    else
      plan.getBody().emplaceBlock();
    for (auto &op : llvm::make_early_inc_range(m.getBody()->getOperations()))
      if (&op != plan.getOperation())
        op.erase();
    m->removeAttr("jq.tile");
  }
};
class WarpToSched : public impl::WarpToSchedBase<WarpToSched> {
  void runOnOperation() override {
    auto m = getOperation();
    auto schedules = m.getOps<Schedule>();
    if (!llvm::hasSingleElement(schedules) || !(*schedules.begin())->hasAttr("verified")) {
      m.emitError("jq-warp-to-sched: jq-check-schedule must pass first");
      return signalPassFailure();
    }
    Lowering(m, *schedules.begin()).run();
  }
};
} // namespace
} // namespace jq
