#include "jq/Dialect/Sched/Sched.h"
#include "jq/Dialect/Warp/Warp.h"
#include "jq/Support/OpRegistry.h"
#include "jq/Transforms/Passes.h"
#include "mlir/IR/IRMapping.h"
#include "llvm/ADT/SetVector.h"
#include <map>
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
  int64_t offset = 0, columns = 1, flags = 0;
  bool whole = false;
};
// How often a role waits for an event: once, once per tile, or for every page.
enum class When { never, role, tile, page };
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
  DenseSet<std::pair<Attribute, Attribute>> implied; // action, buffer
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
  // Whether an action runs after a writer of the same rows even without the read `besides`.
  bool follows(Action a, Attribute writer, ViewAttr besides = {}) {
    return llvm::any_of(a.getReads().getAsRange<ViewAttr>(), [&](ViewAttr v) {
      if (v == besides || !v.getArrival())
        return false;
      return llvm::any_of(v.getArrival().getAs<ArrayAttr>("writers"), [&](Attribute w) {
        return w == writer || follows(actions.lookup(w), writer);
      });
    });
  }
  void allocateEvents() {
    DenseMap<Attribute, int> phases;
    for (auto [i, p] : llvm::enumerate(s.getBody().getOps<Phase>()))
      for (auto d : p.getBody().getOps<Do>())
        for (auto id : d.getActions())
          phases[id] = i;
    std::map<int, std::pair<int64_t, int64_t>> announced;
    for (auto a : m.getOps<Action>())
      for (auto v : a.getReads().getAsRange<ViewAttr>()) {
        auto info = v.getArrival();
        if (!info || v.getPlace() == Place::acc || v.getPlace() == Place::smem)
          continue;
        bool whole = isa<StringAttr>(info.get("count"));
        auto writers = info.getAs<ArrayAttr>("writers");
        if (!whole && llvm::all_of(writers, [&](Attribute w) { return follows(a, w, v); })) {
          implied.insert({a.getId(), v.getBuffer()});
          continue;
        }
        if (events.count(v.getBuffer()))
          continue;
        int64_t width =
            llvm::divideCeil(buffer(v).getColumns(), std::max(page, integer(info, "cols")));
        Event e{info, 0, width, 0, whole};
        if (string(info, "scope") == "flag") {
          // One flag per rank pair announces all that a phase wrote for other ranks.
          int phase = 0;
          for (auto w : writers)
            phase = std::max(phase, phases.lookup(w));
          auto [it, first] = announced.try_emplace(phase);
          if (first)
            it->second = {alloc(4), alloc(4 * ranks, true)};
          std::tie(e.offset, e.flags) = it->second;
        } else {
          e.offset = alloc(whole ? 4 : 4 * blocks * width);
        }
        events[v.getBuffer()] = e;
      }
  }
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
    set("transit", integer(tile, "transit"));
    set("slots", integer(tile, "slots"));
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
    }
    allocateEvents();
    for (auto [_, n] : arrivals)
      full = std::max(full, n);
    set("full", full);
    set("empty", integer(tile, "groups") * TargetSpec(m).get("mma", "issue_warps") * lanes);
    set("barrier", 1 + integer(tile, "groups") + roles.size());
    for (auto buf : m.getOps<Buffer>())
      if (buf->hasAttr("tally"))
        storage[FlatSymbolRefAttr::get(buf.getSymNameAttr())].offset = alloc(4 * placement.size());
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
      if (buf->hasAttr("tally"))
        continue;
      if (buf->hasAttr("origin")) {
        x.offset = alloc(4 * blocks * rows);
      } else if (buf->hasAttr("counts") || buf->hasAttr("table")) {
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
    for (auto key : {"local", "window", "windows"})
      set(key == StringRef("window") ? "own" : key,
          param(key, StringRef(key) == "windows" ? "uint8_t**" : "uint8_t*", 8));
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
  void event(ViewAttr v, bool signal, bool boundary = false) {
    auto e = events.lookup(v.getBuffer());
    SmallVector<NamedAttribute> attrs = {
        field("scope", e.arrival.get("scope")),
        field("count", signal ? num(1) : v.getArrival().get("count")),
        field("ranks", e.arrival.get("ranks")),
        field("offset", e.offset),
        field("flags", e.flags),
        field("columns", e.columns),
        field("unit", std::max(page, integer(e.arrival, "cols"))),
        field("span", integer(e.arrival, "cols")),
        field("start", v.getStart()),
        field("whole", int64_t(e.whole)),
        field("boundary", int64_t(boundary))};
    if (signal)
      emit<ep::Signal>(attrs);
    else
      emit<ep::Wait>(attrs);
  }
  // Accesses are ordered without a fence through the generic proxy, or through one proxy within a
  // block. A writer of global memory is another block, so there two async accesses need one too.
  bool crosses(ViewAttr v, Action a) {
    if (!v.getArrival())
      return false;
    auto read = string(leaf(a), "read");
    return llvm::any_of(v.getArrival().getAs<ArrayAttr>("writers"), [&](Attribute writer) {
      return string(leaf(actions.lookup(writer)), "write") != read ||
             (v.getPlace() != Place::smem && read != "generic");
    });
  }
  When when(Action a, ViewAttr v) {
    if (!v.getArrival() || v.getPlace() == Place::acc ||
        implied.contains({a.getId(), v.getBuffer()}))
      return When::never;
    if (v.getPlace() == Place::smem)
      return When::page;
    auto e = events.lookup(v.getBuffer());
    return e.whole ? When::role : e.columns == 1 ? When::tile : When::page;
  }
  void fence(ArrayRef<Action> work, When at) {
    llvm::SetVector<StringRef> spaces;
    for (auto a : work)
      for (auto v : a.getReads().getAsRange<ViewAttr>())
        if (when(a, v) == at && crosses(v, a))
          spaces.insert(v.getPlace() == Place::smem ? "shared" : "global");
    for (auto space : spaces)
      emit<ep::Fence>({field("space", space)});
  }
  void await(ArrayRef<Action> work, When at) {
    for (auto a : work)
      for (auto v : a.getReads().getAsRange<ViewAttr>())
        if (when(a, v) == at && v.getPlace() != Place::smem)
          event(v, false);
    fence(work, at);
  }
  void pageLoop(ArrayRef<Action> work, int64_t pages) {
    await(work, When::tile);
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
      await(a, When::page);
      call(a);
      if (producer)
        emit<ep::Signal>({field("scope", "mbarrier"), field("side", "full")});
    }
    if (!producer)
      emit<ep::Signal>({field("scope", "mbarrier"), field("side", "empty")});
  }
  void group(FlatSymbolRefAttr id, Role role, SmallVector<Action> &work, DenseSet<int64_t> &waited,
             int barrier) {
    auto domain = work.front().getDomain();
    int64_t n = 0, k = 0;
    bool routed = false;
    for (auto a : groups[id]) {
      n = std::max(n, attr(a, "n"));
      k = std::max(k, attr(a, "k"));
      for (auto v : a.getReads().getAsRange<ViewAttr>()) {
        if (v.getRows() == Rows::routed)
          routed = true;
        if (when(a, v) == When::role && waited.insert(events.lookup(v.getBuffer()).offset).second)
          event(v, false);
      }
    }
    fence(work, When::role);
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
        if (!llvm::is_contained(paged, a)) {
          await(a, When::tile);
          if (llvm::any_of(a.getReads().getAsRange<ViewAttr>(),
                           [&](ViewAttr v) { return when(a, v) == When::page; }))
            result = a.emitError("jq-warp-to-sched: ")
                     << a.getId() << " reads single pages outside a page loop";
          call(a);
        }
        bool synced = false;
        for (auto v : a.getWrites().getAsRange<ViewAttr>()) {
          auto e = events.lookup(v.getBuffer());
          if (!e.arrival || e.whole)
            continue;
          if (!synced) {
            if (domain == Domain::tiles)
              sync("group", 1, integer(tile, "groups"));
            else
              sync("role", barrier, workers);
          }
          synced = true;
          event(v, true);
        }
      }
    }
    for (auto a : work)
      for (auto v : a.getWrites().getAsRange<ViewAttr>()) {
        auto e = events.lookup(v.getBuffer());
        if (!e.whole)
          continue;
        // Peers may start the next launch once they see the flag. The block raises it at the phase
        // boundary, when none of its roles reads this launch's inputs any more.
        if (string(e.arrival, "scope") == "flag") {
          flags.insert({e.offset, v});
          continue;
        }
        if (workers == int64_t(s.getThreads()))
          sync("block");
        else
          sync("role", barrier, workers);
        event(v, true);
      }
  }
  std::map<int64_t, ViewAttr> flags; // by counter, raised at the next phase boundary
  LogicalResult result = success();
  void program(ep::Plan plan) {
    auto &body = plan.getBody().emplaceBlock();
    b.setInsertionPointToEnd(&body);
    for (auto a : m.getOps<Action>())
      if (!a.getScalar().empty())
        scalar(a);
    auto entry = emit<ep::Entry>(field("launch", s.getLaunchRegs()));
    auto *start = &entry.getBody().emplaceBlock();
    int index = 0;
    bool adjusted = false;
    for (auto phase : s.getBody().getOps<Phase>()) {
      bool adjust = !adjusted && phase->hasAttr("specialized");
      adjusted |= adjust;
      auto quota = [&](Role r) -> int64_t { return adjusted ? r.getRegs() : s.getLaunchRegs(); };
      b.setInsertionPointToEnd(start);
      if (index)
        sync("block");
      // Phases talk through memory only. Each role program builds its own state, and a phase that
      // moves pages starts from a fresh ring.
      if (llvm::any_of(phase.getBody().getOps<Do>(), [&](Do d) {
            return llvm::any_of(d.getActions(), [&](Attribute id) {
              return view(actions[id].getWrites()).getPlace() == Place::smem;
            });
          })) {
        emit<ep::Init>({field("full", layout.get("full")), field("empty", layout.get("empty"))});
        sync("block");
      }
      auto raised = std::exchange(flags, {});
      ep::Warps team;
      for (auto [rid, r] : llvm::enumerate(roles)) {
        b.setInsertionPointToEnd(start);
        // setmaxnreg belongs to a whole warpgroup. Warps with one quota change it together, before
        // they split into roles.
        if (!rid || quota(roles[rid - 1]) != quota(r)) {
          int64_t threads = 0;
          for (auto next : llvm::drop_begin(roles, rid)) {
            if (quota(next) != quota(r))
              break;
            threads += next.getWarps() * lanes;
          }
          team = emit<ep::Warps>(
              {field("start", attr(r, "start") * lanes), field("threads", threads)});
          b.setInsertionPointToEnd(&team.getBody().emplaceBlock());
          if (adjust && quota(r) != s.getLaunchRegs())
            emit<ep::Regs>({field("quota", quota(r)),
                            field("increase", int64_t(quota(r) > s.getLaunchRegs()))});
        }
        auto info = b.getDictionaryAttr({field("index", index++), field("role", r.getIdAttr()),
                                         field("phase", phase.getIdAttr()),
                                         field("start", attr(r, "start") * lanes),
                                         field("threads", r.getWarps() * lanes)});
        b.setInsertionPointToEnd(&team.getBody().front());
        ep::Invoke::create(b, loc, info);
        b.setInsertionPoint(entry);
        auto f = ep::Func::create(b, loc, info);
        b.setInsertionPointToEnd(&f.getBody().emplaceBlock());
        if (!rid)
          for (auto [_, v] : raised)
            event(v, true, true);
        DenseSet<int64_t> waited;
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
    }
  }

public:
  Lowering(ModuleOp module, Schedule schedule)
      : m(module), s(schedule), b(s), loc(s.getLoc()),
        tile(m->getAttrOfType<DictionaryAttr>("jq.tile")), rows(integer(tile, "rows")),
        cols(integer(tile, "cols")), lanes(TargetSpec(m).get("warp", "lanes")),
        ranks(attr(m, "jq.ranks")), limit(attr(m, "jq.max_tokens")), top(attr(m, "jq.top_k")) {}
  LogicalResult run() {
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
    return result;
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
    if (failed(Lowering(m, *schedules.begin()).run()))
      signalPassFailure();
  }
};
} // namespace
} // namespace jq
