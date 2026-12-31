#include "jq/Dialect/Warp/Warp.h"
#include "jq/Support/OpRegistry.h"
#include "jq/Transforms/Passes.h"
using namespace mlir;
using namespace heddle::warp;
using namespace heddle::tileview;
namespace jq {
#define GEN_PASS_DEF_CHECKSCHEDULE
#include "jq/Transforms/Passes.h.inc"
namespace {
struct Assignment {
  int phase, order, position;
  ArrayAttr roles;
};
class CheckSchedule : public impl::CheckScheduleBase<CheckSchedule> {
public:
  using impl::CheckScheduleBase<CheckSchedule>::CheckScheduleBase;
  void runOnOperation() override {
    auto m = getOperation();
    if (!llvm::hasSingleElement(m.getOps<Schedule>()) || !m->hasAttr("jq.tile") ||
        !m->hasAttr("jq.gpu")) {
      m.emitError("jq-check-schedule: expected one schedule and decomposed tiles");
      return signalPassFailure();
    }
    auto s = *m.getOps<Schedule>().begin();
    if (failed(bindLeaves(m, ops.getValue())) || failed(check(m, s)))
      return signalPassFailure();
    s->setAttr("verified", UnitAttr::get(&getContext()));
  }
  LogicalResult check(ModuleOp m, Schedule s) {
    TargetSpec gpu(m);
    auto tile = m->getAttrOfType<DictionaryAttr>("jq.tile");
    auto lanes = gpu.get("warp", "lanes"), alloc = gpu.get("registers", "alloc_warps");
    auto regs = gpu.section("registers");
    auto valid = [&](int64_t n) {
      return n >= integer(regs, "min") && n <= integer(regs, "max") && !(n % integer(regs, "step"));
    };
    DenseMap<Attribute, Role> roles;
    DenseMap<Attribute, Action> actions;
    DenseMap<Attribute, Assignment> assigned;
    DenseMap<Attribute, int> order;
    int64_t warps = 0, steady = 0, quota = 0;
    Builder b(&getContext());
    for (auto &op : s.getBody().front())
      if (!isa<Role, Phase>(op))
        return op.emitError("jq-check-schedule: expected warp.role or warp.phase");
    for (auto role : s.getBody().getOps<Role>()) {
      auto n = role.getWarpsAttr().getInt(), r = role.getRegsAttr().getInt();
      if (!roles.try_emplace(role.getIdAttr(), role).second || n <= 0 ||
          n > gpu.get("warp", "per_block"))
        return role.emitError("R3 invalid role or warp count ") << role.getIdAttr() << " " << n;
      if (!valid(r))
        return role.emitError("R3 ")
               << role.getIdAttr() << " needs " << r << " registers, allowed " << regs;
      if (warps % alloc && r != quota)
        return role.emitError("R3 ")
               << role.getIdAttr() << " needs " << r << " registers, allocation unit has " << quota;
      role->setAttr("start", b.getI64IntegerAttr(warps));
      quota = r;
      warps += n;
      steady += lanes * r * n;
    }
    int64_t threads = warps * lanes, launch = s.getLaunchRegsAttr().getInt(),
            cap = integer(regs, "per_block");
    if (threads != s.getThreadsAttr().getInt() || warps > gpu.get("warp", "per_block"))
      return s.emitError("R3 ") << s.getIdAttr() << " needs " << threads << " threads, scheduled "
                                << s.getThreads() << ", limit "
                                << gpu.get("warp", "per_block") * lanes;
    if (!valid(launch) || launch * threads > cap || steady > cap)
      return s.emitError("R3 ") << s.getIdAttr() << " needs launch " << launch << " per thread, "
                                << launch * threads << " open and " << steady
                                << " steady registers, available " << cap;
    for (auto a : m.getOps<Action>()) {
      if (!actions.try_emplace(a.getId(), a).second)
        return a.emitError("R5 duplicate action ") << a.getId();
    }
    int phase = 0, position = 0;
    bool specialized = false;
    for (auto p : s.getBody().getOps<Phase>()) {
      for (auto a : m.getOps<Action>())
        if (a.getDomain() != Domain::tokens && a.getDomain() != Domain::experts &&
            p.getOverAttr() && llvm::is_contained(p.getOverAttr(), a.getGroupAttr()))
          specialized = true;
      if (specialized)
        p->setAttr("specialized", b.getUnitAttr());
      if (!p.getOverAttr() || p.getOverAttr().empty())
        return p.emitError("R5 invalid iteration domain for ") << p.getIdAttr();
      if (auto over = p.getOverAttr()) {
        int i = 0;
        for (auto stage : over)
          if (!order.try_emplace(stage, ++i).second)
            return p.emitError("R5 duplicate stage ") << stage;
      }
      DenseSet<Attribute> used;
      for (auto &op : p.getBody().front())
        if (!isa<Do>(op))
          return op.emitError("jq-check-schedule: expected warp.do");
      for (auto d : p.getBody().getOps<Do>()) {
        if (d.getRoles().empty() || d.getActions().empty())
          return d.emitError("R5 empty assignment");
        for (auto id : d.getActions()) {
          auto a = actions.lookup(id);
          if (!a || assigned.count(id))
            return d.emitError("R5 unknown or repeated action ") << id;
          auto kind = a.getKind();
          auto group = a.getGroupAttr();
          if (!llvm::is_contained(p.getOverAttr(), group))
            return d.emitError("R5 missing group for ") << id;
          used.insert(group);
          int index = order.lookup(group);
          assigned[id] = {phase, index, ++position, d.getRoles()};
          DenseSet<Attribute> unique;
          for (auto rid : d.getRoles()) {
            auto r = roles.lookup(rid);
            if (!r || !unique.insert(rid).second)
              return d.emitError("R1 unknown or repeated role ") << rid;
            if (kind == Kind::mma || kind == Kind::finish) {
              auto unit = gpu.get("mma", kind == Kind::mma ? "issue_warps" : "drain_warps");
              if (r.getWarps() % unit || r->getAttrOfType<IntegerAttr>("start").getInt() % unit)
                return d.emitError("R1 ") << id << " needs aligned groups of " << unit << " warps, "
                                          << rid << " has " << r.getWarps();
            }
            if (auto leaf = a->getAttrOfType<DictionaryAttr>("leaf")) {
              auto need = integer(leaf, "registers"),
                   have = specialized ? int64_t(r.getRegs()) : launch;
              if (need > have)
                return d.emitError("R3 ")
                       << id << " needs " << need << " registers, " << rid << " has " << have;
            }
          }
        }
      }
      if (used.size() != p.getOverAttr().size())
        return p.emitError("R5 unbound iteration group in ") << p.getOverAttr();
      ++phase;
    }

    for (auto a : m.getOps<Action>()) {
      if (!assigned.count(a.getId()))
        return a.emitError("R5 missing assignment for ") << a.getId();
      auto use = assigned.lookup(a.getId());
      for (auto pages : {a.getReads(), a.getWrites()})
        for (auto v : pages.getAsRange<ViewAttr>())
          if (!m.lookupSymbol<Buffer>(v.getBuffer().getValue()))
            return a.emitError("R5 ") << a.getId() << " names unknown buffer " << v.getBuffer();
      for (auto v : a.getReads().getAsRange<ViewAttr>()) {
        if (!v.getArrival()) {
          auto buf = m.lookupSymbol<Buffer>(v.getBuffer().getValue());
          if (!buf || !buf.getArgument())
            return a.emitError("R5 ") << a.getId() << " missing arrival for " << v.getBuffer();
          continue;
        }
        auto writers = v.getArrival().getAs<ArrayAttr>("writers");
        if (!writers || writers.empty())
          return a.emitError("R5 missing writers for ") << a.getId();
        for (auto id : writers) {
          auto def = assigned.lookup(id);
          if (!assigned.count(id))
            return a.emitError("R5 ") << a.getId() << " needs writer " << id;
          if (llvm::none_of(actions.lookup(id).getWrites().getAsRange<ViewAttr>(),
                            [&](ViewAttr w) { return w.getBuffer() == v.getBuffer(); }))
            return a.emitError("R5 ") << id << " does not write " << v.getBuffer();
          if (string(v.getArrival(), "scope") == "flag" && def.phase >= use.phase)
            return a.emitError("R5 ") << a.getId() << " needs a phase boundary after " << id
                                      << ", peers see its rows only then";
          if (v.getPlace() == Place::acc && !gpu.tmem() && def.roles != use.roles)
            return a.emitError("R2 ") << a.getId() << " needs accumulator from " << def.roles
                                      << ", visible only there, assigned " << use.roles;
          if (def.phase == use.phase && def.order == use.order && def.position >= use.position &&
              llvm::any_of(def.roles,
                           [&](Attribute role) { return llvm::is_contained(use.roles, role); }))
            return a.emitError("R5 ") << a.getId() << " needs " << id << " before position "
                                      << use.position << ", got " << def.position;
          bool local = v.getPlace() == Place::smem || v.getPlace() == Place::acc;
          if (!(def.phase < use.phase ||
                (def.phase == use.phase &&
                 (def.order < use.order ||
                  (local && def.order == use.order && actions.lookup(id)->isBeforeInBlock(a))))))
            return a.emitError("R5 ") << a.getId() << " needs earlier writer " << id << ", tile "
                                      << def.order << " vs " << use.order;
        }
      }
      for (auto pages : {a.getReads(), a.getWrites()})
        for (auto v : pages.getAsRange<ViewAttr>()) {
          if (v.getPlace() != Place::peer)
            continue;
          auto link = m->getAttrOfType<DictionaryAttr>("jq.link");
          StringRef need = pages == a.getReads() ? "bulk_read" : "store";
          auto access = link ? link.getAs<ArrayAttr>("access") : ArrayAttr{};
          if (!access || v.getLink() != link.getAs<StringAttr>("name") ||
              !llvm::is_contained(access, b.getStringAttr(need)))
            return a.emitError("R7 ") << a.getId() << " needs " << need << ", available " << access;
        }
      if (a.getKind() == Kind::mma) {
        auto x = view(a.getReads()), w = view(a.getReads(), 1);
        auto types = gpu.section("mma").getAs<ArrayAttr>("encodings");
        a->removeAttr("scale");
        StringRef scale = x.getScale().empty() && w.getScale().empty() ? "none" : "software";
        for (auto d : types.getAsRange<DictionaryAttr>()) {
          if (string(d, "a") != encoding(x.getElement()) ||
              string(d, "b") != encoding(w.getElement()) ||
              string(d, "acc") != encoding(view(a.getWrites()).getElement()))
            continue;
          if (string(d, "scale") == "hardware") {
            auto block = integer(d, "block");
            if (x.getScale().size() != 2 || w.getScale().size() != 2 || x.getScale()[0] != 1 ||
                w.getScale()[0] != 1 || x.getScale()[1] != block || w.getScale()[1] != block)
              continue;
          } else if (string(d, "scale") != scale)
            continue;
          a->setAttr("scale", d.get("scale"));
          break;
        }
        if (!a->hasAttr("scale"))
          return a.emitError("R8 ")
                 << a.getId() << " needs " << encoding(x.getElement()) << "/"
                 << encoding(w.getElement()) << " " << scale << " scale, available " << types;
      }
    }
    auto groups = integer(tile, "groups");
    int64_t named = 1 + groups + roles.size() + integer(tile, "barriers");
    int64_t smem = integer(tile, "smem") + integer(tile, "scratch") + integer(tile, "transit") +
                   integer(tile, "stages") * 2 * sizeof(uint64_t);
    int64_t tmem = gpu.tmem() ? integer(tile, "rows") * integer(tile, "cols") * 4 : 0;
    if (smem > gpu.get("memory", "smem") || tmem > gpu.get("memory", "tmem"))
      return s.emitError("R4 ") << s.getIdAttr() << " needs smem " << smem << ", tmem " << tmem
                                << ", available " << gpu.section("memory");
    if (named > gpu.get("barriers", "named"))
      return s.emitError("R6 ") << s.getIdAttr() << " needs " << named
                                << " named barriers, available " << gpu.get("barriers", "named");
    s->setAttr("smem", b.getI64IntegerAttr(smem));
    s->setAttr("tmem", b.getI64IntegerAttr(tmem));
    return success();
  }
};
} // namespace
} // namespace jq
