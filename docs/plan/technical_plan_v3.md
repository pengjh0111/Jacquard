# Jacquard 技术方案（v3）

Dec 14, 2026 · @Iris Gagné

v3 保留 v2 的对象模型和“编译期保证合法、运行期只做选择”，改动三处：对象图覆盖整个 MoE 层，编译器在 warp 粒度上统一编排 router、top-k、规划、专家与 combine；静动态混合调度写成一个具体算法；硬件知识分成文档能力、运行期查询与实测标定三类，合法性只依赖前两类。机制的默认取舍按 M2 实测确定。

## 1 研究问题与贡献

**研究表述。** Jacquard 把整个 MoE 层编译成一张 warp 级对象图（操作数页、计算状态、归约与控制对象），并用静动态混合算法调度它。与路由无关的部分在编译期按批大小档静态排程，包括 router 与 top-k 的分解、权重的投机预取与静态前缀。与路由相关的部分在每次调用时，由每个 SM 复制执行的规划按标定成本做注水式划分。执行期只处理就绪与尾部领取。编译器保证计划合法，选择只依赖标定后的成本。

**问题。** 路由每次都改变各专家的 token 数 c\_e，进而改变权重复用、状态大小、可并行的工作量与就绪关系。M1.5 暴露了两类损失：

- **放置固定。** B = 1 时 SM 间负载最大值与均值之比为 1.956；zipf 1.2、B = 256 时为 1.591，尾部 764 µs。
- **阶段串行。** B = 1 时 router、top-k、plan 三段的 trace 跨度为 8.5、13.6、17.3 µs（trace 本身有 1.44–1.68 倍开销）。同一调用的全部权重约 72 MiB，按 M2 测得的 2.62 TB/s 只需约 29 µs，小 B 时前导与阶段边界和流式读取在同一量级。

固定的 tile 任务体与按阶段执行都无法同时处理这两类损失：前者要按路由重新分组与放置，后者要跨算子的 warp 级流水。

**三点贡献。**

1. **整程序 warp 级编排。** 路由、top-k、规划、激活收集、专家收缩、SwiGLU 与 combine 都表示为对象上的 fill、step、move、reduce、finish 与控制操作。tile 任务与阶段都不再是调度单位：算子之间没有全局屏障，依赖精确到对象（行组、专家的中间激活、token 的 combine）。内存角色可以越过算子边界预取，例如 w13 的归约还在进行时，w2 的权重页已经读入环中。
2. **静动态混合调度算法。** 编译期对每个批大小档做静态综合：角色布局、寄存器与 smem 划分、前导的分解与放置、静态前缀，以及运行期查的成本表。每次调用，每个 SM 复制执行同一个规划，在一条静态排序的工作线上按成本注水划分，计入静态负载与切口归约的代价，复杂度 O(B·k + E)。执行期，工作线末尾一段留给空闲 SM 领取，吸收成本模型的误差。
3. **与硬件解耦的机制层。** 对象机制建立在 TMA、mbarrier、cluster 与 DSMEM、L2 缓存策略、原子和 PDL 这些原语上。能力来自文档，限制来自运行期查询，成本来自标定，合法性只依赖前两者。换一个目标，编译器得到另一份合法菜单与另一组成本，编译器代码不变。

单个机制都不新（第 12 节）。论点落在两处：把整个层作为 warp 级对象图统一编排；以及由路由驱动、由标定成本支撑、由编译器保证合法的混合调度。

## 2 范围与设计原则

**范围。** 编译与评测的单位仍是一个 MoE 层：router、top-k、路由专家、可选的 shared expert（MoESpec.shared，Qwen3-30B-A3B 为 null）与 combine，单 GPU 或单节点 EP，场景是 decode。首个验证配置是 Qwen3-30B-A3B（H = 2048，I = 768，E = 128，top-8，BF16）。批大小档在现有的 1–256 之外增加 512 与 1024：只有 c\_e 超过一个状态能容纳的 token 数时，一页权重才需要多个消费者；sm\_90a、BF16 下这个上限是 256，而 c\_e ≤ B，所以这种情形只在 B > 256 时出现（第 4 节）。

**沿用部分。** 前端（torch.export → jq\_graph）、MoESpec、EP 扩展、构建产物、框架接入、诊断与追踪沿用 v1；对象模型与模板菜单沿用 v2，按本文修订。

**设计原则**

1. **基于机制，不基于型号。** 设计只引用硬件机制。数值只能来自三处：文档给出的能力（TargetSpec）、运行期查询（DeviceInfo）、实测标定（标定文件）。编译器、运行时与 jq-lib 的源码中没有设备常量（AGENTS.md 规则 1）。
2. **合法性与选择分离。** 计划是否合法只取决于能力与资源限制；在合法计划之间如何选择只取决于标定成本。目标设备没有标定文件时，编译报错并给出生成命令，不使用默认数值（规则 2）。
3. **编译期保证合法，运行期只做选择**（v2）；运行时只填表，不生成代码（v1）。
4. **规划在设备端复制执行**（v1）：每个 SM 读同一份路由结果，用同一个确定性函数算出全局计划，只取自己那一份。
5. **字节次序静态，划分与共享动态**（v2）；静态前缀可以在路由完成前开始。
6. **关键路径上的跨 SM 跳转是一等成本。** H800 上一跳 0.6–0.7 µs。编排的目标之一是减少关键路径上的跳数；等待一律用紧轮询。

**实现顺序。** 先建好 warp 粒度的完整 lowering 基础，包括标定层（M3、M4）；再在其上实现混合调度算法（M5）；最后实测并优化（M6）。里程碑与验收见 [Jacquard 实现 TODO（v3）](https://claude.ai/artifact/6fg2f87eSmUM7mNixQTLtN)。

## 3 整程序对象图

整个 MoE 层的每个算子都降为对象上的操作。下表是 Qwen3-30B-A3B 的映射；shared expert 存在时与 w13、w2 相同，只是 token 域与路由无关。

| 算子 | 对象 | 操作 | 依赖 | 与路由相关 |
| --- | --- | --- | --- | --- |
| router：logits = x · Wrᵀ | Wr 页（E × H，512 KiB）、x 页、logit 状态 | fill、step；按 K 切分时加 reduce；finish 写 logits | x 就绪（PDL wait 之后） | 否 |
| softmax、top-k、重归一 | logits → 路由对象（ids、权重） | select（控制操作） | 该 token 的全部 logits | 否 |
| 规划 | 路由对象 → 本 SM 的命令流、页的缓存策略、事件目标值 | plan（控制操作，每个 SM 复制执行） | 全部路由对象 | 是 |
| 激活收集 | 按 token 列表取 x 的行，组成激活页 | fill（bulk 行拷贝） | 规划 | 是 |
| w13 与 SwiGLU | W13 页、状态 (e, 行组, token 块, k 进度)、切口归约 | fill、step、move、reduce、finish（SwiGLU 后写 h） | 激活页 | 是 |
| w2 | W2 页、h 页、状态 | fill、step、finish（乘路由权重后写槽位） | 专家 e 的全部 w13 finish | 是 |
| combine | 每个 (token, 行块) 的 k 个槽位 | reduce（固定顺序，最后到达者求和） | 该 token 的 k 个 w2 finish | 是 |

**没有阶段屏障。** 依赖精确到对象：w2(e) 只等专家 e 的中间激活，combine(t) 只等 token t 的 k 个贡献。生产者 warp 按命令顺序为各 WG 的环取页，只受槽位数限制，所以 w2 的权重页会在 w13 收尾、切口归约与信号传递期间进入环中。H800 上每个 SM 在途 128 KiB 时，一个环约容纳 6 µs 的流式读取，足以盖住 w13 与 w2 之间一跳信号加一次归约（约 3–4 µs）。

**角色是静态的，工作不是。** 每个 kernel 变体的 CTA 角色布局（控制 warp、生产者 warp、若干计算 WG）与寄存器划分在编译期确定（第 6 节）。一个计算 WG 在一次调用中做什么，由它的命令流决定：可能先算 router 的几行，再算专家 e3 行组 g5 的后半段 k，再开始 e4 的行组 g0。原来属于一个 tile 任务的 k 区间可以分到两个 SM 上，再经切口归约合并；同一个 SM 的两个 WG 也可以同时推进不同专家的状态。

**前导的编排（以 B = 1 为例）。** 关键路径是 x 就绪 → router → top-k → 规划 → 第一页专家权重。

- router 按行切到各 SM，每个 SM 算一两个 logit，读 4–8 KiB 的 Wr；Wr 在 PDL 的 wait 之前已预取进 L2。
- 各 SM 写出 logit 后对同一个计数器加一；所有 SM 等计数器到齐（一跳），读回 128 个 logit，在本地做 top-k 与规划，不再有第二跳。
- 前导期间 HBM 基本空闲。生产者按静态前缀把每个专家 w13 的前几页预取进 L2（evict\_last）。B = 1 时只有 8/128 的预取会被用到，但它占用的是本来空闲的带宽，换来的是选中专家的首页命中 L2。

B 较大、几乎所有专家都活跃时，router 改为按 (专家组, token 组) 二维切分，top-k 按 token 组分布执行并多一跳，静态前缀直接把权重页读入 smem 环（第 6 节）。这些都是按批大小档做的静态决定。

&#91;embedded content: B = 1 时一个 SM 上各角色的工作 · 示意\]

前导期间计算 WG 空闲，HBM 用于预取；w13 与 w2 的边界上，生产者已经在为 w2 取页，计算 WG 只等切口归约与一跳信号。

## 4 对象、作用域与共享

v2 的三类对象与五种操作保留，增加控制对象与三种控制操作，并按 M2 修订共享的实现。

| 对象 | 例子 | 物理位置 | 大小（Qwen3-30B-A3B，BF16） |
| --- | --- | --- | --- |
| 操作数页 | 权重页 (tensor, e, g, kb)、激活页、h 页 | 消费者 WG 的 smem 槽位 | 权重页 16 或 32 KiB；激活页 N × 64 × 2 B |
| 计算状态 | (e, 行组, token 块, k 进度) | WG 寄存器；挂起时在本地 smem、cluster 对端 smem 或全局内存；sm\_100 上在 TMEM | 64 行 × N × 4 B：N = 8 时 2 KiB，N = 256 时 64 KiB |
| 归约 | 切口部分和、combine 槽位 | 归约方的 smem 或全局槽位 | 与状态相同；combine 每个 (token, 行块) 有 k 个槽位 |
| 控制对象 | 路由结果、命令流、事件、领取计数器 | smem 与全局工作区 | 命令 32 B；事件与计数器各一个字 |

**操作。** fill、step、move、reduce、finish（v2），加上 select（top-k 与重归一）、plan（复制规划）、claim（尾部领取）三种控制操作。

**作用域。** wg、cta、cluster、gpu、sys（v2）。cluster 默认大小为 2：H800 上两个 SM 的配对由 TPC 固定，66 个 cluster 用满全部 132 个 SM。

**何时一页需要多个消费者。** 一个状态能容纳的 token 数有上限 N\_max，由 MMA 指令的 N 范围与寄存器预算决定（sm\_90a、BF16 为 256）。

- **c\_e ≤ N\_max：一页一个消费者。** 计算比取页慢时，划分会给这个 SM 少分页（第 6 节），也不需要共享。H800 上 N = 256 时每页计算约 0.56 µs，满载时每个 SM 取一页约 0.83 µs，仍是取页更慢。
- **c\_e > N\_max：一页被 n\_e = ⌈c\_e / N\_max⌉ 个状态消费。** 空间共享：不同 SM 上的状态在差不多同一时间读同一页，第二个读者命中 L2。时间共享：同一个 SM 依次处理各块，后面的块重读这一页，靠 L2 保留。

因为 c\_e ≤ B，sm\_90a、BF16 下跨 SM 共享只在 B > 256、EP 或寄存器预算更紧的目标上出现。主配置 B ≤ 256 时，规划选择的始终是单消费者。

**共享的实现。**

- **默认走 L2。** 消费者各自用 TMA unicast 读同一页，第二个读者命中 L2。会被再读的页用 evict\_last，只读一次的流用 evict\_first；策略由规划写进页表。
- **TMA multicast 是候选。** 要求 multicast 能力、消费者在同一 cluster、各 CTA 的目标槽位偏移相同（v2 的消费者组环），只在标定成本判断有利时选用。H800 上它在所有测量组合中都更慢（0.49–0.87 倍）。
- **不实现单副本远端页。** wgmma 的 smem 操作数只能位于当前 CTA 的共享内存（[PTX ISA 对矩阵描述符的说明](https://forums.developer.nvidia.com/t/wgmma-matrix-start-address/339466)），远端页无论如何都要逐个消费者搬运，没有流量上的好处。DSMEM 只用于状态与归约。

**页表与状态表**（v2）保留。页表项变为：逻辑页 → (消费者 WG, 槽位序号, 缓存策略)，由规划写入；状态表不变。

## 5 机制取舍

每种机制都分成三档：默认实现；实现为候选、由标定成本决定是否选用；不实现。依据列的编号对应 M2 报告的关键数字表。

| 机制 | 默认 | 候选 | 不采用 | 依据 |
| --- | --- | --- | --- | --- |
| 单读者权重流 | TMA unicast 加 evict\_first；每个 SM 的在途字节取 smem 允许的最大值 | 页 16 或 32 KiB；环深 | — | K6、K17 |
| 跨 SM 共享页 | L2 冗余 unicast，消费者时间对齐，页用 evict\_last | TMA multicast | 单副本 DSMEM 远端页 | K7、K10 |
| cluster | 大小 2 | 大小 4 或 8，需模板要求并接受 SM 损失 | — | K1 |
| 切口与 combine 归约 | 同 cluster：st.async 推送后按固定顺序求和；跨 cluster：全局槽位加最后到达者求和 | 非确定性数值模式下的 bulk 全局归约与向量原子 | red.shared::cluster 的 f32 原子加 | K12、K13 |
| 状态移动 | 本地 smem 挂起；同 cluster 用 st.async；其余经全局内存 | 执行期转移进行中的小状态（M6 视 trace 决定） | — | K11 |
| 跨 SM 依赖 | gpu 作用域计数器加目标值，紧轮询 | — | 带退避或 nanosleep 的轮询 | K14、K16 |
| cluster 内依赖 | 远端 mbarrier arrive、red.async | — | — | K14 |
| 尾部领取 | relaxed 原子计数器，提前领取下一单位 | — | acq\_rel 领取（慢一倍） | K15 |
| 启动 | cooperative 加 cluster 属性的持久 kernel，每层一次 | — | 非 cooperative 的超量启动（不保证共驻） | K2 |
| PDL | 隐藏启动；wait 之前预取 Wr 与静态前缀 | — | 指望与前一个 kernel 并行计算 | K4 |
| L2 预取 | cp.async.bulk.prefetch.L2 加缓存策略，用于静态前缀 | — | 不带策略的预取（4 MiB 集合下保留差） | K4、K17 |
| 命令分派 | switch 分派，处理函数全部内联，命令按变体成组 | 代码量超出预算时改用指针分派 | 非内联处理函数 | K19 |
| 放置依据 | cluster 内编号 | — | SM 编号、GPC、L2 分区 | K1、K18 |

**各机制在哪个区间起作用。**

- **小 B（1–16）：** 前导编排、所有 SM 同时流式读、切口归约、静态前缀的 L2 投机预取。
- **中 B（32–256）：** N 变体与寄存器配置、按成本划分、静态前缀直接入环（几乎所有专家活跃时）。
- **大 B（> 256）与 EP：** 消费者集合（空间或时间共享）与 L2 保留策略。

## 6 静动态混合调度算法

算法分三层：编译期对每个批大小档做静态综合；每次调用时，每个 SM 复制执行规划，在工作线上按成本注水划分；执行期，空闲 SM 领取工作线末尾的一段。三层用同一个成本模型（第 7 节）：编译期直接调用它，运行期只查它预先算好的表。

&#91;embedded content: 混合调度的三层 · 编译期、每次调用、执行期\]

编译期的结果作为常量编进 kernel；每次调用中，各 SM 用同一规则算出同一个全局划分，只生成自己的命令流；执行期只剩就绪推进与尾部领取。

### 6.1 工作线

与路由相关的工作排成两条工作线，w13 一条，w2 一条。线上的单位是一页权重上的 step，次序在编译期固定：专家按编号、行组递增、k 块递增。c\_e > N\_max 的专家，各 token 块依次重复这一段，使读同一页的状态分到不同 SM 上并在时间上对齐。一个单位的成本按投影、N 变体和是否首个读者查表。两条线分别划分：每个 SM 先走自己的 w13 段，再走 w2 段，所以所有 SM 大致同时结束 w13，w2 的权重在等待中间激活时已经进环。

### 6.2 静态综合（编译期，每个批大小档）

输入是 MoESpec、TargetSpec、DeviceInfo、标定文件与批大小档，可选一份路由先验（各专家被选中的频率，默认均匀）。

1. **菜单。** 为每个收缩枚举合法的分解与参数（v2 第 6 节的合法性检查），缺能力的不进菜单。
2. **kernel 配置。** 选角色布局（控制 warp、生产者 warp、计算 WG 数）、各角色的寄存器、smem 划分（权重环的页大小与深度、激活槽、归约槽、命令队列）、cluster 大小，以及编译哪些 N 变体。目标是该档在均匀与偏斜两组路由下的预测时间，约束是寄存器、smem 与指令缓存预算。
3. **前导排程。** 对与路由无关的子图做列表调度：router 的切法（按行、按 token、二维）、top-k 复制还是分布、规划由哪些 warp 执行。优先级是到第一页专家权重的关键路径，跳的代价用标定值。
4. **静态前缀。** 前导期间 HBM 的空闲时间乘以流式速率，就是可以无代价预取的字节数。它分给各专家 w13 的前几页：专家被选中的概率接近 1 时，直接读入 smem 环并计入该 SM 的静态负载；否则只预取进 L2。均匀路由下一个专家不活跃的概率是 (1 − k/E)^B，Qwen3-30B-A3B 在 B = 128 时约为 0.03%。
5. **静态负载向量 L\_s。** SM s 可以开始与路由相关工作的预测时刻，包括前导分给它的工作与已提交的静态前缀。L\_s 只取少数几个值，编进 kernel。
6. **运行期表。** 每条工作线、每个 N 变体的单位成本；切口代价（同 cluster、跨 cluster）；吸附阈值 σ；尾部比例 φ；N 变体表。全部作为常量编进 kernel，运行期不访问标定文件。

### 6.3 每次调用的规划（每个 SM 复制执行）

```text
输入：topk_ids[B][k]、topk_w[B][k]，一跳之后可见，或由本 SM 刚刚算出
1  计数：c_e、活跃专家表、每个专家的 token 列表          O(B·k + E)，warp 同步扫描
2  对每个活跃专家：N_e = 不小于 min(c_e, N_max) 的最小已编译变体；n_e = ⌈c_e / N_max⌉
3  对每条工作线 p：按静态次序累加单位成本，得到前缀 P_p 与总量 W_p   O(E)
4  注水：解 T*，使 Σ_s max(0, T* − L_s) = W_p                 O(L_s 的取值个数)
   本 SM 的容量 cap_s = max(0, T* − L_s)，起点 C_s = Σ_{s' < s} cap_{s'}
   w2 线以 w13 线的结束时刻作为 L_s
5  定位：在 P_p 上二分查找 [C_s, C_s + cap_s) 覆盖的单位           O(log E)
6  切口：端点落在行组内部时，若到行组边界的距离 < σ(边界类型) × 行组成本，
   把端点吸附到边界；否则在此切开并登记一个切口归约。相邻两个 SM 用同一规则推出同一结论
7  生成：本 SM 各 WG 的命令流（按 N 变体成组）、页的缓存策略、切口归约的所有者与通道、
   事件目标值；线末比例 φ 的单位不分配，留给领取
```

SM 在工作线上按 (cluster 编号, cluster 内编号) 排序，cluster 大小为 2 时一半的切口落在同一 cluster 内，用 st.async 推送；跨 cluster 的切口用全局槽位，其 σ 更大，更倾向吸附。切口的所有者是持有该行组最后一个 k 块的 SM，它做归约与 finish。

### 6.4 执行期

- **就绪。** SM 内靠槽位屏障，跨 SM 靠事件计数器。
- **领取。** 每条工作线末尾比例 φ 的单位以整个行组为粒度放进领取池，不产生切口。SM 做完自己的份额后用 relaxed 原子领取，领取下一单位与执行当前单位重叠。φ 由 M5 的消融实验确定，φ = 0 就是纯规划划分。
- **转移进行中的小状态。** 机制在 M4 实现，是否用于尾部由 M6 的 trace 决定。

### 6.5 合法性

v2 的三层合法性（编译期验证、规划按构造保证、debug 构建的超时诊断）保留。规划按构造另外保证四点：

- 每个 WG 一个槽位环，命令次序与环的次序一致；生产者按各环的空槽轮流取页，不会死锁。
- 每个切口恰有一个所有者；归约的生产者数是 2（切口）或 k（combine）。
- 依赖只指向更早或并行的工作：w2 的单位只等中间激活的事件，目标值由所有 SM 用同一函数算出。
- 领取池的单位不属于任何规划份额，不会被执行两次。

### 6.6 B = 1 的例子

8 个活跃专家共有 w13 3072 页、w2 1536 页（16 KiB 页），平均每个 SM 分到 23.3 页 w13 与 11.6 页 w2。w13 的行组是 32 页，几乎每个 SM 都有 1–2 个切口；w2 的行组是 12 页，切口基本都能吸附到边界。按 2.62 TB/s，72 MiB 需要约 29 µs；加上约 4 µs 的前导与约 2 µs 的 combine 收尾，预测约 35 µs。M5 用这类预测做对照，实测与预测之差需要解释。

## 7 成本模型与硬件知识分层

硬件知识分三类，各有来源与用途，互不混用。需要实测确认的量只出现在标定文件中，编译器与 jq-lib 只依赖机制。

| 类别 | 内容 | 产生方式 | 用途 |
| --- | --- | --- | --- |
| TargetSpec（`targets/<arch>.yaml`） | ISA 能力与文档给出的架构限制：MMA 族与操作数来源、N 范围、TMA 与 multicast、cluster 可移植上限、DSMEM、st.async 与 red.async、bulk 归约支持的类型、CLC、setmaxnreg | 按官方文档编写；每个字段带出处与核实状态（文档、设备已核实、未核实） | 合法性；未核实的能力不进菜单 |
| DeviceInfo | SM 数、每块 smem 上限、寄存器、L2 大小、时钟、各 (cluster 大小, smem) 下的最大常驻 cluster 数、是否支持 cooperative 启动 | 编译时与加载时在目标设备上用 CUDA 驱动与占用 API 查询 | 合法性与资源尺寸（grid、环深上限） |
| 标定文件（`calibration/<设备键>.json`） | 成本参数（下表） | jq-calibrate 在目标设备上实测；按 schema 版本化；设备键由型号、计算能力、SM 数、显存时钟与驱动主版本组成 | 只用于选择：配置、前导排程、静态前缀、运行期表 |

**规则。**

- 源码与 TargetSpec 中不出现实测数值；合法性检查不读标定文件。
- 缺少标定文件时编译报错并提示运行 jq-calibrate，没有默认数值。
- lit 测试用合成的标定夹具，而不是 H800 的数，以确定性地检查选择逻辑。
- 设备端只看到编进 kernel 的表。
- M2 的 K1（常驻 cluster 数）由占用 API 直接查询，不进标定。
- H800 的标定文件随仓库提交；原始探针数据仍在 `reports/`。

**jq-calibrate。** 产品工具，复用 bench/probe 的核函数（不复制，规则 3），按固定方法测一组参数并写成标定文件；每个成本参数只有一个来源。M2 的方法问题在这里修正。

| 组 | 参数 | 来源 | 用于 |
| --- | --- | --- | --- |
| stream | 流式速率 R(每 SM 在途字节, 活跃 SM 比例, 页大小)；首页延迟（HBM、L2 命中） | P2 的 V0 | 页大小、环深、静态前缀 |
| share | 冗余 unicast 与 multicast 的交付比 (消费者数, 消费节奏, 放置) | P2 | 共享方式 |
| retention | L2 命中率 (策略, 集合大小, 页龄)，含预取加策略 | P7，修正页龄 | 时间共享、静态前缀 |
| sync | 单跳延迟（gpu、cluster）；领取延迟与吞吐 | P6 | 关键路径、领取粒度 |
| move | 状态移动延迟 (路径, N) | P4 | N\_move、切口处理 |
| reduce | 归约延迟 (机制, 生产者数, N)；SwiGLU 收尾 | P5 | 吸附阈值、combine |
| step | 每页 step 时间 (投影, N 变体, 操作数来源) | 新增，用 jq-lib 的真实 step | 单位成本 |
| dispatch | 每条命令的开销 (活跃处理函数体积) | P8，改用真实解释器 | 命令粒度、N 变体数 |
| plan | 规划延迟 (E, B·k, warp 数) | 新增，用 jq-lib 的规划函数 | 前导排程、静态前缀 |
| launch | kernel 间隔、PDL 启动偏移 | P1 | 主机侧与 PDL |

**成本模型。** 一个单位的时间 = max(取页时间, step 时间) + 分派开销的分摊；一个 SM 的时间 = L\_s + 其单位时间之和 + 切口与 combine 的固定代价；前导按带跳代价的关键路径计算。模型是编译器中的一个纯函数，输入 (MoESpec, TargetSpec, DeviceInfo, 标定, 分解)，输出预测时间；静态综合直接调用它，运行期表由它预先算出。M5 用实测检验它，剩余误差由尾部领取吸收。

## 8 执行框架

**启动。** 每层每次调用一个持久 kernel，以 cooperative 加 cluster 属性启动，grid 等于最大常驻 cluster 数乘以 cluster 大小，在加载期由占用 API 查询。kernel 可被 CUDA graph 捕获；PDL 用于隐藏启动，并在 wait 之前预取。主机按 B 选择该档的 kernel 变体，这是多配置的第一层。

**CTA 角色。**

- **控制 warp：** select、plan、事件等待与领取。
- **生产者 warp：** 为各计算 WG 的环发 TMA，按各环的空槽轮流取页；静态前缀的预取也由它发出。
- **计算 WG：** 每个 WG 有自己的命令流与槽位环，执行 step、finish、reduce、move。

角色数量与各角色的寄存器按 kernel 变体静态确定；setmaxnreg 重分寄存器只发生在静态确定的切换点，这是多配置的第二层。

**命令。** 定长 32 B：操作码、对象编号、槽位序号、要等待与要通知的事件、缓存策略。规划把同一 N 变体的命令排在一起。

**解释器的约束（来自 M2）。**

- 一个计算 WG 的解释循环是一个函数体，所有处理函数内联。含 wgmma 的代码不得跨越非内联调用，否则 ptxas 会把 wgmma 串行化（C7509、C7510）。
- 解释器只包含该 kernel 变体的菜单可能发出的操作码与 N 变体。N 变体取 8 到 N\_max 之间的 2 的幂，用补零换代码量；活跃处理函数的总体积受标定得到的指令缓存预算约束。
- 一条命令覆盖若干页、数微秒的工作，使约 300 周期的分派开销可以忽略。

**事件。** 跨 SM 依赖用 gpu 作用域计数器与目标值，等待方紧轮询（acquire 读，不退避）；cluster 内用远端 mbarrier 到达。M1.5 的事件实现比裸 flag 慢约 0.3 µs，M3 按此重写。

**工作区**（v2）。静态区、路由对象、计划输出（命令流、页表、状态表、切口与 combine 槽位）、同步区（事件、领取计数器）。布局由 jq\_sched 决定；主机不做任何与路由有关的规划。

## 9 IR 与 lowering

lowering 仍是 graph → tile → warp → sched → CUDA。v3 的变化是：tile 层覆盖整个程序，静态综合成为一个独立的 pass，并且只有它读标定文件。

| 方言 | v2 中的含义 | v3 的变化 |
| --- | --- | --- |
| jq\_graph | MoE 层算子、路由规范、布局 | 不变 |
| jq\_tile | 带共享关系的收缩、收缩之间的事件、每个收缩的模板菜单 | 覆盖整个程序：router、select、plan、gather、combine 都是 jq\_tile 算子，各有访问映射与事件 |
| jq\_warp | 对象类型、五种操作、消费者组与槽位环、命令解释器、多配置 | 增加控制对象与 select、plan、claim；角色布局成为 IR 的一部分 |
| jq\_sched | 模板表、规划参数、表布局 | 增加静态综合的结果：每档的 kernel 变体、前导排程、静态前缀、L\_s、运行期成本表 |

**pass 顺序**

1. jq-attach-specs、jq-graph-normalize、jq-graph-layout：不变。
2. jq-graph-to-tile：生成整个层的 tile 算子与事件。
3. jq-tile-decompose：枚举每个收缩的合法分解，只读 TargetSpec 与 DeviceInfo。
4. jq-tile-to-warp：降为对象、操作与槽位环。
5. jq-sched-synthesize（新增）：对每个批大小档做静态综合（第 6.2 节），调用成本模型，是唯一读标定文件的 pass。
6. jq-warp-roles：按综合结果生成角色布局与解释循环。
7. jq-warp-to-sched：表布局与合法性检查。
8. jq-emit-cuda：每档一个 kernel 变体，连同常量表与规划函数的实例。

成本模型是编译器中的一个库，供 jq-sched-synthesize 调用，有自己的单元测试。分层边界不变（AGENTS.md 规则 6）：编译器不生成 warp 内的计算代码，规划函数与各处理函数都来自 jq-lib。

**jq-lib 的新增。** L1：每个 WG 的槽位环与命令队列、紧轮询事件、领取池、状态挂起缓冲、两种确定性归约通道（cluster 推送；全局槽位加最后到达者）。L2：fill（unicast 加缓存策略、bulk 行收集、带策略的 L2 预取）、step（wgmma SS 与 RS）、finish（SwiGLU；乘路由权重后写槽位）、reduce、select（top-k 与重归一）、plan（warp 同步的复制规划）。l0 的能力判断集中到一个头文件，由架构特性宏推出，并由测试保证与 TargetSpec 一致。

## 10 目标差异与能力门控

设计不绑定 H800。下表按 M2 的 ISA 矩阵（ptxas 离线编译）与文档更新；sm\_120 仍没有运行时证据。

| 能力 | sm\_90a（H800） | sm\_100a（B200） | sm\_120a（RTX 5090） | 核实状态 |
| --- | --- | --- | --- | --- |
| MMA 族 | wgmma，ptxas 只在 sm\_90a 接受 | tcgen05（sm\_100a、101a） | mma.sync | 文档加 ISA 矩阵 |
| 状态驻留 | 寄存器 | TMEM | 寄存器 | 文档 |
| 每个 CTA 的 smem 上限 | 227 KB（H800 查询为 232448 B） | 227 KB | 99 KB | 文档；以 DeviceInfo 查询为准 |
| cluster | 可移植上限 8，可选 16（H800 上 16 可用） | 支持 | 文档有冲突 | sm\_120 未核实 |
| TMA multicast | 支持 | 支持 | ptxas 接受但给出提示；CUTLASS 文档称 GeForce 没有 | sm\_120 按文档设为不支持 |
| DSMEM | 支持 | 支持 | 取决于 cluster | sm\_120 未核实 |
| Cluster Launch Control | 无（ptxas 拒绝） | 支持 | ptxas 接受 | sm\_120 运行时未核实 |
| setmaxnreg | 支持 | 支持 | ptxas 接受并给出提示 | sm\_120 运行时未核实 |

**能力门控。** TargetSpec 的每个能力字段写明出处与核实状态。jq-tile-decompose 只把所需能力都已具备且已核实的模板放进菜单，缺少或未核实的写进编译日志。这是编译期的菜单裁剪，不是运行时回退。jq-lib l0 的能力宏与 TargetSpec 由同一组事实推出，测试检查二者一致。`targets/sm120a.yaml` 在 M3 中改为：multicast 不支持，cluster 上限与 DSMEM 标为未核实；M8 在 RTX 5090 上实测后再定。

## 11 风险与开放问题

- **主配置下共享机制不触发。** B ≤ 256、BF16、sm\_90a 时，规划总是选单消费者。消费者集合的价值要靠 B > 256、EP 或寄存器预算更紧的目标来证明；评测不覆盖这些区间，这部分贡献就无法成立。
- **成本模型误差。** 标定在特定时钟与驱动下测得，运行时功耗与时钟的变化会带来偏差。设备键包含驱动与显存时钟；尾部领取吸收残差；M5 报告预测与实测之差。
- **前导仍在关键路径上。** 小 B 时即使只剩一跳，前导仍占整层时间的 10% 左右。静态前缀与 PDL 能盖住一部分；再往下要跨层重叠，超出单层范围。
- **确定性的代价。** 生产者多时槽位法变慢（32 个生产者时 25.6 µs）。切口只有 2 个生产者；combine 有 k 个（Qwen3 为 8），它对尾部的影响要在 M5 实测。
- **代码体积。** kernel 变体、N 变体与操作码的组合会增大解释器，超出指令缓存预算后分派开销上升。按档分别编译 kernel 变体，命令按变体成组。
- **sm\_120 未知。** cluster、DSMEM、multicast 在 RTX 5090 上的情况要到 M8 才能确认。在此之前 sm\_120 只要求编译与菜单正确，不作为评测目标。
- **计数器权限。** M6 需要 ncu 的 HBM、L2 与停顿计数器，开始前要在 H800 主机上开放权限。
- **新颖性。** 评审会把整程序编排与 MPK、Event Tensor 比较，把混合调度与 Stream-K 比较。消融实验要分别给出两者的收益。

## 12 相关工作定位

Jacquard 的贡献不在单一机制，而在两点的组合：整个层作为 warp 级对象图统一编排；由路由驱动、由标定成本支撑、由编译器保证合法的混合调度。

| 工作 | 调度单位与时机 | 与 Jacquard 的差别 |
| --- | --- | --- |
| [Stream-K](https://arxiv.org/pdf/2301.03598)（PPoPP 2023） | 稠密 GEMM；按内层迭代总量均分给各处理单元，划分在启动前按形状确定；部分和经全局内存合并 | 每次调用在设备端按路由与标定成本划分多个专家的工作，计入静态负载；切口可吸附，归约通道按拓扑选择 |
| [Hazy megakernel](https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles)（2025） | 解释器加指令；每个 SM 的指令序列在主机侧事先排好；[TP Llama](https://hazyresearch.stanford.edu/blog/2025-09-28-tp-llama-intro) 的指令粒度为数十微秒 | 计划在设备端每次调用生成，单位是 warp 级对象 |
| [MPK](https://arxiv.org/pdf/2512.22219)（OSDI 2026） | SM 级任务图，编译期生成任务，kernel 内的运行时调度 | 拆开任务内部，整个层作为对象图统一编排，算子之间没有阶段屏障 |
| [Event Tensor](https://arxiv.org/abs/2604.13327)（MLSys 2026） | tile 任务之间的事件表示成带符号维的张量，可生成静态或动态调度 | 沿用事件张量表示对象间的依赖，调度对象在任务以下 |
| [ClusterFusion](https://arxiv.org/pdf/2508.18850v1)（2025） | DSMEM 上的 cluster 级归约与收集，用于 decode 的算子融合 | 归约通道是类似的原语，按切口位置在 cluster 与全局之间选择 |
| [Muse Spark megakernel](https://lmsys.org/blog/2026-11-05-muse-spark-open-ultrafast/)（LMSYS，2026） | 每层一个 kernel，按 4 个一组的 cluster 启动，DSMEM 归约，权重预取到 smem 与 L2 | 为单一模型手写；Jacquard 由编译器生成，按路由与标定选择 |
| [Cohere megakernel](https://cohere.com/blog/megakernels)（2026） | 沿用 Hazy 的解释器设计 | 同 Hazy |

DeepGEMM Mega MoE 仍是单层性能的对比基线（v1）。

## 参考资料

**本项目文档**

- [Jacquard M2 验收（v1）](https://claude.ai/artifact/MnG5begfSfTS2kWxn7X3Ex)
- [M2 报告：reports/m2/REPORT.md](https://github.com/pengjh0111/Jacquard/blob/main/reports/m2/REPORT.md)
- [Jacquard 技术方案（v2）](https://claude.ai/artifact/CscuhqVRJfk3a6dSv8RwGE)
- [Jacquard 实现 TODO（v2）](https://claude.ai/artifact/JKSRhiJ7omcfwzF3eWsVV6)
- [Jacquard M2 硬件机制实测 Prompt（v1）](https://claude.ai/artifact/Qg2nfmiJN7mQZTnpgUfEgK)
- [Jacquard 技术方案（v1）](https://claude.ai/artifact/87P8PKGT7JfXime87AdQ4s)

**硬件文档与测量**

- [When and Why to Use TMA（IISWC 2026，arXiv 2610.34907）](https://arxiv.org/pdf/2610.34907)
- [Demystifying the Impact of Physical Non-Idealities on Kernel Performance（arXiv 2610.37466）](https://arxiv.org/pdf/2610.37466)
- [Dissecting the NVIDIA Hopper Architecture through Microbenchmarking and Multiple Level Analysis（arXiv 2501.12084）](https://arxiv.org/html/2501.12084v2)
- CCCL PTX 文档：[red.async](https://nvidia.github.io/cccl/unstable/libcudacxx/ptx/instructions/red_async.html)、[cp.reduce.async.bulk](https://nvidia.github.io/cccl/unstable/libcudacxx/ptx/instructions/cp_reduce_async_bulk.html)、[st.async](https://nvidia.github.io/cccl/unstable/libcudacxx/ptx/instructions/st_async.html)、[mbarrier.arrive](https://nvidia.github.io/cccl/unstable/libcudacxx/ptx/instructions/mbarrier_arrive.html)、[clusterlaunchcontrol](https://nvidia.github.io/cccl/unstable/libcudacxx/ptx/instructions/clusterlaunchcontrol.html)
- [wgmma 矩阵描述符与当前 CTA 的共享内存（NVIDIA 论坛，引 PTX ISA）](https://forums.developer.nvidia.com/t/wgmma-matrix-start-address/339466)
- CUDA 编程指南：[Programmatic Dependent Launch](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/programmatic-dependent-launch.html)、[Cluster Launch Control](https://docs.nvidia.com/cuda/archive/13.4.1/cuda-programming-guide/04-special-topics/cluster-launch-control.html)
- [Hopper Tuning Guide](https://docs.nvidia.com/cuda/hopper-tuning-guide/index.html.md)、[Blackwell Tuning Guide](https://docs.nvidia.com/cuda/archive/13.2.1/blackwell-tuning-guide/index.html)
- [CUTLASS：Blackwell functionality](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/blackwell_functionality.html)
- [Tilus：Tensor Memory Tensor](https://nvidia.github.io/tilus/latest/programming-guides/type-system/tmemory-tensor.html)

**相关系统**

- [Stream-K](https://arxiv.org/pdf/2301.03598)、[Look Ma, No Bubbles](https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles)、[TP Llama megakernel](https://hazyresearch.stanford.edu/blog/2025-09-28-tp-llama-intro)、[MPK](https://arxiv.org/pdf/2512.22219)、[Event Tensor](https://arxiv.org/abs/2604.13327)、[ClusterFusion](https://arxiv.org/pdf/2508.18850v1)、[Muse Spark Open Ultrafast（LMSYS）](https://lmsys.org/blog/2026-11-05-muse-spark-open-ultrafast/)、[Cohere：Megakernels](https://cohere.com/blog/megakernels)
