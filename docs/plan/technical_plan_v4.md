# Jacquard 技术方案 v4

Dec 19, 2026 · @Iris Gagné

## 0. 本版变化

v4 把调度对象从“一段迭代空间交给一组组成固定的 warp”改为“带类型的工作项交给有能力的执行者”，并把运行期的决定按延迟分成三层。v3 的机制层、标定层、前端与 IR 分层大体保留，执行层与调度算法重写。

| 方面 | v3 | v4 | 原因 |
| --- | --- | --- | --- |
| 出发点 | 整层 warp 级对象图加混合调度 | 运行期按路由与执行进度，在全层范围以 warp 为粒度分配搬运与计算 | warp 分工在编译期固定，就没有运行期分配可言 |
| 调度对象 | 页区间（工作线的一段）交给组成固定的 worker | 带类型的工作项：搬运、MMA 链、合并、combine、路由与控制 | 按页区间划分本质上是 Stream-K |
| warp 分工 | 每档在编译期固定：控制、权重、激活、aux、计算 WG | 不绑定角色；执行者按能力取工作项；寄存器模式可在运行期切换 | 计算 WG 有 68%–81% 的时间在等操作数 |
| 批大小档 | 每档一套执行框架 | 编译期只产出能力集；B 只用于确定 workspace 上界和按代码预算裁剪变体 | 档按总 B 选，反映不了每个专家的 token 数 |
| 规划 | 每个 CTA 复制执行完整的注水划分，实测 8–55 µs | 开局自举只用路由直方图，O(E + W)，零跳；token 列表在 select 时一并写出 | 规划在关键路径上 |
| 调度器位置 | 只有复制规划，加尾部领取池 | 三层：各 SM 复制自举，专用控制 CTA 异步迁移租约，SM 内 warp 自调度（第 5.2 节） | 中大 B 的主要损失是尾部，例如 W1 natural B = 64 时 197 µs |
| 切口合并 | 所有者等待其余部分 | 最后到达者合并 | 去掉跨 SM 的等待，租约可以迁移 |
| 激活通路 | 每档固定流式或常驻 | 每个租约按 N\_e 选策略：流式、常驻、一次重排、K 外层 | B ≥ 700 时激活等待占 39%–48% |
| 数据通路 | 每个计算 WG 一个环 | 每个 SM 一个页槽池，任何 warp 都可以填 | 搬运与具体消费者解耦 |
| EP | 留到 M9 再定 | 第 9 节给出接口：到达队列是控制平面的第二个租约来源；dispatch 与 combine 是搬运类工作项 | 设计上不放弃 EP |
| dtype | BF16 | BF16 不变；低比特在 M7 | — |

本轮（M5）完成除 EP 以外的全部实现，见[《Jacquard 实现 TODO（v4）》](https://claude.ai/artifact/75uFXHnwNj5aLnY8qP9f34)与[《Jacquard Prompt 4》](https://claude.ai/artifact/LGyZEsPRzFi44HkTbf95E6)。

## 1. 问题与出发点

decode 时 MoE 层整体受带宽约束，但每一步读哪些字节、每字节伴随多少计算和额外搬运，要等路由算出来才知道。Jacquard 在运行期依据这些信息，决定每个 warp 做什么。

**场景。** 编译与评测的单位是一个 MoE 层的 decode：router、top-k、路由专家、可选的共享专家与 combine。每步 B 个 token，连续批处理下 B 为 1–1024。首个验证配置是 Qwen3-30B-A3B（H = 2048，I = 768，E = 128，top-8，BF16）。本轮实现单 GPU；EP 保留在设计内，接口见第 9 节。

**运行期才确定的量。**

| 量 | 取值范围 | 影响 |
| --- | --- | --- |
| 被激活的专家集合 | B = 1 时 8 个；B 较大时接近 128 个 | 读哪些权重字节 |
| 每个专家的 token 数 N\_e | 0 到 B | 每字节权重的计算量为 N\_e FLOP/B，BF16 拐点约 325 |
| 每个行块的激活与权重字节比 | N\_e/(64·S) | N\_e = 8 时 1/8，N\_e = 256 时为 4 |
| SM 之间的负载 | 随路由偏斜而变 | 等待与尾部 |

**可用的硬件机制。** Hopper 提供：单线程发起、按字节数完成的 TMA；须由 warpgroup 共同发起的异步 wgmma；带事务计数的 mbarrier；在 CTA 寄存器池内按 warpgroup 重分配的 setmaxnreg；cluster 与 DSMEM；L2 原子操作。持久 megakernel 让这些机制覆盖整个层和所有 SM。设计只引用机制，数值只来自文档、运行期查询和标定。

**出发点。** decode 时 MoE 层整体受带宽约束，但路由在每一步决定了读哪些字节，以及每个 SM 上每字节伴随多少计算与额外搬运。Hopper 的异步机制让搬运与计算由不同 warp 解耦执行、分别追踪完成；持久 megakernel 让这种解耦覆盖整个层和所有 SM。Jacquard 在运行期以 warp（组）为粒度，在全层范围内决定每个执行者承担哪些搬运、哪些计算。

**现状。** M4.6 的 pipeline 骨架已完整，但 300 个对比点没有一个胜出，默认 schedule 的几何平均速度只有最快基线的 0.38–0.55 倍。差距来自三处：

- **前导与规划在关键路径上。** W1 自然路由 B = 1 时，约 16 µs 后才开始第一条专家命令，而整层下限约 25 µs。
- **warp 分工按档固定。** 计算 WG 有 68%–81% 的时间在等操作数；B = 1024 时激活等待占 45.5%，尾部 1369 µs。
- **运行期只做一次性的页区间划分。** 成本模型的完成时间预测中位误差 37%，执行中没有反馈修正。

## 2. 核心思想

Jacquard 把一个 MoE 层编译成持久 megakernel，kernel 里的 warp 不绑定角色。运行期，kernel 内的分层调度依据路由与执行进度，决定每个 SM 读哪些权重字节、每个 warp 下一步做搬运还是计算，并在执行中持续修正。

**一、工作与执行者解耦。** 编译器把整层降为带类型的工作项：搬运权重页、搬运激活、MMA 链、部分和合并、combine、路由与控制。每类工作项声明它需要的执行者能力：一个线程、一个 warp，或处于某种寄存器模式的 warpgroup。warp 只是执行者，具备能力且空闲的执行者取下一个就绪的工作项。

**二、按延迟分层的运行期分配。** 三层决定各自依赖不同的信息，承受不同的延迟：

- **开局（零跳）。** 路由直方图可见后，每个 SM 用同一个确定性函数算出初始所有权，即每个 SM 负责哪些权重字节，以及每个专家用哪种搬运策略。
- **执行中（微秒级，不在关键路径上）。** 专用控制 CTA 读取进度遥测，在租约开始之前，把它迁到预计更早空闲的 SM。
- **每一刻（纳秒级）。** SM 内的 warp 依据页槽池、累加状态与依赖的就绪情况自取工作。

**三、编译期给能力与成本，运行期只做选择。** 编译器生成每类工作项的代码变体、寄存器模式、依赖模板与保证无死锁的全局键序，并把标定成本编成表。运行期只在这些合法选项之间按路由与进度选择，不生成代码，也不改变数值结果。

**可检验的主张。** 每条主张对应第 10 节的实验。

| 区间 | 主要损失（M4.6） | 起作用的决定 | 主张 |
| --- | --- | --- | --- |
| 小 B（1–16） | 前导与规划约 16 µs；权重等待 43%–50% | 零跳自举；页槽池让任何 warp 都能补充在途字节 | 延迟接近按标定流速算出的下限 |
| 中 B（16–256） | 尾部 66–356 µs；忙碌峰均比 1.1–1.4 | 控制平面迁移租约 | 尾部不超过整层时间的 10% |
| 大 B 与偏斜路由 | 激活等待 39%–48%；尾部 600–2100 µs | 按 N\_e 选激活策略与寄存器模式；迁移租约 | 激活等待显著下降，延迟比最快基线更低或持平 |

**新意所在。** 单个机制都不新：持久 kernel、warp 特化、TMA、复制规划、工作窃取、专用调度核都有先例（第 3 节）。论点在于：在 decode MoE 这种每一步工作分布都不同的场景里，把"warp 做哪类工作"和"SM 负责哪些字节"作为运行期决定；按硬件各层的通信延迟，把这些决定分配到最便宜且信息足够的层级；并由编译器保证所有选择都合法。

## 3. 相关工作与定位

现有工作在两个维度上与 Jacquard 不同：运行期决定由谁、在何时做出；决定的对象是 SM 或 tile 任务，还是 warp 的工作类型。

| 工作 | 运行期决定由谁、何时做出 | 决定的对象 | 与 Jacquard 的区别 |
| --- | --- | --- | --- |
| [CUTLASS 持久 kernel](https://docs.nvidia.com/cutlass/4.4.2/media/docs/cpp/blackwell_cluster_launch_control.html)、[Stream-K](https://arxiv.org/pdf/2301.03598) | 每个 CTA 按形状自行算出下一个 tile；Blackwell 上可用 CLC 硬件动态分配 | tile；warp 角色固定 | 不看路由；Jacquard 的开局划分沿用其做法 |
| [MonoMoE](https://arxiv.org/abs/2609.04244) | 7 个 schedule 参数按形状离线调优 | 每 CTA 8 个计算 warp、4 个预取与尾处理 warp | 手写、离线；没有偏斜处理 |
| DeepGEMM Mega MoE（[vLLM 接入](https://docs.vllm.ai/en/stable/api/vllm/model_executor/layers/fused_moe/deep_gemm_mega_moe/)） | 离线固定 | 每 CTA 的固定分工：4 个 dispatch、2 个 TMA、1 个 MMA 发射、1 个调度、8 个尾处理兼 combine | 手写；分工不随路由变化 |
| [GC-MoE](https://arxiv.org/pdf/2611.04222) | 部署时固定 | 用 Green Context 把 SM 分成通信与计算两组（B300 上 20/128） | 静态 SM 分区 |
| [Weave](https://arxiv.org/pdf/2609.21483) | 每层路由后，每个 block 各自算出同一个 c\*（约 0.54 µs）；之后用全局原子领取 tile | SM 的通信或计算角色；GEMM tile | SM 粒度、每层一次；手写 |
| [MPK](https://arxiv.org/pdf/2512.22219) | 一部分 SM 作调度者，按事件就绪把任务派给 worker SM；MoE 另有编译期切任务、运行期按元数据微调的均衡器 | SM 级任务；worker 角色固定 | 调度者派发每个任务；不决定 warp 做什么 |
| [Event Tensor](https://arxiv.org/pdf/2604.13327) | 静态调度用预排队列；动态调度用一个全局队列，空闲 SM 原子弹出就绪任务 | SM 上的 tile 任务 | MoE 单 token 时动态调度为未融合版本的 0.95 倍，静态为 1.02–1.04 倍 |
| [FlashMoE](https://arxiv.org/html/2506.04667v3) | 一个专用 OS block：1 个 warp 调度，3 个 warp 解码远端 tile 包 | tile 任务，派给其余 block | 集中派发；不在 warp 粒度分配 |
| [Pagoda](https://engineering.purdue.edu/tgrogers/publication/yeh-ppopp-2017/yeh-ppopp-2017.pdf)（PPoPP 2017） | 常驻 MasterKernel 以 warp 粒度调度主机提交的窄任务 | 相互独立的小任务 | warp 粒度动态调度的先例；没有跨 SM 的字节所有权与依赖 |
| [PD-Flow](https://arxiv.org/pdf/2612.10676)（训练） | 每步按解析模型选预编译 kernel；kernel 内 GEMM 完成后，其 warp 加入行级算子 | 两个算子之间单向的 warp 转移 | 单向、发生在阶段末尾；Jacquard 双向、由路由与进度驱动、覆盖整层 |
| [PAWS](https://engineering.purdue.edu/tgrogers/publication/shen-micro-2026/shen-micro-2026.pdf)（MICRO 2026） | 硬件 warp 调度器优先发射进度落后的 warp | 指令发射优先级 | 不重新分配工作 |
| [Tawa](https://arxiv.org/abs/2510.14719)（CGO 2026） | 编译期 | 单个 tile 程序内的生产者与消费者划分 | 自动化但静态、局限在一个 tile 程序内 |
| [Caladan](https://pdos.csail.mit.edu/papers/caladan:osdi20.pdf)（OSDI 2020，CPU） | 专用调度核每 10 µs 读取控制信号，重分配核 | CPU 核 | 控制平面的类比；Jacquard 的对象是租约与 warp 工作类型 |

*Diagram: Jacquard 位于运行期、warp 粒度这一格，并由路由驱动、覆盖整层 (定位 · 何时决定 × 决定什么)*

右上一格里，PD-Flow 与 Pagoda 也在运行期以 warp 为单位转移工作，但前者只在阶段末单向转移，后者处理相互独立的窄任务；PAWS 只改变发射优先级。

空白处是：在运行期持续地、以 warp 为粒度分配工作类型，同时在 SM 之间分配字节所有权，并由编译器生成、保证合法。评审最可能拿来比较的是 MPK 与 Event Tensor（自动 megakernel）、Weave（运行期 MoE 调度）、Mega MoE（工业基线），以及 PD-Flow 与 Pagoda（动态 warp 分配）。消融实验要分别给出三层决定各自的收益。

## 4. 执行模型

每个工作 SM 上运行一个 CTA，其中的 warp 都是通用执行者：它们按自身能力从本 SM 的就绪队列取带类型的工作项，经页槽池交换数据；跨 SM 的依赖由工作项上的计数器表达。

### 4.1 工作项

| 类型 | 内容 | 执行者 | 开始条件 | 占用的状态 |
| --- | --- | --- | --- | --- |
| route | 一组专家 × 一组 token 的 router logits | warp，或 MMA 模式的 warpgroup | x 就绪 | 无 |
| select | 一组 token 的 top-k 与重归一；累加直方图，写出 token 列表 | warp | 该组 token 的 logits | 无 |
| wload | 一页权重（专家, 投影, 行块, 页）读入页槽 | 一个线程（TMA） | 页所在租约归本 SM；池中有空槽 | 一个页槽 |
| aload | 一段激活读入激活区：逐行拷贝或一条二维 TMA | warp | token 列表完成；采用重排策略时重排完成 | 激活区 |
| permute | 把一个专家的 token 行重排进连续缓冲 | warp | token 列表完成 | 无 |
| chain | 一个行块在一段页上的累加，以及链尾：写部分和，或在最后到达时合并并做尾处理 | MMA 模式的 warpgroup | 首页与激活就绪；w2 还要求 h(e) 已完成 | 累加器，每线程 S·N/2 个寄存器 |
| combine | 每个 (token 块, 行块) 的 k 份贡献按 top-k 次序求和并写出 | warp（最后到达者） | 计数器到齐 | 无 |
| control | 展开租约、读取收件箱、写进度、切换寄存器模式 | warp | 无 | 无 |

共享专家等与路由无关的工作，以同样的类型出现，属于不依赖路由的静态租约（第 5.3 节）。

### 4.2 执行者与寄存器模式

- **执行者的形状。** wgmma 要求一个 warpgroup 的 4 个 warp 共同发起，所以 chain 的执行者是 warpgroup；TMA 只需一个线程；其余类型是普通 SIMT 工作，任何 warp 都能做。这是能力要求，不是角色。
- **寄存器模式。** 一个模式给 CTA 内每个 warpgroup 指定一个寄存器上限，总和不超过寄存器池。编译器生成一小组模式，例如：
  - 流式模式：一个轻量 warpgroup，两个可容纳 N = 256 累加器的 MMA warpgroup；
  - 计算模式：三个可容纳 N ≤ 128 累加器的 MMA warpgroup。
- **能力。** 一个 warpgroup 在某模式下的能力，是其寄存器上限能容纳的 chain 变体（N, S）的集合。模式在运行期按 SM 切换，协议见第 6.5 节。
- **CTA 的组成**（warpgroup 数、线程数）由编译期能力集决定，受寄存器池与 smem 约束，不按批大小变化。

### 4.3 SM 内的数据结构

- **页槽池。** 若干个同样大小的权重页槽，每个槽有自己的 full 与 empty 屏障，空闲槽记在 smem 里。任何 warp 都可以申请空槽并发出 TMA；消费它的 chain 用完后释放。槽数由成本模型按在途字节目标确定。
- **激活区。** 按策略使用：流式时是若干激活片；常驻时存放一个专家的整个激活块；重排时存放二维 TMA 读入的激活片。
- **就绪队列。** 按执行者能力分类，存放已展开的工作项；另有按全局键排序的本地租约队列，以及收件箱游标。
- **部分和暂存。** chain 写出部分和之前的缓冲。

### 4.4 状态与切换边界

warp 没有角色，但有状态；切换的规则只针对状态：

1. warpgroup 只在 chain 之间换做另一条 chain，这时累加器已空出。
2. 同一条 chain 的两页之间，warpgroup 可以顺带执行不碰累加器的短工作项，例如为后续页发 TMA、读收件箱。
3. 寄存器模式只在相关 warpgroup 没有活跃累加器时切换，并按第 6.5 节的协议完成。
4. 需要整个 warpgroup 执行的工作项，由该 warpgroup 的领头 warp 取出，经命名屏障广播给其余 3 个 warp。

### 4.5 两个例子（W1）

- **B = 1。** 每个专家 N = 8，全部 SM 处于流式模式。轻量 warpgroup 的 4 个 warp 持续执行 control 与 wload，让页槽池保持满；激活只有几 KB，常驻；两个 MMA warpgroup 轮流跑 chain，切开的行块在最后到达者处合并。
- **B = 1024 的热点 SM。** 该 SM 的租约属于 N\_e 约 1000 的热点专家，计算受限。专家的 token 已重排，激活用二维 TMA 读入；SM 切到能容纳 N = 256 链的模式，MMA warpgroup 尽量多地并行推进行块。

## 5. 调度

调度分四层：编译期给出能力集与成本表；开局时每个 SM 复制算出初始所有权；执行中由专用控制 CTA 异步迁移租约；SM 内的 warp 自调度。租约是工作线上的一段连续工作（同一专家、投影与 token 块内的若干行块与页），是 SM 之间分配与迁移的单位。

*Diagram: 运行期决定按延迟分三层；新增的是专用控制 CTA (调度层级 · 编译期之下的三层运行期决定)*

开局分配在每个 SM 上复制计算，不增加跳数；控制 CTA 只迁移尚未开始的租约；每个 warp 下一步做什么在 SM 内决定。

### 5.1 编译期：能力集

编译器为每个形状产出一个能力集，内容如下：

- 每类工作项的代码变体：chain 的 (N, S)、尾处理种类、激活策略，route 与 select 的切法；
- 寄存器模式、每种模式下的页槽数与激活区大小；
- 依赖模板与全局键序；
- 成本表：每个变体的每页成本、链尾与合并成本、按 B 区间的租约目标成本、按 N\_e 的激活策略阈值；
- 控制平面参数：滞回阈值、发射视野、未分配比例。

变体总量受代码预算约束，预算来自标定的分派开销。B 只用于两件事：workspace 的上界；代码超预算时把变体分成若干不相交的子集，按 B 区间选入口。各入口只在包含的变体上不同，调度逻辑完全相同。合法性检查保证：运行期可能做出的每一个选择都放得下、不死锁。

### 5.2 调度器放在哪里：调研与结论

结论：开局分配保留在每个 SM 上复制计算；同时设一个专用控制 CTA，但它不派发任务，只在租约开始之前迁移租约；warp 级的选择留在 SM 内。依据是下表：每类决定放在信息足够、延迟又可承受的最低一层。

| 决定 | 需要的信息 | 何时可得 | 延迟预算 | 放在 |
| --- | --- | --- | --- | --- |
| 初始所有权与激活策略 | 路由直方图（E 个计数） | top-k 完成后 | 在关键路径上；B = 1 时整层下限约 25 µs | 各 SM 复制 |
| 租约迁移 | 各 SM 的实际进度 | 执行中持续更新 | 微秒级，只要早于需要 | 控制 CTA |
| warp 下一步做什么 | 本 SM 的页槽、累加状态与事件 | 每一刻 | 纳秒级 | SM 内 |
| 远端 token 到达（EP） | 到达队列 | 陆续到达 | 微秒级 | 控制 CTA |

**三种现有做法的证据。**

- **复制计算。** [Weave](https://arxiv.org/pdf/2609.21483) 的每个 block 各自算出同一个 SM 划分，约 0.54 µs；CUTLASS 的持久调度器按形状自行算 tile。零跳、无竞争，但只能用开局时已知的信息，而且只算一次。
- **专用调度者派发每个任务。** [MPK](https://arxiv.org/pdf/2512.22219) 把 SM 分成 worker 与 scheduler；[FlashMoE](https://arxiv.org/html/2506.04667v3) 用一个 OS block。决定可以持续做，但每个任务都要经过一次派发。派发落在关键路径上时小 B 吃亏：[Event Tensor](https://arxiv.org/pdf/2604.13327) 的全局队列在 MoE 单 token 时只有未融合版本的 0.95 倍，静态预排则是 1.02–1.04 倍。
- **空闲时拉取。** Weave 的 tile 领取、Event Tensor 的队列弹出、M4.6 的领取池。只在空闲时被动反应，看不到全局。

**OS 的经验。** [Caladan](https://pdos.csail.mit.edu/papers/caladan:osdi20.pdf) 用一个专用调度核，每 10 µs 读取控制信号并重分配 CPU 核，收敛约 20 µs。[McClure 等](https://www.usenix.org/conference/nsdi22/presentation/mcclure)发现，对微秒级小任务，重分配常常不如静态分配。由此得到两条约束：控制平面要按足够粗的单位行动，并带滞回；它只迁移尚未开始的工作。

**控制 CTA 的职责与代价。**

- 只做三件事：读取进度；在租约开始之前，把它迁到预计更早空闲的 SM；EP 时把到达的 token 变成租约。
- 默认 1 个，占一个 SM，H800 上约为带宽的 0.8%。数量是 schedule 字段，0 表示关闭控制平面，用作消融基线。
- 迁移是唯一的再分配机制：M4.6 的领取池删除。开局时可以留一部分租约不分配（比例 φ），由控制 CTA 按进度分出。

**为什么这样最好。**

- **性能。** 开局零跳，所以 B = 1 时不比复制规划慢。迁移早于需要，不在关键路径上。租约粒度按 B 查表：B 小时是几页，B 大时是几个行块，避免细粒度重分配的代价。M4.6 中大 B 的尾部有 66–2100 µs，正是它要消除的。
- **新意。** kernel 内分离控制平面与数据平面，MPK 与 FlashMoE 已经做过。Jacquard 的不同在于控制平面决定什么：字节所有权与工作类型的配比，而不是“下一个就绪任务”；以及它不在关键路径上。叙事上可以类比 Caladan：微秒级、按信号重分配资源的专用调度者被搬进 GPU kernel，对象从 CPU 核变成 SM 的字节与 warp 的工作。
- **EP。** 到达是天然的增量事件，需要一个持续运行的接收者；复制规划处理不了陆续到达的工作。

### 5.3 开局自举（各 SM 复制）

1. **route 与 select。** select 为每个 (token, choice) 对专家计数做原子加一，得到位置 p，把 (token, choice) 写入该专家 token 列表的第 p 项。所以 select 结束时 token 列表也已完成，不再单独建 CSR。列表内 token 的次序不影响数值，因为每个 token 的输出只依赖它自己那一列。
2. **一跳。** 全部 select 单元完成后，各 SM 读入 E 个计数。
3. **自举。** 对每个活跃专家，由 N\_e 查表得到 chain 变体、激活策略与每页成本；按目标成本把工作线切成租约，切点离行块边界足够近时吸附过去；在工作 SM 之间注水，计入静态租约的负载；留出比例 φ 的未分配租约。复杂度 O(E + W)，W 为工作 SM 数。每个 SM 只展开自己的租约，控制 CTA 用同一函数得到完整的初始映射。
4. **开始。** 立即为首个租约发出 wload；激活的搬运与重排同时开始。

与路由无关的工作（共享专家、权重的 L2 预取）是静态租约，按编译期的放置规则分配，键小于所有路由租约，可以在路由完成前开始。目标：从计数可见到首页 wload 发出，B ≤ 64 时不超过 1 µs，B = 1024 时不超过 3 µs。

### 5.4 控制平面（专用控制 CTA）

```text
初始化：用与工作 SM 相同的函数算出初始所有权，得到每个 SM 的剩余成本 R_s
循环，直到所有租约完成：
  1  读取全部工作 SM 的进度记录（每个线程一条）
  2  更新速度估计 v_s（已完成成本 / 已用时间，指数平滑）与预计完成时刻 T_s = now + R_s / v_s
  3  若 max T − min T > H（滞回阈值，按 B 查表）：
       在 T 最大的 SM 的租约中，选键最大、状态为“已授予”且在其发射视野之外的租约 L
       CAS L 的状态：已授予(慢 SM) → 已授予(T 最小的 SM)；失败则换下一个
       把 L 写入接收方的收件箱，更新 R
  4  未分配的租约：分给预计最早空闲、且剩余工作低于阈值的 SM
```

H、发射视野与阈值来自运行期表。进度记录每个 SM 一条，每轮读取约 2 KB。

### 5.5 SM 内自调度

每个 warp（或 warpgroup 的领头 warp）空闲时执行同一个选择函数，默认优先级如下：

1. 正在进行的 chain 继续下一页；页间若页槽池有空槽、发射游标尚未到视野上限，顺带发一页 wload。
2. 空闲的 MMA 模式 warpgroup：取键最小、开始条件已满足、变体符合其能力的 chain。
3. 其他 warp：wload（保持页槽池满）、aload 与 permute（为即将开始的 chain）、combine、control（展开下一个租约、读收件箱、写进度、判断寄存器模式）。
4. 都没有：短暂自旋后重试。

chain 只在开始条件满足时才开始，所以没有 warp 会等待一个尚未开始的工作项。模式判断由 control 项按接下来几个租约的变体组成查表，带滞回。

## 6. 机制

三层调度只依赖 TMA、mbarrier、smem 与 gpu 作用域的原子操作、setmaxnreg、PDL。本节给出它们的协议，以及无死锁与确定性的论证。

### 6.1 租约与所有权

租约表放在全局 workspace，每项含：全局键；坐标（专家、投影、token 块、起止的行块与页）；切开行块时的部分编号；成本；一个状态字。状态只经 CAS 改变：

| 状态 | 含义 | 允许的转移 |
| --- | --- | --- |
| 未分配 | 开局留出的比例 φ | 控制 CTA：→ 已授予(s) |
| 已授予(s) | 归 SM s，尚未发出任何页 | s：→ 已发射(s)；控制 CTA：→ 已授予(t)，即迁移 |
| 已发射(s) | s 已为它发出第一页 | s：→ 完成 |
| 完成 | 全部工作项已完成 | 无 |

- 状态字带调用代数：代数不等于本次调用的，视为按开局函数授予，所以每次调用不必清零租约表。
- SM 开始一个租约前先 CAS 到“已发射”；CAS 失败说明它已被迁走，跳过。
- 收件箱是每个 SM 一个全局环：控制 CTA 在 CAS 成功之后写入租约编号并以 release 更新尾指针；SM 在 control 项中轮询，按键序并入本地租约队列。

### 6.2 进度遥测

每个工作 SM 一条 64 B 的进度记录：已完成的成本单位、已完成的租约数、最后更新时刻（globaltimer）、空闲标志。SM 在每个租约完成时写一次。控制 CTA 容忍读到稍旧的值，用 relaxed 读。这些记录同时供 trace 与诊断使用。

### 6.3 页槽池与发射视野

- 每个槽有自己的 full 与 empty 屏障；空闲槽用 smem 原子操作维护。
- 发射游标沿本 SM 已展开的页序列前进；在途页数不超过槽数。
- 租约的第一页发出时，租约转为“已发射”；视野之外的租约始终可以迁移，所以迁移不会浪费已发出的预取。
- chain 的 warpgroup 在 wgmma 读完一页后释放对应的槽。

### 6.4 最后到达者合并

- 开局把一个行块切成 n 个部分时，每个部分的 chain 结束后，先把 FP32 部分和写进按（专家, 投影, token 块, 行块, 部分）编号的全局槽，再对该行块的计数器做 release 加一。
- 加一的返回值表明自己是最后一个的部分，成为最后到达者，以 acquire 读入其余部分的槽。先写槽、后计数，保证最后到达者读到的槽都已写完。
- 最后到达者按部分编号顺序把各部分与自己的累加器相加，再做尾处理：w13 做 SwiGLU 并写 h，w2 乘路由权重后写 combine 槽。
- combine 沿用最后到达者按 top-k 次序求和。
- 没有任何部分等待其他部分，所以租约可以自由迁移。合并只走全局槽；M4 的 cluster 推送通道需要事先知道对端，与迁移冲突，删除。

### 6.5 寄存器模式切换

setmaxnreg 以整个 warpgroup 为单位；增加寄存器的一方会停住，直到 CTA 的寄存器池里有足够的空闲寄存器。两个 warpgroup 同时申请增加而池不够时会死锁（[NVIDIA 论坛的例子](https://forums.developer.nvidia.com/t/about-setmaxnreg/356190)）。切换协议：

1. control 项写入目标模式，选择函数不再把新 chain 分给受影响的 warpgroup。
2. 受影响的 warpgroup 做完当前 chain，累加器空出。需要减少的执行 setmaxnreg.dec 后到达切换屏障；需要增加的直接到达并等待。
3. 屏障完成即全部减少已发生，需要增加的再执行 setmaxnreg.inc，然后更新模式字。

减少的一方从不等待增加的一方，所以不会死锁。代价是排空气泡、一次屏障与 setmaxnreg 本身的延迟，由标定组 reconf 给出；策略带滞回。每种模式下的代码必须在该模式的寄存器上限内编译；ptxas 能否在一个循环中交替接受不同的上限尚未确认，列为第 11 节的风险。

### 6.6 事件与依赖

- h(e, t)：专家 e、token 块 t 的 w13 行块完成计数，放行对应的 w2 chain。
- select 完成计数：放行开局自举。
- 重排完成标志：放行该专家的二维 TMA 激活读取。
- combine 计数与切口计数：选出最后到达者。
- 等待只出现在 chain 开始前，并且是非阻塞检查；所有计数器在 gpu 作用域紧轮询。

### 6.7 无死锁

不变式：

- **P1 键序。** 每条依赖边从小键指向大键：静态租约最小，同一专家与 token 块的 w13 租约小于其 w2 租约。
- **P2 非阻塞开始。** 执行者只开始开始条件已满足的工作项；chain 开始后只等待它自己的页与激活。
- **P3 无等待合并。** 切口与 combine 都由最后到达者完成。
- **P4 不丢失。** 每个租约任一时刻恰有一个状态；迁移以 CAS 完成；收件箱写入发生在 CAS 成功之后；工作 SM 与控制 CTA 在全局完成计数到齐前不退出。
- **P5 公平。** 选择函数在队首受阻时，取键最小的就绪工作项。
- **P6 资源预留。** 页槽与激活区为本 SM 键最小的未完成租约保留至少一条 chain 所需的容量；其余租约的预取不得占用预留部分。否则，池可能被等待 h(e) 的 w2 页占满，而 h(e) 又依赖一个刚迁入、发不出页的 w13 租约。

论证：设 L 是键最小的未完成租约。由 P1，L 的依赖全部完成。由 P4，L 归某个 SM，或在未分配池中并将在有限时间内被授予。在持有它的 SM 上，L 也是键最小的未完成租约，由 P6 它的页与激活能够发出，开始条件在有限时间内满足。由 P5 它会被选中，由 P2、P3 开始后的等待都会结束。所以 L 在有限时间内完成，归纳可知全部完成。控制 CTA 数为 0 时要求 φ = 0。

### 6.8 确定性

切点与部分编号由开局确定，迁移不重切；每个部分的运算序列与执行它的 SM 和模式无关；部分和按编号顺序相加，combine 按 top-k 次序；token 在列表中的次序不影响任何 token 的结果。所以同一输入的输出逐位一致，与迁移、warp 分配和模式切换都无关。chain 变体宽度不同时是否逐位一致，由不变性测试确认。

## 7. 成本模型与标定

硬件知识的三类分层与规则不变（v3 第 7 节）：合法性只读 TargetSpec 与 DeviceInfo，成本只来自标定文件。v4 改变的是成本模型的对象：从“页区间的预测时间”变为“每类工作项的成本”，并加入运行期的速度修正。

**结构。**

- **工作项成本。** wload 按页大小与在途字节下的流速；aload 按策略计字节与发射次数；chain 按变体的每页成本加链头链尾；另有合并、combine、permute 与模式切换。
- **SM 级的完成时间。** 约等于权重字节、激活字节、MMA 与发射四项的最大者，加固定成本。开局的注水与控制 CTA 的预测都用它。
- **运行期修正。** 控制 CTA 用观测到的速度 v\_s 取代表中的速度。修正只影响迁移，不影响数值。

**运行期表**（编译期由成本模型算出，运行期只查表）：每个变体的每页成本；按 B 区间的租约目标成本；按 N\_e 区间的激活策略与寄存器模式；滞回阈值 H；发射视野；未分配比例 φ。

**新增与改写的标定组。** 其余组（stream、sync、share、retention、move、launch、step）沿用；读者已被删除的组与键（plan 组、reduce.push、sync.claim，以及只服务于 cluster 推送的键）随旧机制删除。

| 组 | 测什么 | 用于 |
| --- | --- | --- |
| pool（新增） | 页槽申请与释放；多个 warp 同时发 TMA 时的流速 | 页槽数与在途字节 |
| strategy（新增） | 四种激活策略在各 N 下的每页成本 | 激活策略表 |
| reconf（新增） | 模式切换全过程：排空、屏障、dec 与 inc | 模式表与滞回 |
| lease（新增） | CAS 迁移；收件箱从写入到被接收方看到的延迟 | 控制平面参数 |
| control（新增） | 控制 CTA 一轮的时长与 SM 数的关系 | 控制周期与 H |
| prologue（改写） | route、select、计数可见、自举、首页 wload 的时刻 | 关键路径 |
| reduce（改写） | 最后到达者读取并合并全局槽的代价 | 吸附阈值与租约切分 |
| unit、dispatch（重采） | 新 worker 循环下 chain 的每页成本与分派开销 | 成本表与代码预算 |

拟合 R² 低于 0.9 的点要在报告中解释（M4.6 的 unit 组有 48/128 点低于 0.9）。

## 8. 编译器 pipeline 与 IR

lowering 仍是 graph → tile → warp → sched → CUDA，前端、jq\_graph 与 jq\_tile 不变。jq\_warp 从“角色与环”改为“工作项类型、寄存器模式与池”；jq\_sched 增加控制平面的数据布局。分层边界不变：编译器不生成 warp 内的计算代码，工作项的实现、自举函数与控制循环都来自 jq-lib。

| 方言 | M4.6 | v4 |
| --- | --- | --- |
| jq\_graph | MoE 层算子、路由规范、布局 | 不变 |
| jq\_tile | 整层 tile 算子、事件与合法菜单 | 不变；菜单扩展到激活策略 |
| jq\_warp | config、role（control、weight、act、aux、compute）、ring、queue、opcode、line、static\_program | worktype（操作数、能力需求、状态占用、成本表引用）、mode、pool、lease\_line（键序与切分模板）、static\_lease、controller；删除 role、ring、queue |
| jq\_sched | 表布局、workspace、每档 schedule | 租约表、收件箱、进度表、token 列表、部分和槽与计数器的布局；运行期表；一份不分档的 schedule |

**pass 顺序。**

1. jq-attach-specs、graph-normalize、graph-layout、graph-to-tile、tile-events：不变。
2. jq-tile-decompose：枚举合法变体，只读 TargetSpec 与 DeviceInfo。
3. jq-choose-capabilities（取代 jq-choose-schedule）：在代码预算内选变体集合、模式、池大小与控制 CTA 数，并算出运行期表；唯一读标定的 pass。
4. jq-tile-to-warp：生成 worktype 与 lease\_line。
5. jq-warp-workers（取代 jq-warp-roles）：生成通用 worker 循环、按能力的分派表与模式切换点。
6. jq-warp-to-sched：workspace 与表的布局；合法性检查包括寄存器、smem、键序无环与 P6 的预留。
7. jq-emit-cuda：一个入口（代码超预算时是若干个按 B 区间选择的入口）、runtime.bin、schedule.json。

**schedule v2。** 编译期部分是能力集、模式、池与控制 CTA 数；运行期部分是第 7 节的表与阈值。消融开关都是运行期字段：迁移开关、φ、激活策略固定或按表选择、模式固定或按表选择、每个 warp 的能力掩码。用能力掩码把每个 warp 限定为一类工作，就得到“固定分工”的对照，不需要第二套实现。

**删除。** 角色类型与按角色的循环（RoleLoops 中的角色体）、每个计算 WG 的环与命令队列、PlanLines 与完整注水规划、领取池与 CLAIM、切口所有者与 cluster 推送通道、每档的 kernel 变体与按档的选择。

## 9. 运行时、ABI 与 EP 扩展接口

每层每次调用仍是一次持久 kernel 启动；所有与路由有关的决定都在设备端，主机只传 B 与指针。EP 的接口在本节定下，实现留到 M6。

### 9.1 启动与 workspace

- **启动。** 一次 cooperative 启动；grid = W 个工作 CTA 加 C 个控制 CTA，均为每 SM 一个。合并改走全局槽后，默认不再需要 cluster；cluster 大小仍是 schedule 字段，大于 1 时控制 CTA 占用整个 cluster。PDL 用于隐藏启动，并在 wait 之前预取 router 权重与静态租约的前几页。kernel 可被 CUDA graph 捕获。
- **workspace。** 按 B\_max 定尺寸：租约表、每 SM 的收件箱、进度表、每个专家的 token 列表、重排缓冲、部分和槽、combine 槽与各类计数器。状态字带调用代数；计数器由观察到目标值的一方复位，或按调用代数解释（实现时决定）；调用之间没有主机端清零。
- **Engine。** 接口沿用 M4.6：set\_runtime\_schedule 覆盖运行期表；dump\_plan 导出租约的初始与最终所有者、迁移记录与进度序列；trace 按工作项记录。

### 9.2 EP 扩展接口

EP 下，本地专家的 token 从其他 GPU 陆续到达，这正是控制平面要处理的增量工作。接口只在五处扩展，执行层不变：

| 位置 | 单 GPU（本轮） | EP（M6） |
| --- | --- | --- |
| 租约来源 | 本地路由直方图 | 另加到达队列：每项是（来源 rank, 专家, token 数, 接收缓冲偏移），由控制 CTA 变成租约，键按到达顺序分配且不破坏 P1 |
| 工作项类型 | 第 4.1 节 | 另加 dispatch\_send（token 块 → 目标 rank 的对称缓冲）与 combine\_send（部分输出 → 来源 rank），都是搬运类，由任意 warp 执行 |
| 作用域 | wg、cta、cluster、gpu | 另加 sys，用于对称内存上的计数器与槽 |
| MoESpec | 不含 EP | 另加 ep：world size、rank、专家放置 |
| 标定 | 第 7 节各组 | 另加 link 组：每对 GPU 的带宽与延迟 |

全局完成条件改为“本地租约完成，且预期的到达都已处理”，P1–P6 不变。本轮的代码把租约创建集中在一个函数里，输入是路由直方图；EP 只增加输入，不改执行层。按 AGENTS.md 规则 3，本轮不加入没有使用者的 EP 类型或字段。

## 10. 评测设计与成功标准

评测沿用 M4.6 的对比框架（bench/compare、W1–W5、natural、uniform、zipf:1.2、hot:8 四种路由与同一 B 网格），方法不变。新增的重点是分开衡量三层决定各自的收益。

| 实验 | 问题 | 设置 |
| --- | --- | --- |
| E1 延迟与对比 | 与现有实现和下限相比如何？ | 全部 workload、路由与 B；延迟、相对最快基线的加速、SoL 比 |
| E2 消融 | 每层决定各贡献多少？ | 累加：只有开局（控制 CTA 为 0，φ = 0）→ 加迁移 → 加激活策略选择 → 加模式切换；另加“固定分工”对照（能力掩码把每个 warp 限定为一类工作） |
| E3 机制代价 | 各机制本身多贵？ | 自举延迟随 B、迁移延迟、控制周期、模式切换、页槽操作 |
| E4 时间线与损失分解 | 剩余差距在哪里？ | 每个 SM 的工作组成、等待类别、尾部、迁移事件 |
| E5 成本模型 | 预测有多准？ | 开局预测与实测；运行期修正前后的完成时刻误差 |
| E6 正确性与稳健性 | 机制会不会改变结果或卡死？ | 迁移开关与随机延迟注入下逐位一致；强制迁移与极端路由下的压力测试；导出日志的不变式检查 |

**M5 的成功标准。** 未达成的项按如实记录的规则处理。

- **W1 延迟。** 每个（路由, B）的中位延迟不高于 M4.6 的默认 schedule；natural 与 zipf:1.2 下 B ≤ 64 的每一点快于最快基线；全部点的几何平均加速不低于 1.0。
- **W2–W5。** 几何平均加速不低于 0.9。
- **SoL 比**（相对按标定流速算出的权重流式下限）。B ≤ 256 的中位不超过 1.3；B ≤ 1024 的中位不超过 1.5。
- **关键路径。** 外部路由 B = 1 时，首页 wload 在 kernel 开始后 3 µs 内发出，内部 router 时 6 µs 内；从计数可见到首页 wload，B ≤ 64 时不超过 1 µs，B = 1024 时不超过 3 µs。
- **尾部。** B ≥ 16 时，最晚与中位 SM 的完成时刻之差不超过整层时间的 10%。
- **正确性。** 确定性与无死锁测试全部通过；导出日志中没有丢失或重复执行的租约。

## 11. 风险与待验证假设

- **setmaxnreg 在循环中交替。** CUTLASS 只在 kernel 开头的不同分支里各调一次。同一个 warpgroup 在循环中来回切换时，ptxas 能否按区域尊重不同的上限、不产生溢出，需要先用小 kernel 验证。不支持时，模式切换限制为每次调用开局时一次，并记为偏差。
- **自调度的开销。** 12 个 warp 在 smem 队列上的原子操作与选择逻辑会加在每个工作项上。chain 的分派在 M4.6 为 60–130 周期，工作项粒度要保证这项开销不超过几个百分点。
- **控制平面在小 B 时收益有限。** B = 1 时整层约 25 µs，控制 CTA 只有十几轮机会。微秒级小任务上，重分配可能不如静态分配；滞回阈值、租约粒度与控制 CTA 数量都由消融实验确定。
- **迁移的浪费。** 只迁移视野之外的租约，但 L2 中已经预取的页仍可能作废。
- **代码体积。** 工作项类型、变体、策略与模式的组合会增大代码，超出指令缓存后分派变慢（M4.6：宽度从 1 种增到 6 种，入口开销从 60 周期涨到约 130 周期）。
- **开局仍需一跳。** 计数全部可见之前不能开始路由相关的工作；前导中只有静态租约与 L2 预取可以重叠。
- **不同宽度的逐位一致。** wgmma 的不同 N 形状对同一列的累加顺序是否完全相同，由不变性测试确认；如果不同，确定性要求收窄为“同一输入、同一路由下一致”。
- **新意。** 与 MPK、Event Tensor、Weave、PD-Flow、Pagoda 的区分，取决于 E2 能否分别证明三层决定的收益。
- **计数器权限。** E4 需要 ncu 的 HBM、L2 与停顿计数器，开始前要在 H800 主机上开放权限。

## 12. 参考

**本项目**

- [Jacquard 技术方案（v3）](https://claude.ai/artifact/G6tmjuquQ4mzxv2Ndhx5S2)、[Jacquard 实现 TODO（v3）](https://claude.ai/artifact/6fg2f87eSmUM7mNixQTLtN)
- [Jacquard M4.5/M4.6 验收](https://claude.ai/artifact/6UfweUmp9CHbCiJLRkDAts)、[Jacquard：问题、核心思想与 pipeline](https://claude.ai/artifact/WsZPr8zD29Kf8yU1ix6Gtg)、[Jacquard Prompt 3](https://claude.ai/artifact/EeBZSaYZvRLziNpEJJG9n8)
- [M4.6 报告](https://github.com/pengjh0111/Jacquard/blob/main/reports/m4.6/REPORT.md)、[M4.6 对比诊断](https://github.com/pengjh0111/Jacquard/blob/main/reports/m4.6/results/diagnostics.md)、[M4.5 报告](https://github.com/pengjh0111/Jacquard/blob/main/reports/m4.5/REPORT.md)、[H800 标定文件](https://github.com/pengjh0111/Jacquard/blob/main/calibration/nvidia-h800-cc90-sm132-mem2619.json)

**调度与 megakernel**

- [MPK（OSDI 2026）](https://arxiv.org/pdf/2512.22219)、[Event Tensor](https://arxiv.org/pdf/2604.13327)、[Weave](https://arxiv.org/pdf/2609.21483)、[FlashMoE](https://arxiv.org/html/2506.04667v3)、[MonoMoE](https://arxiv.org/abs/2609.04244)、[GC-MoE](https://arxiv.org/pdf/2611.04222)、[DeepGEMM Mega MoE 在 vLLM 中的接入](https://docs.vllm.ai/en/stable/api/vllm/model_executor/layers/fused_moe/deep_gemm_mega_moe/)
- [Stream-K](https://arxiv.org/pdf/2301.03598)、[CUTLASS：Blackwell Cluster Launch Control](https://docs.nvidia.com/cutlass/4.4.2/media/docs/cpp/blackwell_cluster_launch_control.html)

**warp 级的动态分配**

- [Pagoda（PPoPP 2017）](https://engineering.purdue.edu/tgrogers/publication/yeh-ppopp-2017/yeh-ppopp-2017.pdf)、[PD-Flow](https://arxiv.org/pdf/2612.10676)、[PAWS（MICRO 2026）](https://engineering.purdue.edu/tgrogers/publication/shen-micro-2026/shen-micro-2026.pdf)、[Tawa（CGO 2026）](https://arxiv.org/abs/2510.14719)
- [setmaxnreg 的死锁例子（NVIDIA 论坛）](https://forums.developer.nvidia.com/t/about-setmaxnreg/356190)

**操作系统的微秒级调度**

- [Caladan（OSDI 2020）](https://pdos.csail.mit.edu/papers/caladan:osdi20.pdf)、[Efficient Scheduling Policies for Microsecond-Scale Tasks（NSDI 2022）](https://www.usenix.org/conference/nsdi22/presentation/mcclure)
