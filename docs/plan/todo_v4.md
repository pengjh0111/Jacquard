# Jacquard 实现 TODO（v4）

Dec 19, 2026 · @Iris Gagné

v4 按技术方案 v4 重排里程碑：M5 是最后一轮完整实现整改（EP 除外），之后依次是 EP（M6）、低比特（M7）、sm\_120（M8）与框架接入（M9）。M0–M4.6 已完成。

## 1. 里程碑总览

M5 把执行层与调度算法一次重写到位，合并了 v3 的 M5（调度算法）与 M6（实测与优化）。设计依据见[《Jacquard 技术方案 v4》](https://claude.ai/artifact/4n6De7GMJAYBwvg1o7T6i4)。

| 里程碑 | 目标 | 依赖 |
| --- | --- | --- |
| M0–M4.6 | 工程基线、硬件机制实测、整层对象图、跨 SM 机制、schedule 与对比框架（已完成） | — |
| M5 | 工作项与执行者解耦；三层运行期分配（复制自举、控制 CTA、SM 内自调度）；激活策略与寄存器模式；全量实验与对比 | M4.6 |
| M6 | EP：到达队列作为租约来源，dispatch 与 combine 作为搬运类工作项 | M5 |
| M7 | 低比特数据通路与模型族 | M5 |
| M8 | 第二类目标 sm\_120（RTX 5090） | M5 |
| M9 | 框架接入与端到端评测 | M5；EP 部分依赖 M6 |

M6、M7、M8 之间没有强依赖。

## 2. M5 清单

每一项对应技术方案 v4 的一节，实现细节与提交顺序见 Prompt 4。

### 2.1 工作项与执行者（方案第 4 节）

- [ ] **M5.1** jq\_warp 改为 worktype、mode、pool、lease\_line、static\_lease、controller；verifier 检查能力、寄存器、smem、键序无环与 P6 预留；删除 role、ring、queue。
- [ ] **M5.2** jq-lib L1：页槽池（每槽 full 与 empty 屏障、smem 空闲表）、按能力分类的就绪队列、本地租约队列与收件箱游标、部分和暂存。
- [ ] **M5.3** 通用 worker 循环（jq-warp-workers）：选择函数按方案第 5.5 节的优先级，非阻塞开始，受阻时取键最小的就绪项；chain 页间顺带发 wload；每个 warp 的能力掩码是运行期字段。

### 2.2 开局（方案第 5.3 节）

- [ ] **M5.4** select 在写 top-k 的同时原子累加专家计数、写出 token 列表；全部 select 完成后一跳。外部路由走同一条路径，只是没有 route。
- [ ] **M5.5** 自举函数：从计数出发，O(E + W)；按 B 区间的目标成本切租约并吸附到行块边界；注水计入静态租约；留出比例 φ。工作 SM 与控制 CTA 用同一个函数。
- [ ] **M5.6** 静态租约：共享专家与权重的 L2 预取；router 权重与静态租约的前几页在 PDL wait 之前预取。

### 2.3 控制平面（方案第 5.4、6.1、6.2 节）

- [ ] **M5.7** 租约表与带调用代数的状态字；CAS 协议；每个 SM 的收件箱环。
- [ ] **M5.8** 进度记录与控制 CTA 循环：速度估计、完成时刻预测、滞回、发射视野、未分配池。控制 CTA 数是 schedule 字段，0 表示关闭。
- [ ] **M5.9** 全局完成计数与退出条件；计数器由观察到目标值的一方复位，或按调用代数解释（Prompt 4 第 4.6 节的决策）；调用之间没有主机端清零。

### 2.4 数据通路（方案第 6.3、6.4 节）

- [ ] **M5.10** 切口与 combine 都由最后到达者合并，部分和按编号顺序相加；删除切口所有者与 cluster 推送通道。
- [ ] **M5.11** 发射视野与 P6 预留；槽数与在途字节由成本模型决定。

### 2.5 激活策略（方案第 4.1、5.3 节）

- [ ] **M5.12** 四种策略：流式、常驻、重排（permute 工作项加二维 TMA）、K 外层。按 N\_e 查表选择；可固定为一种，用于消融。

### 2.6 寄存器模式（方案第 4.2、6.5 节）

- [ ] **M5.13** 先用独立的小 kernel 验证 ptxas 对循环中交替 setmaxnreg 的支持：寄存器上限、溢出与正确性。
- [ ] **M5.14** 模式集合、切换协议、按接下来租约的组成选择并带滞回；模式可固定，用于消融。

### 2.7 编译器（方案第 5.1、8 节）

- [ ] **M5.15** jq-choose-capabilities：在代码预算内选变体集合、模式、池与控制 CTA 数，算出运行期表；删除每档 kernel 与按档选择。
- [ ] **M5.16** schedule v2：字段、文件覆盖、校验、导出与 Python 接口；更新 docs/schedule.md；写明 M4.6 字段的去向。
- [ ] **M5.17** jq-warp-to-sched 的 workspace 布局（租约表、收件箱、进度表、token 列表、重排缓冲、部分和槽、计数器）；emit 一个入口，或按代码预算分成几个入口。

### 2.8 运行时（方案第 9.1 节）

- [ ] **M5.18** Engine：一次启动 W 个工作 CTA 与 C 个控制 CTA；dump\_plan 导出租约日志（初始与最终所有者、迁移、时间）；trace 按工作项记录。

### 2.9 成本模型与标定（方案第 7 节）

- [ ] **M5.19** 成本模型改为工作项成本与 SM 级完成时间；运行期表生成器。
- [ ] **M5.20** 新增 pool、strategy、reconf、lease、control 组；改写 prologue 与 reduce；重采 unit 与 dispatch；更新 H800 标定文件。

### 2.10 删除

- [ ] **M5.21** RoleLoops 中的角色体、每个计算 WG 的环与命令队列、PlanLines 与完整注水规划、CLAIM 与领取池、切口所有者与 cluster 推送、每档 kernel、按档的框架选择。

### 2.11 测试

- [ ] **M5.22** lit 覆盖新 IR、每个 pass 与 verifier 的拒绝路径；tests/lib 覆盖每个新的 L1、L2 对象；e2e 覆盖全部 B 与路由、控制 CTA 为 0 与 1、强制迁移、随机延迟注入；确定性逐位一致；对导出日志检查不变式（不丢不重、键序、P6）。

### 2.12 实验与报告

- [ ] **M5.23** 方案第 10 节的 E1–E6；reports/m5/ 报告与自检。

## 3. M5 验收条件

性能条件来自技术方案第 10 节；未达成的项按“如实记录”处理，写出差距、已排除的原因与下一步实验。

**性能**

- W1：每个（路由, B）的中位延迟不高于 M4.6 默认 schedule；natural 与 zipf:1.2 下 B ≤ 64 的每一点快于最快基线；全部点的几何平均加速不低于 1.0。
- W2–W5：几何平均加速不低于 0.9。
- SoL 比：B ≤ 256 的中位不超过 1.3，B ≤ 1024 的中位不超过 1.5。
- 关键路径：外部路由 B = 1 时首页 wload 在 kernel 开始后 3 µs 内发出，内部 router 时 6 µs 内；计数可见到首页 wload，B ≤ 64 不超过 1 µs，B = 1024 不超过 3 µs。
- 尾部：B ≥ 16 时，最晚与中位 SM 的完成时刻之差不超过整层时间的 10%。

**功能与工程**

- 全部测试通过；确定性与无死锁测试在迁移开关、随机延迟与极端路由下通过；导出日志中没有丢失或重复执行的租约。
- 第 2.10 节列出的旧机制已删除，搜索确认。
- schedule v2 的每个字段在 docs/schedule.md 中有说明，每个取值至少在一个 e2e 用例中运行过。
- docs/design.md 有 P1–P6 的无死锁论证与确定性论证。
- E1–E6 完成，E2 分别给出三层决定与“无固定分工”各自的收益或损失。
- reports/m5/ 已提交并推送，自检逐项完成。

## 4. M6–M9 扩展里程碑

**M6 EP**（接口见方案第 9.2 节）

- [ ] **M6.1** 到达队列作为控制 CTA 的第二个租约来源；键按到达顺序分配，保持 P1。
- [ ] **M6.2** dispatch\_send 与 combine\_send 作为搬运类工作项；sys 作用域的计数器与对称缓冲。
- [ ] **M6.3** MoESpec.ep；link 标定组；全局完成条件包含预期的到达。

验收：EP = 2、4、8 的 e2e 通过；给出与 DeepGEMM Mega MoE 的单层对比。

**M7 低比特数据通路与模型族**

- [ ] **M7.1** FP8 块缩放、MXFP4、INT4 分组进入类型系统与打包器。
- [ ] **M7.2** 反量化与激活量化作为新的工作项类型；它们与 MMA 争寄存器，是寄存器模式切换的主要用户。
- [ ] **M7.3** FP8 的累加提升；各格式的 strategy 与 unit 标定。

验收：三个模型族 × 三种权重格式 e2e 通过。

**M8 第二类目标 sm\_120**

- [ ] **M8.1** RTX 5090 上运行 jq-calibrate 与能力探针，核实 cluster、DSMEM、multicast、setmaxnreg。
- [ ] **M8.2** mma.sync 的 chain 变体；状态归属单位从 warpgroup 变为 warp 组。

验收：同一个 MoESpec 在 sm\_90a 与 sm\_120a 上 e2e 通过并对比性能。

**M9 框架接入与端到端评测**

- [ ] **M9.1** vLLM、SGLang、TensorRT-LLM 的接入；CUDA graph 捕获。
- [ ] **M9.2** 端到端吞吐与 TPOT；路由偏斜、权重格式与目标的敏感性。

验收：至少一个框架有完整的端到端数据。

### M9 adapter work after the M5.2 smoke tests

- [ ] **vLLM.** Repeat `bash reports/m5.2/experiments/vllm/run.sh` using
  the [wheel and worker instructions](../serving.md). The 0.11.0 worker
  calls the registered unquantized method with router logits. It owns
  top-k and sends weights and IDs by keyword to the external Engine.
  For 3badf95402287289ef160feb5ab2d76e97bbd358 verify the modular
  Qwen3 block, FusedMoEFactory, MoERunner, select_experts,
  RoutedExperts.forward_modular and apply path. Check is_monolithic,
  loader ordering and expert maps. For internal routing, intercept
  before gate in the block or runner. Prove score precision,
  normalization, gate ownership and a single reduction before enabling
  it. Add a real checkpoint, teacher-forced logits, serve and memory
  tests. Investigate the synthetic generation divergence.
- [ ] **SGLang.** Repeat `bash reports/m5.2/experiments/sglang/run.sh`
  with b1319a0da979726ed863deb8394873dea8a0dca1 on PYTHONPATH.
  The source probe uses the plugin loader before argument parsing,
  add_moe_runner_backend_choices, register_moe_runner_core and a
  registered AROUND hook on UnquantizedFusedMoEMethod.create_moe_runner.
  The ordinary CUDA branch can otherwise select TRITON. Check the actual
  runner class in every worker. Map StandardDispatchOutput hidden_states
  and StandardTopKOutput to forward_routed and return StandardCombineInput
  without another reduction. Revalidate the one-layer graph test in
  the full pinned environment with Python 3.11+, Torch 2.15 and
  FlashInfer 0.7.8. Package the adapter, integrate loading, internal
  routing and serving. The M5.1 tuned 0.5.5 baseline stays isolated.
- [ ] **TensorRT-LLM.** Run `bash reports/m5.2/experiments/trtllm/run.sh`
  in the 0.21.0 PyTorch installation. It constructs CutlassFusedMoE
  and checks renormalized routing. Test Modeling V1 at
  2bb71378666e91bda3ca76f9b0f9bda3ca2aa02b separately. Trace Qwen3MoE,
  create_moe, moe_resolution, create_moe_backend and ConfigurableMoE.
  Resolve MoeConfig.tactic, descriptor, family, priority, can_implement
  and constructor constraints before trying register_impl_ahead_of.
  If no compatible family exists, propose a factory argument accepting
  a registered descriptor and constructor with a capability predicate.
  Require an explicit selection log and GPU launch trace. Check logical
  up/gate ordering, ID and weight order, finalize semantics, dynamic
  shapes, device prefixes and graph replay. Evaluate Modeling V2 and
  serialized TensorRT plugins separately.
- [ ] **Common acceptance.** Publish one interface and a version and
  rejection matrix. Compare single-layer, multi-layer and service
  requests under fixed tokens. Verify memory peaks, concurrency,
  reload and graph invalidation. After M6 add TP/EP dispatch, ID remapping,
  unreduced outputs and cross-device combine. A locally combined output
  cannot serve an unreduced interface.

## 5. 写 prompt 的方式与默认决定

**写 prompt 的方式**

1. M5 只写一份 prompt（Prompt 4），不拆分。写到 IR 定义、pass 顺序、库接口、协议、测试用例、工作包与提交顺序的粒度。
2. 决策记录编号为 M5-Dnn，格式与 Prompt 3 相同（Where、Options、Choice、Evidence、Impact、Commit）。
3. AGENTS.md 的规则 13 改写：调度参数都在 schedule 中；运行期的决定只由设备端的三层调度函数（自举、控制 CTA、worker 选择）依据这些参数做出；pass、emitter 与其余 jq-lib 代码不做选择。新增规则 15：代码不按 warp 或 warpgroup 编号选择工作类型。

**默认决定**（有不同意见请在交给 agent 之前提出）

- [ ] dtype 保持 BF16；验证配置以 W1 为主，W2–W5 用于对比。
- [ ] 控制 CTA 默认 1 个，0 作为消融基线。
- [ ] 切口合并只走全局槽；cluster 默认大小为 1。
- [ ] 四种激活策略都实现，由表选择。
- [ ] 寄存器模式至少两种（流式、计算）；ptxas 不支持循环中交替时，每次调用只在开局切换一次。
- [ ] 删除每档 kernel、领取池与切口所有者，不保留旧路径。
- [ ] EP 本轮不实现，也不加入没有使用者的 EP 代码；租约创建集中在一个函数中。
