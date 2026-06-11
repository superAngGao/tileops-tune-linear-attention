# AKO-Style 调试 GQA Decode Kernel 技术总结

日期：2026-06-10

讨论对象：2026-06-11 组内分享

## 摘要

本报告总结本轮将 AKO-style 方法应用到 TileOps GQA decode kernel 调试中的过程、设计取舍和阶段性结论。

本轮探索的目标有两个：

```text
1. 用 AKO-style 闭环调试 GQA decode kernel。
   GQA decode 的组合空间较大，既有 kernel 内部复杂性，也有 dispatch 策略复杂性。

2. 熟悉并本地化 AKO 方法。
   为后续调试 GDN 等 linear attention kernel 建立可复用的实验制度、记录方式和决策口径。
```

核心结论：

```text
1. 在当前 dense contiguous GQA decode case 中，AKO-style 方法的主要收益来自 dispatch policy，
   而不是产出一个全面强于 upstream 的 non-WS kernel。

2. 对 Qwen3.5 group=8，AKO-style sweep 发现 split=32 明显优于 upstream/default split=16：
       S=4K:    1.19x
       S=8K:    1.17x
       S=16K:   1.33x
       S=32K:   1.57x
       S=64K:   1.77x
       S=128K:  1.91x

3. WS 的有效区间被收窄到 Qwen3.5 group=8, S=4K, split=32。
   对 Llama4 group=5，目前不建议默认启用 WS。

4. kernel 内部优化有小收益，但不是主收益来源。
   当前保留的内部优化包括：
       v002: split_length shared mask
       v003: combine 复用 glse_vec
       v007: denominator-form combine
   其中 v007 在推荐点上的几何平均收益约 1.0027x，是小而真实的 cleanup。
```

因此，本轮最重要的经验不是“AKO 自动生成了更强 kernel”，而是：

```text
AKO-style 方法帮助我们把一个复杂 kernel 问题拆成可审计的 policy surface 和 variant archive，
并在较大组合空间中定位了真正有收益的决策层级。
```

## 1. 背景与目的

### 1.1 为什么选择 GQA decode

GQA decode 是一个适合检验 AKO-style 方法的 case，原因是它不是单一 kernel knob 能解释的问题。

输入参数上，它至少包含：

```text
B
S / KV cache length
Hq
Hkv
group = Hq / Hkv
D
dtype
KV layout
backend
split count
workspace / non-workspace path
```

实现路径上，它包含：

```text
non-WS split-KV path
WS producer / consumer path
combine kernel
partial output / partial LSE workspace
dispatch policy
external backend comparison: FA3 / FlashInfer / upstream TileOps
```

这类问题的难点是：局部 kernel 改动、split 参数、backend 选择和 workload shape 强耦合。只做常规 autotune 容易把问题限制在某个 kernel family 内，错过更高层的 policy 收益。

### 1.2 为什么要熟悉 AKO 方法

我们后续还需要调试 GDN / Gated DeltaNet 这类 linear attention kernel。它和 GQA decode 的计算形式不同，但同样不是单一 kernel knob 能解决的问题。

以当前 GatedDeltaNet decode 为例，single-step recurrence 的核心形式是：

```text
old_val  = S @ k
v_new    = beta * v - alpha * beta * old_val
o_inter  = alpha * (S @ q)
o_intra  = (q . k) * v_new
o        = o_inter + o_intra
S_new    = alpha * S + outer(k, v_new)

where alpha = exp(g)
```

这里的状态 `S` 是 `[B, H, DK, DV]`，decode 每一步都要读旧 state、算输出、再写新 state。与 attention decode 读 KV cache 不同，GDN 的 state 是递推状态；一次数值错误会进入 `S_new`，并在后续 token 中继续传播。

因此，GDN 的复杂性至少体现在以下几类策略维度：

```text
1. State layout / bandwidth
   state 是 DK x DV 矩阵，decode 每步至少涉及 state read 和 new_state write。
   fp32、fp16、bf16 的带宽和数值稳定性取舍会直接影响性能与误差传播。

2. K-tiling / state tiling
   当前 kernel 用 k_tile 切 DK 维度，并用 T.Pipelined + T.copy 预取 state tile。
   k_tile、num_stages、threads 不是孤立 knob，而是共同决定 shared memory footprint、
   occupancy、HBM traffic 和 tensor-core utilization。

3. Fused matvec strategy
   当前实现把 k 和 q 填进 padded qk_tile，用 T.gemm 同时算 S@k 和 S@q。
   这带来 tensor core 利用，但也引入 fragment layout、padding、shared extraction 和
   dot-product 顺序等细节风险。

4. State update pass
   输出计算和 state update 不是同一类工作。
   Pass 1 更像 fused matvec，Pass 2 是 alpha*S + outer(k, v_new) 的大规模写回。
   两个 pass 的瓶颈可能不同，不能只看总 latency。

5. Numerical path
   alpha=exp(g)、beta、alpha_beta、q.k、S@k、S@q 同时参与。
   fast math、accum dtype、native dtype、是否使用 tensor core 都可能改变误差传播。

6. Dispatch boundary
   不同 DK/DV、batch/head、dtype、decode vs chunked recurrence，可能需要不同 kernel family。
   单纯 autotune k_tile/threads 未必能覆盖算法族选择。

7. Correctness reference
   GDN 的 correctness 不能只看单步 output。
   还需要检查 new_state，以及多 token rollout 后 state 是否持续稳定。

8. Debug / performance path 分离
   FP32 precision kernel、native dtype kernel、tensor-core kernel可能都需要保留。
   它们分别服务于 reference、stability 和性能路径，不能混成一个默认实现。
```

这些问题和本轮 GQA decode 的经验正好对应：

```text
GQA decode:
    需要把 kernel-internal variant 和 dispatch policy 分开记录。

GDN:
    也需要把 recurrence 数值路径、state layout、tiling/pipeline、dispatch family 分开记录。

GQA decode:
    需要 upstream/default split 与手动 split 分开比较。

GDN:
    也需要 FP32 reference、native dtype path、tensor-core path 分开比较。

GQA decode:
    dead-end variant 如果不记录，会重复试 combine / WS / partial workspace。

GDN:
    dead-end variant 如果不记录，会重复试 k_tile、pipeline stage、state update fusion、
    fast math、fragment extraction 等方向。
```

所以，本轮 GQA decode 不只是为了拿到一个局部优化结果，更重要的是演练一套后续可迁移到 GDN 的方法：先定义 workload 和 correctness contract，再区分 kernel 内部策略与 dispatch 策略，最后把每个 variant 的假设、结果和失败原因沉淀下来。

## 2. 原版 AKO 方法概括

原版 AKO 的核心不是一个新的 kernel 搜索算法，而是一个 agentic kernel optimization harness。它把 coding agent 放进一个有 benchmark、profiler、reference、skill、archive 和 trap 记录的环境中，让 agent 持续执行闭环优化。

更准确地说，AKO 由三类机制组成：

```text
┌─────────────────────────────────────────────────────────────────────┐
│ 一、问题定义与实验契约                                                │
│                                                                     │
│  待优化对象        workload 表          正确性 reference / tolerance │
│  benchmark 接口     优化目标             允许修改的边界              │
│  profiler 接口      skill / 用户 hints   历史 archive / traps        │
└─────────────────────────────────────────────────────────────────────┘
                                  │
                                  │  定义清楚以后，agent 才能无歧义地执行实验
                                  ▼
┌─────────────────────────────────────────────────────────────────────┐
│ 二、单轮优化闭环                                                      │
│                                                                     │
│  建 baseline  →  提出假设  →  生成 variant  →  执行门禁  →  做决策    │
│                                                                     │
│  correctness      code/profile     kernel/wrapper     compile        │
│  benchmark        archive/hints    allowed files      check/bench    │
│  profile          failure memory   isolated child     keep/reject    │
└─────────────────────────────────────────────────────────────────────┘
                                  │
                                  │  每一轮的结果必须结构化写回
                                  ▼
┌─────────────────────────────────────────────────────────────────────┐
│ 三、跨轮记忆与 campaign 管理                                          │
│                                                                     │
│  保存 diff + hypothesis + result + profiler summary + decision        │
│  更新 best variant / dead-end / trap / next-round prompt              │
│  下一轮从 archive 出发，而不是从空白上下文重新猜方向                  │
└─────────────────────────────────────────────────────────────────────┘
```

这里最容易被低估的是第一部分。它不是一个可有可无的“前置信息”，而是 AKO 能不能稳定工作的基础：如果没有把问题定义清楚，后面的 agent loop 很容易退化成一次性 patch、随机试参，或者把 benchmark、baseline、dispatch 边界混在一起改。

### 2.1 问题定义与实验契约：具体要定义什么

所谓“问题定义与实验契约”，就是把一句开放式任务：

```text
请优化这个 kernel。
```

改写成一组可以被 agent、benchmark harness 和人类 reviewer 共同执行的约束：

```text
优化哪个 operator；
在哪些 workload row 上优化；
用谁当正确性 reference；
用什么 benchmark 协议测性能；
和哪个 baseline 比；
允许改哪些文件；
每轮结果必须如何记录。
```

这部分的重要性不低于后面的优化循环。因为 kernel 优化里很多错误不是来自代码本身，而是来自实验定义不清：

```text
1. workload 没定义清楚，导致一个 variant 只优化了单点，却被误认为全局更优；
2. reference 没定义清楚，导致“跑得快但错”的结果进入性能比较；
3. baseline 没固定，导致新结果和旧结果不在同一比较口径下；
4. 可修改边界没定义，导致 agent 同时改 kernel、dispatch、benchmark，最后无法归因；
5. archive 没定义，导致失败方向第二天又被重复尝试。
```

结合 TileOps 的开发规范和本轮 GQA decode 实验，这一层不能只停留在 AKO 的抽象字段上，而要落到 TileOps 可执行、可复现、可 review 的对象上：

```text
1. Operator identity
   要明确是 TileOps 里的哪个 operator / kernel family。
   本轮不是笼统优化 attention，而是优化：
       tileops/kernels/attention/gqa_decode.py
       GQA decode split-KV path

   同时要区分：
       non-WS split path
       WS producer-consumer path
       combine path
       dispatch policy

2. Source boundary
   TileOps 里 kernel、wrapper、dispatch 和 benchmark 往往在不同层。
   因此要写清：
       哪些 kernel source 可以改；
       哪些 Python wrapper / config / dispatch 可以改；
       哪些 benchmark harness 可以扩展；
       哪些 reference / scoring 逻辑必须冻结。

   本轮 GQA decode 的边界是：
       kernel source:
           tileops/kernels/attention/gqa_decode.py
       benchmark harness:
           benchmarks/ops/attention/bench_gqa_decode_policy_microbench.py
       report / archive:
           experiments/ws_kernel_evolution/notes/*.md
           results/*.jsonl
       frozen reference:
           torch SDPA math reference
           upstream TileOps comparison checkout / commit

3. Workload space
   TileOps 的 benchmark 需要落成可枚举的 workload rows，而不是自然语言描述。
   对 GQA decode，本轮至少要显式给出：
       scenario id
       B
       S / KV cache length
       Hq
       Hkv
       group = Hq / Hkv
       D
       dtype
       KV layout
       split candidate
       block_N candidate
       backend / path candidate

   本轮实际覆盖的主 surface 是：
       llama4_g5_hkv8:
           B=1, group=5, Hkv=8, D=128, dtype=fp16
           S in {4K, 8K, 16K, 32K, 64K, 128K}
           split in {16, 32}
           backend/path in {tileops_split, tileops_ws}

       qwen35_g8_hkv2:
           B=1, group=8, Hkv=2, D=128, dtype=fp16
           S in {4K, 8K, 16K, 32K, 64K, 128K}
           split in {16, 32}
           backend/path in {tileops_split, tileops_ws}

4. Correctness contract
   TileOps kernel 不能只看 latency，必须先过 correctness。
   本轮 GQA decode 的 correctness contract 是：
       reference:
           torch SDPA math reference
       checked output:
           decode output tensor
       dtype:
           fp16 kernel output vs reference
       tolerance:
           按 fp16 decode 可接受误差判断
       acceptance:
           spot-check 中 max_diff 约 1e-4 到 2e-4 量级视为合理

   这也要求 benchmark harness 支持 --check，并把 max_diff 写入结果或日志。

5. Benchmark contract
   TileOps 的实验结果必须能复现，不能只记录一句“快了”。
   本轮约定：
       benchmark entry:
           python -m benchmarks.ops.attention.bench_gqa_decode_policy_microbench
       output:
           results/gqa_decode_policy_microbench_*.jsonl
       warmup / repeat / trial:
           quick check 用小 repeat；
           正式 sweep 用固定 repeat / trial；
       execution:
           固定 docker image、GPU device、PYTHONPATH、workspace mount
       result schema:
           scenario, B, S, split, block_N, backend/path, latency, correctness status, max_diff

   compile fail、JIT artifact、明显 benchmark 噪声不能被当成 kernel 结论，必须在记录里标出来。

6. Objective / scoring
   本轮目标不是“任意单点最快”，而是解释 GQA decode 的 policy surface。
   因此 scoring 需要同时保留几种比较口径：
       current local variant vs previous local variant
       current local variant vs upstream default dispatch
       current local non-WS vs upstream manually matched split
       WS vs non-WS under the same scenario / S / split

   这也是为什么我们后来区分出：
       Qwen 的主要收益来自 split=32 dispatch；
       local non-WS kernel 本体没有全面超过 upstream；
       WS 只在 Qwen short-S 区间有额外收益。

7. Profiling / debugging contract
   TileOps kernel 调试通常需要把 benchmark 现象和 kernel 结构对应起来。
   本轮轻量 AKO 主要依赖：
       benchmark surface
       upstream/local diff
       spot correctness
       variant archive

   如果进入更深的 kernel-internal 优化，应补充：
       NCU profile workload 选择；
       kernel name / launch 过滤方式；
       profile 摘要如何写回 archive；
       compile / lowering 异常如何记录成 trap。

8. Agent constraints
   约束必须跟当轮问题一致。
   例如本轮如果讨论 kernel-internal 优化，就要明确：
       dispatch 不作为收益来源；
       benchmark/reference 不随 variant 改动；
       不能通过改 workload 或 scoring 让结果变好；
       每个 variant 只验证一个主要假设。

   如果讨论 dispatch policy，则反过来要冻结 kernel body，并显式比较不同 split / backend path。

9. Archive contract
   TileOps 实验很容易跨多天、多 commit、多 runner，因此每轮至少要记录：
       variant id
       hypothesis
       changed files / diff
       workload coverage
       correctness result
       performance result
       decision
       reason
       trap / dead-end

   本轮对应的归档位置包括：
       gqa_decode_microbenchmark_report.md
       gqa_decode_internal_kernel_ako_log.md
       gqa_decode_ako_experience_report.md
       results/gqa_decode_policy_microbench_*.jsonl
```

为了避免这部分写得过细或过粗，可以把信息分成三种层级：

```text
row-level: 每个 workload row 都必须显式给出
    workload id
    shape / dtype / layout
    backend 或 kernel family 候选
    split / tile / chunk 等运行参数候选
    correctness reference
    benchmark command 或 adapter input

scenario-level: 一组 workload 共享的设定
    模型语义，例如 Llama4 GQA 或 Qwen3.5 GQA
    硬件目标，例如 H100 / H800 / B200
    默认 tolerance
    默认 warmup / repeat / trial
    默认 baseline

campaign-level: 整个优化任务共享的规则
    允许修改的文件范围
    禁止修改的 reference / benchmark / scoring 文件
    是否允许引入新 backend
    是否允许改 dispatch
    结果归档格式
    停止条件
```

原则不是“越细越好”，而是要细到 AKO loop 可以无歧义地执行：

```text
agent 看到一个 workload row，
就应该能知道：
    该跑哪个 kernel；
    用什么输入；
    和谁比正确性；
    和谁比性能；
    用哪个统计量判定 keep / reject；
    失败后要把什么写回 archive。
```

对后续 GDN / linear attention 来说，同样需要在这一层提前定义更多 correctness 细节：

```text
GDN decode:
    不只检查 output，还要检查 new_state；
    不只检查单步，还要考虑多 token rollout；
    不只比较 native dtype path，还要保留 FP32/reference path；
    state layout、DK/DV tiling、decode/chunked mode 都应进入 workload 或 scenario 定义。
```

### 2.2 单轮优化闭环：AKO 一轮实际做什么

有了问题定义与实验契约之后，AKO 才进入单轮优化闭环。一个标准 round 可以写成：

```text
1. 建立 baseline
   跑 correctness，确认当前 best variant 可信；
   跑 benchmark，得到每个 workload 的 latency / speedup；
   必要时跑 profiler，得到瓶颈线索。

2. 提出可验证假设
   基于代码、profile、benchmark surface、archive、用户 hints、skill catalog 选择一个方向。
   这个假设要能说明：
       为什么它可能变快；
       影响哪些 workload；
       correctness 风险是什么；
       如何用 quick probe 验证。

3. 生成 variant
   在允许修改的边界内改 kernel / wrapper / dispatch / adapter。
   原版 AKO4X 通常用 child workspace 隔离 variant，避免污染主线。

4. 执行门禁
   compile gate:
       不能编译的 variant 直接 reject 或记录为 compile trap。

   correctness gate:
       不正确的 variant 不能进入性能比较。

   quick benchmark gate:
       先跑小覆盖面，判断是否有希望。

   full benchmark / profile gate:
       对有希望的 variant 跑完整 sweep 或 profiler。

5. 做决策
   keep:
       correctness 通过，且在目标 workload / objective 上有稳定收益。

   reject:
       correctness 错、性能退化、收益不可复现，或引入不可接受复杂度。

   defer:
       有线索但证据不足，需要更多 profile 或更小 probe。

   rerun:
       怀疑 benchmark 噪声、JIT artifact、thermal / runner artifact。
```

这一步是 AKO 与普通 autotune 的重要区别。autotune 主要枚举预定义 knob；AKO 的 agent 会把代码结构、profile 线索、历史失败经验和用户 hints 转成可验证的 hypothesis，然后用门禁把“猜测”变成可审计的实验记录。

### 2.3 跨轮记忆：archive、trap 和 master / child

AKO 的 archive 不只保存 best code，也保存失败原因。一次 round 结束后，archive 至少应该保留：

```text
1. variant id
2. changed files / diff
3. hypothesis
4. workload coverage
5. correctness result
6. benchmark result
7. profiler summary, if any
8. decision: keep / reject / defer / rerun
9. reason
10. traps / surprising observations
```

这样下一轮 agent 拿到的不是空白上下文，而是：

```text
哪些方向已经证明有收益；
哪些方向只是单点噪声；
哪些方向 correctness 风险高；
哪些 benchmark artifact 不可信；
哪些 workload bucket 还没有解释。
```

AKO4X 进一步用 master / child workspace 组织多轮 campaign：

```text
master:
    维护全局目标、baseline、archive、best variant、下一轮方向。

child:
    在隔离 workspace 中尝试一个或一组 variant；
    可以自由改代码、跑 benchmark、跑 profiler；
    结束后把结果交回 master。

archive:
    master 根据 child 结果更新 best、dead-end、trap 和下一轮 prompt。
```

这种设计解决几个工程问题：

```text
1. variant 之间互不污染；
2. failed experiment 不会破坏主线；
3. 多轮优化不会只依赖 agent 当前上下文记忆；
4. 失败路径也被结构化保存；
5. 后续 round 可以基于 archive 继续，而不是重新猜方向。
```

### 2.4 原版 AKO 如何找方向

原版 AKO 找方向的资料来源不是单一 checklist，而是多种信息的组合：

```text
1. 当前 kernel / wrapper / benchmark 代码；
2. correctness reference 和 tolerance；
3. benchmark surface，包括不同 workload bucket 上的异常点；
4. profiler 输出，例如 NCU、sanitizer、compile log；
5. 历史 archive，包括 best variant、dead-end、trap；
6. AKO4X harness 自带或用户扩展的 per-DSL SKILL；
   例如 Triton、CUDA、CuTe DSL、TileLang、C++、profiler-ncu、sanitizer 等。
7. 用户提供的 knowledge / hints；
   例如算法说明、设计文档、优化约束、是否允许 web search、某个 workload 可能是 combine-bound。
8. 必要时的 web search 或外部资料；
9. reward-hacking / trap catalog，例如 benchmark 被误改、只优化了错误输入、reference 过弱。
```

这里需要区分三类来源：

```text
AKO4X 内置来源:
    templates/skills/ 下的 per-DSL / per-tool SKILL；
    例如 cuda、triton、cute-dsl、tilelang、profiler-ncu、sanitizer。

用户提供来源:
    knowledge/、HINTS.md、prompt 中的约束和方向提示。

运行中沉淀来源:
    archive、ITERATIONS、TRAPS、profiler output、benchmark surface、failed variants。
```

所以，skill catalog 不是单纯由用户提供。用户可以补充或覆盖 knowledge / hints，也可以新增 SKILL；但在 AKO4X 里，per-DSL SKILL layer 本身是 harness 的一部分。本轮 TileOps 实验没有直接使用完整 AKO4X skill catalog，我们主要依赖 TileOps 代码、benchmark 结果、upstream/local diff、人工记录和领域经验。

这点很重要：AKO 不是靠固定 checklist，也不是让 agent 自由发挥。它依赖的是明确的问题定义、稳定的实验接口、可验证的单轮假设，以及 skill / archive / user hints 共同形成的上下文。

## 3. GQA Decode 的复杂性

本轮我们把复杂性分成两个层面：kernel 内部复杂性和 dispatch 策略复杂性。

### 3.1 Kernel 内部复杂性

GQA decode 的 split-KV kernel 本身至少包括以下阶段：

```text
1. QK score 计算；
2. mask / valid length 处理；
3. online softmax / logsumexp；
4. PV accumulation；
5. partial O 和 partial LSE 写出；
6. combine kernel 读 partial，完成跨 split 归一化和最终输出。
```

这些阶段的性能敏感点不同：

```text
QK/PV 主循环:
    受 block_H、block_N、group size、register pressure、shared memory layout 影响。

partial workspace:
    fp16 / fp32 决定带宽和数值稳定性取舍。

combine:
    对 split count 敏感。split=16/32 时，combine 开销虽然小，但在短 S 或小 group 场景中会变得可见。

WS path:
    producer / consumer overlap 可能减少短 S latency，但也可能引入额外 synchronization 和 combine 成本。
```

从策略维度看，kernel 内部至少有几类可调方向：

```text
1. Tile shape / work decomposition
   block_H、block_N、num_split、threads、num_stages。
   这里的难点是 GQA decode 的有效 M 不是 Hq，而是 group size；
   block_H 太大可能浪费 row work，太小又可能触发 lowering / occupancy / vectorization 问题。

2. Split-KV partial state
   partial O、partial LSE 的 dtype、layout、写出方式和 combine 方式。
   fp16 partial 更轻，fp32 partial 更稳，但带宽和 combine 成本不同。

3. Mask / sequence boundary
   split_length、valid length、tail split、非整齐 split 的处理方式。
   这类逻辑通常不是主 FLOPs，但会影响 inner-loop load、branch 和 correctness。

4. Combine kernel
   combine 要跨 split 做 max / exp / sum / weighted output。
   当 S 较短或 split 较大时，combine 不再完全可以忽略。

5. Workspace pipeline
   WS path 把 split partial 生产和消费拆成 producer / consumer。
   它可能降低短 S latency，也可能引入额外 synchronization、workspace traffic 和调度开销。

6. Small-M / group-aware kernel family
   GQA 的 group size 可能是 5、8 或其他小值。
   是否需要专门的小 M kernel family，是一个独立于普通 split-KV kernel cleanup 的策略问题。
```

第三章只定义这些内部复杂性维度；具体哪些方向有效、哪些方向无效，放到第五章成果部分讨论。

### 3.2 Dispatch 策略复杂性

GQA decode 的 dispatch 复杂性来自策略维度组合，而不是某一个固定 knob。至少需要同时考虑：

```text
1. Workload scenario
   不同模型的 Hq、Hkv、group、D 不同。
   即使都是 GQA decode，group=5 和 group=8 也可能落在不同策略区间。

2. Sequence length S
   S 决定主循环工作量、split chunk 大小、combine 占比和 implementation-family crossover。
   短 S 与长 S 的最优策略不一定相同。

3. Split / chunk policy
   split 太小会降低并行度；
   split 太大则增加 partial workspace 和 combine 成本。
   num_split 与 chunk_len 需要按 scenario / S 一起判断。

4. Backend family
   这里的 backend 指 kernel 实现范式，而不是某个项目或 baseline 名称。
   候选范式包括：
       CUDA scalar / vector path
       warp-level MMA path
       WGMMA / tensor-core path
       warp-specialized producer-consumer path
       split-KV / persistent / cooperative scheduling path
       WS producer-consumer path
   不同范式对应不同的硬件单元、同步方式、shared/register layout 和 launch/scheduling 成本。

5. Tile / block policy
   block_N 会影响 memory coalescing、loop count、tail handling 和 occupancy。
   它和 num_split 共同决定每个 split 的 chunk_len。

6. dtype / layout / support constraints
   dtype、KV layout、paged/contiguous、backend 支持范围会限制可选策略。
   某些实现范式可能只支持特定 group size、dtype 或 layout。
```

因此，GQA decode 更像一个 policy surface 问题：

```text
scenario × S bucket × group size × implementation family × split/chunk × tile/block policy × dtype/layout
```

第三章只展开这个策略空间；具体在本轮实验中哪个区间选择哪个策略，放到第五章给出。

## 4. 我们对 AKO 的变体化设计

### 4.1 原版 AKO 与本轮轻量变体的对照

我们没有直接照搬 AKO4X 的多 agent campaign，而是保留 AKO 的核心闭环，做了一个更适合当前 GQA decode 调试节奏的轻量变体。

对照如下：

```text
1. Workload 定义

   原版 AKO:
       面向 benchmark suite，通常由 adapter 提供 list_workloads / run / profile。

   本轮变体:
       手工固定 GQA decode workload surface：
           Llama4 group=5
           Qwen3.5 group=8
           S=4K 到 128K
           split=16 / 32，以及必要细扫

   取舍:
       不追求通用 benchmark suite，先保证当前 policy surface 可解释、可复现。

2. Benchmark adapter

   原版 AKO:
       通过统一 adapter 抽象不同 benchmark，agent 只需要调用标准接口。

   本轮变体:
       使用 benchmarks.ops.attention.bench_gqa_decode_policy_microbench，
       统一输出 JSONL，方便跨 variant、跨 backend、跨 split 比较。

   取舍:
       adapter 还没有产品化，但已经满足本轮 sweep、check、perf 对比需要。

3. Correctness gate

   原版 AKO:
       每个 variant 必须通过 reference / tolerance，避免 reward hacking。

   本轮变体:
       对 torch SDPA math reference 做 spot-check；
       fp16 decode 接受 upstream fast-partial 同量级误差，约 <= 2e-4。

   取舍:
       使用小而高价值的 correctness sweep，优先覆盖 Llama4 split=16 和 Qwen split=32。

4. Baseline / comparison

   原版 AKO:
       维护当前 best variant 和 benchmark baseline，所有 variant 都与同协议结果比较。

   本轮变体:
       显式区分三类 baseline：
           upstream/default split=16
           upstream 手动 split=32
           本地 protected kernel commit

   取舍:
       这是本轮最关键的适配。它避免把 dispatch policy 收益误报成 kernel 本体收益。

5. Variant 隔离

   原版 AKO:
       master / child 多 workspace campaign；child 自由尝试，master 归档结果。

   本轮变体:
       没有多 workspace campaign。
       先提交 protected commit，再用小 patch 尝试 variant；
       keep 则提交，reject 则回滚，保持主线干净。

   取舍:
       牺牲自动化隔离，换取更低工程成本和更强人工审查。

6. Profiler / sanitizer

   原版 AKO:
       profiler 和 sanitizer 是固定工具入口，停滞时会重新 profile。

   本轮变体:
       主要依赖 benchmark surface、代码阅读、upstream diff 和历史经验；
       NCU 尚未进入固定 loop。

   取舍:
       足够支撑当前 dispatch / combine 级别判断；
       但对后续 GDN / linear attention，profiler 应该系统化接入。

7. Skill / knowledge

   原版 AKO:
       有 per-DSL / per-tool SKILL catalog。
       这些 SKILL 是 harness 的一部分，也允许用户扩展；
       覆盖 Triton / CUDA / CuTe DSL / TileLang / C++ / profiler-ncu / sanitizer 等。

   本轮变体:
       没有独立 skill catalog；
       方向主要来自代码结构、benchmark 结果、upstream/local diff、历史 dead-end 和领域 tuning 常识。

   取舍:
       本轮靠人工约束和即时记录足够；
       未来如果迁移到 GDN，可以把 recurrent scan、layout、numerics、profiler 经验沉淀成 skill。

8. Archive / report

   原版 AKO:
       自动归档 best、dead-end、traps、profile summary，形成 cross-round memory。

   本轮变体:
       使用 markdown log + git commit + JSONL result：
           gqa_decode_ako_style_tuning_plan.md
           gqa_decode_internal_kernel_ako_log.md
           gqa_decode_microbenchmark_report.md
           gqa_decode_ako_experience_report.md

   取舍:
       archive 仍偏手工，但每个 variant 已经有 hypothesis、result、decision、reason。
```

这个轻量变体更适合当前目标：

```text
1. 快速建立 GQA decode policy surface；
2. 避免多 agent / 多 workspace 的工程成本；
3. 保持每个结论可解释、可审计；
4. 显式区分 kernel 本体收益和 dispatch policy 收益；
5. 为后续 GDN / linear attention 设计更完整 AKO harness 做准备。
```

### 4.2 本轮方向如何产生

本轮方向不是凭空生成，而是来自几类资料：

```text
1. upstream vs local diff
   例如 non-WS 与 upstream 的差异主要在 partial workspace 和 combine。

2. benchmark surface
   Qwen group=8 在 split=32 上的收益来自系统性 sweep，而非单点猜测。

3. kernel 结构分析
   combine、partial output、split_length mask、block_H / group mismatch 都来自代码路径阅读。

4. 历史 dead-end
   v004-v009 的 reject 结果会约束后续不要重复尝试同类改动。

5. 领域 tuning 常识
   例如减少 global read、减少 log/exp、调整 combine threads、减少 wasted rows。
```

## 5. 阶段性成果

### 5.1 Dispatch policy 成果

本轮最重要的成果是明确了当前 dense contiguous GQA decode 的 dispatch boundary。

```text
Llama4 group=5:
    S=4K-128K:
        tileops_split split=16
    WS:
        当前不默认启用

Qwen3.5 group=8:
    S=4K:
        tileops_ws split=32
    S>=8K:
        tileops_split split=32
```

相对 upstream/default split=16，Qwen3.5 group=8 的收益为：

```text
S=4K:    1.19x
S=8K:    1.17x
S=16K:   1.33x
S=32K:   1.57x
S=64K:   1.77x
S=128K:  1.91x
```

但需要强调：

```text
如果 upstream 也手动使用 split=32，
我们的 non-WS kernel 基本与 upstream-style split path 持平。
```

因此，这个收益应被归因于 dispatch policy，而不是 kernel 本体全面超越 upstream。

### 5.2 Kernel 内部成果

本轮保留的 kernel 内部改动：

```text
v002 split_length shared mask
v003 combine reuse glse_vec
v007 denominator-form combine
```

其中 v007 的正式结果：

```text
recommended points geo mean vs v003: 1.0027x

Llama4 split=16 non-WS:
    geo mean: 0.9993x

Qwen3.5 non-WS split=32:
    geo mean: 1.0061x
```

这个结果说明：

```text
kernel-internal AKO 可以带来小幅 cleanup 收益，
但当前主收益仍不在 kernel 内部。
```

### 5.3 Correctness 与 upstream 关系

我们额外验证了 upstream GQADecodeKernel 对 torch SDPA math reference 的 correctness：

```text
scenario: Llama4 group=5, Qwen3.5 group=8
S:        4K, 8K, 32K
split:    16, 32
dtype:    fp16

max_diff 最大约 1.83e-4
```

这说明 upstream split path 本身是正确且很强的。后续报告中不应把 upstream 作为“错误 baseline”处理。

## 6. 反思

### 6.1 AKO 的价值边界

本轮最重要的反思是：AKO 的价值不一定体现为“自动写出一个更强 kernel”。

在这个 case 中，它的价值主要体现在：

```text
1. 把复杂组合空间变成可审计 policy surface；
2. 让 dispatch boundary 从经验判断变成数据结论；
3. 避免把 correctness audit、debug path、kernel body 改动和 dispatch 收益混在一起；
4. 系统记录 rejected variants，减少重复试错；
5. 为后续更复杂 kernel 建立实验制度。
```

如果只用“是否产生全面强于 upstream 的 kernel”评价 AKO，本轮会显得收益有限；但如果评价“是否帮助我们在复杂空间中定位真正收益来源”，本轮是成功的。

### 6.2 对 autotune 的补充关系

常规 autotune 擅长在固定 kernel family 内搜索局部参数：

```text
block_N
num_stages
threads
num_split
```

但本轮的主要机会是：

```text
scenario-specific split policy
WS vs non-WS boundary
backend selection
upstream/default policy 修正
```

因此，AKO-style 方法不是替代 autotune，而是把 autotune 放到更大的决策面里：

```text
先用 AKO-style loop 找正确 policy surface，
再对每个稳定区域做局部 autotune。
```

### 6.3 为什么 kernel 内部优化不够好

本轮 kernel-internal AKO 的收益较小，需要单独反思。这里不能简单归因于“AKO 不擅长 kernel 内部优化”，更准确的说法是：我们这轮轻量 AKO 的信息输入、搜索边界和验证工具，更适合发现 policy / dispatch 问题，不足以系统打开一个已经较成熟的 kernel body。

具体原因有两类。

第一类是问题本身的客观限制：

```text
1. upstream split path 本身已经很强。
   correctness spot-check 证明 upstream 不是错误 baseline；
   性能上，当 upstream 也手动使用 split=32 时，Qwen non-WS 基本与本地持平。
   这说明可挖空间不是“明显 bug 修复”，而是很窄的 micro-architecture 空间。

2. 当前 GQA decode dense contiguous case 的主收益不在 kernel body。
   对 Qwen，真正的大收益来自 split=32 policy；
   对 Llama，upstream/default split=16 已经接近最优。
   当主要瓶颈被 policy 解释后，kernel-internal variant 只能在小比例开销里找收益。

3. split decode 的内部优化容易被 combine、workspace traffic 和 launch/JIT 噪声稀释。
   v002/v003/v007 主要作用在 mask、combine、denominator-form cleanup 这类局部路径；
   对长 S，主循环占比更高，combine cleanup 不容易显著改变总 latency；
   对短 S，noise、workspace 和 dispatch 影响又更明显。

4. correctness 约束迫使我们回到保守 fast path。
   fp32 partial 提高了稳定性直觉，但实际带来带宽和 combine 成本；
   最后 non-WS/WS 都回到 fp16 partial fast path，说明这类数值路径改动不是免费收益。
```

第二类是我们这轮 AKO 变体执行上的不足：

```text
1. profiler 没有进入固定闭环。
   我们主要靠 benchmark surface、代码 diff 和 spot-check 推断瓶颈；
   缺少固定 NCU 指标来回答：
       是 memory-bound 还是 instruction-bound？
       combine 的真实占比是多少？
       register pressure / occupancy / shared memory bank conflict 有没有恶化？
       TileLang lowering 后生成的实际指令是否符合假设？

2. kernel-internal 搜索空间没有被形式化。
   dispatch surface 被枚举得比较清楚：
       scenario × S × split × WS/non-WS
   但 kernel 内部没有同等清楚地定义：
       block_H / block_N / threads / num_stages
       partial dtype / layout / store path
       combine reduction form
       index/mask hoisting
       shared/register staging
   因此 agent 更像在做少量手工 variant，而不是系统探索 kernel body。

3. 没有建立 low-level evidence chain。
   一个 kernel-internal 假设应该从：
       source change
       generated CUDA / PTX / SASS
       NCU metric
       latency result
   四层同时闭合。
   本轮大多数内部 variant 只闭合了 source change 和 latency result，
   中间的 codegen / hardware metric 证据不足。

4. TileLang DSL 降低了改动成本，也遮蔽了部分硬件细节。
   AKO 可以快速改 TileLang source，
   但如果不检查 lowering 结果，agent 很难判断一个源码级 cleanup 是否真的减少指令、
   改善 memory transaction，或只是被 compiler 改写成等价甚至更差的形式。

5. 早期把 stability path 和 performance path 混在了一起。
   fp32 partial 是一个合理的 correctness / stability 方向，
   但它不应该被默认当作 performance candidate。
   这说明 kernel-internal AKO 需要先命名路径：
       debug/stability path
       production fast path
       experimental path
   否则实验结果容易被不同目标混淆。

6. 没有投入新的 kernel family。
   本轮内部优化主要是在 upstream-style split kernel 上做 cleanup；
   没有真正设计 small-M / group-aware kernel family，
   也没有系统尝试 CUDA / MMA / WGMMA / warp-specialized 等实现范式切换。
   如果 upstream family 已经接近局部最优，只做局部 patch 很难带来数量级收益。
```

所以，本轮更准确的结论是：

```text
AKO 在 kernel 内部没有失败，但我们只给了它“轻量源码变体 + benchmark 验证”的条件；
在一个强 upstream kernel 上，这不足以产生显著 kernel-body 超越。

如果下一轮目标是 kernel-internal optimization，
AKO loop 必须升级成 profiler-driven、codegen-aware、family-aware 的流程。
```

对应的改进方向是：

```text
1. 每个 kernel-internal variant 必须绑定一个 profiler question；
2. 每个保留或拒绝的 variant 都记录 NCU 指标和 generated code 证据；
3. 把 debug/stability path 与 production fast path 明确分开；
4. 先做 workload bucket 归因，再决定优化 combine、mainloop、workspace 还是 launch overhead；
5. 对 small-M / group-aware 新 kernel family 单独建 campaign，而不是混在 cleanup variant 中；
6. 对 GDN 这类后续 kernel，从第一天就把 profiler、codegen dump、TRAPS.md 放进 AKO contract。
```

### 6.4 当前方法的不足

本轮轻量版 AKO 仍有不足：

```text
1. profiler 使用不够系统。
   主要依赖 benchmark surface 和代码分析，NCU 尚未进入固定 loop。

2. variant archive 还比较手工。
   目前靠 md log 和 git commit，尚未形成自动化 archive structure。

3. trap catalog 还不完整。
   已记录 correctness / fp32 partial / compile failure 等问题，
   但还没有形成独立 TRAPS.md。

4. dispatch policy 还没有正式接入生产代码。
   当前主要是实验结论，需要后续实现和更广覆盖测试。

5. workload surface 仍有限。
   目前集中在 dense contiguous KV、B=1 主线、Llama4/Qwen3.5 两类 group。
```

### 6.5 对 GDN / linear attention 的启发

后续调试 GDN 等 linear attention kernel 时，建议复用本轮方法，但做得更系统：

```text
1. 先定义 workload taxonomy；
2. 建立统一 JSONL benchmark adapter；
3. 明确 correctness reference 和 tolerance；
4. 把 dispatch policy 和 kernel-internal variant 分开记录；
5. 每个 variant 都写 hypothesis / result / decision；
6. 对 profiler 结果建立固定入口；
7. 对 dead-end 建立 TRAPS.md；
8. 周期性生成 report，而不是只保留流水账。
```

对 linear attention 尤其要注意：

```text
1. recurrence / scan / blockwise state 的 correctness 更容易出隐性错误；
2. dispatch boundary 可能比 GQA decode 更复杂；
3. kernel 内部 pipeline 和 memory layout 可能需要更强 profiler 支撑；
4. stable numeric path 与 performance path 必须分开命名和验证。
```

## 7. 建议的讨论问题

明日讨论可以围绕以下问题展开：

```text
1. 我们是否接受当前 GQA decode 的结论：
   主收益来自 dispatch policy，而非 kernel 本体全面超越 upstream？

2. Qwen3.5 group=8 split=32 policy 是否应该进入正式 dispatch？

3. WS 是否只在 Qwen3.5 S=4K split=32 启用？

4. 是否需要为 fp32 partial 保留显式 debug / stability config？

5. 如果继续做 kernel-internal AKO，是否必须把 NCU、generated CUDA/PTX/SASS、
   low-level metric 和 TRAPS.md 纳入固定闭环？

6. 后续是否投入 small-M / group-aware 新 kernel family？

7. GDN / linear attention 的 AKO harness 是否需要从一开始就加入 NCU 和 TRAPS.md？
```

## 8. 结论

本轮 AKO-style GQA decode 调试证明：

```text
1. 对复杂 kernel，优化对象不应只定义为 kernel body；
   dispatch policy 也必须是一等公民。

2. AKO-style loop 的最大价值是建立可重复、可审计、可积累的实验制度。

3. 在本 case 中，AKO-style 方法发现了常规单 kernel autotune 不容易覆盖的 policy 收益。

4. kernel 内部优化仍有价值，但在本轮轻量 AKO 条件下，
   它只产生了小幅 cleanup 收益，尚不足以超越强 upstream kernel body。

5. 若下一轮目标是 kernel-internal optimization，
   AKO loop 必须升级成 profiler-driven、codegen-aware、family-aware 的流程。

6. 这套流程值得迁移到 GDN / linear attention，但需要更系统的 profiler 和 trap archive。
```

一句话总结：

```text
这次 AKO 应用的成功点，不是“生成了一个神奇 kernel”，
而是“帮助我们把 GQA decode 的复杂优化空间拆清楚，并把真正的收益边界找出来”。
```

## 参考资料

```text
1. AKO4X GitHub:
   https://github.com/TongmingLAIC/AKO4X

2. AKO4ALL GitHub:
   https://github.com/TongmingLAIC/AKO4ALL

3. 本轮实验记录:
   gqa_decode_ako_style_tuning_plan.md
   gqa_decode_policy_modeling_plan.md
   gqa_decode_microbenchmark_report.md
   gqa_decode_internal_kernel_ako_log.md
```
