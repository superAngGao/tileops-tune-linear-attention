# Gated DeltaNet Decode Benchmark Plan

日期：2026-06-10

目标：为 TileOps Gated DeltaNet single-step decode kernel 建立 AKO-style benchmark surface，并最终得到正确且高性能的 production decode kernel。当前只关注 decode，不讨论 chunked forward。

成功标准：

```text
1. Correctness first
   single-step output 和 new_state 必须通过 reference check；
   production dtype 至少要有 bf16 correctness 结论；
   num_steps stress 不能出现 state drift 失控、NaN 或 Inf。

2. Performance second
   在正确性成立的 dtype/path 上比较 latency；
   TileOps variant 必须超过 TileOps current default；
   最终目标是接近或超过 FLA T=1 baseline。

3. Evidence complete
   不能只靠 latency 判断 variant；
   每个能编译运行的 variant 都需要 benchmark、NCU 和 correctness 证据；
   compile failure 是唯一可以跳过 NCU 的情况；
   codegen 对 candidate、surprising result、correctness failure 和关键 baseline 必须补齐。
   严格 AKO 必须串行执行：上一轮 correctness / benchmark / NCU / decision 完成后，
   才能设计下一轮 variant；一次性预写多个 variant 只能算 prefilter sweep。
```

## 1. 当前对象

TileOps decode 入口：

```text
tileops.ops.GatedDeltaNetDecodeOp
tileops/kernels/gated_deltanet_recurrence.py
```

计算形式：

```text
old_val  = S @ k
v_new    = beta * v - alpha * beta * old_val
o_inter  = alpha * (S @ q)
o_intra  = (q . k) * v_new
o        = o_inter + o_intra
S_new    = alpha * S + outer(k, v_new)

where alpha = exp(g)
```

注意：GDN decode recurrence 本身和历史 `seqlen` 无关。

```text
GQA decode:
    单步 kernel 直接读 KV cache，latency 随历史 seqlen 增长。

GDN decode:
    单步 kernel 读写 recurrent state S，state shape 是 [B, H, DK, DV]；
    单步计算图和访存量只由 B, H, DK, DV, dtype 决定；
    历史 token 数不会作为 kernel shape 进入单步 decode。

因此，本轮 performance benchmark 不设置 seqlen 维度。
如果需要测 128K，应命名为 num_steps stability stress：
    连续执行同一个 single-step recurrence 多次；
    检查 state error 是否随步数累积；
    检查 repeated-step average latency 是否稳定；
    但不能把它解释为单步 kernel 对 seqlen=128K 的支持或复杂度。
```

主要 kernel 结构：

```text
Pass 1:
    用 T.gemm 同时计算 S@k 和 S@q。

Pass 2:
    写 new_state = alpha*S + outer(k, v_new)。

关键 knob:
    k_tile in {16, 32, 64}
    num_stages in {1, 2, 3}
    threads in {128, 256}
```

现有 benchmark：

```text
benchmarks/ops/bench_gated_deltanet_recurrence.py
```

现有 correctness：

```text
tests/ops/test_gated_deltanet_recurrence.py
```

注意：现有 tests 中 fp16/bf16 decode correctness 被标记为临时 skip，原因是 TileLang 0.1.9 下低精度 decode failure 仍在隔离中。对本轮目标来说，这不是一个旁支问题，而是 Phase 0 blocker：在 bf16 correctness 没有结论前，bf16 性能结果只能作为 profiling signal，不能作为 production kernel 结论。

## 2. Benchmark 分层

建议把 decode benchmark 分成五层。这里的核心修正是：性能结论必须使用和 CI 一致的 kernel-only timing；手写 CUDA event loop 只能作为临时 smoke signal，不能用于和 FLA / CI 做 gap 结论。

```text
1. Correctness / stability
   单步 output + new_state；
   多步 num_steps stress output + state drift。

2. Compile / runtime smoke
   只回答能不能编译、能不能运行、是否明显错；
   可以用短 warmup/repeat；
   不输出 speedup / gap 结论。

3. CI-compatible kernel-only latency
   使用 benchmarks.benchmark_base.bench_kernel；
   CUPTI kernel-only timing，带 L2 flush 和 input clone pool；
   这是 TileOps default / variant / FLA T=1 的唯一性能比较口径。

4. Config sweep
   固定 workload，扫 k_tile / num_stages / threads；
   每个可运行点都用 CI-compatible kernel-only latency。

5. Profiler evidence
   每个能编译运行的 variant 都跑 NCU；
   compile failure 记录为 NCU skipped；
   用 NCU 回答 memory-bound、TC utilization、state read/write traffic、
   occupancy、register pressure、grid decomposition 等问题。
```

Benchmark contract：

```text
Primary performance API:
    benchmarks.benchmark_base.bench_kernel

Primary timing meaning:
    kernel active time, not Python closure elapsed time,
    not launch-to-launch CUDA event elapsed timeline。

Required record fields:
    timing_method
    warmup / repeat / trials
    L2 flush enabled or not
    input clone pool enabled or not
    GPU id and GPU name
    TileOps config / FLA config
    scale convention

Forbidden comparison:
    CUDA event loop result vs CI benchmark result
    CUDA event loop result vs FLA kernel-only result
```

建议执行阶段：

```text
Phase 0: correctness unblock
    先确认 fp32 path 的 single-step / num_steps stress；
    隔离 bf16/fp16 failure 是 kernel 数值问题、TileLang lowering 问题，还是 reference/tolerance 问题；
    明确 production dtype，优先 bf16。
    输出物：
        correctness matrix；
        accepted tolerance；
        debug path / production candidate path 命名；
        blocking issue list。

Phase 1: baseline + NCU
    在 fp32 debug path 和 bf16 candidate path 上测 TileOps default、FLA T=1、torch reference；
    latency 必须使用 BenchmarkBase / bench_kernel 的 kernel-only 口径；
    每个能编译运行的 baseline / variant 都采 NCU。

Phase 2: config policy
    扫 k_tile / num_stages / threads；
    只保留 correctness 通过或已解释 correctness 风险的配置。

Phase 3: kernel-internal variants
    基于上一轮 NCU/codegen/FLA optional reference 设计单个 variant；
    每个 variant 走 correctness -> compile/runtime smoke -> kernel-only benchmark -> NCU/codegen -> decision。
    compile failure 可跳过 NCU；
    correctness failure 只要 kernel 能运行，也要跑 NCU 作为诊断证据。
    不应先固定十个 variant 再统一跑完；那是 sweep，不是 AKO loop。
```

## 3. 建议 workload surface

### 3.1 主线 serving surface

decode 的并行度主要来自 `B * H`，state 大小来自 `DK * DV`。

```text
dtype:
    bf16: production candidate
    fp32: correctness / debug candidate
    fp16: 暂缓作为主结论，等 correctness 明确后再纳入

heads:
    H = 32 作为主线

batch:
    B in {1, 2, 4, 8}

dimensions:
    (DK, DV) in {
        (64, 64),
        (128, 128)
    }
```

这一组回答最核心的问题：

```text
1. 小 batch 下 kernel launch / occupancy 是否吃亏？
2. B=1/2/4/8 下是否已经接近 state bandwidth ceiling？
3. DK/DV 从 64 到 128 后，k_tile 和 threads 的最优点是否变化？
4. bf16 path 相比 fp32 debug path 的收益和误差边界如何？
```

`B in {16, 32, 64}` 暂时不作为主线，只作为后续 pressure test。原因是本轮目标更接近 decode serving 小 batch 场景；大 batch 更像吞吐压力测试，容易掩盖 B=1/2 时的 occupancy、launch、state traffic 问题。

### 3.2 非方阵 state surface

如果后续模型可能出现 `DK != DV`，建议加入：

```text
(DK, DV) in {
    (64, 128),
    (128, 64)
}

B in {1, 4, 8}
H = 32
dtype = bf16
```

这组主要看：

```text
1. Pass 1 的 S@k/S@q matvec 是否更受 DV 影响；
2. Pass 2 的 state write 是否更受 DK*DV 影响；
3. k_tile 对非方阵 state 是否需要单独 policy。
```

### 3.3 Correctness / stability surface

单步 correctness 不够，因为 decode 会把 `new_state` 带入下一 token。

建议：

```text
single-step:
    B in {1, 2}
    H in {4, 8}
    (DK, DV) in {(64, 64), (128, 128)}
    dtype in {fp32, bf16}

multi-step stability stress:
    steps in {8, 128, 1024, 8192, 32768, 131072}
    B in {1, 2}
    H in {4, 8}
    (DK, DV) = (64, 64)
    dtype in {fp32, bf16}
```

输入分布也要进入 correctness/stability contract。至少覆盖：

```text
default:
    q/k/v ~ N(0, 0.1)
    g = -rand
    beta in [0, 0.5]

slow decay:
    g 接近 0，alpha 接近 1；
    更容易暴露 state accumulation drift。

strong decay:
    g 更负，alpha 显著小于 1；
    检查 underflow / stale-state 问题。

beta edge:
    beta 接近 0；
    beta 接近 1；
    检查 v_new 和 state update 的边界行为。
```

需要同时检查：

```text
per-step output max_diff / rel_diff
per-step new_state max_diff / rel_diff
最后一轮 state drift
rolling max state drift
是否出现 NaN / Inf
```

长 num_steps stress 建议分两档执行：

```text
correctness stress:
    steps in {8, 128, 1024}
    每步和 torch reference 对齐 output + state。

stability / endurance stress:
    steps in {8192, 32768, 131072}
    不一定每步都保存 output；
    周期性采样 state norm、max_abs、NaN/Inf、与 reference 的 checkpoint diff。
```

## 4. 对照 baseline

建议保留三类 baseline：

```text
1. torch reference
   用于 correctness，不适合作为性能主 baseline。

2. FLA fused_recurrent_gated_delta_rule, T=1
   用于外部性能对照。
   nightly docker 中的 FLA Triton 实现可以作为优化方向参考，
   包括 state layout、program decomposition、mask/guard 写法、load/store pattern。
   但 FLA 不是每个 variant 的约束，也不是必须模仿的实现范式。

3. TileOps current default
   用于 AKO variant 对照。
```

比较口径必须分开：

```text
TileOps variant vs TileOps default:
    判断本地 kernel/config 是否进步。

TileOps best vs FLA:
    判断是否具备外部竞争力。
    如果 TileOps 选择与 FLA 不同的 kernel family，也应允许通过 NCU/codegen 解释其优势。

TileOps production dtype vs fp32 debug path:
    判断性能路径和稳定路径的取舍。

Allocation / state update mode:
    当前 op 返回 new_state，benchmark 会包含输出分配和 out-of-place state write。
    production serving 可能希望预分配或原地更新 state。
    如果后续实现 in-place / preallocated state path，必须单独命名和单独 benchmark。
```

## 5. 第一轮建议测例

第一轮不要铺太大，先建立 baseline 和 config surface。

```text
Correctness:
    B=1, H=4, DK=DV=64, dtype=fp32, steps=8
    B=1, H=4, DK=DV=64, dtype=bf16, steps=8
    B=2, H=8, DK=DV=128, dtype=fp32, steps=128
    B=2, H=8, DK=DV=128, dtype=bf16, steps=128

Long num_steps stress:
    B=1, H=4, DK=DV=64, dtype=bf16, steps=8192
    B=1, H=4, DK=DV=64, dtype=bf16, steps=131072

Latency baseline:
    H=32
    B in {1, 2, 4, 8}
    (DK, DV) in {(64, 64), (128, 128)}
    dtype in {fp32, bf16}
    modes:
        current out-of-place new_state path
        preallocated / in-place path, if implemented later

Config sweep:
    representative points:
        B=1, H=32, DK=DV=128, dtype=bf16
        B=2, H=32, DK=DV=128, dtype=bf16
        B=4, H=32, DK=DV=128, dtype=bf16
        B=8, H=32, DK=DV=128, dtype=bf16
    k_tile in {16, 32, 64}
    num_stages in {1, 2, 3}
    threads in {128, 256}
```

## 6. 搜索空间 / 决策空间

GDN decode 的 AKO 搜索空间需要定义，但不能只定义成 autotune knob。建议分成六层：

```text
A. Workload surface
   B, H, DK, DV, dtype, input distribution。
   注意：不包含 seqlen；128K 只属于 num_steps stability stress。

B. Config space
   k_tile in {16, 32, 64}
   num_stages in {1, 2, 3}
   threads in {128, 256}

C. Numerical path
   fp32 debug / reference-friendly path
   bf16 production candidate
   fp16 pending correctness

D. Kernel-internal variant space
   state 是否读两遍
   S@k / S@q 融合方式
   qk_dot serial loop 是否优化
   Pass 1 / Pass 2 是否重排或融合
   state update 是否 preallocated / inplace
   shared/register staging
   generated code 是否真的改善

E. Pipeline / buffering / overlap space
   single buffer / double buffer / triple buffer
   state tile prefetch 与 matvec overlap
   matvec partial reduction 与 qk_dot overlap
   v_new 生成与 state update preparation overlap
   state update store 与下一 tile prefetch overlap
   producer-consumer pipeline 的 stage boundary
   barrier / wait placement

F. Implementation / scheduling family
   当前 TileLang tensor-core path
   FP32 scalar/debug path
   small-B / state-tile family
   persistent / split-state scheduling
   WS producer-consumer family
   FLA-inspired / FLA-divergent / FLA-agnostic family
```

Pipeline / buffering / overlap 是本轮更重要的一类搜索空间。GDN decode 的核心不是简单调 `k_tile`，而是把 state tile load、S@k/S@q、qk_dot、v_new、state update、store 这些部分按依赖关系流水起来。

依赖关系：

```text
old_val = S@k:
    v_new 依赖完整 old_val。

q_state = S@q:
    o_inter 依赖完整 q_state。

qk_dot = q.k:
    o_intra 依赖 qk_dot 和 v_new。

state update:
    S_new = alpha*S + outer(k, v_new)
    每个 state tile 的 update 依赖 v_new，但不依赖 q_state。
```

这意味着：

```text
1. v_new 生成之前，state update 不能真正开始；
2. 但 state tile prefetch 可以和前一个 tile 的 matvec overlap；
3. qk_dot 可以和 state matvec / tile load 组合调度；
4. v_new 生成后，state update 可以按 tile streaming 写回；
5. state update store 可以和后续 tile prefetch / compute 形成流水。
```

因此，多重 buffer 和 overlap 的组合需要作为一等搜索方向：

```text
1. Single-buffer baseline
   当前路径的对照，最容易 debug。

2. Double-buffer state tile
   prefetch tile[t+1] while compute tile[t]。

3. Triple-buffer state tile
   load / compute / store 三段同时在不同 tile 上推进。

4. Split pass pipeline
   Pass 1 先做完整 S@k/S@q，再 streaming Pass 2；
   或者把 Pass 1 partial result 与 Pass 2 preparation 拆成更细 stage。

5. WS producer-consumer pipeline
   producer 负责 state tile load + matvec partial；
   consumer 负责 state update / store；
   需要明确 stage boundary 和 barrier placement。
```

WS / persistent / split-state 这类写法应该进入搜索空间，但它们不是第一轮普通 knob。它们属于 implementation / scheduling family，进入条件应由 NCU 和 baseline 现象触发。

可能收益：

```text
1. small-B occupancy
   B 小时 grid 并行度不足，persistent 或 split-state scheduling 可能提高 SM 利用。

2. state tile streaming
   当前 Pass 1 和 Pass 2 都读 state。
   如果能让同一个 state tile 同时服务 matvec 和 update，
   WS / persistent pipeline 可能减少重复 state traffic。

3. multi-buffer overlap
   load / compute / store 如果能在不同 state tile 上并行推进，
   可能比单纯调 k_tile 更有收益。

4. producer-consumer overlap
   producer 负责 state tile load / matvec；
   consumer 负责 state update / store。
   如果 NCU 显示 state load/store stall 明显，WS 值得作为候选。
```

主要风险：

```text
1. v_new 依赖完整 S@k，state update 又依赖 v_new；
   producer/consumer 能重叠多少不是显然的。

2. 多重 buffer 会增加 shared memory footprint 和 register pressure；
   可能降低 occupancy。

3. WS 会增加同步、register pressure 和 shared memory footprint；
   对单步 decode，overhead 可能超过收益。

4. correctness 还没解锁时，WS / overlap 会让数值路径和调试路径更复杂。

5. 如果 NCU 显示瓶颈不是 state traffic、pipeline stall 或 occupancy，
   盲目引入 WS 可能只是在增加实现复杂度。
```

进入条件：

```text
只有当 NCU 或 baseline 证明以下至少一项成立，才进入 WS / persistent family：
    small-B achieved occupancy 明显不足；
    state load/store stall 是主要瓶颈；
    state 读两遍在 DRAM/L2 traffic 中占比明显；
    load / compute / store pipeline stall 明显；
    current TileLang TC path 的 mainloop 已经不是主要问题。
```

## 7. Profiler anchors

本轮 AKO 从第一轮就把 NCU 放进固定闭环。原则上每个能编译运行的 variant 都要 NCU；下面三个只是最小必含 anchor：

```text
single-request:
    B=1, H=32, DK=DV=128, dtype=bf16

small continuous batch:
    B=2, H=32, DK=DV=128, dtype=bf16

upper mainline batch:
    B=8, H=32, DK=DV=128, dtype=bf16
```

要回答的问题：

```text
1. Pass 1 T.gemm 是否真正用到 tensor core；
2. Pass 2 state update 是否被 global memory bandwidth 限制；
3. k_tile=16/32/64 对 occupancy、shared memory、register pressure 的影响；
4. state read 两遍是否是主要瓶颈；
5. qk_dot serial loop 在 DK=128 时是否可见。
```

每个 NCU anchor 至少记录：

```text
1. kernel name / launch config；
2. achieved occupancy；
3. DRAM bytes / L2 bytes / memory throughput；
4. tensor core 或 mma 指令利用情况；
5. register count / shared memory usage；
6. top stall reasons；
7. 与该 variant hypothesis 直接相关的一两个指标。
```

## 8. AKO 输入源与 variant 证据链

这一轮应该比 GQA decode 的轻量 AKO 更完整，但证据链也要分层。所有 variant 都必须记录 hypothesis、correctness、compile/runtime smoke、CI-compatible kernel-only benchmark、NCU 和 decision。compile failure 可以记录 NCU skipped；correctness failure 只要 kernel 能运行，也要保留 NCU。

```text
1. Hypothesis
   例如：减少 state 读次数、改变 k_tile、拆分 Pass 1/Pass 2、
   避免 qk_dot serial loop、调整 shared/register staging。

2. Benchmark evidence
   single-step kernel-only latency；
   repeated-step average latency；
   TileOps default / variant 对比；
   milestone variant 再和 FLA T=1 对比。
   所有正式性能结论必须来自 BenchmarkBase / bench_kernel。
   CUDA event loop 只能记录为 smoke，不得用于 speedup/gap。

3. NCU evidence
   该 variant 想改善的指标是否真的改善。
   compile failure 可以跳过 NCU，因为没有可 profile 的 kernel；
   correctness failure 只要 kernel 能运行，也要跑 NCU，
   因为“快但错”的 profile 对定位错误路径和设计下一轮 variant 仍有价值。

4. Codegen evidence
   TileLang generated CUDA / PTX / SASS 关键片段；
   确认源码改动没有被 lowering 抹平或变差。
   对明显 early reject variant 可只记录 source diff 和失败原因。

5. Correctness evidence
   output + new_state；
   必要时 num_steps stress checkpoint。

6. Decision
   keep / reject / defer / rerun，以及原因。
```

FLA Triton reference 是可选输入源，而不是每个 variant 的必填项。variant 可以分成三类：

```text
FLA-inspired:
    借鉴 FLA 的 tiling、program mapping、numerical path 或 load/store pattern。

FLA-divergent:
    明确走不同实现，例如 TileLang fused matvec/state update、
    不同 state tiling、不同 accumulation 或 update order。

FLA-agnostic:
    完全由 NCU、TileOps codegen、state traffic 和 correctness 结果驱动。
```

FLA Triton 参考重点：

```text
1. program_id 如何映射 B/H/D tiles；
2. state read/write 是否分 tile；
3. 是否同时计算 S@k 和 S@q；
4. q.k、v_new、state update 的顺序；
5. bf16/fp32 accumulation 路径；
6. mask/guard 对非整齐 DK/DV 的处理方式；
7. 是否有可迁移到 TileLang 的 layout 或 pipeline 设计。
```

## 9. 待讨论问题

```text
1. production 主 dtype 是否先定为 bf16？
2. fp16 correctness failure 是否先作为 blocker 处理，还是暂时从 benchmark 结论中剔除？
3. H=32 是否足够代表目标模型，是否需要 H=16 或 H=64？
4. 主线 B 是否固定为 {1, 2, 4, 8}，把 B>=16 放到 pressure test？
5. 外部 baseline 是否只用 FLA T=1，还是还要找其他 decode implementation？
6. 第一轮是否先做 config sweep，再做 kernel body variant？
7. 128K num_steps stress 是作为 correctness endurance、repeated-step latency 测试，还是两者都要？
8. FLA Triton 参考应只进入设计文档，还是同步建立 source-to-source 对照笔记？
9. bf16 correctness unblock 是否作为所有 performance 结论的前置条件？
```

## 10. Iter001-010 初始发现

十轮 AKO-style 迭代已经完成，原始数据和小结见：

```text
results/iter001_010_config_correctness_v2.jsonl
notes/iter001_010_summary.md
```

本轮最重要的结论是：当前 GDN decode 的 bf16 production candidate 还没有进入“正常 config autotune”阶段。更前置的 blocker 是 `num_stages>1` 在 TileLang lowering / layout inference 阶段编译失败。

现象：

```text
bf16 + num_stages=2/3:
    compile fail
    InputShape() = [num_stages, 16, k_tile]
    shape        = [16, k_tile]

bf16 + num_stages=1:
    k_tile=32, threads=128 可以编译并通过 single-step correctness。
```

因此，下一轮 AKO 的 priority 应调整为：

```text
1. 先围绕 num_stages=1 建立可编译、正确的 bf16 baseline surface；
2. 对 num_stages=1 candidate 做 B sweep、DK/DV sweep、num_steps stress；
3. 对 candidate 采 NCU anchor，确认真实瓶颈；
4. 并行最小化复现 num_stages>1 compile failure；
5. 在 bf16 baseline 和 NCU 证据成立前，不急着进入 WS / persistent / split-state family。
```

当前候选点：

```text
B=1, H=32, DK=DV=128, dtype=bf16
k_tile=32, num_stages=1, threads=128
historical CUDA-event smoke latency ~= 0.02048 ms
o_max_abs ~= 9.68e-04
state_max_abs ~= 9.76e-04
```

补充 quick FLA gap anchor：

```text
B=1, H=32, DK=DV=128, dtype=bf16
TileOps candidate: k_tile=32, num_stages=1, threads=128
FLA: fused_recurrent_gated_delta_rule, T=1, scale=1.0

BenchmarkBase / bench_kernel, CUPTI kernel-only:
    TileOps candidate = 0.01046 ms
    FLA T=1           = 0.00461 ms
    TileOps latency   = 2.27x FLA
```

该结果只代表单点 quick benchmark。由于 FLA 默认 scale 是 `1/sqrt(K)`，而 TileOps 当前公式没有 scale，FLA 对照必须显式设置 `scale=1.0` 才能比较 output。

注意：不要用手写 CUDA event loop 包住 Python closure 来和 CI 结果直接比较。该口径会把 kernel launch 之间的 GPU idle gap 计入 elapsed time；CI benchmark 使用 CUPTI kernel-only timing，比较的是 kernel active time。

## 11. Restart001-010 正式 AKO 结果

benchmark contract 修正后，已经重新从头跑了十轮 AKO。原始结果和小结见：

```text
results/restart001_010_ci_kernel.jsonl
notes/restart001_010_ci_summary.md
```

关键结果：

```text
B=1,H=32,DK=DV=128,bf16:
    FLA T=1                 0.00463 ms
    TileOps k32,s1,t128      0.01049 ms
    TileOps latency_vs_fla   2.27x slower

B=8,H=32,DK=DV=128,bf16:
    FLA T=1                 0.01433 ms
    TileOps k32,s1,t128      0.01298 ms
    TileOps latency_vs_fla   0.906x

B=1,H=32,DK=DV=64,bf16:
    FLA T=1                 0.00314 ms
    TileOps k16,s1,t128      0.00768 ms
    TileOps latency_vs_fla   2.45x slower
```

新的 AKO 决策：

```text
1. B=1 是主要性能 gap，不能继续只靠普通 config sweep。
2. B=8 已经 competitive，说明当前 TileOps kernel 不是全局低效。
3. 下一步必须做 NCU/codegen 对照，解释 B=1 gap 与 B=8 追平的差异。
4. k_tile=64,num_stages=1 是 correctness failure，state 对但 output 错，需要单独隔离。
5. num_stages>1 compile failure 仍是 pipeline / multi-buffer 方向的 blocker。
```
