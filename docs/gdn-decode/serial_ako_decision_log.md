# GDN Decode Serial AKO Decision Log

日期：2026-06-10

## serial001 decision

```text
hypothesis:
    restart013 的 NCU 显示 v-split 仍是 block=256、grid=128；
    FLA Triton T=1 使用 BK=128, BV=8, num_warps=1, grid=(16, B*H)。

implementation:
    新增 tileops_flastyle_kernel。
    每个 CTA 处理一个 (B,H,Vtile)，v_tile=8, threads=32。
    使用 scalar reductions，不走 T.gemm。

correctness:
    pass
    o_max_abs ~= 8.5e-4
    state_max_abs ~= 9.8e-4

latency:
    0.006636 ms
    FLA restart011 ~= 0.004612 ms
    gap ~= 1.44x FLA

NCU:
    grid=512
    block=32
    duration=7.65 us
    waves/SM=0.48
    achieved occupancy=5.88%
    registers/thread=255

FLA NCU reference:
    grid=512
    block=32
    duration=5.86 us
    waves/SM=0.14
    achieved occupancy=5.78%
    registers/thread=72

decision:
    serial001 成功复现了 FLA 的 grid/block 形态；
    剩余 gap 的第一嫌疑不是 grid，而是 TileLang fragment 造成的 register pressure。

next:
    serial002 把 [DK,Vtile] state tile 从 fragment/register 改到 shared memory。
    目标是降低 regs/thread，观察 shared memory traffic 是否比 register pressure 更划算。
```

## serial002 decision

```text
hypothesis:
    serial001 的主要问题是 regs/thread=255；
    将 [DK,Vtile] state tile 放到 shared memory，可能降低 register pressure。

implementation:
    新增 tileops_flastyle_shared_kernel。
    保持 v_tile=8, threads=32, grid=512。

correctness:
    pass

latency:
    0.007633 ms
    slower than serial001 0.006636 ms

NCU:
    grid=512
    block=32
    duration=9.38 us
    registers/thread=163
    dynamic shared/block=4.10 KB
    waves/SM=0.32
    achieved occupancy=5.98%
    L1/TEX throughput=42.40%

compare with serial001:
    regs/thread: 255 -> 163 improved
    duration: 7.65 us -> 9.38 us regressed
    L1/TEX: 24.52% -> 42.40% regressed
    waves/SM: 0.48 -> 0.32 regressed

decision:
    shared-memory staging lowers register count but introduces too much shared/L1 traffic
    and does not improve actual occupancy enough.
    reject serial002 as performance path.

next:
    serial003 returns to register/fragment storage but reduces v_tile from 8 to 4.
    This directly halves the [DK,Vtile] fragment footprint and increases grid to 1024.
    The cost is extra q/k reload and more CTAs; NCU will tell whether lower regs beats extra overhead.
```

## serial003 decision

```text
hypothesis:
    v_tile=4 should reduce [DK,Vtile] fragment footprint versus serial001 v_tile=8.

implementation:
    tileops_flastyle_kernel, v_tile=4, threads=32。

correctness:
    pass

latency:
    0.008003 ms
    slower than serial001 0.006636 ms

NCU:
    grid=1024
    block=32
    duration=9.15 us
    regs/thread=255
    waves/SM=0.97
    achieved occupancy=10.92%
    L1/TEX=39.10%
    L2=32.03%

decision:
    v_tile=4 增加了 grid 和 achieved occupancy，
    但 TileLang lowering 没有降低 regs/thread，仍然是 255。
    额外 CTA 和 q/k/state 重读成本超过 occupancy 收益。
    reject serial003.

next:
    serial004 不再保存 [DK,Vtile] state tile。
    使用 two-pass global-read:
        pass 1: 读 global state 计算 old_val；
        pass 2: 再读 global state，计算 new_state 和 output。
    这样用一次额外 state read 换掉巨大 fragment/register live range。
    当前 DRAM throughput 只有约 3%，有空间用带宽换寄存器。
```

## serial004 decision

```text
hypothesis:
    two-pass global-read 可以去掉 [DK,Vtile] fragment，
    用额外 state read 换低 register pressure。

implementation:
    tileops_flastyle_twopass_kernel, v_tile=8, threads=32。

correctness:
    pass

latency:
    0.015838 ms
    much slower than serial001 0.006636 ms

NCU:
    grid=512
    block=32
    duration=16.74 us
    regs/thread=38
    waves/SM=0.12
    achieved occupancy=5.94%
    L1/TEX=14.03%
    L2=8.94%
    SM active cycles=21411.80

decision:
    register pressure was reduced successfully,
    but the second global pass and longer scalar loop destroy latency.
    This proves serial001's state reuse is important.
    reject serial004.

next:
    serial005 keeps serial001's one-CTA state reuse,
    but stores h_frag in native dtype instead of fp32.
    This tries to reduce register footprint without moving the tile to shared memory
    or rereading global state.
```

## serial005 decision

```text
hypothesis:
    native dtype h_frag may reduce register footprint while preserving serial001's state reuse.

implementation:
    tileops_flastyle_nativefrag_kernel, v_tile=8, threads=32。

correctness:
    pass by bf16 absolute tolerance,
    but relative error is noisy near zero.

latency:
    0.007810 ms
    slower than serial001 0.006636 ms

NCU:
    grid=512
    block=32
    duration=8.93 us
    regs/thread=255
    waves/SM=0.48
    achieved occupancy=5.93%

codegen:
    generated CUDA still has one h_frag[128] per thread.
    native dtype did not lower NCU register count.

decision:
    reject serial005.

new codegen finding:
    serial001 generated CUDA uses threadIdx.x & 7 for v lane selection.
    With threads=32 and v_tile=8, four different threads compute the same v lane.
    output store is guarded to the first 8 threads, but new_state stores are not guarded.
    This means serial001 has duplicated work and duplicate writes.

next:
    serial006 uses the same flastyle register kernel with threads=8, v_tile=8.
    Goal: remove four-way duplicate work in TileLang lowering.
```

## serial006 decision

```text
hypothesis:
    serial001 had four-way duplicate work because threads=32 and v_tile=8.
    Using threads=8 should map one thread to one value lane.

implementation:
    tileops_flastyle_kernel, v_tile=8, threads=8。

correctness:
    pass

latency:
    0.006073 ms
    faster than serial001 0.006636 ms
    still slower than FLA restart011 0.004612 ms

NCU:
    grid=512
    block=8
    duration=7.30 us
    regs/thread=255
    waves/SM=0.48
    achieved occupancy=5.98%

decision:
    Removing duplicate work helps, but block=8 wastes warp lanes.
    serial006 is current best TileOps candidate.

next:
    serial007 uses v_tile=32, threads=32.
    This maps one full warp to 32 value lanes with no duplicate lane work.
    It trades grid size 512 -> 128 for full warp utilization.
```

## serial007 decision

```text
hypothesis:
    serial006 used only 8 lanes per warp.
    v_tile=32, threads=32 should use the full warp without duplicate value lanes.

implementation:
    tileops_flastyle_kernel, v_tile=32, threads=32。

correctness:
    pass

latency:
    0.005938 ms
    current best TileOps point
    still slower than FLA restart011 0.004612 ms

NCU:
    grid=128
    block=32
    duration=7.46 us
    regs/thread=255
    waves/SM=0.12
    achieved occupancy=1.56%

decision:
    full-warp value tile helps benchmark latency,
    but grid=128 underfills H200 and NCU occupancy collapses.
    serial007 is current best but not obviously the final shape.

next:
    serial008 uses v_tile=16, threads=16.
    It is the midpoint between serial006 and serial007:
        serial006: grid=512, block=8
        serial007: grid=128, block=32
        serial008: grid=256, block=16
```

## serial008 decision

```text
latency:
    0.005940 ms, tied with serial007.

NCU:
    grid=256
    block=16
    duration=7.10 us
    regs/thread=255
    waves/SM=0.24
    achieved occupancy=3.02%

decision:
    v_tile 16/32 are both viable, with serial007 slightly simpler because it uses a full warp.
    register pressure remains unchanged.
```

## serial009 decision

```text
hypothesis:
    Use explicit tx guard to avoid serial001 duplicate work while keeping block=32/grid=512.

implementation:
    tileops_flastyle_guarded_kernel, v_tile=8, threads=32。

correctness:
    pass

latency:
    0.006081 ms, essentially same as serial006.

NCU:
    grid=512
    block=32
    duration=7.49 us
    regs/thread=255
    waves/SM=0.48
    achieved occupancy=5.89%

decision:
    Explicit guard removes duplicate work but does not beat serial006/007.
    The main remaining issue is still h_frag register pressure.

next:
    serial010 keeps single-pass state reuse but removes T.Parallel over dim_k
    in h_frag load/update, avoiding generated #pragma unroll.
    Goal: reduce regs/thread without rereading state or moving h_frag to shared memory.
```

## serial010 decision

```text
hypothesis:
    Keep single-pass state reuse but avoid generated unroll in h_frag load/update.

implementation:
    tileops_flastyle_nounroll_kernel, v_tile=32, threads=32.

correctness:
    pass

latency:
    0.005976 ms, not better than serial007/008.

NCU:
    grid=128
    block=32
    duration=7.30 us
    regs/thread=255
    waves/SM=0.12
    achieved occupancy=1.56%

decision:
    Removing unroll does not reduce register pressure; ptxas still allocates 255 regs/thread.
    The live [DK,Vtile] h_frag tile is the real pressure source.

next:
    serial011 uses the closed-form output equation to avoid h_frag entirely:
    pass 1 computes S@k, S@q, q.k and output; pass 2 rereads state only for update.
    NCU will decide whether lower registers are worth the extra state read.
```

## serial011 decision

```text
hypothesis:
    Avoid h_frag entirely by using the closed-form output expression:
    pass 1 computes S@k, S@q, q.k and output; pass 2 rereads state only for update.

implementation:
    tileops_flastyle_formula_twopass_kernel, v_tile=32, threads=32.

correctness:
    pass

latency:
    0.013101 ms, much slower than serial007/008 (~0.00594 ms) and FLA restart011 (0.004612 ms).

NCU:
    grid=128
    block=32
    duration=14.18-14.37 us
    regs/thread=48
    waves/SM=0.03
    achieved occupancy=1.56%
    memory throughput ~=3.5%
    compute throughput ~=3.5%

decision:
    The register hypothesis is confirmed: removing h_frag drops regs from 255 to 48.
    The performance hypothesis fails: the extra state read and scalar two-pass work dominate.
    This direction is useful diagnostically but not a winner in v_tile=32 form.

next:
    serial012 keeps the low-register formula two-pass structure but increases v_tile to 64.
    Goal: reduce CTA overhead and q/k reload count while checking whether regs remain below the 255-reg single-pass path.
```

## serial012 decision

```text
hypothesis:
    Increase formula two-pass value tile to 64 to reduce CTA overhead and q/k reloads while keeping low register pressure.

implementation:
    tileops_flastyle_formula_twopass_kernel, v_tile=64, threads=64.

correctness:
    pass

latency:
    0.013178 ms, no improvement over serial011.

NCU:
    grid=64
    block=64
    duration=14.30-14.53 us
    regs/thread=48
    waves/SM=0.02
    achieved occupancy=3.12%
    memory throughput ~=3.5%
    compute throughput ~=3.5%

decision:
    Reducing CTA count and q/k reload count does not improve latency.
    Formula two-pass is not primarily CTA-overhead or q/k-reload bound at v_tile=32/64.

next:
    serial013 tests the opposite direction: v_tile=16, threads=16.
    If more CTA-level parallelism also fails, reject the formula two-pass family for this shape.
```

## serial013 decision

```text
hypothesis:
    Increase formula two-pass CTA count with v_tile=16, threads=16 to test whether the family is mainly underfilled.

implementation:
    tileops_flastyle_formula_twopass_kernel, v_tile=16, threads=16.

correctness:
    pass

latency:
    0.012902 ms, only slightly faster than serial011/012 and still far behind serial007/008.

NCU:
    grid=256
    block=16
    duration=13.92-14.05 us
    regs/thread=48
    waves/SM=0.06
    achieved occupancy=3.00%
    memory throughput ~=7.2%
    compute throughput ~=7.2%

decision:
    More CTA-level parallelism improves utilization counters but does not materially reduce duration.
    The low-register formula two-pass family is rejected for this shape: the extra state pass and scalar structure dominate.

next:
    serial014 returns to the best single-pass FLA-style structure and tries ptxas register capping.
    Goal: keep state reuse while testing whether controlled spilling can beat the 255-reg allocation.
```

## serial014 decision

```text
hypothesis:
    Return to the best single-pass FLA-style shape and cap ptxas registers at 128 using -Xptxas -maxrregcount=128.

implementation:
    tileops_flastyle_regcap_kernel, v_tile=32, threads=32, max_regs=128, regcap_mode=0.

correctness:
    pass

latency:
    0.005943 ms, essentially tied with serial007.

NCU:
    grid=128
    block=32
    duration=7.10-7.46 us
    regs/thread=255
    waves/SM=0.12
    achieved occupancy=1.56%

decision:
    The register cap did not take effect; NCU still reports 255 regs/thread.
    This reproduces serial007 rather than testing a real spill/occupancy tradeoff.

next:
    serial015 keeps the same kernel but passes --maxrregcount=128 directly.
    This is a compiler-flag plumbing control before abandoning register cap via TileLang compile_flags.
```

## serial015 decision

```text
hypothesis:
    Use direct --maxrregcount=128 on the same single-pass FLA-style kernel to test whether serial014 only used the wrong flag form.

implementation:
    tileops_flastyle_regcap_kernel, v_tile=32, threads=32, max_regs=128, regcap_mode=1.

correctness:
    pass

latency:
    0.005967 ms, essentially tied with serial007/014.

NCU:
    grid=128
    block=32
    duration=7.20-7.52 us
    regs/thread=255
    waves/SM=0.12
    achieved occupancy=1.56%

decision:
    Direct --maxrregcount also does not change NCU regs/thread.
    Register capping through current TileLang compile_flags is not an effective optimization lever here.

next:
    Return to the FLA Triton implementation and look for a structural reason it keeps regs/thread near 72.
    The next variant should change live state-tile structure rather than compiler flags.
```

## serial016 decision

```text
hypothesis:
    Move the live state tile from registers to shared memory at v_tile=32/threads=32, avoiding serial002's v8 lane-duplication shape.

implementation:
    tileops_flastyle_shared_kernel, v_tile=32, threads=32.

correctness:
    pass

latency:
    0.007818 ms, faster than formula two-pass but slower than serial007/008.

NCU:
    grid=128
    block=32
    duration=9.02-9.47 us
    regs/thread=156
    dynamic shared memory/block=16.38 KB
    waves/SM=0.08
    achieved occupancy=1.56%
    L1/TEX throughput ~=11.7-12.0%

decision:
    Shared state lowers register pressure but adds too much shared/L1 traffic.
    It is not competitive in fp32-shared form.

next:
    serial017 stores the shared state tile in native bf16 dtype.
    Goal: halve shared footprint/traffic and see whether shared-state reuse can become viable.
```

## serial017 decision

```text
hypothesis:
    Store the shared state tile in native bf16 to reduce serial016 shared-memory footprint and traffic.

implementation:
    tileops_flastyle_shared_native_kernel, v_tile=32, threads=32.

correctness:
    pass by bf16 absolute tolerance, but relative errors are much worse than previous variants.

latency:
    0.011105 ms, slower than serial016.

NCU:
    grid=128
    block=32
    duration=13.18-13.50 us
    regs/thread=104
    dynamic shared memory/block=8.19 KB
    waves/SM=0.06
    achieved occupancy=1.56%

decision:
    Shared footprint is halved, but added bf16 conversion/rounding makes the kernel slower and numerically worse.
    Reject shared-native for this shape.

next:
    serial018 revisits the low-register formula two-pass path but pipelines the second-pass state update with T.copy.
    Goal: distinguish formula-path algorithmic cost from a poorly scheduled raw update pass.
```

## serial018 decision

```text
hypothesis:
    Keep formula two-pass low-reg output path, but pipeline the second-pass state update with T.copy.

implementation:
    tileops_flastyle_formula_twopass_pipelined_kernel, k_tile=32, v_tile=32, num_stages=1, threads=32.

correctness:
    pass

latency:
    0.012865 ms, only marginally better than serial011 and still far behind serial007/008.

NCU:
    grid=128
    block=160
    duration=14.50-14.69 us
    regs/thread=240
    dynamic shared memory/block=2.05 KB
    waves/SM=0.97
    achieved occupancy ~=7.5%

decision:
    T.Pipelined + T.copy does not preserve the low-register formula shape here.
    It creates a heavier block and nearly returns to high register pressure.
    Reject the pipelined formula two-pass branch.

next:
    serial019 returns to the best single-pass FLA-style family and tests v_tile=64/threads=64.
    Goal: map whether q/k reload and CTA overhead matter more than the reduced grid size.
```

## serial019 decision

```text
hypothesis:
    Increase single-pass value tile to 64 to reduce CTA overhead and q/k reloads.

implementation:
    tileops_flastyle_kernel, v_tile=64, threads=64.

correctness:
    pass

latency:
    0.006151 ms, slower than serial007/008.

NCU:
    grid=64
    block=64
    duration=7.46-7.87 us
    regs/thread=255
    waves/SM=0.12
    achieved occupancy=3.12%

decision:
    Larger value tiles do not help the single-pass path.
    Reducing q/k reloads and CTA overhead cannot compensate for lower grid parallelism and persistent 255-reg pressure.

next:
    serial020 closes the tile-scaling boundary with v_tile=128/threads=128.
    If it loses, keep the single-pass search centered on v_tile=16/32.
```

## serial020 decision

```text
hypothesis:
    Test the extreme single-pass q/k-reuse point with v_tile=128, threads=128.

implementation:
    tileops_flastyle_kernel, v_tile=128, threads=128.

correctness:
    pass

latency:
    0.006506 ms, slower than serial007/008.

NCU:
    grid=32
    block=128
    duration=8.13-8.48 us
    regs/thread=255
    waves/SM=0.12
    achieved occupancy=6.24%
    L1/TEX throughput ~=24%

decision:
    Extreme q/k reuse loses. The grid is too small and the live h_frag pressure remains 255 regs/thread.
    Single-pass tile scaling is closed for now: v_tile=16/32 is the useful region.

rounds 011-020 summary:
    formula two-pass: correct but 12.9-13.2 ms benchmark / ~14 us NCU; reject.
    register cap: no effect on NCU regs/thread; reject as current TileLang compile-flag lever.
    shared-state: lowers regs but too much shared/L1/conversion cost; reject.
    single-pass larger tiles: v64/v128 slower; keep v16/v32 best.

next:
    serial021 should test whether the remaining gap is TileLang lowering rather than algorithm.
    Build a minimal FLA-style raw CUDA reference in the experiment harness, using one thread/lane per V element and explicit scalar loops.
```

## serial021 decision

```text
hypothesis:
    Add a raw CUDA FLA-style diagnostic kernel to separate TileLang lowering issues from algorithmic structure.

implementation:
    tileops_raw_cuda_flastyle_kernel, v_tile=8, threads=32.

result:
    compile failed before correctness.

error:
    TVM InternalError: GlobalVar collision for gated_deltanet_decode_raw_cuda_flastyle.

decision:
    This is a plumbing failure, not an algorithm result.

next:
    serial022 renames the CUDA source entry to avoid colliding with the TileLang prim_func GlobalVar and reruns the same diagnostic.
```

## serial022 decision

```text
hypothesis:
    Fix serial021 raw CUDA entry-name collision and run a FLA-style raw CUDA diagnostic kernel.

implementation:
    tileops_raw_cuda_flastyle_kernel, v_tile=8, threads=32, unrolled h[128] loops.

correctness:
    pass

latency:
    0.006029 ms, slightly slower than TileLang serial007/008 and still slower than FLA.

NCU:
    grid=512
    block=32
    duration mostly 7.04-7.30 us, one profiled repeat at 14.59 us
    regs/thread=255
    waves/SM=0.48
    achieved occupancy ~=5.9%

decision:
    Raw CUDA with one thread owning h[128] also hits 255 regs/thread.
    The gap to FLA is not just TileLang syntax; the naive CUDA per-lane array lowering is still worse than Triton lowering.

next:
    serial023 disables loop unrolling in the raw CUDA kernel.
    Goal: see whether ptxas can lower registers by spilling/localizing h[128], and whether that tradeoff is useful.
```

## deepwiki-consult-001

```text
purpose:
    Verify whether AKO can consult TileLang DeepWiki programmatically and use the result in next-round design.

deepwiki endpoint:
    https://mcp.deepwiki.com/mcp

handshake:
    success
    server: DeepWiki 2.14.3
    tools observed: read_wiki_structure, read_wiki_contents, ask_question

question:
    In TileLang, how does T.alloc_fragment map to registers/local memory for a live tile such as shape [128, 8] float32?
    Are there layout annotations or pass configs to reduce per-thread register pressure when NCU reports 255 registers/thread?

answer summary:
    T.alloc_fragment allocates in local.fragment scope, normally register-level thread-private storage.
    Fragment layout controls ownership of logical elements across threads/register locations.
    LayoutInference estimates register requirements for Fragment layouts.
    DeepWiki suggests T.annotate_min_blocks_per_sm(n) as the direct TileLang mechanism that affects generated __launch_bounds__(maxThreadsPerBlock, minBlocksPerMultiprocessor).
    Higher n can encourage lower register usage / higher occupancy, but may introduce spilling.

decision:
    DeepWiki MCP is usable as an AKO Consult step.
    It should generate testable hypotheses only; NCU remains the decision source.

next candidate hypothesis:
    Add T.annotate_min_blocks_per_sm(n) to the current best single-pass FLA-style TileLang variant.
    Verify generated CUDA launch bounds, correctness, latency, and NCU regs/local-memory behavior.
```

deepwiki-consult-timeout-policy:
    DeepWiki MCP queries must use connect timeout 5s, total timeout 30s, max attempts 2.
    If unavailable, mark Consult unavailable and continue AKO from local docs/source/NCU evidence.
    DeepWiki timeout is not a blocker and must not pause the serial AKO loop.

## serial023 decision

```text
hypothesis:
    Disable loop unrolling in raw CUDA h[128] implementation to see whether ptxas can reduce registers by spilling/local memory.

implementation:
    tileops_raw_cuda_flastyle_kernel, v_tile=8, threads=32, unroll_mode=0.

correctness:
    pass

latency:
    0.111651 ms, catastrophically slower than serial022 and FLA.

NCU:
    grid=512
    block=32
    duration=78.21-79.58 us
    regs/thread=25
    waves/SM=0.12
    achieved occupancy=5.92%

decision:
    no-unroll does reduce registers, but only by creating an unusably slow local/spill-style implementation.
    Reject raw CUDA no-unroll.

next:
    serial024 uses raw CUDA formula two-pass to avoid h[128] entirely.
    This tests whether two-pass slowness was TileLang lowering or algorithmic cost.
```

## serial024 decision

```text
hypothesis:
    Use raw CUDA formula two-pass to avoid h[128] entirely and compare against TileLang formula two-pass.

implementation:
    tileops_raw_cuda_flastyle_kernel, v_tile=8, threads=32, raw_algo=1.

correctness:
    pass

latency:
    0.007536 ms, much faster than TileLang formula two-pass but slower than best single-pass and FLA.

NCU:
    grid=512
    block=32
    duration=8.54-8.93 us
    regs/thread=255
    waves/SM=0.48
    achieved occupancy ~=6.0%

decision:
    Raw CUDA formula two-pass avoids the TileLang formula branch's 13us latency, so TileLang lowering was part of that branch's cost.
    However, fully unrolled raw formula still reaches 255 regs/thread and remains slower than the best single-pass path.
    Two-pass is not the next winning direction.

next:
    serial025 tests DeepWiki's concrete TileLang suggestion: T.annotate_min_blocks_per_sm(2) on best single-pass v_tile=32.
```

deepwiki-consult-deep-research-check:
    Official DeepWiki MCP tools/list was checked on 2026-06-11.
    Exposed tools are read_wiki_structure(repoName), read_wiki_contents(repoName), ask_question(repoName, question).
    ask_question has no deep_research/mode/research parameter in the official MCP schema.
    AKO will not rely on a Deep Research mode through official DeepWiki MCP.
    For deeper consult, AKO can compose read_wiki_structure + read_wiki_contents + ask_question + local source grep under the same timeout policy.

## serial025 decision

```text
hypothesis:
    Apply T.annotate_min_blocks_per_sm(2) to the best single-pass v_tile=32 TileLang variant.

implementation:
    tileops_flastyle_minblocks_kernel, v_tile=32, threads=32, min_blocks_per_sm=2.

correctness:
    pass

latency:
    0.005954 ms, tied with serial007/008.

codegen:
    generated CUDA contains __launch_bounds__(32, 2).

NCU:
    grid=128
    block=32
    duration=7.10-7.39 us
    regs/thread=255
    waves/SM=0.12
    achieved occupancy=1.56%

decision:
    DeepWiki suggestion is wired correctly at codegen level, but n=2 does not change register allocation.
    Not a performance improvement.

next:
    serial026 increases min_blocks_per_sm to 4 on the same single-pass variant.
    Goal: test whether a stronger launch-bound constraint forces lower regs or only preserves 255 regs.
```

## serial026 decision

```text
hypothesis:
    Increase T.annotate_min_blocks_per_sm from 2 to 4 on the best single-pass v_tile=32 variant.

implementation:
    tileops_flastyle_minblocks_kernel, v_tile=32, threads=32, min_blocks_per_sm=4.

correctness:
    pass

latency:
    0.005942 ms, tied with best TileLang single-pass.

codegen:
    generated CUDA contains __launch_bounds__(32, 4).

NCU:
    grid=128
    block=32
    duration=7.33-7.42 us
    regs/thread=255
    waves/SM=0.12
    achieved occupancy=1.56%

decision:
    Stronger launch bounds still do not affect ptxas register allocation for this live fragment.
    Stop min_blocks_per_sm branch for now.

consult:
    DeepWiki suggested T.annotate_layout + custom Fragment for h_frag.

next:
    serial027 tests an explicit current-layout Fragment annotation without changing algorithm semantics.
```

## serial027 decision

date:
    2026-06-11

hypothesis:
    DeepWiki suggested T.annotate_layout + custom Fragment. The first controlled test
    applies an explicit current-layout annotation to h_frag: thread=j owns
    h_frag[:, j], local index=kk. This checks whether explicit layout metadata changes
    TileLang codegen/register allocation without changing algorithm semantics.

variant:
    tileops_flastyle_layout_kernel, v_tile=32, threads=32, layout_mode=1.

correctness:
    pass.

benchmark:
    latency_ms=0.0059405.

ncu:
    grid=128
    block=32
    duration=7.10-7.42 us
    regs/thread=255
    achieved occupancy=1.56%
    DRAM throughput=3.03-3.16%

decision:
    The explicit current layout is equivalent to the inferred layout for this kernel.
    Codegen still materializes the 128-element live h fragment, so the register bottleneck
    remains unchanged. A useful layout change would need a real algorithmic redistribution
    across K and therefore cross-thread reductions; it is not a drop-in annotation tweak.

next:
    serial028 tests whether raw formula two-pass is paying meaningful redundant q.k work
    by computing q.k once in lane0 and broadcasting it through a shared scalar.
```

## serial028 decision

date:
    2026-06-11

hypothesis:
    serial024 raw formula computes q.k redundantly once per active V lane. Compute q.k
    only in lane0 and broadcast it through one shared scalar to test whether duplicated
    q.k work is a meaningful part of the formula two-pass cost.

variant:
    tileops_raw_cuda_flastyle_kernel, v_tile=8, threads=32, raw_algo=2.

correctness:
    pass.

benchmark:
    latency_ms=0.01276484.

ncu:
    grid=512
    block=32
    duration=12.29-12.77 us
    regs/thread=255
    waves/SM=0.48
    achieved occupancy=5.94-5.97%
    DRAM throughput=2.67-2.92%
    compute throughput=25.80-26.98%

comparison:
    serial024 raw formula v_tile=8 without q.k broadcast:
        latency_ms=0.00753598
        duration=8.54-8.93 us
        regs/thread=255
        compute throughput=17.00-17.77%

decision:
    Reject for v_tile=8. Reducing redundant q.k arithmetic does not help because the
    shared scalar path introduces a CTA-wide synchronization while only 8 of 32 lanes
    produce output. The kernel becomes longer despite doing less duplicated arithmetic.

next:
    serial029 keeps the q.k broadcast idea but increases v_tile to 32 so every lane
    produces an output element and one q.k computation serves a full warp of outputs.
```

## serial029 decision

date:
    2026-06-11

hypothesis:
    serial028 showed q.k broadcast with v_tile=8 is dominated by synchronization while
    only 8 lanes produce output. Increase v_tile to 32 so all lanes are active and one
    broadcasted q.k serves 32 output elements.

variant:
    tileops_raw_cuda_flastyle_kernel, v_tile=32, threads=32, raw_algo=2.

correctness:
    pass.

benchmark:
    latency_ms=0.01015284.

ncu:
    grid=128
    block=32
    duration=11.42-11.55 us
    regs/thread=255
    waves/SM=0.12
    achieved occupancy=1.56%
    DRAM throughput=1.98-2.00%
    compute throughput=7.11-7.19%

decision:
    Reject. Increasing v_tile reduces CTA count from 512 to 128, but the resulting
    wave count is too small and the shared broadcast path still costs more than the
    redundant parallel q.k arithmetic it removes. This confirms q.k duplication is not
    the dominant bottleneck for the current formula branch.

next:
    serial030 removes q.k broadcast while keeping v_tile=32 to isolate low grid/occupancy
    from synchronization overhead.
```

## serial030 decision

date:
    2026-06-11

hypothesis:
    serial029 combined v_tile=32 with q.k broadcast and was slow. Remove the broadcast
    while keeping v_tile=32 to isolate whether the regression came from low grid/occupancy
    or from synchronization.

variant:
    tileops_raw_cuda_flastyle_kernel, v_tile=32, threads=32, raw_algo=1.

correctness:
    pass.

benchmark:
    latency_ms=0.00662768.

ncu:
    grid=128
    block=32
    duration=8.03-8.38 us
    regs/thread=255
    waves/SM=0.12
    achieved occupancy=1.56%
    DRAM throughput=2.69-2.81%
    compute throughput=4.55-4.73%

comparison:
    serial029 v_tile=32 with q.k broadcast:
        latency_ms=0.01015284
        duration=11.42-11.55 us
    serial024 v_tile=8 no broadcast:
        latency_ms=0.00753598
        duration=8.54-8.93 us

decision:
    The q.k broadcast/synchronization path is the main cause of serial029's slowdown.
    Plain v_tile=32 formula is better than v_tile=8 formula in benchmark latency, but
    it remains slower than the best single-pass TileLang/FLA-style path. The formula
    branch is useful diagnostically, not yet the winner.

next:
    serial031 tests v_tile=16 as the midpoint between v_tile=8's CTA parallelism and
    v_tile=32's lower q.k/state overhead.
```

## serial031 decision

date:
    2026-06-11

hypothesis:
    serial024 v_tile=8 has more CTAs and more q.k duplication; serial030 v_tile=32 has
    fewer CTAs but low waves/SM. Test v_tile=16 as the midpoint.

variant:
    tileops_raw_cuda_flastyle_kernel, v_tile=16, threads=32, raw_algo=1.

correctness:
    pass.

benchmark:
    latency_ms=0.00668542.

ncu:
    grid=256
    block=32
    duration=7.81-7.94 us
    regs/thread=255
    waves/SM=0.24
    achieved occupancy=3.01-3.02%
    DRAM throughput=2.84-2.89%
    compute throughput=9.57-9.75%

comparison:
    serial024 formula v_tile=8:
        latency_ms=0.00753598
        duration=8.54-8.93 us
    serial030 formula v_tile=32:
        latency_ms=0.00662768
        duration=8.03-8.38 us
    serial027 best TileLang single-pass:
        latency_ms=0.00594050
        duration=7.10-7.42 us

decision:
    v_tile=16 is a valid midpoint but not a winner. Formula two-pass no longer looks
    like the path to beat FLA or the current TileLang single-pass kernel: even with
    better v_tile choices it pays extra state traffic and does not eliminate the 255
    regs/thread cap.

next:
    serial032 returns to the raw CUDA single-pass h[128] family and tests v_tile=32,
    so every warp lane owns an output element.
```

## serial032 decision

date:
    2026-06-11

hypothesis:
    The formula branch did not beat the best single-pass path. Return to the raw CUDA
    single-pass h[128] implementation and test v_tile=32 so every warp lane produces
    one output element.

variant:
    tileops_raw_cuda_flastyle_kernel, v_tile=32, threads=32, raw_algo=0.

correctness:
    pass.

benchmark:
    latency_ms=0.00592958.

ncu:
    grid=128
    block=32
    duration=7.14, 16.13, 7.49 us
    regs/thread=255
    waves/SM=0.12
    achieved occupancy=1.56%
    DRAM throughput=1.39-3.15%
    compute throughput=2.17-4.91%

comparison:
    serial027 TileLang single-pass v_tile=32:
        latency_ms=0.00594050
        duration=7.10-7.42 us
    serial022 raw single-pass v_tile=8:
        latency_ms=0.006029
        duration=7.04, 14.59, 7.30 us

decision:
    This is the best raw CUDA single-pass point so far and essentially ties the best
    TileLang single-pass benchmark latency. It does not solve the core register issue:
    regs/thread is still 255. The NCU outlier suggests this tiny-grid kernel is noisy,
    so future decisions should compare repeated benchmark medians rather than single
    NCU pass anomalies.

next:
    serial033 tests raw CUDA single-pass v_tile=16 to complete the h-live v_tile sweep.
```

## serial033 decision

date:
    2026-06-11

hypothesis:
    serial022 raw single-pass v_tile=8 and serial032 v_tile=32 are close to the best
    path. Test v_tile=16 to complete the raw h-live v_tile sweep.

variant:
    tileops_raw_cuda_flastyle_kernel, v_tile=16, threads=32, raw_algo=0.

correctness:
    pass.

benchmark:
    latency_ms=0.00598206.

ncu:
    grid=256
    block=32
    duration=7.30, 14.78, 7.14 us
    regs/thread=255
    waves/SM=0.24
    achieved occupancy=2.98-2.99%
    DRAM throughput=1.52-3.16%
    compute throughput=4.74-9.85%

decision:
    v_tile=16 does not beat v_tile=32 in the stable benchmark. The extra wave count
    does not compensate enough, and the same 255-reg live-state bottleneck remains.
    Raw single-pass v_tile=32 is the best point in this family so far.

next:
    serial034 applies raw CUDA __launch_bounds__(32,2) to the v_tile=32 single-pass
    candidate to test whether ptxas can reduce registers or only spill.
```

## serial034 decision

date:
    2026-06-11

hypothesis:
    serial032/033 show the h-live single-pass family is best but still capped at
    255 regs/thread. Apply raw CUDA __launch_bounds__(32,2) to the best v_tile=32
    variant.

variant:
    tileops_raw_cuda_flastyle_kernel, v_tile=32, threads=32, raw_algo=0,
    raw_min_blocks_per_sm=2.

implementation note:
    The first syntax placement caused TileLang's external CUDA parser to reject the
    source. Moving __launch_bounds__ after the return type fixed compilation.

correctness:
    pass after syntax fix.

benchmark:
    latency_ms=0.00592972.

ncu:
    grid=128
    block=32
    duration=7.04-7.39 us
    regs/thread=255
    waves/SM=0.12
    achieved occupancy=1.56%
    DRAM throughput=3.05-3.21%
    compute throughput=4.76-5.01%

decision:
    Reject as an optimization. The launch-bounds annotation does not lower the
    measured register allocation for this live h[128] raw CUDA kernel, and performance
    is equivalent to serial032.

next:
    serial035 tests a direct compile flag, --maxrregcount=128, to determine whether a
    hard register cap is honored and, if so, whether spill/local cost is acceptable.
```

## serial035 decision

date:
    2026-06-11

hypothesis:
    serial034 launch bounds did not reduce regs/thread. Add a direct raw CUDA compile
    flag --maxrregcount=128 on the best v_tile=32 single-pass variant.

variant:
    tileops_raw_cuda_flastyle_kernel, v_tile=32, threads=32, raw_algo=0,
    raw_maxrregcount=128.

correctness:
    pass.

benchmark:
    latency_ms=0.01081854.

ncu:
    grid=128
    block=32
    duration=12.45-12.64 us
    regs/thread=128
    waves/SM=0.06
    block limit by registers=16
    achieved occupancy=1.56%
    DRAM throughput=1.80-1.83%
    compute throughput=6.27-6.34%
    local-memory optimization hints=75-93.75% estimated local speedup

decision:
    Reject. The hard register cap is honored, but it spills the live h[128] state and
    roughly doubles benchmark latency. Since this kernel has only 128 CTAs at v_tile=32,
    the theoretical occupancy improvement does not translate into achieved occupancy.

next:
    serial036 tests a softer cap, --maxrregcount=192, to see whether there is a useful
    middle ground before abandoning register capping.
```

## serial036 decision

date:
    2026-06-11

hypothesis:
    serial035 proved --maxrregcount=128 is honored but too spill-heavy. Try a softer
    cap of 192 registers on the same best raw single-pass variant.

variant:
    tileops_raw_cuda_flastyle_kernel, v_tile=32, threads=32, raw_algo=0,
    raw_maxrregcount=192.

correctness:
    pass.

benchmark:
    latency_ms=0.00902604.

ncu:
    grid=128
    block=32
    duration=10.18-10.50 us
    regs/thread=192
    waves/SM=0.12
    theoretical occupancy=12.50%
    achieved occupancy=1.56%
    DRAM throughput=2.16-2.22%
    compute throughput=5.13-5.29%
    local-memory optimization hints=87.5% estimated local speedup

decision:
    Reject. A softer cap is less catastrophic than 128 regs, but still much slower
    than uncapped 255 regs. For this B=1/H=32/D=128 decode shape, reducing theoretical
    register occupancy does not improve achieved occupancy enough to pay for spills.

next:
    serial037 tries a near-ceiling cap, --maxrregcount=224. If this is also slower,
    close the register-cap branch.
```

## serial037 decision

date:
    2026-06-11

hypothesis:
    serial035/036 show caps at 128 and 192 spill too much. Try a near-ceiling cap of
    224 to find whether any gentle register limit can improve stability without large
    spill cost.

variant:
    tileops_raw_cuda_flastyle_kernel, v_tile=32, threads=32, raw_algo=0,
    raw_maxrregcount=224.

correctness:
    pass.

benchmark:
    latency_ms=0.00706754.

ncu:
    grid=128
    block=32
    duration=8.51-8.96 us
    regs/thread=224
    waves/SM=0.12
    achieved occupancy=1.56%
    DRAM throughput=2.52-2.65%
    compute throughput=4.79-5.01%
    local-memory optimization hints=87.5% estimated local speedup

decision:
    Reject and close the register-cap branch for now. Even a near-ceiling cap worsens
    latency and NCU duration, while achieved occupancy remains unchanged for this tiny
    B=1/H=32 grid. The core issue is not simply asking ptxas for fewer registers; it is
    the algorithmic live h[128] state itself.

next:
    serial038 changes the representation of that live state by caching h as bf16 inside
    the raw single-pass kernel, testing a precision/footprint tradeoff.
```

## serial038 decision

date:
    2026-06-11

hypothesis:
    Register caps spill the float h[128] live state. Store the temporary h cache as
    bf16 inside the raw single-pass algorithm to reduce live-state footprint at the
    cost of extra conversion/rounding.

variant:
    tileops_raw_cuda_flastyle_kernel, v_tile=32, threads=32, raw_algo=3.

correctness:
    pass under the current bf16 absolute/relative policy, but relative error is large
    on near-zero elements.

benchmark:
    latency_ms=0.00639106.

ncu:
    grid=128
    block=32
    duration=7.78-8.29 us
    regs/thread=255
    waves/SM=0.12
    achieved occupancy=1.56%
    DRAM throughput=2.73-2.92%
    compute throughput=4.33-4.62%

decision:
    Reject. Using __nv_bfloat16 h[128] does not reduce measured register allocation;
    ptxas still reports 255 regs/thread, and extra conversion/rounding makes latency
    worse. A smaller element type alone is not enough unless the representation is
    actually packed.

next:
    serial039 explicitly packs two K positions into one __nv_bfloat162 cache entry,
    h2[64], to test whether packed live-state storage changes register allocation.
```

## serial039 decision

date:
    2026-06-11

hypothesis:
    serial038 bf16 h[128] did not lower regs. Pack two K positions into one
    __nv_bfloat162 cache entry h2[64] to force a smaller live cache representation.

variant:
    tileops_raw_cuda_flastyle_kernel, v_tile=32, threads=32, raw_algo=4.

correctness:
    pass under the current bf16 absolute/relative policy, with the same near-zero
    relative-error caveat as serial038.

benchmark:
    latency_ms=0.00689476.

ncu:
    grid=128
    block=32
    duration=8.35-8.58 us
    regs/thread=255
    waves/SM=0.12
    achieved occupancy=1.56%
    DRAM throughput=2.65-2.71%
    compute throughput=4.11-4.22%

decision:
    Reject. Explicit bf16x2 packing still does not lower NCU's reported regs/thread;
    ptxas either expands the packed values or the surrounding conversions keep register
    pressure equally high. The extra pack/unpack path is slower than both float h[128]
    and scalar bf16 h[128].

next:
    serial040 removes the h cache entirely and uses a two-pass reload algorithm:
    pass 1 computes old_val, pass 2 reloads state to write new_state and accumulate out.
```

## serial040 decision

date:
    2026-06-11

hypothesis:
    Packed h cache did not reduce regs. Remove the h cache entirely: pass 1 computes
    old_val, pass 2 reloads state and simultaneously writes new_state and accumulates
    output.

variant:
    tileops_raw_cuda_flastyle_kernel, v_tile=32, threads=32, raw_algo=5.

correctness:
    pass.

benchmark:
    latency_ms=0.00824260.

ncu:
    grid=128
    block=32
    duration=9.60-9.89 us
    regs/thread=255
    waves/SM=0.12
    achieved occupancy=1.56%
    memory throughput=5.11-5.23%
    DRAM throughput=2.28-2.35%
    L2 throughput=7.53-7.83%
    compute throughput=3.63-3.75%

decision:
    Reject. The extra state read is costly, and the fully unrolled two-pass reload
    kernel still reports 255 regs/thread. Removing the explicit h[128] array is not
    enough if the unrolled code creates equivalent live temporaries.

next:
    serial041 keeps the two-pass reload algorithm but disables unrolling to test whether
    unroll expansion is responsible for the register explosion.
```

## serial041 decision

date:
    2026-06-11

hypothesis:
    serial040 still used 255 regs/thread despite removing h cache, likely because full
    unrolling creates many live temporaries. Disable unroll for the two-pass reload
    algorithm.

variant:
    tileops_raw_cuda_flastyle_kernel, v_tile=32, threads=32, raw_algo=5,
    unroll_mode=0.

correctness:
    pass.

benchmark:
    latency_ms=0.08651756.

ncu:
    grid=128
    block=32
    duration=62.05-62.37 us
    regs/thread=25
    waves/SM=0.03
    achieved occupancy=1.56%
    memory throughput=0.80-0.81%
    DRAM throughput=0.35%
    compute throughput=1.54-1.55%

decision:
    Reject. Disabling unroll proves unroll expansion is related to register pressure,
    but the looped kernel is much too slow. The useful space is not no-unroll; it is
    partial unroll or algorithmic restructuring.

next:
    serial042 tests #pragma unroll 4 on the two-pass reload algorithm. serial043 applies
    the same partial-unroll idea to the current best raw single-pass kernel.
```

## serial042 decision

date:
    2026-06-11

hypothesis:
    serial041 proved no-unroll lowers registers but is far too slow. Use partial
    #pragma unroll 4 on the two-pass reload algorithm as a middle ground.

variant:
    tileops_raw_cuda_flastyle_kernel, v_tile=32, threads=32, raw_algo=5,
    unroll_mode=4.

correctness:
    pass.

benchmark:
    latency_ms=0.02144706.

ncu:
    grid=128
    block=32
    duration=22.56-22.72 us
    regs/thread=32
    waves/SM=0.03
    achieved occupancy=1.56%
    memory throughput=2.21-2.22%
    DRAM throughput=0.97%
    compute throughput=2.28-2.29%

decision:
    Reject. Partial unroll reduces regs/thread from 255 to 32, but the looped execution
    cost is still much too high. For this decode kernel, the fast path currently depends
    on full unroll; lowering register pressure by reducing unroll destroys throughput.

next:
    serial043 applies the same unroll4 setting to the current best raw single-pass
    h[128] variant to test whether the conclusion generalizes beyond two-pass reload.
```

## serial043 decision

date:
    2026-06-11

hypothesis:
    Apply partial #pragma unroll 4 to the current best raw single-pass v_tile=32 kernel.
    If full unroll is creating unnecessary pressure, unroll4 may preserve most scheduling
    benefit while reducing regs or outliers.

variant:
    tileops_raw_cuda_flastyle_kernel, v_tile=32, threads=32, raw_algo=0,
    unroll_mode=4.

correctness:
    pass.

benchmark:
    latency_ms=0.02454298.

ncu:
    grid=128
    block=32
    duration=23.62-24.26 us
    regs/thread=32
    waves/SM=0.03
    achieved occupancy=1.56%
    memory throughput=5.09-5.27%
    DRAM throughput=0.91-0.93%
    compute throughput=2.58-2.66%

decision:
    Reject. The result generalizes: partial unroll lowers registers but loses the
    instruction-level parallelism/scheduling shape needed for this tiny decode kernel.
    The best measured point in this 20-round block remains the full-unroll raw
    single-pass v_tile=32 kernel from serial032/034, essentially tied with the TileLang
    single-pass v_tile=32 baseline.

## serial024-043 block summary

scope:
    20 strict AKO rounds were completed with correctness, benchmark, NCU, and per-round
    decisions. All runs used GPU1 exposed in the container as NVIDIA_VISIBLE_DEVICES=1.

best candidate in this block:
    serial032 raw CUDA single-pass, v_tile=32, full unroll:
        latency_ms=0.00592958
        NCU duration mostly 7.14-7.49 us with one NCU outlier
        regs/thread=255
    This is essentially tied with serial027 TileLang single-pass v_tile=32:
        latency_ms=0.00594050
        NCU duration=7.10-7.42 us

negative branches closed:
    q.k broadcast:
        serial028/029 showed shared broadcast is slower than redundant parallel q.k.
    formula/two-pass variants:
        serial030/031 improved over early formula variants but did not beat single-pass.
    launch bounds:
        serial034 did not lower regs/thread.
    register caps:
        serial035/036/037 lowered regs but introduced spill/local cost and lost latency.
    bf16/bf162 h-cache compression:
        serial038/039 did not lower regs/thread and added conversion cost.
    two-pass reload / partial unroll:
        serial040/041/042/043 showed that removing or reducing unroll can lower regs, but
        execution becomes far slower; full unroll is currently necessary for performance.

current diagnosis:
    The GDN decode inner loop is dominated by a hard tradeoff: the fast variants keep
    the 128-element state slice live and fully unrolled, which pushes ptxas to 255
    regs/thread but gives the best latency. Attempts to reduce registers through caps,
    smaller storage types, packing, reloads, or partial unroll either fail to reduce
    registers or lose much more throughput than they gain.

next search direction:
    The next useful direction should be structural rather than scalar tweaking: distribute
    the K dimension across lanes/warps with explicit reductions, or design a different
    state-tile/work partition that reduces per-thread live state without relying on local
    memory or serial loops.
```

## serial044 decision

date:
    2026-06-11

hypothesis:
    Start structural search by distributing K across 4 lanes per output. Each lane
    handles 32 K elements, then the group reduces old_val and out with warp shuffles.
    This should reduce per-thread live K state without relying on ptxas register caps.

variant:
    tileops_raw_cuda_flastyle_kernel, raw_algo=6, raw_group_size=4, v_tile=8,
    threads=32.

correctness:
    pass.

benchmark:
    latency_ms=0.00491838.

ncu:
    grid=512
    block=32
    duration=5.76-5.92 us
    regs/thread=80
    waves/SM=0.16
    achieved occupancy=5.68-5.74%
    memory throughput=21.07-21.75%
    DRAM throughput=3.75-3.87%
    compute throughput=6.08-6.27%

comparison:
    serial032 raw single-pass v_tile=32:
        latency_ms=0.00592958
        regs/thread=255
    FLA reference:
        latency_ms~=0.00461

decision:
    Accept as new best TileOps candidate. This is the first structural AKO variant that
    materially improves latency: per-thread live state drops from 128 K elements to 32,
    and NCU registers drop from 255 to 80 without catastrophic local-memory spill.

next:
    Sweep K-split group sizes. serial045 tests group_size=2/v_tile=16; serial046 tests
    group_size=8/v_tile=4; then group_size=16 and 32 if the trend remains useful.
```

## serial045-048 decision

date:
    2026-06-11

hypothesis:
    Sweep K-split group size to find the balance between per-thread live K state,
    shuffle reductions, output lanes per CTA, and grid size.

variants:
    serial045: group_size=2, v_tile=16
    serial046: group_size=8, v_tile=4
    serial047: group_size=16, v_tile=2
    serial048: group_size=32, v_tile=1

correctness:
    all pass.

benchmark:
    serial044 group4/v8  latency_ms=0.00491838
    serial045 group2/v16 latency_ms=0.00458240
    serial046 group8/v4  latency_ms=0.00562434
    serial047 group16/v2 latency_ms=0.00816576
    serial048 group32/v1 latency_ms=0.01259330

ncu:
    serial045:
        grid=256, regs/thread=166, duration=5.34-5.47 us
    serial046:
        grid=1024, regs/thread=48, duration=6.59-6.78 us
    serial047:
        grid=2048, regs/thread=32, duration=9.31-14.82 us
    serial048:
        grid=4096, regs/thread=31, duration=13.82-14.08 us

decision:
    group_size=2 is the current best. It uses enough K-splitting to reduce the
    serial032 255-register live state, while keeping 16 output lanes per CTA and only
    one shuffle step. group_size>=8 over-splits: registers fall, but extra CTAs,
    reductions, and memory traffic dominate.

next:
    raw_algo=6 reads state twice to avoid caching h. serial049+ will test raw_algo=7:
    K-split with per-lane h chunk caching, trading more registers for one state read.
```

## serial049-051 decision

date:
    2026-06-11

hypothesis:
    Keep the K-split structure from serial045-048, but cache each lane's K chunk of
    alpha-scaled state. This trades registers for removing the second state read in
    the state-update/output pass.

variants:
    serial049: raw_algo=7, group_size=2, v_tile=16, k_chunk=64
    serial050: raw_algo=7, group_size=4, v_tile=8,  k_chunk=32
    serial051: raw_algo=7, group_size=8, v_tile=4,  k_chunk=16

correctness:
    all pass.

benchmark:
    serial049 group2/v16 latency_ms=0.00427840
    serial050 group4/v8  latency_ms=0.00438908
    serial051 group8/v4  latency_ms=0.00527608

ncu:
    serial049:
        grid=256, regs/thread=164, duration=5.15-5.41 us,
        achieved occupancy=2.97-3.00%, memory throughput=14.01-14.83%,
        DRAM throughput=4.10-4.34%, compute throughput=6.33-6.70%
    serial050:
        grid=512, regs/thread=80, duration=5.31-5.70 us,
        achieved occupancy=5.61-5.64%, memory throughput=22.16-23.84%,
        DRAM throughput=3.91-4.17%, compute throughput=6.34-6.82%
    serial051:
        grid=1024, regs/thread=48, duration=6.27-6.53 us,
        achieved occupancy=10.48-10.59%, memory throughput=35.20-36.79%,
        DRAM throughput=3.38-3.53%, compute throughput=6.06-6.33%

comparison:
    serial045 raw_algo=6 group2/v16:
        latency_ms=0.00458240, regs/thread=166
    serial049 raw_algo=7 group2/v16:
        latency_ms=0.00427840, regs/thread=164
    FLA reference:
        latency_ms~=0.00461

decision:
    Accept serial049 as the new best. The NCU data rejects the simple "lower
    registers/higher occupancy is always better" explanation: group4 and group8 have
    many fewer registers and higher achieved occupancy, but extra CTAs and more
    fragmented V work dominate. For this shape, group2 keeps enough V work per CTA
    while removing the second state read, and it is now slightly faster than the FLA
    reference under the current corrected decode benchmark.

next:
    Optimize the group2 cached structure itself. The first target is warp communication:
    replace down-reduce plus rank0 v_new broadcast with a group2 XOR exchange so both
    lanes compute v_new locally. This may reduce shuffle/branch overhead without
    changing memory traffic.
```

## serial052 decision

date:
    2026-06-11

hypothesis:
    In the best cached group2 kernel, replace down-reduce plus rank0 broadcast with
    a group2 XOR exchange. Both lanes compute v_new locally, which may reduce shuffle
    and branch overhead.

variant:
    serial052: raw_algo=8, group_size=2, v_tile=16

correctness:
    pass.

benchmark:
    serial049 raw_algo=7 group2/v16 latency_ms=0.00427840
    serial052 raw_algo=8 group2/v16 latency_ms=0.00458688

ncu:
    serial052:
        grid=256, regs/thread=165, duration=5.22-5.54 us,
        achieved occupancy=2.96-2.98%, memory throughput=13.88-14.65%,
        DRAM throughput=4.04-4.27%, compute throughput=6.25-6.59%

decision:
    Reject. The XOR exchange does not improve the compiled kernel. Compared with
    serial049, grid and occupancy are unchanged, registers increase by one, and the
    measured latency regresses. The original down-reduce plus broadcast shape is a
    better codegen point for this kernel.

next:
    Test unroll pressure around serial049. The cached group2 kernel keeps 64 floats
    live per lane; reducing loop unroll may lower instruction/register pressure even
    if it sacrifices some ILP.
```

## serial053-054 decision

date:
    2026-06-11

hypothesis:
    Tune loop unroll around the cached group2 best point. If the 64-float h cache
    creates excessive live ranges, partial unroll may reduce register pressure enough
    to improve latency.

variants:
    serial053: raw_algo=7, group_size=2, v_tile=16, unroll_mode=64
    serial054: raw_algo=7, group_size=2, v_tile=16, unroll_mode=32

correctness:
    both pass.

benchmark:
    serial049 full/default unroll latency_ms=0.00427840
    serial053 unroll64          latency_ms=0.00427454
    serial054 unroll32          latency_ms=0.01246726

ncu:
    serial053:
        grid=256, regs/thread=164, duration=5.09-5.47 us,
        achieved occupancy=2.97-2.99%, memory throughput=14.01-15.04%
    serial054:
        grid=256, regs/thread=32, duration=12.86-12.99 us,
        achieved occupancy=2.99%, memory throughput=8.04-8.14%,
        compute throughput=3.59-3.63%

decision:
    Keep serial053 as a tiny measurement improvement, but treat it as the same
    structural plateau as serial049: NCU registers and occupancy are identical. Reject
    serial054. The large latency regression despite much lower registers means this
    kernel needs the ILP from high/full unroll; reducing unroll to 32 destroys the
    useful schedule. Skip unroll16/unroll8 for now because NCU already shows the
    direction is wrong.

next:
    Try a light register-cap sweep close to the natural 164-register allocation. A
    very low cap is likely bad, but caps near 160 may reveal whether ptxas can trim a
    few registers without losing the full-unroll schedule.
```

## serial057-062 decision

date:
    2026-06-11

hypothesis:
    Keep the serial053/serial049 cached group2 structure and full-ILP unroll64
    schedule, but cap registers near the natural 164-register allocation. The goal is
    not higher occupancy, because grid size remains small, but better ptxas scheduling
    and shorter live ranges without crossing into spill/ILP loss.

variants:
    serial057: raw_maxrregcount=160
    serial058: raw_maxrregcount=152
    serial059: raw_maxrregcount=144
    serial060: raw_maxrregcount=136
    serial061: raw_maxrregcount=140
    serial062: raw_maxrregcount=148

correctness:
    all pass.

benchmark:
    serial053 no cap latency_ms=0.00427454
    serial057 r160   latency_ms=0.00431422
    serial058 r152   latency_ms=0.00423226
    serial059 r144   latency_ms=0.00389248
    serial060 r136   latency_ms=0.00476930
    serial061 r140   latency_ms=0.00440960
    serial062 r148   latency_ms=0.00421060

ncu:
    serial057:
        regs/thread=159, duration=5.06-5.25 us
    serial058:
        regs/thread=151, duration=5.12-5.18 us
    serial059:
        regs/thread=144, duration=4.90-5.25 us
    serial060:
        regs/thread=136, duration=5.60-6.11 us
    serial061:
        regs/thread=140, duration=5.28-11.10 us, with one large outlier
    serial062:
        regs/thread=148, duration=5.02-5.34 us

decision:
    Accept serial059 as the new best. The cap sweep is not monotonic: lightly capping
    to 160 or 152 is only neutral/slightly useful, 144 is the best observed point, and
    140/136 cross the lower boundary and regress. This suggests ptxas can profitably
    trim about 20 registers from the natural allocation while keeping the unroll64
    schedule, but further pressure breaks the useful instruction schedule.

comparison:
    serial032 single-pass raw baseline:
        latency_ms=0.00592958
    serial049 cached group2:
        latency_ms=0.00427840
    serial059 cached group2 + unroll64 + r144:
        latency_ms=0.00389248
    FLA reference:
        latency_ms~=0.00461

next:
    Fine bracket the register-cap optimum with r142 and r146. If neither beats r144,
    freeze serial059 as the current best and move back to algorithmic structure rather
    than more compiler flags.
```

## serial063-064 decision

date:
    2026-06-11

hypothesis:
    Fine bracket the register-cap optimum around the r144 point from serial059.

variants:
    serial063: raw_maxrregcount=142
    serial064: raw_maxrregcount=146

correctness:
    both pass.

benchmark:
    serial059 r144 latency_ms=0.00389248
    serial063 r142 latency_ms=0.00441858
    serial064 r146 latency_ms=0.00385152

ncu:
    serial063:
        regs/thread=142, duration=5.41-5.63 us
    serial064:
        regs/thread=146, duration=4.80-4.86 us,
        memory throughput=15.90-16.00%, compute throughput=7.12-7.17%

decision:
    Accept serial064 as the new best. The lower side r142 regresses, while r146
    improves both formal benchmark latency and NCU duration relative to r144. The
    current register-cap optimum is very local; more aggressive pressure damages the
    schedule, but a small amount of headroom above 144 improves codegen.

next:
    Test r145 and r147 to finish the local cap bracket. If neither beats r146, freeze
    serial064 as the best register-cap point.
```

## serial065-066 decision

date:
    2026-06-11

hypothesis:
    Finish the local register-cap bracket around serial064/r146.

variants:
    serial065: raw_maxrregcount=145
    serial066: raw_maxrregcount=147

correctness:
    both pass.

benchmark:
    serial064 r146 latency_ms=0.00385152
    serial065 r145 latency_ms=0.00388796
    serial066 r147 latency_ms=0.00388218

ncu:
    serial065:
        regs/thread=144, duration=4.80-4.90 us
    serial066:
        regs/thread=146, duration=4.86-4.93 us

decision:
    Keep serial064/r146 as the best register-cap point. r145 and r147 are both close
    but do not beat it in the formal benchmark or NCU duration. The cap search is now
    locally exhausted.

next:
    Move from compiler-flag tuning back to structure. The next hypothesis is K/Q reuse:
    in group2/v16 each block's v lanes repeatedly load the same K and Q vectors. A
    shared K/Q staging variant may reduce redundant global reads, at the cost of a
    synchronization and shared-memory traffic.
```

## serial067-068 decision

date:
    2026-06-11

hypothesis:
    Stage K/Q once per CTA in shared memory for the cached group2 kernel. The
    baseline repeatedly loads the same per-head K and Q vectors across v lanes.

variants:
    serial067: raw_algo=9, shared K/Q, raw_maxrregcount=146
    serial068: raw_algo=9, shared K/Q, no register cap

correctness:
    both pass.

benchmark:
    serial064 no shared K/Q r146 latency_ms=0.00385152
    serial067 shared K/Q r146    latency_ms=0.00379594
    serial068 shared K/Q no cap  latency_ms=0.00395452

ncu:
    serial067:
        regs/thread=104, duration=4.64-4.96 us,
        memory throughput=15.40-16.54%, DRAM throughput=4.49-4.79%
    serial068:
        regs/thread=106, duration=4.80-4.83 us,
        memory throughput=15.78-15.90%, DRAM throughput=4.61-4.65%

decision:
    Accept serial067 as the new best. Shared K/Q staging is worthwhile despite the
    synchronization: it reduces register allocation substantially and improves formal
    latency. The cap flag remains relevant even though the numeric cap is far above
    the resulting 104 registers; it changes ptxas codegen versus no cap.

next:
    Retune register cap for the shared K/Q structure directly around the observed
    104-register allocation. Test r104 and r96 to find whether the new structure can
    tolerate a lower cap.
```

## serial069-070 decision

date:
    2026-06-11

hypothesis:
    Directly retune register caps for the shared K/Q structure around its observed
    104-register allocation.

variants:
    serial069: shared K/Q, raw_maxrregcount=104
    serial070: shared K/Q, raw_maxrregcount=96

correctness:
    both pass.

benchmark:
    serial067 shared K/Q r146 latency_ms=0.00379594
    serial069 shared K/Q r104 latency_ms=0.00385850
    serial070 shared K/Q r96  latency_ms=0.00413244

ncu:
    serial069:
        regs/thread=104, duration=4.54-4.83 us
    serial070:
        regs/thread=96, duration=5.06-5.22 us

decision:
    Keep serial067. r104 occasionally shows a fast NCU sample, but the formal
    benchmark does not beat r146 and the register count is identical; r96 clearly
    crosses the lower boundary and regresses. The useful cap effect in serial067 is a
    ptxas codegen effect, not simply a lower numeric cap.

next:
    Try launch_bounds/min_blocks on the shared K/Q structure. Since shared K/Q reduced
    registers and changed block limits, min_blocks may influence ptxas differently
    from the earlier non-shared variants.
```

## serial071 decision

date:
    2026-06-11

hypothesis:
    Add `__launch_bounds__(32, 2)` to the shared K/Q best point.

variant:
    serial071: shared K/Q, r146, raw_min_blocks_per_sm=2

correctness:
    pass.

benchmark:
    serial067 shared K/Q r146     latency_ms=0.00379594
    serial071 shared K/Q r146 lb2 latency_ms=0.00381824

ncu:
    serial071:
        regs/thread=104, duration=4.67-4.74 us,
        memory throughput=16.18-16.33%, DRAM throughput=4.72-4.76%

decision:
    Reject for now. NCU is competitive and stable, but the formal benchmark does not
    beat serial067. launch_bounds=2 does not change the register count and appears to
    be a small scheduling perturbation rather than a reliable improvement.

next:
    Test unroll32 inside the shared K/Q structure. Shared staging lowered register
    pressure substantially; it may tolerate less unroll better than the non-shared
    kernel, or confirm that full/unroll64 remains necessary.
```

## serial072 decision

date:
    2026-06-11

hypothesis:
    Shared K/Q lowers register pressure, so partial unroll might become viable.

variant:
    serial072: shared K/Q, r146, unroll32

correctness:
    pass.

benchmark:
    serial067 shared K/Q unroll64 latency_ms=0.00379594
    serial072 shared K/Q unroll32 latency_ms=0.00542976

ncu:
    serial072:
        regs/thread=71, duration=5.89-6.27 us,
        memory throughput=14.56-15.56%, DRAM throughput=3.53-3.76%

decision:
    Reject. Even after shared K/Q reduces register pressure, the kernel still needs
    the ILP/code shape from unroll64. Lower registers are not useful if the instruction
    schedule loses throughput.

next:
    Split the shared-staging contribution. Test K-only shared staging and Q-only
    shared staging to see whether serial067's gain comes mostly from reusing K, reusing
    Q, or the combined codegen effect.
```

## serial073-074 decision

date:
    2026-06-11

hypothesis:
    Split the shared K/Q contribution into K-only and Q-only staging.

variants:
    serial073: shared K only
    serial074: shared Q only

correctness:
    both pass.

benchmark:
    serial067 shared K/Q latency_ms=0.00379594
    serial073 shared K   latency_ms=0.00417354
    serial074 shared Q   latency_ms=0.00428614

ncu:
    serial073:
        regs/thread=136, duration=4.93-16.51 us
    serial074:
        regs/thread=145, duration=5.15-5.22 us

decision:
    Reject both. The gain in serial067 is not explained by staging only one vector.
    K-only and Q-only both keep high register pressure and lose the good codegen shape;
    the useful variant is the combined K/Q shared staging.

next:
    Test bf16 shared K/Q staging. The current serial067 stores K/Q in float shared
    memory; bf16 shared reduces shared footprint but adds conversion on use.
```

## serial075 decision

date:
    2026-06-11

hypothesis:
    Store shared K/Q as bf16 instead of float to reduce shared footprint.

variant:
    serial075: shared K/Q bf16, r146

correctness:
    pass.

benchmark:
    serial067 shared K/Q float latency_ms=0.00379594
    serial075 shared K/Q bf16  latency_ms=0.00414390

ncu:
    serial075:
        regs/thread=96, duration=5.15-5.28 us,
        memory throughput=16.93-17.30%, compute throughput=8.28-8.46%

decision:
    Reject. bf16 shared lowers register allocation and increases reported throughput
    percentages, but duration and formal benchmark regress. The extra conversion and
    changed schedule outweigh the smaller shared footprint.

next:
    Try bf16 for the per-lane h cache while keeping K/Q as float shared. This targets
    the large live h array more directly than bf16 K/Q shared.
```

## serial076 decision

date:
    2026-06-11

hypothesis:
    Keep K/Q in float shared memory, but store the per-lane h cache as bf16 to reduce
    live state pressure.

variant:
    serial076: shared K/Q float, h cache bf16, r146

correctness:
    pass by the configured absolute thresholds, but relative errors are much noisier
    than serial067.

benchmark:
    serial067 shared K/Q float, h float latency_ms=0.00379594
    serial076 shared K/Q float, h bf16  latency_ms=0.00401794

ncu:
    serial076:
        regs/thread=102, duration=4.90-5.12 us,
        memory throughput=15.07-15.66%, DRAM throughput=4.37-4.57%

decision:
    Reject. The bf16 h cache reduces register allocation slightly, but the benchmark
    and NCU duration both regress. The noisier relative error also makes this a poor
    direction for a production candidate.

next:
    Try moving alpha/beta scalar staging into shared memory while keeping serial067's
    float K/Q and h cache structure, to test whether reducing scalar live ranges helps.
```

## serial077 decision

date:
    2026-06-11

hypothesis:
    Shared scalar staging for alpha/beta may shorten scalar live ranges and help the
    scheduler around the K/Q shared staging barriers.

variant:
    serial077: shared K/Q float, shared alpha/beta scalars, h float, r146

correctness:
    pass.

benchmark:
    serial067 shared K/Q float latency_ms=0.00379594
    serial077 shared scalars   latency_ms=0.00428412

ncu:
    serial077:
        regs/thread=104, duration=5.02-5.38 us,
        memory throughput=14.11-15.16%, DRAM throughput=4.13-4.42%

decision:
    Reject. Staging alpha/beta in shared memory adds synchronization/shared traffic
    without reducing the effective register allocation, so it worsens both formal
    latency and NCU duration.

next:
    Return to the accepted serial067 code shape and search the register-cap
    neighborhood. The current best likely depends on ptxas scheduling heuristics:
    r146 works, no-cap is slower, and much lower caps are slower. Test nearby caps
    before introducing another structural variant.
```

## serial078 decision

date:
    2026-06-11

hypothesis:
    r146 may be close to a local ptxas scheduling optimum; test the lower neighbor
    without changing the shared K/Q structure.

variant:
    serial078: shared K/Q float, r144

correctness:
    pass.

benchmark:
    serial067 shared K/Q r146 latency_ms=0.00379594
    serial078 shared K/Q r144 latency_ms=0.00380672

ncu:
    serial078:
        regs/thread=104, duration=4.54-4.64 us,
        memory throughput=16.44-16.81%, DRAM throughput=4.80-4.91%

decision:
    Reject as a new best. r144 preserves the good low-register code shape, but the
    formal latency is slightly slower than serial067. This suggests the cap value is
    not a broad improvement lever below r146.

next:
    Test the upper neighbor r148. If r148 also fails, the current r146 point is a
    narrow local best and the next useful work should change code structure rather
    than continuing dense cap sweeps.
```

## serial079 decision

date:
    2026-06-11

hypothesis:
    Test the upper neighbor of the accepted r146 shared K/Q cap.

variant:
    serial079: shared K/Q float, r148

correctness:
    pass.

benchmark:
    serial067 shared K/Q r146 latency_ms=0.00379594
    serial079 shared K/Q r148 latency_ms=0.00382404

ncu:
    serial079:
        regs/thread=104, duration=4.58-4.90 us,
        memory throughput=15.78-16.59%, DRAM throughput=4.57-4.84%

decision:
    Reject. r148 keeps the same 104-register allocation but is slower and has a
    worse NCU tail than r144/r146. Dense cap sweeping is now low value: the current
    code shape has a narrow local best around r146, but the cap itself is not a
    robust new optimization dimension.

next:
    Change code structure again. The useful clue from NCU is that serial067 improves
    after reducing register pressure via shared K/Q, while single-vector or bf16
    staging regresses. Try a lightweight address/index precompute in the shared K/Q
    structure to reduce repeated pointer arithmetic without adding barriers.
```

## serial080 decision

date:
    2026-06-11

hypothesis:
    Precomputing K/Q/state/V/O base pointers may reduce repeated address arithmetic
    in the accepted shared K/Q r146 structure.

variant:
    serial080: shared K/Q float, precomputed pointers, r146

correctness:
    pass.

benchmark:
    serial067 shared K/Q r146      latency_ms=0.00379594
    serial080 shared K/Q preptr    latency_ms=0.00451900

ncu:
    serial080:
        regs/thread=107, duration=5.18-5.50 us,
        memory throughput=13.87-14.64%, DRAM throughput=4.05-4.28%

decision:
    Reject. The pointer precompute increases register allocation from 104 to 107 and
    worsens duration substantially. ptxas was already handling the address arithmetic
    well enough; making pointer liveness explicit hurts scheduling.

next:
    Return to the serial067 structure. Try stronger launch_bounds pressure
    (min_blocks_per_sm=3) to see whether ptxas can find a lower-register schedule
    without the heavy structural cost of precomputed pointers.
```

## serial081 decision

date:
    2026-06-11

hypothesis:
    Stronger launch_bounds pressure may change ptxas scheduling or register
    allocation for the accepted shared K/Q r146 structure.

variant:
    serial081: shared K/Q float, r146, __launch_bounds__(32, 3)

correctness:
    pass.

benchmark:
    serial067 shared K/Q r146     latency_ms=0.00379594
    serial081 shared K/Q r146 lb3 latency_ms=0.00382270

ncu:
    serial081:
        regs/thread=104, duration=4.54-4.93 us,
        memory throughput=15.65-16.75%, DRAM throughput=4.53-4.88%

decision:
    Reject. launch_bounds=3 keeps the same 104-register allocation and does not
    improve the formal benchmark. The NCU duration tail is worse than serial067.

next:
    Keep the serial067 structure but change the unroll directive form. Test
    unroll_mode=1 (#pragma unroll without an explicit count) to see whether ptxas
    chooses a better expansion than the explicit unroll64 form.
```

## serial082 decision

date:
    2026-06-11

hypothesis:
    Plain #pragma unroll may let ptxas choose a better expansion than explicit
    unroll64 for the shared K/Q structure.

variant:
    serial082: shared K/Q float, r146, unroll_mode=1

correctness:
    pass.

benchmark:
    serial067 shared K/Q unroll64 latency_ms=0.00379594
    serial082 shared K/Q auto     latency_ms=0.00382650

ncu:
    serial082:
        regs/thread=104, duration=4.61-7.78 us,
        memory throughput=9.82-16.56%, DRAM throughput=2.86-4.84%

decision:
    Reject. The first two NCU samples match the serial067 register shape, but the
    third sample has a large duration outlier; the formal benchmark also does not
    improve. Explicit unroll64 remains the better directive for this shape.

next:
    Try a small dataflow specialization: beta is only needed by the group leader
    lane that computes v_new. Avoid loading/holding beta on the non-leader lane in
    each group.
```

## serial083 decision

date:
    2026-06-11

hypothesis:
    beta is only consumed by k_rank==0 lanes; leader-only beta load may reduce scalar
    liveness on non-leader lanes.

variant:
    serial083: shared K/Q float, leader-only beta load, r146

correctness:
    pass.

benchmark:
    serial067 shared K/Q baseline latency_ms=0.00379594
    serial083 leader beta        latency_ms=0.00380738

ncu:
    serial083:
        regs/thread=104, duration=4.64-4.70 us,
        memory throughput=16.35-16.53%, DRAM throughput=4.74-4.79%

decision:
    Reject as a new best, but keep as an informative near miss. The change produces
    a stable NCU profile with the same register count, but the formal benchmark is
    still slightly slower than serial067.

next:
    Combine leader-only beta with the lower r144 cap. Since serial083 is stable but
    not faster, a nearby cap may reveal whether the leader-beta branch needs a
    slightly different ptxas schedule than serial067.
```

## serial084 decision

date:
    2026-06-11

hypothesis:
    The leader-beta structure may prefer a slightly lower register cap than the
    serial067 shared K/Q baseline.

variant:
    serial084: shared K/Q float, leader-only beta, r144

correctness:
    pass.

benchmark:
    serial067 shared K/Q baseline latency_ms=0.00379594
    serial084 leader beta r144    latency_ms=0.00379706

ncu:
    serial084:
        regs/thread=104, duration=4.64-4.80 us,
        memory throughput=15.94-16.53%, DRAM throughput=4.65-4.80%

decision:
    Near miss, but not accepted over serial067. The benchmark is within 0.03% of the
    best, with the same register allocation and a stable NCU profile. This variant is
    worth keeping as a secondary candidate, but it is not a new best.

next:
    Fine-bracket the leader-beta cap at r145. If r144 and r146 are both near misses,
    r145 may expose a small ptxas scheduling difference.
```

## serial085 decision

date:
    2026-06-11

hypothesis:
    The leader-beta structure may have a local cap optimum between r144 and r146.

variant:
    serial085: shared K/Q float, leader-only beta, r145

correctness:
    pass.

benchmark:
    serial067 shared K/Q baseline latency_ms=0.00379594
    serial085 leader beta r145    latency_ms=0.00379196

ncu:
    serial085:
        regs/thread=104, duration=4.64-5.02 us,
        memory throughput=15.17-16.54%, DRAM throughput=4.43-4.82%

decision:
    Accept as a tentative new best. The improvement is small (~0.10%) and NCU has
    one slower sample, so this needs later confirmation, but it is the fastest formal
    benchmark result so far under the corrected CI-shaped benchmark.

next:
    Test the lower side of the same leader-beta family at r143. This checks whether
    r145 is a true local point or the whole lower-cap region is comparable.
```

## serial086 decision

date:
    2026-06-11

hypothesis:
    If the leader-beta improvement is a broad lower-cap effect, r143 should remain
    competitive with r145.

variant:
    serial086: shared K/Q float, leader-only beta, r143

correctness:
    pass.

benchmark:
    serial085 leader beta r145 latency_ms=0.00379196
    serial086 leader beta r143 latency_ms=0.00381312

ncu:
    serial086:
        regs/thread=104, duration=4.61-4.67 us,
        memory throughput=16.41-16.58%, DRAM throughput=4.76-4.82%

decision:
    Reject. r143 has a stable NCU profile but loses the formal benchmark. The
    leader-beta cap improvement is not broad below r145.

next:
    Confirmation round for serial085. Because the measured gain is only ~0.10%, run
    the same r145 configuration under a new variant id before treating it as a real
    accepted best.
```

## serial087 decision

date:
    2026-06-11

hypothesis:
    Confirm whether serial085's small r145 leader-beta gain is reproducible.

variant:
    serial087: same config as serial085

correctness:
    pass.

benchmark:
    serial067 stable shared K/Q baseline latency_ms=0.00379594
    serial085 tentative leader beta r145 latency_ms=0.00379196
    serial087 confirmation             latency_ms=0.00381442

ncu:
    serial087:
        regs/thread=104, duration=4.64-4.77 us,
        memory throughput=16.05-16.54%, DRAM throughput=4.68-4.80%

decision:
    Reject serial085 as a stable new best. The confirmation run falls back to the
    serial083/086 range. Keep serial067 as the stable best and treat leader-beta r145
    as measurement noise or a non-robust scheduling state.

next:
    Make the beta specialization more local: load beta directly inside the
    k_rank==0 branch instead of declaring a beta_val variable before the loops.
```

## serial088 decision

date:
    2026-06-11

hypothesis:
    Inline beta load inside the k_rank==0 branch may remove the extra beta_val live
    range from raw_algo=16.

variant:
    serial088: shared K/Q float, inline leader beta, r146

correctness:
    fail at codegen/compile setup.

benchmark:
    not run.

ncu:
    not run because correctness/compile failed.

decision:
    Reject this generated variant. The Python code generator built v_new_expr before
    defining v_read, so the round failed before CUDA compilation. This is an AKO
    process finding rather than a kernel-performance finding.

next:
    Fix the generator ordering bug and rerun the same inline-beta hypothesis as
    serial089.
```

## serial089 decision

date:
    2026-06-11

hypothesis:
    After fixing the generator bug, inline beta load inside k_rank==0 may reduce the
    beta live range compared with raw_algo=16.

variant:
    serial089: shared K/Q float, inline leader beta, r146

correctness:
    pass.

benchmark:
    serial067 shared K/Q baseline latency_ms=0.00379594
    serial089 inline beta         latency_ms=0.00382518

ncu:
    serial089:
        regs/thread=104, duration=4.61-4.70 us,
        memory throughput=16.20-16.56%, DRAM throughput=4.72-4.84%

decision:
    Reject. The inline-beta form preserves the same register allocation but worsens
    the formal benchmark. Keeping beta as a normal scalar in serial067 remains better
    than either leader-beta variant.

next:
    Return to the stable serial067 raw_algo=9 family and fill the missing cap point
    at r145. We tested r144/r146/r148 but not the immediate lower neighbor of r146.
```

## serial090 decision

date:
    2026-06-11

hypothesis:
    The stable shared K/Q raw_algo=9 family may have an untested local cap point at
    r145.

variant:
    serial090: shared K/Q float, r145

correctness:
    pass.

benchmark:
    serial067 shared K/Q r146 latency_ms=0.00379594
    serial090 shared K/Q r145 latency_ms=0.00382142

ncu:
    serial090:
        regs/thread=104, duration=4.67-4.83 us,
        memory throughput=15.88-16.53%, DRAM throughput=4.63-4.80%

decision:
    Reject. r145 keeps the same register allocation but is slower than r146 in the
    formal benchmark and NCU duration. The stable local point remains r146.

next:
    Fill the upper immediate neighbor r147 in the same raw_algo=9 family. This
    completes the dense 144-148 cap neighborhood around serial067.
```

## serial091 decision

date:
    2026-06-11

hypothesis:
    The upper immediate neighbor r147 may match or improve the stable r146 cap.

variant:
    serial091: shared K/Q float, r147

correctness:
    pass.

benchmark:
    serial067 shared K/Q r146 latency_ms=0.00379594
    serial091 shared K/Q r147 latency_ms=0.00381506

ncu:
    serial091:
        regs/thread=104, duration=4.64-4.74 us,
        memory throughput=16.19-16.49%, DRAM throughput=4.72-4.80%

decision:
    Reject. r147 has the same register allocation and stable NCU duration, but the
    formal benchmark is slower than r146. The dense 144-148 cap neighborhood supports
    keeping r146 for raw_algo=9.

next:
    Re-run the serial067 configuration under a new id to confirm the stable best
    after the codegen additions for raw_algo=15-17.
```

## serial092 decision

date:
    2026-06-11

hypothesis:
    Re-running serial067's shared K/Q r146 configuration should recover the stable
    best latency range after later codegen additions.

variant:
    serial092: same config as serial067

correctness:
    pass.

benchmark:
    serial067 original shared K/Q r146 latency_ms=0.00379594
    serial092 confirmation             latency_ms=0.00379768

ncu:
    serial092:
        regs/thread=104, duration=4.67-7.58 us,
        memory throughput=10.07-16.57%, DRAM throughput=2.94-4.80%

decision:
    Keep serial067/serial092 as the stable best family. The formal benchmark
    reproduces the best range, but the NCU profile has one large outlier, so do one
    more confirmation run before closing the requested 50-round block.

next:
    Repeat the same serial067 configuration once more as serial093 and compare NCU
    stability.
```

## serial093 decision

date:
    2026-06-11

hypothesis:
    The NCU outlier in serial092 is profiler noise; a second confirmation of
    serial067's shared K/Q r146 configuration should return to the normal 104-reg
    profile.

variant:
    serial093: same config as serial067

correctness:
    pass.

benchmark:
    serial067 original shared K/Q r146 latency_ms=0.00379594
    serial092 confirmation             latency_ms=0.00379768
    serial093 confirmation             latency_ms=0.00381064

ncu:
    serial093:
        regs/thread=104, duration=4.54-4.74 us,
        memory throughput=16.12-16.96%, DRAM throughput=4.69-4.93%

decision:
    Keep serial067 as the stable best. serial093 is slightly slower in the formal
    benchmark but has the expected stable NCU shape, confirming that serial092's
    7.58 us NCU sample was not a structural kernel issue.

next:
    Close this 50-round block. The robust conclusion is that shared K/Q staging with
    raw_algo=9, group_size=2, v_tile=16, unroll64, and r146 remains the best kernel
    found. Later raw_algo=15-17 variants produced useful negative evidence but no
    robust improvement.
```
