# GDN Decode AKO Iter001-010 Summary

日期：2026-06-10

本轮目标：先做十轮 AKO-style 迭代，不急着改 production kernel。每一轮绑定 hypothesis、workload、config、correctness、latency 和 decision，用来判断下一步应该继续做 config sweep、进 NCU，还是先修 correctness / lowering blocker。

原始结果：

```text
results/iter001_010_config_correctness_v2.jsonl
notes/ako_iteration_log.md
scripts/run_decode_ako_rounds.py
```

说明：`ako_iteration_log.md` 中保留了一次早先中断运行写入的 `iter001` 记录；本小结以 `results/iter001_010_config_correctness_v2.jsonl` 为完整十轮的 authoritative 数据源。

重要修正：`iter001-010` 原始 runner 中的 `latency` 字段来自手写 CUDA event loop，只能作为 compile/runtime smoke 的辅助信号，不能用于和 CI benchmark 或 FLA 做性能 gap 结论。后续 runner 已改为 `benchmarks.benchmark_base.bench_kernel`，使用 CI-compatible CUPTI kernel-only timing。

## 1. 结果表

| Iter | 方向 | dtype | Shape | Config | 结果 | Historical event latency | Decision |
| --- | --- | --- | --- | --- | --- | --- | --- |
| iter001 | fp32 debug baseline | fp32 | B=1,H=4,DK=DV=64 | k_tile=16, stages=2, threads=128 | pass | 0.02077 ms | keep_as_baseline |
| iter002 | bf16 correctness gate | bf16 | B=1,H=4,DK=DV=64 | k_tile=16, stages=2, threads=128 | compile fail | n/a | reject_compile |
| iter003 | bf16 default baseline | bf16 | B=1,H=32,DK=DV=128 | k_tile=16, stages=2, threads=128 | compile fail | n/a | reject_compile |
| iter004 | larger k_tile | bf16 | B=1,H=32,DK=DV=128 | k_tile=32, stages=2, threads=128 | compile fail | n/a | reject_compile |
| iter005 | larger k_tile | bf16 | B=1,H=32,DK=DV=128 | k_tile=64, stages=2, threads=128 | compile fail | n/a | reject_compile |
| iter006 | more pipeline stages | bf16 | B=1,H=32,DK=DV=128 | k_tile=16, stages=3, threads=128 | compile fail | n/a | reject_compile |
| iter007 | more pipeline stages | bf16 | B=1,H=32,DK=DV=128 | k_tile=32, stages=3, threads=128 | compile fail | n/a | reject_compile |
| iter008 | reduced staging | bf16 | B=1,H=32,DK=DV=128 | k_tile=32, stages=1, threads=128 | pass | 0.02048 ms | candidate |
| iter009 | more threads | bf16 | B=1,H=32,DK=DV=128 | k_tile=16, stages=2, threads=256 | compile fail | n/a | reject_compile |
| iter010 | more threads | bf16 | B=1,H=32,DK=DV=128 | k_tile=32, stages=2, threads=256 | compile fail | n/a | reject_compile |

## 2. 关键发现

1. fp32 debug path 是可靠 correctness baseline。

   `iter001` 通过 single-step output 和 new_state reference check，误差在 fp32 roundoff 量级。下面的 latency 是历史 CUDA-event smoke 数字，不是正式性能口径：

```text
o_max_abs     = 4.47e-08
state_max_abs = 2.98e-08
median        = 0.02077 ms
```

2. bf16 TC path 的主要 blocker 目前不是数值误差，而是 `num_stages>1` 的 TileLang lowering / layout inference 编译失败。

   所有 `num_stages=2/3` 的 bf16 variant 都在编译阶段失败，错误形态一致：

```text
InputShape() = [num_stages, 16, k_tile]
shape        = [16, k_tile]
```

   其中 `k_tile=16/32/64`、`threads=128/256` 都复现，说明这不是单一 config 的偶发问题，而是 bf16 TC path 与 pipelined shared layout 推导之间的结构性问题。

3. `num_stages=1` 能解锁一个可用 bf16 candidate。

   `iter008` 使用 `k_tile=32, num_stages=1, threads=128`，通过 correctness。下面的 latency 是历史 CUDA-event smoke 数字，不是正式性能口径：

```text
o_max_abs     = 9.68e-04
o_max_rel     = 3.85e-03
state_max_abs = 9.76e-04
state_max_rel = 3.89e-03
median        = 0.02048 ms
```

   这说明低精度路径本身并非完全不可用。下一步应该围绕 `num_stages=1` 建立稳定 baseline，同时单独隔离 `num_stages>1` 的 layout/lowering 问题。

4. 本轮不应直接进入 WS / persistent / split-state 实现。

   这类 implementation family 仍然重要，但需要建立在正确且可编译的 bf16 baseline 和 NCU anchor 之上。当前更前置的问题是：生产候选路径只有 `num_stages=1` 可用，pipeline/multi-buffer 的正常路径还没有过编译门槛。

## 3. AKO 决策

本轮十次迭代后的决策不是“选择最快 config”，而是重新排序问题：

```text
Phase 0 blocker:
    bf16 + T.Pipelined(num_stages>1) + shared layout inference compile failure。

Immediate candidate:
    bf16, B=1,H=32,DK=DV=128, k_tile=32,num_stages=1,threads=128。

Next evidence:
    对 iter008 做 B sweep、DK/DV sweep、num_steps stress 和 NCU anchor。

Parallel investigation:
    最小化复现 num_stages>1 compile failure，定位是 T.copy(acc[:2, :], acc_shared)、
    shared buffer shape、T.gemm accumulator layout，还是 TileLang layout inference 的限制。
```

## 4. 下一轮建议

下一轮不要直接铺大搜索。建议十轮分成两组：

```text
A. 稳定 candidate surface
   iter011: bf16, B=1,H=32,DK=DV=128, k_tile=16, stages=1, threads=128
   iter012: bf16, B=1,H=32,DK=DV=128, k_tile=64, stages=1, threads=128
   iter013: bf16, B=2,H=32,DK=DV=128, k_tile=32, stages=1, threads=128
   iter014: bf16, B=4,H=32,DK=DV=128, k_tile=32, stages=1, threads=128
   iter015: bf16, B=8,H=32,DK=DV=128, k_tile=32, stages=1, threads=128

B. compile failure minimization
   iter016: bf16, minimal shape, stages=2, remove/avoid acc_shared copy if possible
   iter017: bf16, minimal shape, stages=2, change shared buffer shape/layout
   iter018: bf16, minimal shape, stages=2, split S@k and S@q accumulation
   iter019: bf16, minimal shape, stages=2, dump generated TIR/CUDA for failing point
   iter020: compare iter008 NCU with FLA T=1 baseline
```

如果 `stages=1` 在 B sweep 上性能已经明显差于 FLA，且 NCU 显示 small-B occupancy 或 state traffic 是主瓶颈，再进入 WS / persistent / split-state family。

## 5. FLA quick gap anchor

补充一个 quick anchor，用于回答当前 candidate 和 FLA T=1 的初步 gap。这个点不是完整 surface，只是当前 `iter008` candidate 的单点对照。该 anchor 使用修正后的 CI-compatible benchmark 口径。

环境：

```text
docker --gpus '"device=1"'
B=1, H=32, DK=DV=128, dtype=bf16
TileOps config: k_tile=32, num_stages=1, threads=128
FLA: fused_recurrent_gated_delta_rule, T=1, scale=1.0
timing: BenchmarkBase / bench_kernel, CUPTI kernel-only timing,
        warmup=10, repeat=50, trials=3
```

注意：FLA 默认 `scale=1/sqrt(K)`，而 TileOps 当前 decode 公式没有该 scale。对齐公式时需要显式传 `scale=1.0`。否则 final_state 会对齐，但 output 不可比。

结果：

```text
TileOps iter008 candidate = 0.01046 ms
FLA T=1                   = 0.00461 ms

TileOps / FLA latency ratio = 2.27x
FLA / TileOps speed ratio   = 2.27x
TileOps is slower by        = 126.9%
```

Correctness:

```text
TileOps output max_abs vs torch ref = 9.34e-04
TileOps state  max_abs vs torch ref = 9.76e-04

FLA output max_abs vs torch ref = 9.34e-04
FLA state  max_abs vs torch ref = 2.98e-08
```

解读：

```text
在 kernel-only benchmark 口径上，当前 TileOps candidate 仍明显落后 FLA；
FLA 约为 TileOps 的 2.27x speed。

之前用 CUDA event 包住 Python closure 得到过相反结论；
该口径会把 FLA Python/Triton launch 间隙计入 GPU elapsed timeline，
不能和 CI 的 kernel-only benchmark 直接比较。

后续仍需补：
    B in {1,2,4,8}
    DK/DV in {(64,64),(128,128)}
    num_steps stability
    NCU anchor
```
