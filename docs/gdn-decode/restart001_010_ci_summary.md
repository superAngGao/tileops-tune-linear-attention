# GDN Decode AKO Restart001-010 Summary

日期：2026-06-10

本轮是 benchmark contract 修正后的 AKO restart。和旧 `iter001-010` 不同，本轮不沿用旧决策，而是重新建立 FLA baseline、TileOps default/local candidate、config sweep 和小 workload surface。所有性能数字均使用 CI-compatible `BenchmarkBase.bench_kernel`，即 CUPTI kernel-only timing。

原始结果：

```text
results/restart001_010_ci_kernel.jsonl
scripts/run_decode_ako_restart_ci_rounds.py
```

运行环境：

```text
docker --gpus '"device=1"'
NVIDIA_VISIBLE_DEVICES=1
torch current device inside container = 0
GPU = NVIDIA H200
timing = BenchmarkBase.bench_kernel
warmup=10, repeat=50, trials=3
FLA scale=1.0
```

注意：FLA 默认 `scale=1/sqrt(K)`，而 TileOps 当前 GDN decode 公式没有该 scale。本轮所有 FLA 对照都显式使用 `scale=1.0`。

## 1. 结果表

| Iter | Backend | Shape | Config | Correct | Latency | vs FLA | Decision |
| --- | --- | --- | --- | --- | --- | --- | --- |
| restart001 | FLA | B=1,H=32,DK=DV=128 | T=1, scale=1.0 | pass | 0.00463 ms | 1.00x | external_baseline |
| restart002 | TileOps default op | B=1,H=32,DK=DV=128 | default | compile fail | n/a | n/a | reject_compile |
| restart003 | TileOps kernel | B=1,H=32,DK=DV=128 | k16,s1,t128 | pass | 0.01456 ms | 3.15x slower | reject_perf_gap |
| restart004 | TileOps kernel | B=1,H=32,DK=DV=128 | k32,s1,t128 | pass | 0.01049 ms | 2.27x slower | reject_perf_gap |
| restart005 | TileOps kernel | B=1,H=32,DK=DV=128 | k64,s1,t128 | fail output | 0.00793 ms | n/a | reject_correctness |
| restart006 | TileOps kernel | B=1,H=32,DK=DV=128 | k32,s1,t256 | pass | 0.01117 ms | 2.41x slower | reject_perf_gap |
| restart007 | FLA | B=8,H=32,DK=DV=128 | T=1, scale=1.0 | pass | 0.01433 ms | 1.00x | external_baseline |
| restart008 | TileOps kernel | B=8,H=32,DK=DV=128 | k32,s1,t128 | pass | 0.01298 ms | 0.91x latency | candidate_competitive |
| restart009 | FLA | B=1,H=32,DK=DV=64 | T=1, scale=1.0 | pass | 0.00314 ms | 1.00x | external_baseline |
| restart010 | TileOps kernel | B=1,H=32,DK=DV=64 | k16,s1,t128 | pass | 0.00768 ms | 2.45x slower | reject_perf_gap |

## 2. 新结论

1. 旧结论需要收回，新的 benchmark contract 改变了 AKO 决策。

   旧十轮只能说明哪些配置能编译、哪些配置正确；旧 `latency` 是 CUDA-event smoke，不能用于 FLA gap。restart 后，正式性能结论只看 `BenchmarkBase.bench_kernel`。

2. `B=1,H=32,DK=DV=128,bf16` 上，TileOps 仍明显落后 FLA。

```text
FLA                 0.00463 ms
TileOps k16,s1,t128 0.01456 ms, 3.15x slower
TileOps k32,s1,t128 0.01049 ms, 2.27x slower
TileOps k32,s1,t256 0.01117 ms, 2.41x slower
```

   因此，`B=1` 的问题不能只靠 `k_tile/threads` 调参解决，需要进入 NCU/codegen 和 kernel-internal 设计。

3. `B=8,H=32,DK=DV=128,bf16` 上，TileOps compile-safe candidate 已经具备竞争力。

```text
FLA                 0.01433 ms
TileOps k32,s1,t128 0.01298 ms
TileOps latency_vs_fla = 0.906x
```

   这说明当前 TileOps kernel 的主要问题更偏向 small-B / B=1 场景，而不是所有 decode shape 都落后。

4. `k_tile=64,num_stages=1` 是一个重要的 correctness failure。

```text
latency = 0.00793 ms
o_max_abs = 0.39569
state_max_abs = 9.76e-04
```

   这个点的 state error 仍在 bf16 量级，但 output 明显错误，说明问题可能出在 `S@q` / output path、accumulator slicing、或某个 k_tile=64 下的 layout/accumulator 使用，而不是 state update 本身。

5. 本地 TileOps default op 当前仍因 `num_stages=2` layout inference 编译失败。

   注意这和 GitHub Actions main 上的 benchmark 表不同；Actions run 是 `main@adbb005...`，而当前本地 workspace 有实验修改。后续若要对齐 upstream/CI main，需要在 clean checkout 上复测 default op。

## 3. NCU 补证

这轮随后补跑了 NCU basic profile。`restart002` 是 compile failure，没有 kernel 可 profile；其他所有可运行 variant 都已生成 NCU 报告。

```text
profiles/ncu_restart001_010/
notes/restart001_010_ncu_summary.md
```

最重要的 NCU 结论：

```text
B=1, DK=DV=128:
    FLA grid     = 512 blocks, block=32,  waves/SM=0.14, duration=5.67 us
    TileOps grid = 32 blocks,  block=256, waves/SM=0.06, duration=12.47 us

B=8, DK=DV=128:
    FLA grid     = 4096 blocks, duration=15.14 us
    TileOps grid = 256 blocks,  duration=14.44 us
```

这说明 B=1 的主要问题不是单纯 `k_tile/threads`，而是 small-B grid decomposition / available parallelism。B=8 追上 FLA，也支持这个判断。

## 4. 决策

本轮十轮加 NCU 后，AKO 的下一步不应继续盲扫 `k_tile/threads`。优先级应改成：

```text
P0. 保留 k32,s1,t128 作为正确 candidate。

P1. 设计 B=1 split-state / value-tile parallelism:
    目标是让 TileOps grid 不再只有 32 blocks。

P2. 参考 FLA 的 finer-grained value tile decomposition:
    参考其 grid 组织，不绑定其完整实现。

P3. 隔离 k64 correctness failure:
    restart005 的 state 对、output 错，优先查 S@q / output path。

P4. 隔离 num_stages>1 compile failure:
    这是默认 op 和 multi-buffer/pipeline 方向的前置 blocker。
```

## 5. 下一轮建议

下一轮十个 variant 不建议再做普通 config sweep，而应围绕 NCU 暴露的证据缺口展开：

```text
1. B=1 split-state/value-tile prototype A
2. B=1 split-state/value-tile prototype B
3. NCU prototype A
4. NCU prototype B
5. dump/codegen TileOps B=1 k32,s1,t128
6. dump/codegen FLA B=1 reference kernel shape
7. minimal check k64 output failure, isolate S@q
8. k64 variant with split S@k/S@q if feasible
9. minimal repro num_stages=2 compile failure
10. local clean-main default op replay, to reconcile Actions vs current workspace
```
