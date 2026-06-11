# GDN Decode AKO Restart001-010 NCU Summary

日期：2026-06-10

这是对 `restart001-010` 的 NCU 补证。本次修正后，AKO 每个可运行 variant 都需要 NCU；compile failure 没有 kernel 可 profile，只记录为 NCU skipped。

原始 profile：

```text
profiles/ncu_restart001_010/*.ncu-rep
profiles/ncu_restart001_010/*_basic_details.txt
profiles/ncu_restart001_010/ncu_basic_summary.csv
profiles/ncu_restart001_010/ncu_basic_summary.json
```

NCU 口径：

```text
ncu --profile-from-start off --target-processes all --set basic
profile region: cudaProfilerStart/Stop
profile_repeat=3
GPU: NVIDIA H200
device request: docker --gpus '"device=1"'
```

`restart002` 是 default op compile failure，因此没有 NCU。

## 1. NCU 表

| Iter | Backend | Shape | Config | Correct | Duration | Grid | Block | Waves/SM | Achieved Occ | SM Thr | Mem Thr | DRAM Thr | Regs |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| restart001 | FLA | B=1,DK=DV=128 | T=1 | pass | 5.67 us | 512 | 32 | 0.14 | 5.88% | 8.29% | 21.97% | 3.93% | 72 |
| restart003 | TileOps | B=1,DK=DV=128 | k16,s1,t128 | pass | 16.76 us | 32 | 256 | 0.05 | 9.78% | 2.11% | 2.73% | 1.33% | 44 |
| restart004 | TileOps | B=1,DK=DV=128 | k32,s1,t128 | pass | 12.47 us | 32 | 256 | 0.06 | 9.32% | 2.68% | 3.33% | 1.79% | 60 |
| restart005 | TileOps | B=1,DK=DV=128 | k64,s1,t128 | fail output | 10.09 us | 32 | 256 | 0.08 | 8.72% | 3.09% | 3.89% | 2.21% | 71 |
| restart006 | TileOps | B=1,DK=DV=128 | k32,s1,t256 | pass | 13.21 us | 32 | 512 | 0.12 | 18.15% | 4.01% | 4.98% | 1.68% | 48 |
| restart007 | FLA | B=8,DK=DV=128 | T=1 | pass | 15.14 us | 4096 | 32 | 1.11 | 33.84% | 24.95% | 60.13% | 12.18% | 72 |
| restart008 | TileOps | B=8,DK=DV=128 | k32,s1,t128 | pass | 14.44 us | 256 | 256 | 0.48 | 17.90% | 18.01% | 22.51% | 12.16% | 61 |
| restart009 | FLA | B=1,DK=DV=64 | T=1 | pass | 4.33 us | 256 | 32 | 0.06 | 2.99% | 4.09% | 8.99% | 1.35% | 56 |
| restart010 | TileOps | B=1,DK=DV=64 | k16,s1,t128 | pass | 9.32 us | 32 | 256 | 0.04 | 9.79% | 1.67% | 2.13% | 0.63% | 36 |

## 2. 解释

1. B=1 的主要差异是 grid decomposition / small-B parallelism。

```text
B=1, DK=DV=128:
    FLA grid    = 512 blocks, block=32,  waves/SM=0.14, duration=5.67 us
    TileOps grid = 32 blocks, block=256, waves/SM=0.06, duration=12.47 us
```

TileOps 的 block 更大，但 grid 只有 32 blocks，在 H200 132 SM 上无法形成足够 wave。FLA 按更细的 value/state tile 切出 512 blocks，因此在 B=1 下更能填满设备。

2. B=8 上 TileOps 追上 FLA，是因为 grid parallelism 变得足够大。

```text
B=8, DK=DV=128:
    FLA grid     = 4096 blocks, duration=15.14 us
    TileOps grid = 256 blocks,  duration=14.44 us
```

虽然 TileOps 的 achieved occupancy 和 throughput 仍低于 FLA，但单 kernel 做的工作组织不同，B=8 时它不再被 B=1 的极端 grid 不足主导。

3. `k_tile=64` 的 profile 解释了它为什么诱人但不能用。

```text
k64 duration = 10.09 us
k32 duration = 12.47 us
```

`k64` 确实降低了 kernel active time，但 output correctness 明显失败，而 state 仍基本正确。因此下一步应先定位 output path / `S@q` accumulation，而不是把它当作性能 candidate。

4. `threads=256` 提高 occupancy 但不提高最终性能。

```text
k32,t128 duration = 12.47 us, achieved occupancy = 9.32%
k32,t256 duration = 13.21 us, achieved occupancy = 18.15%
```

占用率提升没有转化为速度，说明当前瓶颈不是简单“多线程即可解决”。需要看代码生成、memory movement、以及 pass decomposition。

## 3. AKO 决策修正

本轮不能再称为“只靠 benchmark 的十轮”。修正后的 AKO 决策是：

```text
1. 每个能编译运行的 variant 必须有 NCU。
2. compile failure 是唯一可以跳过 NCU 的情况。
3. correctness failure 仍应 profile，除非 kernel 不能运行；
   restart005 就是例子：快但错，NCU 对定位有帮助。
4. 下一轮优化空间应优先围绕 B=1 grid decomposition / split-state / value-tile parallelism。
5. k64 output correctness failure 是另一个独立分支。
```

## 4. 下一轮方向

下一轮应从普通 config sweep 转向 kernel-internal / scheduling family：

```text
1. B=1 split-state / value-tile parallelism，让 TileOps grid 从 32 blocks 提升到 O(H * Vtiles)。
2. FLA-style value tile decomposition 参考，但不绑定 FLA 实现。
3. k64 output path isolation：分别验证 S@k、S@q、qk_dot、output store。
4. num_stages>1 layout inference minimal repro，解除 pipeline/multi-buffer blocker。
```
