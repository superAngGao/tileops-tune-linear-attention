# FLA Triton Reference Notes for Gated DeltaNet Decode

日期：2026-06-10

目的：记录 nightly docker 中 FLA `fused_recurrent_gated_delta_rule` / gated delta decode 相关 Triton 写法，作为 TileOps GDN decode kernel-internal AKO 的设计参考。

原则：

```text
1. FLA Triton 代码只作为设计参考，不直接照搬。
2. 不要求每个 TileOps variant 都对应一条 FLA reference。
3. 参考 FLA 的目的不是复刻 FLA，而是理解已有实现的设计取舍。
4. 允许并鼓励 FLA-divergent / FLA-agnostic 方向，只要它们有 benchmark、
   NCU、codegen 和 correctness 证据支持。
5. 每条被引用的 FLA 参考必须写清：
   source file / function
   相关代码片段位置
   对应 TileOps kernel 阶段
   可能迁移的思想
   correctness / layout 风险
6. 优化结论必须回到 TileOps benchmark + NCU + correctness。
```

待查方向：

```text
1. program_id 如何映射 B/H/D tiles；
2. state read/write 是否分 tile；
3. S@k 和 S@q 是否融合；
4. q.k、v_new、state update 的顺序；
5. bf16/fp32 accumulation 路径；
6. mask/guard 对非整齐 DK/DV 的处理方式；
7. 是否存在可迁移到 TileLang 的 layout 或 pipeline 设计。
```
