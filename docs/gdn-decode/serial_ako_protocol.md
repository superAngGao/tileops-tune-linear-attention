# GDN Decode Serial AKO Protocol

日期：2026-06-10

本文件记录后续 GDN decode kernel 优化的严格 AKO 执行方式。此前一次性生成并测试多个候选的做法，只能算 config / design prefilter，不能算严格 AKO loop。

## 1. 单轮闭环

每一轮只允许推进一个新的 kernel variant。

```text
1. Hypothesis
   写清本轮要验证的单一假设。

2. Implementation
   只做服务于该假设的最小代码改动。

3. Correctness / compile
   先跑 compile smoke 和 single-step correctness。

4. NCU gate
   如果 correctness 通过，立即跑 NCU。
   如果 correctness 失败但 kernel 可以运行，可以跑 NCU 作为诊断证据；
   但它不能进入 performance candidate。
   如果 compile failure，则记录 failure，跳过 NCU。

5. Consult gate
   如果 NCU 指向 TileLang DSL / lowering / pass config / layout annotation
   等机制性问题，先查询 DeepWiki MCP / official docs / source。
   查询结果只能生成 hypothesis，不能直接作为 decision。

6. Decision
   先读 NCU，再决定：
      accept candidate
      reject
      debug correctness
      design next variant

7. Next-round design
   下一轮 variant 必须引用上一轮 NCU / correctness / DeepWiki 查询证据。
```

核心约束：

```text
不能先固定十个 variant 再统一 benchmark / NCU。
不能只根据 latency 决定下一轮。
不能把 batch sweep 说成 AKO 十轮。
不能让 DeepWiki 直接替代实验 decision。
```

## 2. DeepWiki Consult

DeepWiki MCP 通路已验证可用：

```text
server:
    https://mcp.deepwiki.com/mcp

repo:
    tile-ai/tilelang

tools:
    read_wiki_structure
    read_wiki_contents
    ask_question

verified:
    2026-06-11
```

官方 DeepWiki MCP 当前没有暴露 Deep Research 开关：

```text
tools/list verified:
    read_wiki_structure(repoName)
    read_wiki_contents(repoName)
    ask_question(repoName, question)

not available in official MCP schema:
    deep_research
    mode
    research
    long_running_task
```

因此 AKO 自动流程只使用官方 `ask_question` 的普通 Q&A 能力。
如果需要更深的研究，使用本地扩展流程模拟：

```text
read_wiki_structure
read_wiki_contents
ask_question with a precise NCU/codegen prompt
local source grep
optional web/community question
```

AKO 中使用 DeepWiki 的触发条件：

```text
1. NCU 或 codegen 暴露出 TileLang 使用细节不清楚：
      registers/thread
      local spill
      fragment layout
      pass config
      T.copy / T.Pipelined lowering
      layout annotation

2. 当前实验结果无法仅靠 benchmark/NCU 判定下一轮最小改动。

3. 需要确认某个 TileLang API 是否存在、语义是什么、是否推荐用于当前场景。
```

DeepWiki 查询必须设置 timeout，避免网络或远端服务问题阻塞 AKO：

```text
timeout policy:
    connect timeout: 5s
    total request timeout: 30s
    max attempts: 2

fallback:
    如果两次 timeout / network error / non-2xx response，
    本轮 Consult 标记为 unavailable。
    继续使用 local docs / source grep / existing NCU evidence 设计下一轮，
    不因为 DeepWiki 不可用停止 AKO。

decision rule:
    DeepWiki timeout 不是 blocked。
    DeepWiki 只负责生成 hypothesis；最终 decision 仍由 correctness / benchmark / NCU 决定。
```

命令行调用模板：

```bash
curl --connect-timeout 5 --max-time 30 --retry 1 --retry-delay 2 \
  -sS \
  -H 'Content-Type: application/json' \
  -H 'Accept: application/json, text/event-stream' \
  -X POST https://mcp.deepwiki.com/mcp \
  --data @deepwiki_question.json
```

固定查询模板：

```text
Question:
    In TileLang, for <kernel pattern>, NCU shows <metric>.
    We tried <variants>.
    What TileLang API / layout annotation / pass config / lowering behavior
    is relevant, and what minimal variant should we test next?

Required output:
    concrete API names
    expected codegen / NCU effect
    caveats or likely failure modes
```

本次验证查询得到的有效反馈：

```text
question:
    How does T.alloc_fragment map to registers/local memory for a live
    [128, 8] float32 tile, and how can per-thread register pressure be reduced?

DeepWiki answer summary:
    T.alloc_fragment uses local.fragment scope and is intended for register-level data.
    Fragment layout describes thread ownership of logical tensor elements.
    LayoutInference estimates register count for fragments.
    T.annotate_min_blocks_per_sm(n) can influence generated __launch_bounds__
    via minBlocksPerMultiprocessor, encouraging lower register usage at the
    possible cost of spilling.
```

因此下一类可验证 hypothesis：

```text
Add T.annotate_min_blocks_per_sm(n) to the best single-pass TileLang variant.
Expected:
    generated CUDA __launch_bounds__(threads, n)
    NCU regs/thread may drop
    latency only improves if occupancy gain beats spill/local-memory cost
```

## 3. 执行命令

单点 correctness + kernel-only benchmark：

```bash
python experiments/gated_deltanet_decode_ako/scripts/run_decode_ako_restart_ci_rounds.py \
  --variant-set restart011_020 \
  --variant-id restart013 \
  --output experiments/gated_deltanet_decode_ako/results/serial_round.jsonl \
  --log experiments/gated_deltanet_decode_ako/notes/serial_ako_log.md \
  --warmup 10 \
  --repeat 50 \
  --trials 3
```

单点 NCU：

```bash
ncu --profile-from-start off --target-processes all --set basic \
  --export experiments/gated_deltanet_decode_ako/profiles/serial/restart013_basic \
  --force-overwrite \
  python experiments/gated_deltanet_decode_ako/scripts/profile_decode_ncu_variant.py \
    --variant-id restart013 \
    --metadata-output experiments/gated_deltanet_decode_ako/profiles/serial/restart013_basic_metadata.json \
    --profile-repeat 3
```

## 4. 当前严格下一步

`restart011-020` 已经产生数据，但它是 pilot batch，不作为严格 AKO 十轮计数。

可以从其中抽取一个已完成的点作为新的 serial 起点：

```text
restart013:
    hypothesis: B=1 value split from 32 CTAs to 128 CTAs.
    correctness: pass.
    latency: 0.00949 ms, faster than previous non-vsplit k32 but still 2.06x FLA.
    NCU: grid=128, block=256, waves/SM=0.16, achieved occupancy=9.57%.

serial decision:
    value split improves grid parallelism but does not solve per-CTA overhead;
    v_tile=16 would increase grid further but currently fails TensorCore lowering.

next serial variant should be derived from this NCU evidence, not from a prewritten sweep.
```
