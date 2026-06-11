# Reproduce And Resume

This note describes how to resume the TileOps AKO tuning work from this public
repo in a fresh session.

## Repos

Use two checkouts:

```text
tileops-tune-linear-attention
    Public notes, workflow state, script snapshots, and lightweight artifacts.

TileOPs
    Active development checkout where kernels are edited and benchmarks run.
```

Expected paths in earlier runs:

```text
notes repo: /home/ga/tileops-tune-linear-attention
TileOps repo: /home/ga/TileOPs
```

## Environment

The recorded H200 runs used:

```text
docker image:
    tileops-runner-sshd:nightly-tl019-fullstack-no-tileops-ldfix-registered-tmux

GPU:
    GPU1

common env:
    TILELANG_CLEANUP_TEMP_FILES=1
    PYTHONPATH=/workspace/TileOPs
```

Typical container skeleton:

```bash
docker run --rm --gpus '"device=1"' --ipc=host \
  --ulimit memlock=-1 --ulimit stack=67108864 \
  -e TILELANG_CLEANUP_TEMP_FILES=1 \
  -e PYTHONPATH=/workspace/TileOPs \
  -v /home/ga/TileOPs:/workspace/TileOPs \
  -v /home/ga/tileops-tune-linear-attention:/workspace/tune-notes \
  -w /workspace/TileOPs \
  tileops-runner-sshd:nightly-tl019-fullstack-no-tileops-ldfix-registered-tmux \
  /bin/bash
```

## GDN Decode Strict AKO Loop

Read these first:

```text
docs/gdn-decode/serial_ako_protocol.md
docs/gdn-decode/serial_ako_decision_log.md
docs/gdn-decode/fla_triton_reference_notes.md
artifacts/gdn-decode/README.md
```

Per round:

```text
1. Pick one hypothesis from the latest decision and NCU evidence.
2. Implement the minimal kernel / config / codegen change in TileOps.
3. Add one variant to the runner.
4. Run correctness + kernel-only latency.
5. If correctness passes, run NCU.
6. Decide accept / reject / debug based on correctness, benchmark, and NCU.
7. Append the decision log and copy lightweight artifacts back here.
```

Correctness + latency template:

```bash
python experiments/gated_deltanet_decode_ako/scripts/run_decode_ako_restart_ci_rounds.py \
  --variant-set serial \
  --variant-id serial094 \
  --output experiments/gated_deltanet_decode_ako/results/serial/serial094_ci.jsonl \
  --log experiments/gated_deltanet_decode_ako/notes/serial_ako_decision_log.md \
  --warmup 10 \
  --repeat 50 \
  --trials 3
```

NCU template:

```bash
ncu --profile-from-start off --target-processes all --set basic \
  --export experiments/gated_deltanet_decode_ako/profiles/serial_user/serial094_basic \
  --force-overwrite \
  python experiments/gated_deltanet_decode_ako/scripts/profile_decode_ncu_variant.py \
    --variant-id serial094 \
    --metadata-output experiments/gated_deltanet_decode_ako/profiles/serial_user/serial094_basic_metadata.json \
    --profile-repeat 3
```

After the round, copy back:

```bash
cp experiments/gated_deltanet_decode_ako/results/serial/serial094_ci.jsonl \
  /workspace/tune-notes/artifacts/gdn-decode/results/serial/

cp experiments/gated_deltanet_decode_ako/profiles/serial_user/serial094_basic_details.txt \
  experiments/gated_deltanet_decode_ako/profiles/serial_user/serial094_basic_metadata.json \
  /workspace/tune-notes/artifacts/gdn-decode/profiles/serial_user/
```

Do not commit raw `.ncu-rep` files unless there is a specific reason.

## DeepWiki Consult Gate

DeepWiki is optional evidence generation, not the decision maker. Use it when
NCU points at TileLang DSL, lowering, layout annotation, register allocation, or
pipeline semantics that are unclear.

Use a timeout:

```bash
curl --connect-timeout 5 --max-time 30 --retry 1 --retry-delay 2 \
  -sS \
  -H 'Content-Type: application/json' \
  -H 'Accept: application/json, text/event-stream' \
  -X POST https://mcp.deepwiki.com/mcp \
  --data @deepwiki_question.json
```

If the request times out twice, mark Consult unavailable and continue from local
source, NCU, and existing notes.

## GQA Decode Dispatch Work

Read:

```text
docs/gqa-decode/gqa_decode_microbenchmark_report.md
docs/gqa-decode/gqa_decode_ako_experience_report.md
docs/gqa-decode/gqa_decode_policy_modeling_plan.md
```

Representative benchmark command:

```bash
python -m benchmarks.ops.attention.bench_gqa_decode_policy_microbench \
  --scenarios llama4_g5_hkv8,qwen35_g8_hkv2 \
  --b-list 1 \
  --s-list 4096,8192,16384,32768,65536,131072 \
  --splits 16,32 \
  --block-n-list 128 \
  --backends tileops_split,tileops_ws \
  --output results/gqa_decode_policy_microbench_perf.jsonl
```

Correctness spot-check command:

```bash
python -m benchmarks.ops.attention.bench_gqa_decode_policy_microbench \
  --scenarios llama4_g5_hkv8,qwen35_g8_hkv2 \
  --b-list 1 \
  --s-list 4096,8192,32768 \
  --splits 16,32 \
  --block-n-list 128 \
  --backends tileops_split,tileops_ws \
  --n-warmup 1 \
  --n-repeat 5 \
  --n-trials 1 \
  --check \
  --output results/gqa_decode_policy_microbench_check.jsonl
```

The GQA conclusion to preserve is that the main gain was dispatch-policy
selection, especially Qwen split=32, not a better non-WS kernel body.

