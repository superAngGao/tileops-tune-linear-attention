# GDN Decode Artifacts

This directory contains lightweight artifacts from the Gated DeltaNet decode
AKO work.

## Results

`results/` mirrors JSONL benchmark outputs from the local experiment workspace.
The most important stream is:

```text
results/serial/serial011_ci.jsonl ... serial093_ci.jsonl
```

Each record includes:

- `variant_id`
- backend and shape
- kernel config
- correctness status and max errors
- GPU metadata
- kernel-only latency summary
- hypothesis / expected behavior

The current best stable family is documented in
`docs/gdn-decode/serial_ako_decision_log.md`. As of `serial093`, the best
configuration remains the `serial067` family:

```text
backend: tileops_raw_cuda_flastyle_kernel
raw_algo: 9
raw_group_size: 2
raw_maxrregcount: 146
threads: 32
unroll_mode: 64
v_tile: 16
shape: B=1, H=32, K=128, V=128, bf16
best observed latency: about 0.00380 ms on H200 GPU1
```

## NCU Summaries

`profiles/` contains exported text summaries and metadata JSON for NCU runs.
The raw `.ncu-rep` files are intentionally not committed.

For the current best family, the recurring NCU shape is:

```text
registers/thread: 104
duration: about 4.5-4.8 us in NCU
grid: 256 blocks x 32 threads
theoretical occupancy: 25%
achieved occupancy: about 3%
primary constraint: small grid and register-limited occupancy
```

Use these files to choose the next hypothesis, not as final proof. The decision
rule remains correctness + benchmark + NCU, in that order.

