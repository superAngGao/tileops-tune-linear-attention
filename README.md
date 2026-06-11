# TileOps Linear Attention Tuning Notes

This repository collects public notes from recent TileOps tuning experiments around
linear-attention-adjacent decode kernels and AKO-style optimization workflows.

The documents are research and engineering notes rather than a standalone codebase.
They record benchmark design, kernel/dispatch search spaces, correctness checks,
NCU-guided decisions, and retrospective conclusions.

It is also meant to be a resumable handoff repo: a fresh tuning session should be
able to read the workflow notes, inspect lightweight artifacts, and continue the
next AKO round in a TileOps checkout.

## Contents

### GQA Decode

- [AKO experience report](docs/gqa-decode/gqa_decode_ako_experience_report.md)
- [Microbenchmark report](docs/gqa-decode/gqa_decode_microbenchmark_report.md)
- [Dispatch policy modeling plan](docs/gqa-decode/gqa_decode_policy_modeling_plan.md)
- [Internal kernel AKO log](docs/gqa-decode/gqa_decode_internal_kernel_ako_log.md)
- [AKO-style tuning plan](docs/gqa-decode/gqa_decode_ako_style_tuning_plan.md)
- [Single-tile dispatch threshold notes](docs/gqa-decode/single_tile_dispatch_threshold.md)

### Gated DeltaNet Decode

- [Decode benchmark plan](docs/gdn-decode/decode_benchmark_plan.md)
- [Serial AKO protocol](docs/gdn-decode/serial_ako_protocol.md)
- [Serial AKO decision log](docs/gdn-decode/serial_ako_decision_log.md)
- [FLA Triton reference notes](docs/gdn-decode/fla_triton_reference_notes.md)
- [Initial iteration summary](docs/gdn-decode/iter001_010_summary.md)
- [Restart CI summary](docs/gdn-decode/restart001_010_ci_summary.md)
- [Restart NCU summary](docs/gdn-decode/restart001_010_ncu_summary.md)

### Reproduction And Artifacts

- [Resume guide](reproduce/README.md)
- [Script snapshots](scripts/README.md)
- [GDN decode artifacts](artifacts/gdn-decode/README.md)

## Scope

The current focus is on:

- using AKO as a disciplined loop for kernel and dispatch optimization;
- separating dispatch-policy gains from kernel-body gains;
- benchmarking against upstream TileOps and FLA/Triton references;
- making NCU evidence part of every serious kernel decision;
- preparing reusable methodology for future linear attention kernels.

## Notes

Some documents reference local experiment IDs, branches, PRs, and benchmark files from
the TileOps development workspace. Those references are preserved so the engineering
history remains traceable.

Raw NCU reports are not committed; only lightweight text summaries and metadata are
tracked. The scripts and commands in `reproduce/` describe how to regenerate them.
