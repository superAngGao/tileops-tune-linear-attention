# Script Snapshots

This directory stores lightweight script snapshots from the TileOps experiment
workspace. They are meant to make the AKO workflow recoverable from this public
repo, but the scripts still expect a TileOps checkout with the relevant kernel
classes available on `PYTHONPATH`.

## GDN Decode

- `gdn-decode/run_decode_ako_rounds.py`
  Initial GDN decode AKO / prefilter runner.

- `gdn-decode/run_decode_ako_restart_ci_rounds.py`
  Main serial AKO runner used for correctness and kernel-only CI-style latency.
  This is the primary script to extend when adding new GDN decode variants.

- `gdn-decode/profile_decode_ncu_variant.py`
  Single-variant NCU target. It imports the variant definitions from
  `run_decode_ako_restart_ci_rounds.py`, checks correctness, warms up, then
  brackets the profiled region with CUDA profiler start/stop.

## Usage Model

The cleanest way to resume tuning is:

1. Clone this repo for notes, artifacts, and workflow state.
2. Clone or update TileOps separately.
3. Copy or sync the relevant script into the matching TileOps experiment path,
   or run it from this repo with `PYTHONPATH` pointing at the TileOps checkout.
4. Add exactly one new variant per strict AKO round.
5. Run correctness/latency first; if it passes, run NCU and append the decision
   to `docs/gdn-decode/serial_ako_decision_log.md`.

