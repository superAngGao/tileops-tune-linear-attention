# Single-Tile Dispatch Threshold

This note summarizes the current dispatch intuition for the new
single-tile outer-scheduler variant:

- paired anchor: [\_test_ws_fa3_v2_persistent_anchor_causal.py](/home/ga/TileOPs/_test_ws_fa3_v2_persistent_anchor_causal.py)
- single-tile anchor: [\_test_ws_fa3_v2_persistent_anchor_causal_single_tile.py](/home/ga/TileOPs/_test_ws_fa3_v2_persistent_anchor_causal_single_tile.py)

The goal is not to claim that single-tile is already the final kernel. The
goal is to understand where it becomes a reasonable outer-scheduler choice for
future op dispatch.

## Benchmark sweep

Sources:

- [20260416_184431_anchor_single_tile_experiment.json](/home/ga/TileOPs/experiments/ws_kernel_evolution/data/20260416_184431_anchor_single_tile_experiment.json)
- [20260416_184612_anchor_single_tile_experiment_64k_256k.json](/home/ga/TileOPs/experiments/ws_kernel_evolution/data/20260416_184612_anchor_single_tile_experiment_64k_256k.json)
- [20260416_190139_anchor_single_tile_experiment_8k_16k.json](/home/ga/TileOPs/experiments/ws_kernel_evolution/data/20260416_190139_anchor_single_tile_experiment_8k_16k.json)

Observed:

- `4k`: `-22.26%`
- `8k`: `-9.89%`
- `16k`: `+0.53%`
- `32k`: `+6.24%`
- `64k`: `+2.36%`
- `128k`: `-0.68%`
- `256k`: `-0.08%`

Interpretation:

- `<= 8k`: the paired outer scheduler is clearly better
- `16k`: this is the practical crossover point; the two are almost tied
- `32k-64k`: single-tile gives a real positive signal
- `128k-256k`: single-tile stays competitive, but no longer produces a clean
  runtime win by itself

## L2 / memory-system picture

Source:

- [anchor_single_tile_l2_findings.md](/home/ga/TileOPs/experiments/ws_kernel_evolution/notes/anchor_single_tile_l2_findings.md)

Observed:

- `64k`, `128k`, and `256k` all show a more FA3-like cache signature under
  single-tile:
  - lower L2 miss rate
  - lower DRAM read
  - slightly higher L2 bytes
- `32k` is the outlier: it is faster, but not because of a clean locality win

Interpretation:

- switching the outer scheduler from paired-tile to single-tile does improve
  scheduler freedom and often improves cache behavior
- but that change alone is not sufficient to fully recover FA3's long-sequence
  advantage

## Dispatch intuition

The current data suggests two practical thresholds.

Conservative dispatch rule:

- keep the current paired anchor below `32k`
- only consider single-tile outer scheduling at `>= 32k`

Exploratory dispatch rule:

- allow single-tile to enter the candidate set at `16k`
- but treat `16k` itself as a tie / benchmarking region rather than a stable
  win

## Main takeaway

Single-tile outer scheduling is now best understood as:

- clearly wrong for small shapes
- plausibly better for medium-to-long shapes
- necessary, but not sufficient, for closing the residual long-sequence gap

So the updated design direction is:

1. use `single-tile` as the outer scheduler unit for long-sequence exploration
2. keep `paired` as the preferred small-shape path
3. focus the next stage of work on FA3-style dynamic issuance / section-aware
   global scheduling rather than more paired-tail prefetch tuning
