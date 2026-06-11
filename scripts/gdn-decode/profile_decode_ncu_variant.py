#!/usr/bin/env python3
"""Target script for NCU profiling of one GDN decode AKO restart variant."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

try:
    from run_decode_ako_restart_ci_rounds import (
        bench_ci,
        make_callable,
        make_inputs,
        max_errors,
        passes_correctness,
        reference,
        variants,
    )
except ImportError:
    from experiments.gated_deltanet_decode_ako.scripts.run_decode_ako_restart_ci_rounds import (
        bench_ci,
        make_callable,
        make_inputs,
        max_errors,
        passes_correctness,
        reference,
        variants,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant-id", required=True)
    parser.add_argument("--metadata-output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260610)
    parser.add_argument("--profile-repeat", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=5)
    args = parser.parse_args()

    by_id = {v.variant_id: v for v in variants()}
    if args.variant_id not in by_id:
        raise ValueError(f"unknown variant id: {args.variant_id}")
    v = by_id[args.variant_id]
    idx = list(by_id).index(args.variant_id)

    record = {
        "variant_id": v.variant_id,
        "backend": v.backend,
        "shape": {
            "batch": v.batch,
            "heads": v.heads,
            "dim_k": v.dim_k,
            "dim_v": v.dim_v,
            "dtype": v.dtype,
        },
        "config": v.config,
        "profile_repeat": args.profile_repeat,
    }

    try:
        inputs = make_inputs(v, args.seed + idx)
        ref = reference(*inputs)
        fn, call_args = make_callable(v, inputs)

        with torch.no_grad():
            got = fn(*call_args) if call_args else fn()
        torch.cuda.synchronize()
        errors = max_errors(got, ref, v.backend)
        correct = passes_correctness(v.dtype, errors)

        for _ in range(args.warmup):
            with torch.no_grad():
                fn(*call_args) if call_args else fn()
        torch.cuda.synchronize()

        # The outer ncu process should use --profile-from-start off so only this
        # region is captured, not JIT compilation or warmup.
        torch.cuda.cudart().cudaProfilerStart()
        for _ in range(args.profile_repeat):
            with torch.no_grad():
                fn(*call_args) if call_args else fn()
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStop()

        quick_latency = bench_ci(fn, call_args, warmup=2, repeat=10, trials=1)
        record.update({
            "status": "profiled",
            "correct": correct,
            "errors": errors,
            "quick_latency": quick_latency,
        })
    except BaseException as exc:
        record.update({
            "status": "failed",
            "error_type": type(exc).__name__,
            "error": str(exc),
        })

    args.metadata_output.parent.mkdir(parents=True, exist_ok=True)
    args.metadata_output.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(record, sort_keys=True))
    if record["status"] != "profiled":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
