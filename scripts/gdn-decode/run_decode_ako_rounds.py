#!/usr/bin/env python3
"""Run the first AKO-style rounds for Gated DeltaNet decode.

This script intentionally starts with config/numerical variants before touching
the kernel body. Each variant records correctness, latency, and a decision.
"""

from __future__ import annotations

import argparse
import json
import os
import time
import traceback
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch

from benchmarks.benchmark_base import bench_kernel
from tileops.kernels.gated_deltanet_recurrence import (
    GatedDeltaNetDecodeFP32Kernel,
    GatedDeltaNetDecodeKernel,
)


@dataclass(frozen=True)
class Variant:
    variant_id: str
    family: str
    dtype: str
    batch: int
    heads: int
    dim_k: int
    dim_v: int
    config: dict[str, int]
    hypothesis: str
    expected: str


def torch_dtype(dtype: str) -> torch.dtype:
    return {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }[dtype]


def gpu_metadata() -> dict[str, Any]:
    if not torch.cuda.is_available():
        return {"cuda_available": False}
    device = torch.cuda.current_device()
    return {
        "cuda_available": True,
        "torch_current_device": device,
        "torch_device_name": torch.cuda.get_device_name(device),
        "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "NVIDIA_VISIBLE_DEVICES": os.environ.get("NVIDIA_VISIBLE_DEVICES"),
    }


def make_inputs(
    batch: int,
    heads: int,
    dim_k: int,
    dim_v: int,
    dtype: torch.dtype,
    distribution: str,
    seed: int,
) -> tuple[torch.Tensor, ...]:
    gen = torch.Generator(device="cuda")
    gen.manual_seed(seed)
    q = torch.randn(batch, heads, dim_k, device="cuda", dtype=dtype, generator=gen) * 0.1
    k = torch.randn(batch, heads, dim_k, device="cuda", dtype=dtype, generator=gen) * 0.1
    v = torch.randn(batch, heads, dim_v, device="cuda", dtype=dtype, generator=gen) * 0.1
    state = torch.randn(batch, heads, dim_k, dim_v, device="cuda", dtype=dtype, generator=gen) * 0.1

    if distribution == "default":
        g = -torch.rand(batch, heads, device="cuda", dtype=dtype, generator=gen)
        beta = torch.rand(batch, heads, device="cuda", dtype=dtype, generator=gen) * 0.5
    elif distribution == "slow_decay":
        g = -torch.rand(batch, heads, device="cuda", dtype=dtype, generator=gen) * 0.01
        beta = torch.rand(batch, heads, device="cuda", dtype=dtype, generator=gen) * 0.5
    elif distribution == "beta_edge":
        g = -torch.rand(batch, heads, device="cuda", dtype=dtype, generator=gen)
        beta = torch.full((batch, heads), 0.95, device="cuda", dtype=dtype)
    else:
        raise ValueError(f"unknown distribution: {distribution}")
    return q, k, v, g, beta, state


def reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    state: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    qf, kf, vf = q.float(), k.float(), v.float()
    gf, betaf, sf = g.float(), beta.float(), state.float()

    alpha = torch.exp(gf)
    old_val = torch.einsum("bhkv,bhk->bhv", sf, kf)
    v_new = betaf.unsqueeze(-1) * vf - alpha.unsqueeze(-1) * betaf.unsqueeze(-1) * old_val
    o_inter = alpha.unsqueeze(-1) * torch.einsum("bhkv,bhk->bhv", sf, qf)
    qk_dot = torch.einsum("bhk,bhk->bh", qf, kf).unsqueeze(-1)
    o = o_inter + qk_dot * v_new
    new_state = alpha.unsqueeze(-1).unsqueeze(-1) * sf + kf.unsqueeze(-1) * v_new.unsqueeze(-2)
    return o, new_state


def make_kernel(v: Variant):
    if v.dtype == "float32":
        return GatedDeltaNetDecodeFP32Kernel(
            v.batch,
            v.heads,
            v.dim_k,
            v.dim_v,
            dtype="float32",
            config=v.config,
        )
    return GatedDeltaNetDecodeKernel(
        v.batch,
        v.heads,
        v.dim_k,
        v.dim_v,
        dtype=v.dtype,
        config=v.config,
    )


def max_errors(
    got: tuple[torch.Tensor, torch.Tensor],
    ref: tuple[torch.Tensor, torch.Tensor],
) -> dict[str, float]:
    o, s = got
    ro, rs = ref
    o_abs = (o.float() - ro.float()).abs()
    s_abs = (s.float() - rs.float()).abs()
    o_rel = o_abs / ro.float().abs().clamp_min(1e-6)
    s_rel = s_abs / rs.float().abs().clamp_min(1e-6)
    return {
        "o_max_abs": float(o_abs.max().item()),
        "o_max_rel": float(o_rel.max().item()),
        "state_max_abs": float(s_abs.max().item()),
        "state_max_rel": float(s_rel.max().item()),
    }


def passes_correctness(dtype: str, errors: dict[str, float]) -> bool:
    if dtype == "float32":
        atol, rtol = 5e-4, 5e-4
    elif dtype == "bfloat16":
        atol, rtol = 2e-2, 2e-2
    else:
        atol, rtol = 1e-2, 1e-2
    return (
        errors["o_max_abs"] <= atol
        or errors["o_max_rel"] <= rtol
    ) and (
        errors["state_max_abs"] <= atol
        or errors["state_max_rel"] <= rtol
    )


def bench_ci_kernel_ms(fn, args: tuple[Any, ...], warmup: int, repeat: int, trials: int) -> dict[str, Any]:
    latency_ms = bench_kernel(
        fn,
        args=args,
        n_warmup=warmup,
        n_repeat=repeat,
        n_trials=trials,
    )
    return {
        "method": "BenchmarkBase.bench_kernel",
        "timing": "CUPTI kernel-only with CUDA-event fallback",
        "l2_flush": True,
        "input_clone_pool": True,
        "warmup": warmup,
        "repeat": repeat,
        "trials": trials,
        "latency_ms": float(latency_ms),
    }


def variants() -> list[Variant]:
    base = {"num_stages": 2, "threads": 128, "k_tile": 16}
    return [
        Variant("iter001", "numerical", "float32", 1, 4, 64, 64, base, "Validate fp32 debug path.", "fp32 should pass correctness."),
        Variant("iter002", "numerical", "bfloat16", 1, 4, 64, 64, base, "Check bf16 default correctness gate.", "bf16 may expose current low-precision issue."),
        Variant("iter003", "config", "bfloat16", 1, 32, 128, 128, base, "Baseline bf16 default config.", "Establish default latency/correctness."),
        Variant("iter004", "config", "bfloat16", 1, 32, 128, 128, {"num_stages": 2, "threads": 128, "k_tile": 32}, "Increase k_tile to reduce loop count.", "May improve latency if occupancy remains acceptable."),
        Variant("iter005", "config", "bfloat16", 1, 32, 128, 128, {"num_stages": 2, "threads": 128, "k_tile": 64}, "Increase k_tile further.", "Tests shared/register pressure vs fewer tiles."),
        Variant("iter006", "config", "bfloat16", 1, 32, 128, 128, {"num_stages": 3, "threads": 128, "k_tile": 16}, "Add pipeline stage at k_tile=16.", "May improve prefetch overlap."),
        Variant("iter007", "config", "bfloat16", 1, 32, 128, 128, {"num_stages": 3, "threads": 128, "k_tile": 32}, "Add pipeline stage at k_tile=32.", "Tests overlap vs resource pressure."),
        Variant("iter008", "config", "bfloat16", 1, 32, 128, 128, {"num_stages": 1, "threads": 128, "k_tile": 32}, "Reduce pipeline staging.", "Can win if staging overhead dominates."),
        Variant("iter009", "config", "bfloat16", 1, 32, 128, 128, {"num_stages": 2, "threads": 256, "k_tile": 16}, "Increase threads at default k_tile.", "May improve parallel loops or hurt occupancy."),
        Variant("iter010", "config", "bfloat16", 1, 32, 128, 128, {"num_stages": 2, "threads": 256, "k_tile": 32}, "Increase threads at k_tile=32.", "Tests best candidate with more threads."),
    ]


def decision(v: Variant, correct: bool, latency: dict[str, float] | None, errors: dict[str, float]) -> str:
    if not correct:
        return "reject_for_correctness" if v.dtype == "float32" else "profile_only_blocked_by_correctness"
    if latency is None:
        return "defer"
    return "candidate" if v.variant_id not in {"iter001", "iter002"} else "keep_as_baseline"


def append_log(path: Path, record: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(f"\n## {record['variant_id']} {record['decision']}\n\n")
        f.write("```text\n")
        f.write(f"family: {record['family']}\n")
        f.write(f"dtype: {record['dtype']}\n")
        f.write(f"shape: B={record['batch']}, H={record['heads']}, DK={record['dim_k']}, DV={record['dim_v']}\n")
        f.write(f"config: {record['config']}\n")
        f.write(f"hypothesis: {record['hypothesis']}\n")
        f.write(f"gpu: {record.get('gpu')}\n")
        f.write(f"correct: {record['correct']}\n")
        f.write(f"errors: {record['errors']}\n")
        f.write(f"latency: {record.get('latency')}\n")
        if record.get("error"):
            f.write(f"error: {record['error']}\n")
        f.write(f"decision: {record['decision']}\n")
        f.write("```\n")


def failure_record(v: Variant, run_id: str, stage: str, exc: BaseException, gpu: dict[str, Any]) -> dict[str, Any]:
    return {
        "run_id": run_id,
        "gpu": gpu,
        **asdict(v),
        "correct": False,
        "errors": {},
        "latency": None,
        "error_stage": stage,
        "error": f"{type(exc).__name__}: {exc}",
        "traceback_tail": traceback.format_exc().splitlines()[-12:],
        "decision": f"reject_{stage}",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeat", type=int, default=20)
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.log.parent.mkdir(parents=True, exist_ok=True)

    run_id = time.strftime("%Y%m%d_%H%M%S")
    gpu = gpu_metadata()
    with args.output.open("w", encoding="utf-8") as out:
        for idx, v in enumerate(variants()):
            try:
                td = torch_dtype(v.dtype)
                inputs = make_inputs(v.batch, v.heads, v.dim_k, v.dim_v, td, "default", args.seed + idx)
                ref = reference(*inputs)
                try:
                    kernel = make_kernel(v)
                except BaseException as exc:
                    rec = failure_record(v, run_id, "compile", exc, gpu)
                    out.write(json.dumps(rec, sort_keys=True) + "\n")
                    out.flush()
                    append_log(args.log, rec)
                    print(json.dumps(rec, sort_keys=True))
                    continue
                try:
                    with torch.no_grad():
                        got = kernel(*inputs)
                    torch.cuda.synchronize()
                except BaseException as exc:
                    rec = failure_record(v, run_id, "runtime", exc, gpu)
                    out.write(json.dumps(rec, sort_keys=True) + "\n")
                    out.flush()
                    append_log(args.log, rec)
                    print(json.dumps(rec, sort_keys=True))
                    continue
                errors = max_errors(got, ref)
                correct = passes_correctness(v.dtype, errors)
                latency = bench_ci_kernel_ms(kernel, inputs, args.warmup, args.repeat, args.trials)
                rec = {
                    "run_id": run_id,
                    "gpu": gpu,
                    **asdict(v),
                    "correct": correct,
                    "errors": errors,
                    "latency": latency,
                }
                rec["decision"] = decision(v, correct, latency, errors)
            except BaseException as exc:
                rec = failure_record(v, run_id, "runner", exc, gpu)
            out.write(json.dumps(rec, sort_keys=True) + "\n")
            out.flush()
            append_log(args.log, rec)
            print(json.dumps(rec, sort_keys=True))


if __name__ == "__main__":
    main()
