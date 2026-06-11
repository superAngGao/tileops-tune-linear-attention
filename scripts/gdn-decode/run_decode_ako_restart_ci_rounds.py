#!/usr/bin/env python3
"""Restart GDN decode AKO rounds with CI-compatible benchmark timing."""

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
    GatedDeltaNetDecodeFlaStyleFormulaTwoPassKernel,
    GatedDeltaNetDecodeFlaStyleFormulaTwoPassPipelinedKernel,
    GatedDeltaNetDecodeFlaStyleKernel,
    GatedDeltaNetDecodeFlaStyleGuardedKernel,
    GatedDeltaNetDecodeFlaStyleLayoutKernel,
    GatedDeltaNetDecodeFlaStyleMinBlocksKernel,
    GatedDeltaNetDecodeFlaStyleNativeFragKernel,
    GatedDeltaNetDecodeFlaStyleNoUnrollKernel,
    GatedDeltaNetDecodeFlaStyleRegCapKernel,
    GatedDeltaNetDecodeFlaStyleSharedNativeKernel,
    GatedDeltaNetDecodeFlaStyleSharedKernel,
    GatedDeltaNetDecodeFlaStyleTwoPassKernel,
    GatedDeltaNetDecodeKernel,
    GatedDeltaNetDecodeRawCudaFlaStyleKernel,
    GatedDeltaNetDecodeVSplitKernel,
)
from tileops.ops import GatedDeltaNetDecodeOp

try:
    from fla.ops.gated_delta_rule import fused_recurrent_gated_delta_rule
except ImportError:
    fused_recurrent_gated_delta_rule = None


@dataclass(frozen=True)
class Variant:
    variant_id: str
    family: str
    backend: str
    dtype: str
    batch: int
    heads: int
    dim_k: int
    dim_v: int
    config: dict[str, Any] | None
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


def make_inputs(v: Variant, seed: int) -> tuple[torch.Tensor, ...]:
    dtype = torch_dtype(v.dtype)
    gen = torch.Generator(device="cuda")
    gen.manual_seed(seed)
    q = torch.randn(v.batch, v.heads, v.dim_k, device="cuda", dtype=dtype, generator=gen) * 0.1
    k = torch.randn(v.batch, v.heads, v.dim_k, device="cuda", dtype=dtype, generator=gen) * 0.1
    val = torch.randn(v.batch, v.heads, v.dim_v, device="cuda", dtype=dtype, generator=gen) * 0.1
    g = -torch.rand(v.batch, v.heads, device="cuda", dtype=dtype, generator=gen)
    beta = torch.rand(v.batch, v.heads, device="cuda", dtype=dtype, generator=gen) * 0.5
    state = torch.randn(
        v.batch,
        v.heads,
        v.dim_k,
        v.dim_v,
        device="cuda",
        dtype=dtype,
        generator=gen,
    ) * 0.1
    return q, k, val, g, beta, state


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
    out = o_inter + qk_dot * v_new
    new_state = alpha.unsqueeze(-1).unsqueeze(-1) * sf + kf.unsqueeze(-1) * v_new.unsqueeze(-2)
    return out, new_state


def max_errors(
    got: tuple[torch.Tensor, torch.Tensor],
    ref: tuple[torch.Tensor, torch.Tensor],
    backend: str,
) -> dict[str, float]:
    out, state = got
    if backend == "fla":
        out = out[:, 0]
    ref_out, ref_state = ref
    out_abs = (out.float() - ref_out.float()).abs()
    state_abs = (state.float() - ref_state.float()).abs()
    out_rel = out_abs / ref_out.float().abs().clamp_min(1e-6)
    state_rel = state_abs / ref_state.float().abs().clamp_min(1e-6)
    return {
        "o_max_abs": float(out_abs.max().item()),
        "o_max_rel": float(out_rel.max().item()),
        "state_max_abs": float(state_abs.max().item()),
        "state_max_rel": float(state_rel.max().item()),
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


def make_callable(v: Variant, inputs: tuple[torch.Tensor, ...]):
    q, k, val, g, beta, state = inputs
    if v.backend == "tileops_kernel":
        if v.config is None:
            raise ValueError("tileops_kernel requires explicit config")
        kernel = GatedDeltaNetDecodeKernel(
            v.batch,
            v.heads,
            v.dim_k,
            v.dim_v,
            dtype=v.dtype,
            config=v.config,
        )
        return kernel, inputs
    if v.backend == "tileops_vsplit_kernel":
        if v.config is None:
            raise ValueError("tileops_vsplit_kernel requires explicit config")
        kernel = GatedDeltaNetDecodeVSplitKernel(
            v.batch,
            v.heads,
            v.dim_k,
            v.dim_v,
            dtype=v.dtype,
            config=v.config,
        )
        return kernel, inputs
    if v.backend == "tileops_raw_cuda_flastyle_kernel":
        if v.config is None:
            raise ValueError("tileops_raw_cuda_flastyle_kernel requires explicit config")
        kernel = GatedDeltaNetDecodeRawCudaFlaStyleKernel(
            v.batch,
            v.heads,
            v.dim_k,
            v.dim_v,
            dtype=v.dtype,
            config=v.config,
        )
        return kernel, inputs
    if v.backend == "tileops_flastyle_kernel":
        if v.config is None:
            raise ValueError("tileops_flastyle_kernel requires explicit config")
        kernel = GatedDeltaNetDecodeFlaStyleKernel(
            v.batch,
            v.heads,
            v.dim_k,
            v.dim_v,
            dtype=v.dtype,
            config=v.config,
        )
        return kernel, inputs
    if v.backend == "tileops_flastyle_minblocks_kernel":
        if v.config is None:
            raise ValueError("tileops_flastyle_minblocks_kernel requires explicit config")
        kernel = GatedDeltaNetDecodeFlaStyleMinBlocksKernel(
            v.batch,
            v.heads,
            v.dim_k,
            v.dim_v,
            dtype=v.dtype,
            config=v.config,
        )
        return kernel, inputs
    if v.backend == "tileops_flastyle_layout_kernel":
        if v.config is None:
            raise ValueError("tileops_flastyle_layout_kernel requires explicit config")
        kernel = GatedDeltaNetDecodeFlaStyleLayoutKernel(
            v.batch,
            v.heads,
            v.dim_k,
            v.dim_v,
            dtype=v.dtype,
            config=v.config,
        )
        return kernel, inputs
    if v.backend == "tileops_flastyle_guarded_kernel":
        if v.config is None:
            raise ValueError("tileops_flastyle_guarded_kernel requires explicit config")
        kernel = GatedDeltaNetDecodeFlaStyleGuardedKernel(
            v.batch,
            v.heads,
            v.dim_k,
            v.dim_v,
            dtype=v.dtype,
            config=v.config,
        )
        return kernel, inputs
    if v.backend == "tileops_flastyle_shared_kernel":
        if v.config is None:
            raise ValueError("tileops_flastyle_shared_kernel requires explicit config")
        kernel = GatedDeltaNetDecodeFlaStyleSharedKernel(
            v.batch,
            v.heads,
            v.dim_k,
            v.dim_v,
            dtype=v.dtype,
            config=v.config,
        )
        return kernel, inputs
    if v.backend == "tileops_flastyle_shared_native_kernel":
        if v.config is None:
            raise ValueError("tileops_flastyle_shared_native_kernel requires explicit config")
        kernel = GatedDeltaNetDecodeFlaStyleSharedNativeKernel(
            v.batch,
            v.heads,
            v.dim_k,
            v.dim_v,
            dtype=v.dtype,
            config=v.config,
        )
        return kernel, inputs
    if v.backend == "tileops_flastyle_nativefrag_kernel":
        if v.config is None:
            raise ValueError("tileops_flastyle_nativefrag_kernel requires explicit config")
        kernel = GatedDeltaNetDecodeFlaStyleNativeFragKernel(
            v.batch,
            v.heads,
            v.dim_k,
            v.dim_v,
            dtype=v.dtype,
            config=v.config,
        )
        return kernel, inputs
    if v.backend == "tileops_flastyle_nounroll_kernel":
        if v.config is None:
            raise ValueError("tileops_flastyle_nounroll_kernel requires explicit config")
        kernel = GatedDeltaNetDecodeFlaStyleNoUnrollKernel(
            v.batch,
            v.heads,
            v.dim_k,
            v.dim_v,
            dtype=v.dtype,
            config=v.config,
        )
        return kernel, inputs
    if v.backend == "tileops_flastyle_regcap_kernel":
        if v.config is None:
            raise ValueError("tileops_flastyle_regcap_kernel requires explicit config")
        kernel = GatedDeltaNetDecodeFlaStyleRegCapKernel(
            v.batch,
            v.heads,
            v.dim_k,
            v.dim_v,
            dtype=v.dtype,
            config=v.config,
        )
        return kernel, inputs
    if v.backend == "tileops_flastyle_twopass_kernel":
        if v.config is None:
            raise ValueError("tileops_flastyle_twopass_kernel requires explicit config")
        kernel = GatedDeltaNetDecodeFlaStyleTwoPassKernel(
            v.batch,
            v.heads,
            v.dim_k,
            v.dim_v,
            dtype=v.dtype,
            config=v.config,
        )
        return kernel, inputs
    if v.backend == "tileops_flastyle_formula_twopass_kernel":
        if v.config is None:
            raise ValueError("tileops_flastyle_formula_twopass_kernel requires explicit config")
        kernel = GatedDeltaNetDecodeFlaStyleFormulaTwoPassKernel(
            v.batch,
            v.heads,
            v.dim_k,
            v.dim_v,
            dtype=v.dtype,
            config=v.config,
        )
        return kernel, inputs
    if v.backend == "tileops_flastyle_formula_twopass_pipelined_kernel":
        if v.config is None:
            raise ValueError("tileops_flastyle_formula_twopass_pipelined_kernel requires explicit config")
        kernel = GatedDeltaNetDecodeFlaStyleFormulaTwoPassPipelinedKernel(
            v.batch,
            v.heads,
            v.dim_k,
            v.dim_v,
            dtype=v.dtype,
            config=v.config,
        )
        return kernel, inputs
    if v.backend == "tileops_default_op":
        op = GatedDeltaNetDecodeOp(
            v.batch,
            v.heads,
            v.dim_k,
            v.dim_v,
            dtype=torch_dtype(v.dtype),
        )
        return op, inputs
    if v.backend == "fla":
        if fused_recurrent_gated_delta_rule is None:
            raise RuntimeError("FLA is not importable")

        def call_fla() -> tuple[torch.Tensor, torch.Tensor]:
            return fused_recurrent_gated_delta_rule(
                q.unsqueeze(1),
                k.unsqueeze(1),
                val.unsqueeze(1),
                g=g.unsqueeze(1),
                beta=beta.unsqueeze(1),
                scale=1.0,
                initial_state=state.contiguous(),
                output_final_state=True,
            )

        return call_fla, ()
    raise ValueError(f"unknown backend: {v.backend}")


def bench_ci(fn, args: tuple[Any, ...], warmup: int, repeat: int, trials: int) -> dict[str, Any]:
    latency = bench_kernel(fn, args=args, n_warmup=warmup, n_repeat=repeat, n_trials=trials)
    return {
        "method": "BenchmarkBase.bench_kernel",
        "timing": "CUPTI kernel-only with CUDA-event fallback",
        "l2_flush": True,
        "input_clone_pool": bool(args),
        "warmup": warmup,
        "repeat": repeat,
        "trials": trials,
        "latency_ms": float(latency),
    }


def variants_restart001_010() -> list[Variant]:
    return [
        Variant(
            "restart001", "baseline", "fla", "bfloat16", 1, 32, 128, 128, None,
            "Establish FLA T=1 kernel-only baseline for the main serving point.",
            "This is the external target to beat.",
        ),
        Variant(
            "restart002", "baseline", "tileops_default_op", "bfloat16", 1, 32, 128, 128, None,
            "Measure current TileOps default op under the same contract.",
            "May fail locally if the default staged path hits layout inference.",
        ),
        Variant(
            "restart003", "config", "tileops_kernel", "bfloat16", 1, 32, 128, 128,
            {"k_tile": 16, "num_stages": 1, "threads": 128},
            "Use the compile-safe num_stages=1 path with smaller k_tile.",
            "May reduce shared/register pressure but increase loop count.",
        ),
        Variant(
            "restart004", "config", "tileops_kernel", "bfloat16", 1, 32, 128, 128,
            {"k_tile": 32, "num_stages": 1, "threads": 128},
            "Re-evaluate the previous candidate with CI-compatible timing.",
            "Expected to be correct but still behind FLA.",
        ),
        Variant(
            "restart005", "config", "tileops_kernel", "bfloat16", 1, 32, 128, 128,
            {"k_tile": 64, "num_stages": 1, "threads": 128},
            "Try larger k_tile without pipelined staging.",
            "May reduce loop overhead or increase resource pressure.",
        ),
        Variant(
            "restart006", "config", "tileops_kernel", "bfloat16", 1, 32, 128, 128,
            {"k_tile": 32, "num_stages": 1, "threads": 256},
            "Increase threads on the compile-safe candidate.",
            "May improve scalar loops or hurt occupancy.",
        ),
        Variant(
            "restart007", "baseline", "fla", "bfloat16", 8, 32, 128, 128, None,
            "Check whether the FLA advantage persists at B=8.",
            "Larger B may reduce launch/occupancy effects.",
        ),
        Variant(
            "restart008", "config", "tileops_kernel", "bfloat16", 8, 32, 128, 128,
            {"k_tile": 32, "num_stages": 1, "threads": 128},
            "Apply the compile-safe candidate to B=8.",
            "Tests whether TileOps catches up when grid parallelism is larger.",
        ),
        Variant(
            "restart009", "baseline", "fla", "bfloat16", 1, 32, 64, 64, None,
            "Establish FLA baseline for the smaller state point.",
            "Small state may expose fixed overhead and launch-sensitive behavior.",
        ),
        Variant(
            "restart010", "config", "tileops_kernel", "bfloat16", 1, 32, 64, 64,
            {"k_tile": 16, "num_stages": 1, "threads": 128},
            "Measure the compile-safe TileOps path on smaller state.",
            "Tests whether the gap worsens when state traffic is smaller.",
        ),
    ]


def variants_restart011_020() -> list[Variant]:
    return [
        Variant(
            "restart011", "baseline", "fla", "bfloat16", 1, 32, 128, 128, None,
            "Re-anchor FLA T=1 for the B=1 main serving point before value-split experiments.",
            "Provides the target for restart012-018.",
        ),
        Variant(
            "restart012", "vsplit", "tileops_vsplit_kernel", "bfloat16", 1, 32, 128, 128,
            {"k_tile": 32, "v_tile": 64, "num_stages": 1, "threads": 128},
            "Split each head into two value-column CTAs to increase B=1 grid from 32 to 64 blocks.",
            "May improve waves/SM with limited qk_dot recomputation overhead.",
        ),
        Variant(
            "restart013", "vsplit", "tileops_vsplit_kernel", "bfloat16", 1, 32, 128, 128,
            {"k_tile": 32, "v_tile": 32, "num_stages": 1, "threads": 128},
            "Split each head into four value-column CTAs to increase B=1 grid from 32 to 128 blocks.",
            "Should directly test the NCU grid-decomposition hypothesis.",
        ),
        Variant(
            "restart014", "vsplit", "tileops_vsplit_kernel", "bfloat16", 1, 32, 128, 128,
            {"k_tile": 32, "v_tile": 16, "num_stages": 1, "threads": 128},
            "Split each head into eight value-column CTAs to reach 256 blocks at B=1.",
            "May improve occupancy further but pays more qk_dot and q/k reload overhead.",
        ),
        Variant(
            "restart015", "vsplit", "tileops_vsplit_kernel", "bfloat16", 1, 32, 128, 128,
            {"k_tile": 16, "v_tile": 32, "num_stages": 1, "threads": 128},
            "Combine value-split with smaller k_tile to reduce per-CTA shared/register pressure.",
            "May help if v-split exposes resource pressure rather than pure grid shortage.",
        ),
        Variant(
            "restart016", "vsplit", "tileops_vsplit_kernel", "bfloat16", 1, 32, 128, 128,
            {"k_tile": 16, "v_tile": 16, "num_stages": 1, "threads": 128},
            "Use the highest tested B=1 CTA count with low k_tile pressure.",
            "Tests whether more blocks can compensate for extra recomputation.",
        ),
        Variant(
            "restart017", "vsplit", "tileops_vsplit_kernel", "bfloat16", 1, 32, 128, 128,
            {"k_tile": 64, "v_tile": 32, "num_stages": 1, "threads": 128},
            "Re-test the fast but incorrect k64 direction under value-split to isolate output-path behavior.",
            "Expected to clarify whether k64 failure is independent of full-DV accumulation.",
        ),
        Variant(
            "restart018", "vsplit", "tileops_vsplit_kernel", "bfloat16", 1, 32, 128, 128,
            {"k_tile": 32, "v_tile": 32, "num_stages": 1, "threads": 256},
            "Increase threads on the best value-split middle point.",
            "Checks whether split CTAs benefit from more parallel lanes or become overhead-bound.",
        ),
        Variant(
            "restart019", "baseline", "fla", "bfloat16", 8, 32, 128, 128, None,
            "Re-anchor FLA at B=8 where the default TileOps path was already competitive.",
            "Prevents optimizing only for B=1 while regressing larger decode batch.",
        ),
        Variant(
            "restart020", "vsplit", "tileops_vsplit_kernel", "bfloat16", 8, 32, 128, 128,
            {"k_tile": 32, "v_tile": 32, "num_stages": 1, "threads": 128},
            "Apply value-split to B=8 to check whether extra CTAs become redundant or harmful.",
            "Expected to be less useful than B=1 if existing grid parallelism is already enough.",
        ),
    ]


def variants_serial() -> list[Variant]:
    return [
        Variant(
            "serial001",
            "flastyle",
            "tileops_flastyle_kernel",
            "bfloat16",
            1,
            32,
            128,
            128,
            {"v_tile": 8, "threads": 32},
            "NCU restart013 showed value-split still uses 256-thread CTAs and only 128 blocks; FLA uses BV=8, num_warps=1, grid=512.",
            "If TileLang can lower the scalar small-BV form, NCU should show grid=512 and block close to 32, reducing the B=1 occupancy gap.",
        ),
        Variant(
            "serial002",
            "flastyle_shared",
            "tileops_flastyle_shared_kernel",
            "bfloat16",
            1,
            32,
            128,
            128,
            {"v_tile": 8, "threads": 32},
            "serial001 matched FLA grid/block but used 255 regs/thread vs FLA 72; move the [DK,Vtile] state tile from fragment/register to shared memory.",
            "NCU should show lower regs/thread; if shared-memory traffic is not too costly, latency should move closer to FLA.",
        ),
        Variant(
            "serial003",
            "flastyle",
            "tileops_flastyle_kernel",
            "bfloat16",
            1,
            32,
            128,
            128,
            {"v_tile": 4, "threads": 32},
            "serial002 showed shared memory reduces registers but hurts L1/latency; return to register storage and reduce v_tile from 8 to 4 to lower fragment footprint.",
            "NCU should show lower regs/thread than serial001 and grid=1024; it wins only if extra q/k reload and CTA count cost less than register pressure.",
        ),
        Variant(
            "serial004",
            "flastyle_twopass",
            "tileops_flastyle_twopass_kernel",
            "bfloat16",
            1,
            32,
            128,
            128,
            {"v_tile": 8, "threads": 32},
            "serial003 showed v_tile reduction did not reduce regs/thread; remove the [DK,Vtile] state fragment entirely and reread global state in pass 2.",
            "NCU should show much lower regs/thread. It wins if the added state read is cheaper than the serial001 register pressure.",
        ),
        Variant(
            "serial005",
            "flastyle_nativefrag",
            "tileops_flastyle_nativefrag_kernel",
            "bfloat16",
            1,
            32,
            128,
            128,
            {"v_tile": 8, "threads": 32},
            "serial004 proved rereading state is too slow; keep serial001 state reuse but store h_frag in native dtype to reduce register footprint.",
            "It is useful only if correctness remains within bf16 tolerance and NCU reduces regs/thread without the shared/global reread penalty.",
        ),
        Variant(
            "serial006",
            "flastyle",
            "tileops_flastyle_kernel",
            "bfloat16",
            1,
            32,
            128,
            128,
            {"v_tile": 8, "threads": 8},
            "codegen for serial001 showed four-way duplicate work from threadIdx.x & 7 with 32 threads; use 8 threads so each v lane maps to one thread.",
            "If TileLang allows an 8-thread CTA, latency should drop by removing duplicate per-lane work; NCU should show block=8 and no 32-thread duplication.",
        ),
        Variant(
            "serial007",
            "flastyle",
            "tileops_flastyle_kernel",
            "bfloat16",
            1,
            32,
            128,
            128,
            {"v_tile": 32, "threads": 32},
            "serial006 removed duplicate work but used only 8 lanes per warp; map a full warp to 32 value lanes to remove lane waste.",
            "NCU should show block=32 with no threadIdx modulo duplication. It wins only if full-warp utilization beats the smaller grid.",
        ),
        Variant(
            "serial008",
            "flastyle",
            "tileops_flastyle_kernel",
            "bfloat16",
            1,
            32,
            128,
            128,
            {"v_tile": 16, "threads": 16},
            "serial006 has more grid but wastes warp lanes; serial007 uses full warp but underfills the GPU. Try the midpoint v_tile=16, threads=16.",
            "This should avoid duplicate lane work with grid=256 and half-warp blocks; NCU will decide whether the balance beats serial007.",
        ),
        Variant(
            "serial009",
            "flastyle_guarded",
            "tileops_flastyle_guarded_kernel",
            "bfloat16",
            1,
            32,
            128,
            128,
            {"v_tile": 8, "threads": 32},
            "Use explicit thread binding so only tx<v_tile does work; preserve block=32/grid=512 while avoiding serial001 duplicate work and serial006 block=8 launch shape.",
            "NCU should show block=32, grid=512, no duplicate stores, and reveal whether inactive lanes are cheaper than block=8 CTAs.",
        ),
        Variant(
            "serial010",
            "flastyle_nounroll",
            "tileops_flastyle_nounroll_kernel",
            "bfloat16",
            1,
            32,
            128,
            128,
            {"v_tile": 32, "threads": 32},
            "serial009 still has 255 regs/thread; generated code shows h_frag load/update are unrolled. Use serial loops for those phases while keeping single-pass state reuse.",
            "NCU should show whether removing unroll lowers register pressure enough to beat serial007.",
        ),
        Variant(
            "serial011",
            "flastyle_formula_twopass",
            "tileops_flastyle_formula_twopass_kernel",
            "bfloat16",
            1,
            32,
            128,
            128,
            {"v_tile": 32, "threads": 32},
            "serial010 showed no-unroll still uses 255 regs/thread, so the live h_frag tile itself is the problem. Use the algebraic form to compute S@k, S@q, q.k and output in pass 1, then reread state only for state update.",
            "NCU should show much lower regs/thread than serial007/010. It wins only if the second state read is cheaper than spilling or 255-register single-pass pressure.",
        ),
        Variant(
            "serial012",
            "flastyle_formula_twopass",
            "tileops_flastyle_formula_twopass_kernel",
            "bfloat16",
            1,
            32,
            128,
            128,
            {"v_tile": 64, "threads": 64},
            "serial011 reduced regs/thread to 48 but was slow from two state reads and scalar-loop overhead. Increase value tile to 64 so each CTA covers more lanes and reloads q/k fewer times while keeping the same total value-lane work.",
            "NCU should show whether the formula two-pass path is CTA-overhead/qk-reload bound or fundamentally state-reread bound. It is viable only if latency drops materially without returning to 255 regs/thread.",
        ),
        Variant(
            "serial013",
            "flastyle_formula_twopass",
            "tileops_flastyle_formula_twopass_kernel",
            "bfloat16",
            1,
            32,
            128,
            128,
            {"v_tile": 16, "threads": 16},
            "serial012 kept regs/thread at 48 but did not improve latency, so larger tiles did not remove the bottleneck. Try the opposite: increase CTA count with v_tile=16 to test whether the formula two-pass path is mainly underfilled.",
            "NCU should show higher waves/SM than serial011/012. If latency still stays near 13-14 us, the formula two-pass family should be rejected for this shape.",
        ),
        Variant(
            "serial014",
            "flastyle_regcap",
            "tileops_flastyle_regcap_kernel",
            "bfloat16",
            1,
            32,
            128,
            128,
            {"v_tile": 32, "threads": 32, "max_regs": 128},
            "serial011-013 showed low-register formula two-pass is too slow; return to the best single-pass shape and cap ptxas registers at 128 to test whether controlled spilling beats the 255-reg baseline.",
            "NCU should show lower regs/thread than serial007. It wins only if spill/local-memory cost is smaller than the occupancy loss from 255 regs/thread.",
        ),
        Variant(
            "serial015",
            "flastyle_regcap",
            "tileops_flastyle_regcap_kernel",
            "bfloat16",
            1,
            32,
            128,
            128,
            {"v_tile": 32, "threads": 32, "max_regs": 128, "regcap_mode": 1},
            "serial014 showed the -Xptxas maxrregcount form did not affect NCU regs/thread. Use the direct --maxrregcount=128 form on the same single-pass kernel.",
            "This round is a control for compiler-flag plumbing. If NCU still reports 255 regs/thread, abandon register capping through TileLang compile_flags.",
        ),
        Variant(
            "serial016",
            "flastyle_shared",
            "tileops_flastyle_shared_kernel",
            "bfloat16",
            1,
            32,
            128,
            128,
            {"v_tile": 32, "threads": 32},
            "serial015 showed register caps do not affect the 255-reg single-pass lowering. Move the live state tile to shared memory, but use v_tile=32/threads=32 to avoid the serial002 v8 lane-duplication shape.",
            "NCU should show lower regs/thread than serial007 and reveal whether shared-memory state reuse is cheaper than formula two-pass rereads.",
        ),
        Variant(
            "serial017",
            "flastyle_shared_native",
            "tileops_flastyle_shared_native_kernel",
            "bfloat16",
            1,
            32,
            128,
            128,
            {"v_tile": 32, "threads": 32},
            "serial016 reduced regs/thread but paid 16KB float shared memory per CTA and high L1/shared traffic. Store the shared state tile in native dtype to halve shared footprint and traffic.",
            "Correctness must stay within bf16 tolerance. NCU should show lower dynamic shared memory and possibly lower duration than serial016.",
        ),
        Variant(
            "serial018",
            "flastyle_formula_twopass_pipelined",
            "tileops_flastyle_formula_twopass_pipelined_kernel",
            "bfloat16",
            1,
            32,
            128,
            128,
            {"k_tile": 32, "v_tile": 32, "num_stages": 1, "threads": 32},
            "serial011-013 showed formula two-pass is low-register but slow. Replace the raw second-pass state update with T.Pipelined + T.copy to test whether the reread/update phase was poorly scheduled.",
            "NCU should preserve low regs/thread while reducing duration versus serial011 if the second pass was the bottleneck.",
        ),
        Variant(
            "serial019",
            "flastyle",
            "tileops_flastyle_kernel",
            "bfloat16",
            1,
            32,
            128,
            128,
            {"v_tile": 64, "threads": 64},
            "serial018 showed pipelining the two-pass update creates a heavy 160-thread/240-reg kernel. Return to the best single-pass family and increase value tile to 64 to reduce q/k reloads and CTA overhead.",
            "NCU should show whether single-pass performance is limited by q/k reload/CTA overhead or by low grid parallelism and h_frag register pressure.",
        ),
        Variant(
            "serial020",
            "flastyle",
            "tileops_flastyle_kernel",
            "bfloat16",
            1,
            32,
            128,
            128,
            {"v_tile": 128, "threads": 128},
            "serial019 showed v_tile=64 is slower; close the single-pass tile-scaling dimension with one CTA per head/value row to test the extreme q/k-reuse point.",
            "Expected to lose from very low grid count and high register pressure. NCU should confirm that reducing q/k reload cannot compensate.",
        ),
        Variant(
            "serial021",
            "raw_cuda_flastyle",
            "tileops_raw_cuda_flastyle_kernel",
            "bfloat16",
            1,
            32,
            128,
            128,
            {"v_tile": 8, "threads": 32},
            "serial011-020 suggest the remaining gap is likely TileLang lowering of the live state tile. Add a raw CUDA FLA-style diagnostic kernel: one active lane per V element, grid=512, block=32, h[128] held explicitly in C++.",
            "If NCU regs/thread and latency approach FLA, the gap is TileLang lowering; if not, the simple CUDA mapping is still structurally worse than Triton.",
        ),
        Variant(
            "serial022",
            "raw_cuda_flastyle",
            "tileops_raw_cuda_flastyle_kernel",
            "bfloat16",
            1,
            32,
            128,
            128,
            {"v_tile": 8, "threads": 32},
            "serial021 failed at compile because the raw CUDA entry name collided with the TileLang prim_func GlobalVar. Rename the CUDA entry and rerun the same diagnostic kernel.",
            "If it compiles and passes correctness, NCU will compare raw CUDA register allocation against TileLang and FLA.",
        ),
        Variant(
            "serial023",
            "raw_cuda_flastyle_nounroll",
            "tileops_raw_cuda_flastyle_kernel",
            "bfloat16",
            1,
            32,
            128,
            128,
            {"v_tile": 8, "threads": 32, "unroll_mode": 0},
            "serial022 raw CUDA still used 255 regs/thread. Disable loop unrolling in the raw CUDA h[128] implementation to test whether ptxas can lower registers via local memory/spilling.",
            "NCU should show whether regs/thread drop and whether local-memory cost becomes the dominant bottleneck.",
        ),
        Variant(
            "serial024",
            "raw_cuda_formula_twopass",
            "tileops_raw_cuda_flastyle_kernel",
            "bfloat16",
            1,
            32,
            128,
            128,
            {"v_tile": 8, "threads": 32, "raw_algo": 1},
            "serial023 proved no-unroll lowers registers only by catastrophic spilling. Use a raw CUDA formula two-pass kernel that avoids h[128] entirely, to compare against the TileLang formula two-pass branch.",
            "If raw CUDA formula is much faster than TileLang formula, the issue is TileLang lowering. If it is still slow, the two-pass algorithm is fundamentally unattractive for this shape.",
        ),
        Variant(
            "serial025",
            "flastyle_minblocks",
            "tileops_flastyle_minblocks_kernel",
            "bfloat16",
            1,
            32,
            128,
            128,
            {"v_tile": 32, "threads": 32, "min_blocks_per_sm": 2},
            "DeepWiki suggested T.annotate_min_blocks_per_sm(n) as the TileLang mechanism that maps to __launch_bounds__(threads,n). Apply n=2 to the current best single-pass v_tile=32 variant.",
            "Generated CUDA should show __launch_bounds__(32, 2). NCU should decide whether regs/thread drops and whether any spill/local cost is acceptable.",
        ),
        Variant(
            "serial026",
            "flastyle_minblocks",
            "tileops_flastyle_minblocks_kernel",
            "bfloat16",
            1,
            32,
            128,
            128,
            {"v_tile": 32, "threads": 32, "min_blocks_per_sm": 4},
            "serial025 proved min_blocks_per_sm=2 reaches codegen but does not lower regs/thread. Increase to n=4 on the same single-pass v_tile=32 variant.",
            "Generated CUDA should show __launch_bounds__(32, 4). NCU should decide whether ptxas lowers registers or spills/local memory explode.",
        ),
        Variant(
            "serial027",
            "flastyle_layout",
            "tileops_flastyle_layout_kernel",
            "bfloat16",
            1,
            32,
            128,
            128,
            {"v_tile": 32, "threads": 32, "layout_mode": 1},
            "DeepWiki suggested T.annotate_layout with Fragment. First test an explicit current-layout annotation: thread=j owns h_frag[:,j], local index=kk, without changing the algorithm.",
            "This should verify whether explicit Fragment annotation changes codegen/reg allocation or is equivalent to the inferred layout.",
        ),
        Variant(
            "serial028",
            "raw_cuda_formula_qk_broadcast",
            "tileops_raw_cuda_flastyle_kernel",
            "bfloat16",
            1,
            32,
            128,
            128,
            {"v_tile": 8, "threads": 32, "raw_algo": 2},
            "serial024 raw formula computes q.k redundantly once per active V lane. Compute q.k only in lane0 and broadcast through one shared scalar.",
            "If duplicated q.k is material, latency and NCU duration should improve while regs/thread likely remains high.",
        ),
        Variant(
            "serial029",
            "raw_cuda_formula_qk_broadcast_v32",
            "tileops_raw_cuda_flastyle_kernel",
            "bfloat16",
            1,
            32,
            128,
            128,
            {"v_tile": 32, "threads": 32, "raw_algo": 2},
            "serial028 showed q.k broadcast with v_tile=8 is dominated by synchronization while only 8 lanes produce output. Increase v_tile to 32 so all lanes are active and one broadcasted q.k serves 32 output elements.",
            "If synchronization overhead was mainly caused by inactive lanes and excessive CTAs, NCU duration should drop versus serial028 and possibly versus serial024.",
        ),
        Variant(
            "serial030",
            "raw_cuda_formula_twopass_v32",
            "tileops_raw_cuda_flastyle_kernel",
            "bfloat16",
            1,
            32,
            128,
            128,
            {"v_tile": 32, "threads": 32, "raw_algo": 1},
            "serial029 combined v_tile=32 with q.k broadcast and was still slow. Remove the broadcast while keeping v_tile=32 to isolate whether the regression comes from low grid/occupancy or from synchronization.",
            "If this recovers versus serial029, broadcast synchronization is the main issue. If it remains slow, v_tile=32 formula has insufficient parallelism for this shape.",
        ),
        Variant(
            "serial031",
            "raw_cuda_formula_twopass_v16",
            "tileops_raw_cuda_flastyle_kernel",
            "bfloat16",
            1,
            32,
            128,
            128,
            {"v_tile": 16, "threads": 32, "raw_algo": 1},
            "serial024 v_tile=8 has more CTAs and more q.k duplication; serial030 v_tile=32 has fewer CTAs but low waves/SM. Test v_tile=16 as the midpoint.",
            "If the bottleneck is the tradeoff between parallelism and repeated q.k/state work, v_tile=16 may beat both v8 and v32 formula variants.",
        ),
        Variant(
            "serial032",
            "raw_cuda_flastyle_v32",
            "tileops_raw_cuda_flastyle_kernel",
            "bfloat16",
            1,
            32,
            128,
            128,
            {"v_tile": 32, "threads": 32, "raw_algo": 0},
            "The formula branch did not beat the best single-pass path. Return to the raw CUDA single-pass h[128] implementation and test v_tile=32 so every warp lane produces one output element.",
            "If raw CUDA h-live code benefits from full-warp output lanes more than it suffers from fewer CTAs, it may beat raw v_tile=8 and approach the TileLang single-pass best.",
        ),
        Variant(
            "serial033",
            "raw_cuda_flastyle_v16",
            "tileops_raw_cuda_flastyle_kernel",
            "bfloat16",
            1,
            32,
            128,
            128,
            {"v_tile": 16, "threads": 32, "raw_algo": 0},
            "serial022 raw single-pass v_tile=8 and serial032 v_tile=32 are close to the best path. Test v_tile=16 to complete the raw h-live v_tile sweep.",
            "If raw single-pass has a parallelism/output-lane tradeoff, v_tile=16 may smooth out the grid reduction without leaving too many inactive lanes.",
        ),
        Variant(
            "serial034",
            "raw_cuda_flastyle_v32_launchbounds2",
            "tileops_raw_cuda_flastyle_kernel",
            "bfloat16",
            1,
            32,
            128,
            128,
            {"v_tile": 32, "threads": 32, "raw_algo": 0, "raw_min_blocks_per_sm": 2},
            "serial032/033 show the h-live single-pass family is best but still capped at 255 regs/thread. Apply raw CUDA __launch_bounds__(32,2) to the best v_tile=32 variant.",
            "If ptxas obeys the occupancy target, regs/thread should drop; NCU will show whether any spill/local-memory cost is acceptable.",
        ),
        Variant(
            "serial035",
            "raw_cuda_flastyle_v32_maxrreg128",
            "tileops_raw_cuda_flastyle_kernel",
            "bfloat16",
            1,
            32,
            128,
            128,
            {"v_tile": 32, "threads": 32, "raw_algo": 0, "raw_maxrregcount": 128},
            "serial034 launch bounds did not reduce regs/thread. Add a direct raw CUDA compile flag --maxrregcount=128 on the best v_tile=32 single-pass variant.",
            "If the register cap is honored, NCU should show lower regs/thread and reveal whether spill/local memory destroys latency.",
        ),
        Variant(
            "serial036",
            "raw_cuda_flastyle_v32_maxrreg192",
            "tileops_raw_cuda_flastyle_kernel",
            "bfloat16",
            1,
            32,
            128,
            128,
            {"v_tile": 32, "threads": 32, "raw_algo": 0, "raw_maxrregcount": 192},
            "serial035 proved --maxrregcount=128 is honored but too spill-heavy. Try a softer cap of 192 registers on the same best raw single-pass variant.",
            "If the h[128] live array only needs a modest cap, this may reduce register pressure without the severe local-memory penalty seen at 128.",
        ),
        Variant(
            "serial037",
            "raw_cuda_flastyle_v32_maxrreg224",
            "tileops_raw_cuda_flastyle_kernel",
            "bfloat16",
            1,
            32,
            128,
            128,
            {"v_tile": 32, "threads": 32, "raw_algo": 0, "raw_maxrregcount": 224},
            "serial035/036 show caps at 128 and 192 spill too much. Try a near-ceiling cap of 224 to find whether any gentle register limit can improve stability without large spill cost.",
            "If even 224 is slower or still spills, close the register-cap branch and require algorithmic live-state reduction instead.",
        ),
        Variant(
            "serial038",
            "raw_cuda_flastyle_v32_bf16_hcache",
            "tileops_raw_cuda_flastyle_kernel",
            "bfloat16",
            1,
            32,
            128,
            128,
            {"v_tile": 32, "threads": 32, "raw_algo": 3},
            "Register caps spill the float h[128] live state. Store the temporary h cache as bf16 inside the raw single-pass algorithm to reduce live-state footprint at the cost of extra conversion/rounding.",
            "If bf16 h caching lowers regs or avoids local pressure while staying within bf16 correctness tolerance, it may beat the float h[128] baseline.",
        ),
        Variant(
            "serial039",
            "raw_cuda_flastyle_v32_bf162_hcache",
            "tileops_raw_cuda_flastyle_kernel",
            "bfloat16",
            1,
            32,
            128,
            128,
            {"v_tile": 32, "threads": 32, "raw_algo": 4},
            "serial038 bf16 h[128] did not lower regs. Pack two K positions into one __nv_bfloat162 cache entry h2[64] to force a smaller live cache representation.",
            "If ptxas keeps the packed representation, regs/thread should drop or latency should improve despite extra pack/unpack conversions.",
        ),
        Variant(
            "serial040",
            "raw_cuda_twopass_reload_v32",
            "tileops_raw_cuda_flastyle_kernel",
            "bfloat16",
            1,
            32,
            128,
            128,
            {"v_tile": 32, "threads": 32, "raw_algo": 5},
            "Packed h cache did not reduce regs. Remove the h cache entirely: pass 1 computes old_val, pass 2 reloads state and simultaneously writes new_state and accumulates output.",
            "If avoiding h[128] live state is more valuable than the extra state read, regs/thread and NCU duration should improve versus raw single-pass.",
        ),
        Variant(
            "serial041",
            "raw_cuda_twopass_reload_v32_nounroll",
            "tileops_raw_cuda_flastyle_kernel",
            "bfloat16",
            1,
            32,
            128,
            128,
            {"v_tile": 32, "threads": 32, "raw_algo": 5, "unroll_mode": 0},
            "serial040 still used 255 regs/thread despite removing h cache, likely because full unrolling creates many live temporaries. Disable unroll for the two-pass reload algorithm.",
            "If unrolling caused the register explosion, regs/thread should fall without the catastrophic h[128] local spill seen in serial023.",
        ),
        Variant(
            "serial042",
            "raw_cuda_twopass_reload_v32_unroll4",
            "tileops_raw_cuda_flastyle_kernel",
            "bfloat16",
            1,
            32,
            128,
            128,
            {"v_tile": 32, "threads": 32, "raw_algo": 5, "unroll_mode": 4},
            "serial041 proved no-unroll lowers registers but is far too slow. Use partial #pragma unroll 4 on the two-pass reload algorithm as a middle ground.",
            "If partial unroll controls register pressure without serializing the loop too much, it should improve over both serial040 and serial041.",
        ),
        Variant(
            "serial043",
            "raw_cuda_flastyle_v32_unroll4",
            "tileops_raw_cuda_flastyle_kernel",
            "bfloat16",
            1,
            32,
            128,
            128,
            {"v_tile": 32, "threads": 32, "raw_algo": 0, "unroll_mode": 4},
            "Apply the same partial #pragma unroll 4 to the current best raw single-pass v_tile=32 kernel.",
            "If full unroll is creating unnecessary pressure, unroll4 may preserve most scheduling benefit while reducing regs or outliers.",
        ),
        Variant(
            "serial044",
            "raw_cuda_ksplit_group4_v8",
            "tileops_raw_cuda_flastyle_kernel",
            "bfloat16",
            1,
            32,
            128,
            128,
            {"v_tile": 8, "threads": 32, "raw_algo": 6, "raw_group_size": 4},
            "Start structural search: distribute K across 4 lanes per output. Each lane handles 32 K elements; the group reduces old_val/out with warp shuffles.",
            "If reducing per-thread live K state beats the extra state reload and shuffle reductions, regs/thread and latency should improve versus serial032.",
        ),
        Variant(
            "serial045",
            "raw_cuda_ksplit_group2_v16",
            "tileops_raw_cuda_flastyle_kernel",
            "bfloat16",
            1,
            32,
            128,
            128,
            {"v_tile": 16, "threads": 32, "raw_algo": 6, "raw_group_size": 2},
            "serial044 proved K-split helps. Test group_size=2: each output uses 2 lanes, each lane handles 64 K elements, with fewer shuffles and more output lanes per CTA.",
            "If shuffle overhead dominates group4, group2 may improve; if live K state still dominates, group4 should remain better.",
        ),
        Variant(
            "serial046",
            "raw_cuda_ksplit_group8_v4",
            "tileops_raw_cuda_flastyle_kernel",
            "bfloat16",
            1,
            32,
            128,
            128,
            {"v_tile": 4, "threads": 32, "raw_algo": 6, "raw_group_size": 8},
            "Continue K-split sweep with group_size=8: each lane handles only 16 K elements, but each CTA produces 4 output values and uses more shuffle reduction steps.",
            "If register pressure is still the main bottleneck, group8 may beat group4; otherwise extra CTAs/shuffles may lose.",
        ),
        Variant(
            "serial047",
            "raw_cuda_ksplit_group16_v2",
            "tileops_raw_cuda_flastyle_kernel",
            "bfloat16",
            1,
            32,
            128,
            128,
            {"v_tile": 2, "threads": 32, "raw_algo": 6, "raw_group_size": 16},
            "Extend K-split sweep to group_size=16. This minimizes per-lane K chunk to 8 but produces only 2 output values per CTA.",
            "This should expose whether very small live K state can offset extra grid and shuffle overhead.",
        ),
        Variant(
            "serial048",
            "raw_cuda_ksplit_group32_v1",
            "tileops_raw_cuda_flastyle_kernel",
            "bfloat16",
            1,
            32,
            128,
            128,
            {"v_tile": 1, "threads": 32, "raw_algo": 6, "raw_group_size": 32},
            "Finish the first K-split sweep with group_size=32: a full warp cooperates on one output value, each lane handles 4 K elements.",
            "If maximal K parallelism wins despite one output per CTA, this becomes the next structural direction; otherwise it bounds the over-splitting regime.",
        ),
        Variant(
            "serial049",
            "raw_cuda_ksplit_cached_group2_v16",
            "tileops_raw_cuda_flastyle_kernel",
            "bfloat16",
            1,
            32,
            128,
            128,
            {"v_tile": 16, "threads": 32, "raw_algo": 7, "raw_group_size": 2},
            "Use the best group2 K-split shape, but cache each lane's 64-element K chunk to avoid the second state read in raw_algo=6.",
            "If the extra h chunk registers are cheaper than reloading state, this should improve over serial045.",
        ),
        Variant(
            "serial050",
            "raw_cuda_ksplit_cached_group4_v8",
            "tileops_raw_cuda_flastyle_kernel",
            "bfloat16",
            1,
            32,
            128,
            128,
            {"v_tile": 8, "threads": 32, "raw_algo": 7, "raw_group_size": 4},
            "Test cached K-split with group4. Each lane caches only 32 K elements, which may be a better register/read tradeoff than group2.",
            "If group2 cache is too register-heavy, group4 cached may become the best point.",
        ),
        Variant(
            "serial051",
            "raw_cuda_ksplit_cached_group8_v4",
            "tileops_raw_cuda_flastyle_kernel",
            "bfloat16",
            1,
            32,
            128,
            128,
            {"v_tile": 4, "threads": 32, "raw_algo": 7, "raw_group_size": 8},
            "Test cached K-split with group8. This uses a small 16-element per-lane cache but more CTAs and shuffle steps.",
            "This bounds whether cached K-split shifts the sweet spot toward larger groups.",
        ),
        Variant(
            "serial052",
            "raw_cuda_ksplit_cached_group2_xor_v16",
            "tileops_raw_cuda_flastyle_kernel",
            "bfloat16",
            1,
            32,
            128,
            128,
            {"v_tile": 16, "threads": 32, "raw_algo": 8, "raw_group_size": 2},
            "Specialize the best cached group2 kernel to use xor exchange: both lanes compute v_new locally, replacing down-reduce plus rank0 broadcast.",
            "If shuffle and branch overhead are visible, this should improve over serial049 without changing memory traffic.",
        ),
        Variant(
            "serial053",
            "raw_cuda_ksplit_cached_group2_unroll64_v16",
            "tileops_raw_cuda_flastyle_kernel",
            "bfloat16",
            1,
            32,
            128,
            128,
            {"v_tile": 16, "threads": 32, "raw_algo": 7, "raw_group_size": 2, "unroll_mode": 64},
            "Retest the best cached group2 structure with explicit unroll64 instead of compiler-chosen full unroll.",
            "If full unroll is already optimal this should match serial049; otherwise it may reduce codegen pressure.",
        ),
        Variant(
            "serial054",
            "raw_cuda_ksplit_cached_group2_unroll32_v16",
            "tileops_raw_cuda_flastyle_kernel",
            "bfloat16",
            1,
            32,
            128,
            128,
            {"v_tile": 16, "threads": 32, "raw_algo": 7, "raw_group_size": 2, "unroll_mode": 32},
            "Reduce loop unroll in the best cached group2 structure to unroll32.",
            "If register or instruction pressure dominates, partial unroll may improve over serial049.",
        ),
        Variant(
            "serial055",
            "raw_cuda_ksplit_cached_group2_unroll16_v16",
            "tileops_raw_cuda_flastyle_kernel",
            "bfloat16",
            1,
            32,
            128,
            128,
            {"v_tile": 16, "threads": 32, "raw_algo": 7, "raw_group_size": 2, "unroll_mode": 16},
            "Reduce loop unroll in the best cached group2 structure to unroll16.",
            "This tests whether lower unroll can cut live ranges enough to offset lower ILP.",
        ),
        Variant(
            "serial056",
            "raw_cuda_ksplit_cached_group2_unroll8_v16",
            "tileops_raw_cuda_flastyle_kernel",
            "bfloat16",
            1,
            32,
            128,
            128,
            {"v_tile": 16, "threads": 32, "raw_algo": 7, "raw_group_size": 2, "unroll_mode": 8},
            "Reduce loop unroll in the best cached group2 structure to unroll8.",
            "This bounds the low-unroll regime; if it regresses, the group2 kernel needs ILP more than register relief.",
        ),
        Variant(
            "serial057",
            "raw_cuda_ksplit_cached_group2_unroll64_r160_v16",
            "tileops_raw_cuda_flastyle_kernel",
            "bfloat16",
            1,
            32,
            128,
            128,
            {
                "v_tile": 16,
                "threads": 32,
                "raw_algo": 7,
                "raw_group_size": 2,
                "unroll_mode": 64,
                "raw_maxrregcount": 160,
            },
            "Keep the serial053 schedule but ask ptxas to cap registers slightly below the natural 164-register allocation.",
            "If a light cap trims unused live ranges without spills, it may improve latency; if it spills, NCU will show the cap is unsafe.",
        ),
        Variant(
            "serial058",
            "raw_cuda_ksplit_cached_group2_unroll64_r152_v16",
            "tileops_raw_cuda_flastyle_kernel",
            "bfloat16",
            1,
            32,
            128,
            128,
            {
                "v_tile": 16,
                "threads": 32,
                "raw_algo": 7,
                "raw_group_size": 2,
                "unroll_mode": 64,
                "raw_maxrregcount": 152,
            },
            "Push the light register-cap sweep a bit lower than serial057 while preserving the unroll64 schedule.",
            "This checks whether the cap direction has a nearby optimum or immediately turns into spill/ILP loss.",
        ),
        Variant(
            "serial059",
            "raw_cuda_ksplit_cached_group2_unroll64_r144_v16",
            "tileops_raw_cuda_flastyle_kernel",
            "bfloat16",
            1,
            32,
            128,
            128,
            {
                "v_tile": 16,
                "threads": 32,
                "raw_algo": 7,
                "raw_group_size": 2,
                "unroll_mode": 64,
                "raw_maxrregcount": 144,
            },
            "Continue the register-cap sweep below serial058 while preserving the unroll64 schedule.",
            "If serial058 is not yet at the spill/ILP boundary, this may improve further; otherwise it should regress and mark the lower bound.",
        ),
        Variant(
            "serial060",
            "raw_cuda_ksplit_cached_group2_unroll64_r136_v16",
            "tileops_raw_cuda_flastyle_kernel",
            "bfloat16",
            1,
            32,
            128,
            128,
            {
                "v_tile": 16,
                "threads": 32,
                "raw_algo": 7,
                "raw_group_size": 2,
                "unroll_mode": 64,
                "raw_maxrregcount": 136,
            },
            "Continue the register-cap sweep below serial059 while preserving the unroll64 schedule.",
            "This searches for the lower cap boundary after serial059 became the new best.",
        ),
        Variant(
            "serial061",
            "raw_cuda_ksplit_cached_group2_unroll64_r140_v16",
            "tileops_raw_cuda_flastyle_kernel",
            "bfloat16",
            1,
            32,
            128,
            128,
            {
                "v_tile": 16,
                "threads": 32,
                "raw_algo": 7,
                "raw_group_size": 2,
                "unroll_mode": 64,
                "raw_maxrregcount": 140,
            },
            "Interpolate between the good r144 point and the bad r136 point.",
            "This tests whether the best cap is exactly around 144 or whether a slightly lower cap still works.",
        ),
        Variant(
            "serial062",
            "raw_cuda_ksplit_cached_group2_unroll64_r148_v16",
            "tileops_raw_cuda_flastyle_kernel",
            "bfloat16",
            1,
            32,
            128,
            128,
            {
                "v_tile": 16,
                "threads": 32,
                "raw_algo": 7,
                "raw_group_size": 2,
                "unroll_mode": 64,
                "raw_maxrregcount": 148,
            },
            "Interpolate between r144 and r152 to see if the upper side of the cap plateau is better.",
            "This bounds the local optimum around serial059.",
        ),
        Variant(
            "serial063",
            "raw_cuda_ksplit_cached_group2_unroll64_r142_v16",
            "tileops_raw_cuda_flastyle_kernel",
            "bfloat16",
            1,
            32,
            128,
            128,
            {
                "v_tile": 16,
                "threads": 32,
                "raw_algo": 7,
                "raw_group_size": 2,
                "unroll_mode": 64,
                "raw_maxrregcount": 142,
            },
            "Fine-bracket the register-cap optimum on the lower side of r144.",
            "If r142 still preserves the good schedule, it may improve over serial059; otherwise r144 is the lower boundary.",
        ),
        Variant(
            "serial064",
            "raw_cuda_ksplit_cached_group2_unroll64_r146_v16",
            "tileops_raw_cuda_flastyle_kernel",
            "bfloat16",
            1,
            32,
            128,
            128,
            {
                "v_tile": 16,
                "threads": 32,
                "raw_algo": 7,
                "raw_group_size": 2,
                "unroll_mode": 64,
                "raw_maxrregcount": 146,
            },
            "Fine-bracket the register-cap optimum on the upper side of r144.",
            "If r146 improves over r144, the local optimum is slightly higher; otherwise keep serial059.",
        ),
        Variant(
            "serial065",
            "raw_cuda_ksplit_cached_group2_unroll64_r145_v16",
            "tileops_raw_cuda_flastyle_kernel",
            "bfloat16",
            1,
            32,
            128,
            128,
            {
                "v_tile": 16,
                "threads": 32,
                "raw_algo": 7,
                "raw_group_size": 2,
                "unroll_mode": 64,
                "raw_maxrregcount": 145,
            },
            "Fine-bracket the register-cap optimum between r144 and r146.",
            "This checks whether the best point is exactly r146 or one register lower.",
        ),
        Variant(
            "serial066",
            "raw_cuda_ksplit_cached_group2_unroll64_r147_v16",
            "tileops_raw_cuda_flastyle_kernel",
            "bfloat16",
            1,
            32,
            128,
            128,
            {
                "v_tile": 16,
                "threads": 32,
                "raw_algo": 7,
                "raw_group_size": 2,
                "unroll_mode": 64,
                "raw_maxrregcount": 147,
            },
            "Fine-bracket the register-cap optimum between r146 and r148.",
            "This checks whether one extra register over r146 helps or starts the upper-side regression.",
        ),
        Variant(
            "serial067",
            "raw_cuda_ksplit_cached_group2_shared_kq_r146_v16",
            "tileops_raw_cuda_flastyle_kernel",
            "bfloat16",
            1,
            32,
            128,
            128,
            {
                "v_tile": 16,
                "threads": 32,
                "raw_algo": 9,
                "raw_group_size": 2,
                "unroll_mode": 64,
                "raw_maxrregcount": 146,
            },
            "Stage the per-head K/Q vectors once per CTA in shared memory on top of the current r146 cached group2 best.",
            "If repeated K/Q global loads are visible, shared staging should improve; if sync/shared traffic dominates, it will regress.",
        ),
        Variant(
            "serial068",
            "raw_cuda_ksplit_cached_group2_shared_kq_nocap_v16",
            "tileops_raw_cuda_flastyle_kernel",
            "bfloat16",
            1,
            32,
            128,
            128,
            {
                "v_tile": 16,
                "threads": 32,
                "raw_algo": 9,
                "raw_group_size": 2,
                "unroll_mode": 64,
            },
            "Remove the register cap from the shared K/Q variant to see whether r146 is active or incidental.",
            "If ptxas naturally allocates near 104 registers, the no-cap variant should match or improve serial067.",
        ),
        Variant(
            "serial069",
            "raw_cuda_ksplit_cached_group2_shared_kq_r104_v16",
            "tileops_raw_cuda_flastyle_kernel",
            "bfloat16",
            1,
            32,
            128,
            128,
            {
                "v_tile": 16,
                "threads": 32,
                "raw_algo": 9,
                "raw_group_size": 2,
                "unroll_mode": 64,
                "raw_maxrregcount": 104,
            },
            "Directly cap the shared K/Q variant at its observed 104-register allocation.",
            "If serial067 benefits from the cap flag but not the high numeric cap, r104 should match or improve it.",
        ),
        Variant(
            "serial070",
            "raw_cuda_ksplit_cached_group2_shared_kq_r96_v16",
            "tileops_raw_cuda_flastyle_kernel",
            "bfloat16",
            1,
            32,
            128,
            128,
            {
                "v_tile": 16,
                "threads": 32,
                "raw_algo": 9,
                "raw_group_size": 2,
                "unroll_mode": 64,
                "raw_maxrregcount": 96,
            },
            "Push the shared K/Q register cap below the observed 104-register allocation.",
            "This checks whether the shared K/Q structure can tolerate lower register pressure or crosses into spill/ILP loss.",
        ),
        Variant(
            "serial071",
            "raw_cuda_ksplit_cached_group2_shared_kq_r146_lb2_v16",
            "tileops_raw_cuda_flastyle_kernel",
            "bfloat16",
            1,
            32,
            128,
            128,
            {
                "v_tile": 16,
                "threads": 32,
                "raw_algo": 9,
                "raw_group_size": 2,
                "unroll_mode": 64,
                "raw_maxrregcount": 146,
                "raw_min_blocks_per_sm": 2,
            },
            "Apply __launch_bounds__(32, 2) to the current shared K/Q best.",
            "If ptxas can use the occupancy hint to improve scheduling without harming the low-reg codegen, this may beat serial067.",
        ),
        Variant(
            "serial072",
            "raw_cuda_ksplit_cached_group2_shared_kq_r146_unroll32_v16",
            "tileops_raw_cuda_flastyle_kernel",
            "bfloat16",
            1,
            32,
            128,
            128,
            {
                "v_tile": 16,
                "threads": 32,
                "raw_algo": 9,
                "raw_group_size": 2,
                "unroll_mode": 32,
                "raw_maxrregcount": 146,
            },
            "Reduce unroll in the shared K/Q structure to unroll32 while keeping r146.",
            "This tests whether shared K/Q's lower register pressure makes partial unroll viable.",
        ),
        Variant(
            "serial073",
            "raw_cuda_ksplit_cached_group2_shared_k_only_r146_v16",
            "tileops_raw_cuda_flastyle_kernel",
            "bfloat16",
            1,
            32,
            128,
            128,
            {
                "v_tile": 16,
                "threads": 32,
                "raw_algo": 10,
                "raw_group_size": 2,
                "unroll_mode": 64,
                "raw_maxrregcount": 146,
            },
            "Stage only K in shared memory while keeping Q as global loads.",
            "This tests whether serial067's gain mainly comes from reusing K, which is read in both the old_val and update/out passes.",
        ),
        Variant(
            "serial074",
            "raw_cuda_ksplit_cached_group2_shared_q_only_r146_v16",
            "tileops_raw_cuda_flastyle_kernel",
            "bfloat16",
            1,
            32,
            128,
            128,
            {
                "v_tile": 16,
                "threads": 32,
                "raw_algo": 11,
                "raw_group_size": 2,
                "unroll_mode": 64,
                "raw_maxrregcount": 146,
            },
            "Stage only Q in shared memory while keeping K as global loads.",
            "This tests whether serial067's gain mainly comes from reusing Q in the output accumulation pass.",
        ),
        Variant(
            "serial075",
            "raw_cuda_ksplit_cached_group2_shared_kq_bf16_r146_v16",
            "tileops_raw_cuda_flastyle_kernel",
            "bfloat16",
            1,
            32,
            128,
            128,
            {
                "v_tile": 16,
                "threads": 32,
                "raw_algo": 12,
                "raw_group_size": 2,
                "unroll_mode": 64,
                "raw_maxrregcount": 146,
            },
            "Store shared K/Q staging buffers as bf16 instead of float.",
            "If shared-memory footprint or bandwidth matters more than conversion cost, this may improve over serial067.",
        ),
        Variant(
            "serial076",
            "raw_cuda_ksplit_cached_group2_shared_kq_float_h_bf16_r146_v16",
            "tileops_raw_cuda_flastyle_kernel",
            "bfloat16",
            1,
            32,
            128,
            128,
            {
                "v_tile": 16,
                "threads": 32,
                "raw_algo": 13,
                "raw_group_size": 2,
                "unroll_mode": 64,
                "raw_maxrregcount": 146,
            },
            "Keep K/Q as float shared, but store the per-lane h cache as bf16.",
            "If h-cache registers dominate and bf16 precision is sufficient, this may reduce pressure without the bf16 shared K/Q penalty.",
        ),
        Variant(
            "serial077",
            "raw_cuda_ksplit_cached_group2_shared_kq_scalars_r146_v16",
            "tileops_raw_cuda_flastyle_kernel",
            "bfloat16",
            1,
            32,
            128,
            128,
            {
                "v_tile": 16,
                "threads": 32,
                "raw_algo": 14,
                "raw_group_size": 2,
                "unroll_mode": 64,
                "raw_maxrregcount": 146,
            },
            "Stage alpha=exp(g) and beta once per CTA together with shared K/Q.",
            "Since shared K/Q already synchronizes, this may remove duplicated scalar loads/expf without adding a barrier.",
        ),
        Variant(
            "serial078",
            "raw_cuda_ksplit_cached_group2_shared_kq_r144_v16",
            "tileops_raw_cuda_flastyle_kernel",
            "bfloat16",
            1,
            32,
            128,
            128,
            {
                "v_tile": 16,
                "threads": 32,
                "raw_algo": 9,
                "raw_group_size": 2,
                "unroll_mode": 64,
                "raw_maxrregcount": 144,
            },
            "Fine-bracket the register-cap neighborhood below the accepted shared K/Q r146 point.",
            "If serial067 is sensitive to the cap value rather than only the cap flag, r144 may reveal a lower-side schedule change.",
        ),
        Variant(
            "serial079",
            "raw_cuda_ksplit_cached_group2_shared_kq_r148_v16",
            "tileops_raw_cuda_flastyle_kernel",
            "bfloat16",
            1,
            32,
            128,
            128,
            {
                "v_tile": 16,
                "threads": 32,
                "raw_algo": 9,
                "raw_group_size": 2,
                "unroll_mode": 64,
                "raw_maxrregcount": 148,
            },
            "Fine-bracket the register-cap neighborhood above the accepted shared K/Q r146 point.",
            "If the upper side keeps the same 104-register allocation but changes instruction scheduling favorably, r148 may improve over r146.",
        ),
        Variant(
            "serial080",
            "raw_cuda_ksplit_cached_group2_shared_kq_preptr_r146_v16",
            "tileops_raw_cuda_flastyle_kernel",
            "bfloat16",
            1,
            32,
            128,
            128,
            {
                "v_tile": 16,
                "threads": 32,
                "raw_algo": 15,
                "raw_group_size": 2,
                "unroll_mode": 64,
                "raw_maxrregcount": 146,
            },
            "Precompute K/Q/state/V/O base pointers inside the accepted shared K/Q r146 structure.",
            "If repeated address arithmetic is still visible after ptxas optimization, this should reduce duration without changing memory traffic.",
        ),
        Variant(
            "serial081",
            "raw_cuda_ksplit_cached_group2_shared_kq_r146_lb3_v16",
            "tileops_raw_cuda_flastyle_kernel",
            "bfloat16",
            1,
            32,
            128,
            128,
            {
                "v_tile": 16,
                "threads": 32,
                "raw_algo": 9,
                "raw_group_size": 2,
                "unroll_mode": 64,
                "raw_maxrregcount": 146,
                "raw_min_blocks_per_sm": 3,
            },
            "Apply __launch_bounds__(32, 3) to the accepted shared K/Q r146 structure.",
            "If stronger occupancy pressure changes ptxas scheduling without introducing spills, it may improve over the min_blocks=1/2 variants.",
        ),
        Variant(
            "serial082",
            "raw_cuda_ksplit_cached_group2_shared_kq_r146_unroll_auto_v16",
            "tileops_raw_cuda_flastyle_kernel",
            "bfloat16",
            1,
            32,
            128,
            128,
            {
                "v_tile": 16,
                "threads": 32,
                "raw_algo": 9,
                "raw_group_size": 2,
                "unroll_mode": 1,
                "raw_maxrregcount": 146,
            },
            "Use plain #pragma unroll instead of explicit unroll64 in the accepted shared K/Q r146 structure.",
            "If the compiler can choose a better expansion than the explicit full chunk count, this may improve schedule quality.",
        ),
        Variant(
            "serial083",
            "raw_cuda_ksplit_cached_group2_shared_kq_leader_beta_r146_v16",
            "tileops_raw_cuda_flastyle_kernel",
            "bfloat16",
            1,
            32,
            128,
            128,
            {
                "v_tile": 16,
                "threads": 32,
                "raw_algo": 16,
                "raw_group_size": 2,
                "unroll_mode": 64,
                "raw_maxrregcount": 146,
            },
            "Load beta only on the group leader lane in the accepted shared K/Q r146 structure.",
            "If non-leader beta liveness contributes to register pressure or scheduling, this may improve without changing the math.",
        ),
        Variant(
            "serial084",
            "raw_cuda_ksplit_cached_group2_shared_kq_leader_beta_r144_v16",
            "tileops_raw_cuda_flastyle_kernel",
            "bfloat16",
            1,
            32,
            128,
            128,
            {
                "v_tile": 16,
                "threads": 32,
                "raw_algo": 16,
                "raw_group_size": 2,
                "unroll_mode": 64,
                "raw_maxrregcount": 144,
            },
            "Combine leader-only beta load with the lower r144 cap.",
            "If the leader-beta structure wants slightly lower register pressure than serial067, this may improve the near-miss serial083 result.",
        ),
        Variant(
            "serial085",
            "raw_cuda_ksplit_cached_group2_shared_kq_leader_beta_r145_v16",
            "tileops_raw_cuda_flastyle_kernel",
            "bfloat16",
            1,
            32,
            128,
            128,
            {
                "v_tile": 16,
                "threads": 32,
                "raw_algo": 16,
                "raw_group_size": 2,
                "unroll_mode": 64,
                "raw_maxrregcount": 145,
            },
            "Fine-bracket the leader-only beta structure between r144 and r146.",
            "If r144 and r146 are near misses due to ptxas scheduling, r145 may be the local best.",
        ),
        Variant(
            "serial086",
            "raw_cuda_ksplit_cached_group2_shared_kq_leader_beta_r143_v16",
            "tileops_raw_cuda_flastyle_kernel",
            "bfloat16",
            1,
            32,
            128,
            128,
            {
                "v_tile": 16,
                "threads": 32,
                "raw_algo": 16,
                "raw_group_size": 2,
                "unroll_mode": 64,
                "raw_maxrregcount": 143,
            },
            "Probe the lower side of the leader-only beta register-cap neighborhood.",
            "If r145 is not unique, r143 should remain competitive; if it regresses, the cap optimum is narrow.",
        ),
        Variant(
            "serial087",
            "raw_cuda_ksplit_cached_group2_shared_kq_leader_beta_r145_confirm_v16",
            "tileops_raw_cuda_flastyle_kernel",
            "bfloat16",
            1,
            32,
            128,
            128,
            {
                "v_tile": 16,
                "threads": 32,
                "raw_algo": 16,
                "raw_group_size": 2,
                "unroll_mode": 64,
                "raw_maxrregcount": 145,
            },
            "Repeat the current tentative best leader-only beta r145 configuration.",
            "If serial085 was noise, the confirmation run should fall back to the serial067/084 range.",
        ),
        Variant(
            "serial088",
            "raw_cuda_ksplit_cached_group2_shared_kq_inline_beta_r146_v16",
            "tileops_raw_cuda_flastyle_kernel",
            "bfloat16",
            1,
            32,
            128,
            128,
            {
                "v_tile": 16,
                "threads": 32,
                "raw_algo": 17,
                "raw_group_size": 2,
                "unroll_mode": 64,
                "raw_maxrregcount": 146,
            },
            "Load beta directly inside the group leader branch in the accepted shared K/Q structure.",
            "If the explicit beta_val live range in raw_algo=16 was the issue, this should keep the specialization without added scalar liveness.",
        ),
        Variant(
            "serial089",
            "raw_cuda_ksplit_cached_group2_shared_kq_inline_beta_fixed_r146_v16",
            "tileops_raw_cuda_flastyle_kernel",
            "bfloat16",
            1,
            32,
            128,
            128,
            {
                "v_tile": 16,
                "threads": 32,
                "raw_algo": 17,
                "raw_group_size": 2,
                "unroll_mode": 64,
                "raw_maxrregcount": 146,
            },
            "Rerun the inline leader-beta hypothesis after fixing the generator ordering bug.",
            "If direct in-branch beta use shortens liveness, this may improve over both serial067 and raw_algo=16.",
        ),
        Variant(
            "serial090",
            "raw_cuda_ksplit_cached_group2_shared_kq_r145_v16",
            "tileops_raw_cuda_flastyle_kernel",
            "bfloat16",
            1,
            32,
            128,
            128,
            {
                "v_tile": 16,
                "threads": 32,
                "raw_algo": 9,
                "raw_group_size": 2,
                "unroll_mode": 64,
                "raw_maxrregcount": 145,
            },
            "Fill the missing r145 cap point in the stable shared K/Q raw_algo=9 family.",
            "If serial067's r146 best is a narrow ptxas scheduling point, r145 may match or beat it.",
        ),
        Variant(
            "serial091",
            "raw_cuda_ksplit_cached_group2_shared_kq_r147_v16",
            "tileops_raw_cuda_flastyle_kernel",
            "bfloat16",
            1,
            32,
            128,
            128,
            {
                "v_tile": 16,
                "threads": 32,
                "raw_algo": 9,
                "raw_group_size": 2,
                "unroll_mode": 64,
                "raw_maxrregcount": 147,
            },
            "Fill the missing r147 cap point in the stable shared K/Q raw_algo=9 family.",
            "If r146 is not unique on the upper side, r147 should remain competitive or improve.",
        ),
        Variant(
            "serial092",
            "raw_cuda_ksplit_cached_group2_shared_kq_r146_confirm_v16",
            "tileops_raw_cuda_flastyle_kernel",
            "bfloat16",
            1,
            32,
            128,
            128,
            {
                "v_tile": 16,
                "threads": 32,
                "raw_algo": 9,
                "raw_group_size": 2,
                "unroll_mode": 64,
                "raw_maxrregcount": 146,
            },
            "Repeat the stable serial067 shared K/Q r146 configuration after later codegen additions.",
            "If serial067 remains reproducible, this should recover the best latency range without structural changes.",
        ),
        Variant(
            "serial093",
            "raw_cuda_ksplit_cached_group2_shared_kq_r146_confirm2_v16",
            "tileops_raw_cuda_flastyle_kernel",
            "bfloat16",
            1,
            32,
            128,
            128,
            {
                "v_tile": 16,
                "threads": 32,
                "raw_algo": 9,
                "raw_group_size": 2,
                "unroll_mode": 64,
                "raw_maxrregcount": 146,
            },
            "Second confirmation of the stable serial067 shared K/Q r146 configuration after an NCU outlier.",
            "If the NCU outlier was profiler noise, this run should again show the 104-register shape and best latency range.",
        ),
    ]


def variants(variant_set: str = "all") -> list[Variant]:
    if variant_set == "restart001_010":
        return variants_restart001_010()
    if variant_set == "restart011_020":
        return variants_restart011_020()
    if variant_set == "serial":
        return variants_serial()
    if variant_set == "all":
        return variants_restart001_010() + variants_restart011_020() + variants_serial()
    raise ValueError(f"unknown variant set: {variant_set}")


def decide(record: dict[str, Any], best_by_shape: dict[tuple[int, int, int, int, str], float]) -> str:
    if not record["correct"]:
        stage = record.get("error_stage")
        return f"reject_{stage}" if stage else "reject_correctness"
    if record["backend"] == "fla":
        return "external_baseline"
    latency = record["latency"]["latency_ms"]
    key = (
        record["batch"],
        record["heads"],
        record["dim_k"],
        record["dim_v"],
        record["dtype"],
    )
    fla = best_by_shape.get(key)
    if fla is None:
        return "candidate_no_fla_baseline"
    ratio = latency / fla
    if ratio <= 1.05:
        return "candidate_competitive"
    if ratio <= 1.50:
        return "candidate_gap_moderate"
    return "reject_perf_gap"


def append_log(path: Path, record: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(f"\n## {record['variant_id']} {record['decision']}\n\n")
        f.write("```text\n")
        f.write(f"backend: {record['backend']}\n")
        f.write(f"family: {record['family']}\n")
        f.write(f"dtype: {record['dtype']}\n")
        f.write(f"shape: B={record['batch']}, H={record['heads']}, DK={record['dim_k']}, DV={record['dim_v']}\n")
        f.write(f"config: {record['config']}\n")
        f.write(f"hypothesis: {record['hypothesis']}\n")
        f.write(f"gpu: {record.get('gpu')}\n")
        f.write(f"correct: {record['correct']}\n")
        f.write(f"errors: {record['errors']}\n")
        f.write(f"latency: {record.get('latency')}\n")
        if record.get("fla_latency_ms") is not None:
            f.write(f"fla_latency_ms: {record['fla_latency_ms']}\n")
            f.write(f"latency_vs_fla: {record['latency_vs_fla']}\n")
        if record.get("error"):
            f.write(f"error: {record['error']}\n")
        f.write(f"decision: {record['decision']}\n")
        f.write("```\n")


def failure_record(v: Variant, run_id: str, gpu: dict[str, Any], stage: str, exc: BaseException) -> dict[str, Any]:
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
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument(
        "--append-output",
        action="store_true",
        help="Append JSONL records instead of replacing the output file.",
    )
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeat", type=int, default=50)
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--seed", type=int, default=20260610)
    parser.add_argument(
        "--variant-set",
        choices=["restart001_010", "restart011_020", "serial", "all"],
        default="restart001_010",
    )
    parser.add_argument(
        "--variant-id",
        default=None,
        help="Run exactly one variant. Use this for serial AKO rounds.",
    )
    args = parser.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.log.parent.mkdir(parents=True, exist_ok=True)

    run_id = time.strftime("%Y%m%d_%H%M%S")
    gpu = gpu_metadata()
    best_fla_by_shape: dict[tuple[int, int, int, int, str], float] = {}

    output_mode = "a" if args.append_output else "w"
    with args.output.open(output_mode, encoding="utf-8") as out:
        selected = variants(args.variant_set)
        if args.variant_id is not None:
            selected = [v for v in selected if v.variant_id == args.variant_id]
            if not selected:
                raise ValueError(f"variant {args.variant_id!r} not found in {args.variant_set}")

        for idx, v in enumerate(selected):
            try:
                inputs = make_inputs(v, args.seed + idx)
                ref = reference(*inputs)
                try:
                    fn, call_args = make_callable(v, inputs)
                except BaseException as exc:
                    rec = failure_record(v, run_id, gpu, "compile", exc)
                    rec["decision"] = decide(rec, best_fla_by_shape)
                    out.write(json.dumps(rec, sort_keys=True) + "\n")
                    out.flush()
                    append_log(args.log, rec)
                    print(json.dumps(rec, sort_keys=True))
                    continue

                try:
                    with torch.no_grad():
                        got = fn(*call_args) if call_args else fn()
                    torch.cuda.synchronize()
                except BaseException as exc:
                    rec = failure_record(v, run_id, gpu, "runtime", exc)
                    rec["decision"] = decide(rec, best_fla_by_shape)
                    out.write(json.dumps(rec, sort_keys=True) + "\n")
                    out.flush()
                    append_log(args.log, rec)
                    print(json.dumps(rec, sort_keys=True))
                    continue

                errors = max_errors(got, ref, v.backend)
                correct = passes_correctness(v.dtype, errors)
                latency = bench_ci(fn, call_args, args.warmup, args.repeat, args.trials)
                rec = {
                    "run_id": run_id,
                    "gpu": gpu,
                    **asdict(v),
                    "correct": correct,
                    "errors": errors,
                    "latency": latency,
                }

                key = (v.batch, v.heads, v.dim_k, v.dim_v, v.dtype)
                if correct and v.backend == "fla":
                    best_fla_by_shape[key] = latency["latency_ms"]
                if correct and v.backend != "fla" and key in best_fla_by_shape:
                    rec["fla_latency_ms"] = best_fla_by_shape[key]
                    rec["latency_vs_fla"] = latency["latency_ms"] / best_fla_by_shape[key]

                rec["decision"] = decide(rec, best_fla_by_shape)
            except BaseException as exc:
                rec = failure_record(v, run_id, gpu, "runner", exc)
                rec["decision"] = decide(rec, best_fla_by_shape)

            out.write(json.dumps(rec, sort_keys=True) + "\n")
            out.flush()
            append_log(args.log, rec)
            print(json.dumps(rec, sort_keys=True))


if __name__ == "__main__":
    main()
