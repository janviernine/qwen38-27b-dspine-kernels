#!/usr/bin/env python3
"""Standalone M-sweep for the NVFP4 Marlin path SGLang uses for the 27B's 400 linears.

Question: at c1 the verify GEMM runs at M=17 (1 token + 16 drafts) and the profiler says
1,357 GB/s against a measured 1,640 GB/s GEMV ceiling. Is the 18% M-padding, or the
fp32-reduce scratch buffer (USE_FP32_REDUCE_DEFAULT=True allocates ~6 MB per call)?

Reads nothing from the checkpoint: builds one synthetic NVFP4 layer with the real shapes
(N=13824, K=5120) and the real quant layout (U8 weights, F8_E4M3 group scales, global).
"""
import sys
import time

import torch

sys.path.insert(0, "/workspace/.venv-dspine/lib/python3.12/site-packages")
from sglang.srt.layers.quantization.marlin_utils import marlin_make_workspace
from sglang.srt.layers.quantization.marlin_utils_fp4 import (
    apply_fp4_marlin_linear,
    prepare_nvfp4_layer_for_marlin,
)

N, K = 13824, 5120          # layers.0.mlp.down_proj-ish: the widest target linear
DEV = torch.device("cuda:0")


class Layer(torch.nn.Module):
    pass


def build():
    l = Layer()
    l.weight = torch.randint(0, 256, (N, K // 2), dtype=torch.uint8, device=DEV)
    l.weight_scale = torch.rand(N, K // 16, device=DEV, dtype=torch.float32).to(torch.float8_e4m3fn)
    l.weight_global_scale = torch.tensor(1.0, device=DEV)
    l.output_size_per_partition = N
    l.input_size_per_partition = K
    l.params_dtype = torch.bfloat16
    l.quant_config = None
    prepare_nvfp4_layer_for_marlin(l)
    return l


def bench(l, M, ws, use_fp32_reduce, iters=200):
    x = torch.randn(M, K, device=DEV, dtype=torch.bfloat16)
    for _ in range(20):
        apply_fp4_marlin_linear(x, l.weight, l.weight_scale, l.weight_global_scale,
                                ws, N, K, use_fp32_reduce=use_fp32_reduce)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        apply_fp4_marlin_linear(x, l.weight, l.weight_scale, l.weight_global_scale,
                                ws, N, K, use_fp32_reduce=use_fp32_reduce)
    torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / iters
    nbytes = N * K * 0.5 + (N * K // 16) * 1          # U8 weights + fp8 group scales
    return dt, nbytes / dt / 1e9


def main():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    l = build()
    ws = marlin_make_workspace(DEV)
    nbytes = N * K * 0.5 + (N * K // 16)
    print(f"layer N={N} K={K}  weight+scales = {nbytes/1e6:.1f} MB\n")
    print(f"{'M':>4} {'fp32_reduce':>12} {'us/call':>9} {'GB/s':>8}")
    for M in (1, 17, 32, 64):
        for fr in (True, False):
            try:
                dt, gbs = bench(l, M, ws, fr)
                print(f"{M:>4} {str(fr):>12} {dt*1e6:>9.1f} {gbs:>8.0f}", flush=True)
            except Exception as e:
                print(f"{M:>4} {str(fr):>12}  FAILED: {type(e).__name__}: {e}", flush=True)
    print("\nceiling reference: 1,640 GB/s measured read-only stream (docs/TPS-ROADMAP.md §13)")


if __name__ == "__main__":
    main()
