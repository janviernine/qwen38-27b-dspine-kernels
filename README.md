# Qwen3.8-27B abliterated + DSpine b16 — single-stream (c1) kernel work

Working repo for pushing **c1 decode throughput** past the current plateau on one
RTX PRO 6000 Blackwell (96 GB, SM120). Not a fork of anything: patches here are
developed against a pinned engine and measured on the box they ship to.

## The machine and the pins

| | |
|---|---|
| GPU | NVIDIA RTX PRO 6000 Blackwell Workstation Edition, 97,887 MiB, driver 581.42 |
| Engine | SGLang **0.5.22** (`/workspace/.venv-dspine`) + `sglang_dspine` 0.2.0 editable |
| Kernels | flashinfer-python **0.7.1**, torch 2.14.1+cu130, CUDA 13.0 |
| Target | `Qwen3.8-27B-Heretic-NVFP4` (W4A16, `modelopt_fp4`, 20 GB) |
| Drafter | `tencent/Qwen3.8-27B-DSpine-b16` (BF16, block 16, 3.8 GB) |
| Serve | `serving/serve-dspine.sh` — slots 40, graphs 1 2 4 8, maxreq 8, fp8 KV, 262k ctx |

## Baseline (measured, not claimed)

| metric | value | how |
|---|---:|---|
| c1, 512-tok code prompt | **270–280 tok/s** | `bench/bench-vllm.py`, 3x256 + 2x512, temp 0 |
| c1, median of 6 prompt classes | 165–179 tok/s | skill harness, median of 6 |
| aggregate C4 / C8 | 498–514 / 611–695 tok/s | `bench-concurrency.py` |
| acceptance (median `accept len`) | 3.53 mixed, 5.40 code | server log |
| prefill 4k / 32k | 5.8k / 5.2k tok/s | cold prompt |
| peak VRAM | 69.6 GiB | nvidia-smi |

Roofline: 1,640 GB/s measured (read-only stream) over 20.27 GB/step = **437 tok/s** at
acceptance 5.40, **286** at 3.53. We are at 64% / 62% of those.

## Where the 18.8 ms step goes (profiler, CUDA-graph aware)

| kernel | ms/step | share | note |
|---|---:|---:|---|
| Marlin / `mm_fp4`, 262 calls | 10.08 | 54% | 1,357 GB/s = **82%** of measured GEMV |
| cutlass bf16 (lm_head 1.66 + draft 1.94) | 3.60 | 19% | lm_head already ~1,610 GB/s |
| ReplaySSM state kernel, 48 layers | 1.17 | 6% | one launch per GDN layer |
| `_causal_conv1d_update_kernel`, 48/step | 0.73 | 4% | one launch per layer |
| fused add+rmsnorm, 136 calls | 0.35 | 2% | — |
| attention (all backends) | 0.20 | 1% | — |
| idle gaps | 1.87 | 10% | launch/serialisation between captured regions |

## The three levers (branches)

1. `marlin-m17` — the GEMM runs at M=17 (1 token + 16 drafts). Hypothesis: a tile sized
   for 32 pads half the rows and wastes bandwidth. Test: standalone M-sweep 1/17/32/64 on
   the real shapes. If there is a cliff at 17, a skinny/GEMV path is worth writing.
2. `replayssm-batch` — 48 single-layer launches per step for a state update.
3. `graph-gaps` — 1.87 ms of idle between captured regions.

## Already closed (do not re-open)

- verification width: 12 measured 274.9 vs 278.0; >16 structurally impossible
- SPS tuning: ran 2026-11-13, only ever compared 16-vs-16 and 32-vs-32 (ratio 1.0, no candidate)
- DSpark drafter 200 tok/s, DFlash2 published 21% behind DSpine on acceptance
- bf16 KV -8%; trtllm_mha rejected; fa4 target rejected; CDS/overlap/page-size flat
- 40+ flag arms landed 277–284
