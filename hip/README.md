# RiverFlash HIP backend

This directory is the AMD ROCm/HIP backend for RiverFlash. The upstream CUDA
tree under `native/` is retained unmodified as the reference implementation.

## Verified on this machine

- GPU: AMD Radeon 8060S Graphics, `gfx1151`, RDNA 3.5, wave32
- Runtime: ROCm core-10.0 / HIP 7.15, clang 23, rocWMMA 2.2.1
- Unified memory: 128 GB LPDDR5X (112 GiB visible to HIP)
- Build: CMake 4.2 + Ninja + `/opt/rocm/core-10.0/lib/llvm/bin/clang++`

## Build and run

```bash
cmake -S hip -B hip/build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_HIP_COMPILER=/opt/rocm/core-10.0/lib/llvm/bin/clang++
cmake --build hip/build -j
./hip/build/rf_smoke
```

Current output:

```text
device: AMD Radeon 8060S Graphics | arch: gfx1151 | CUs: 20 | warp: 32 | mem: 112.0 GiB
bf16 gemm 128x128x128: max_abs=3.33786e-06 max_rel=0.000974448
int8 groupwise gemm 128x128x128 g=64: max_abs=9.53674e-07 max_rel=0.000528924
SMOKE OK
```

## Implemented

| Kernel | Path | Numerics |
|---|---|---|
| `bf16_gemm` | native gfx1151 WMMA through rocWMMA, 16x16x16 wave32 fragments (A·B) | checked against a float CPU oracle |
| `bf16_gemm_nt` | A·Wᵀ with weight layout [out,in] and optional bias, bf16 output | checked against a float CPU oracle |
| `i8_groupwise_gemm` | INT8 per-row/per-column group scales, int32 dot accumulation | checked against an int32 + scale CPU oracle |
| `rf_core` | hipified upstream core: HIP arena/heap/ring/pinned uploader, safetensors streaming, OS helpers | `rf_core_smoke` loads `qwen3vl-act-scales.safetensors` and the real 20.97 GB `minimax_h3_ref2va_pruned_int8_convrot.safetensors` (932 tensors) on gfx1151 |
| `rmsnorm_bf16` | wave32 warp-reduced RMSNorm | `rf_ops_smoke`: max_rel 0.0039 |
| `rope_bf16` | in-place rotate-half RoPE | `rf_ops_smoke`: max_rel 0.0038 |
| `attention_bf16` | wave32 causal GQA online-softmax attention | `rf_ops_smoke`: max_rel 0.0039 |
| `convrot_quantize_bf16` | H3 INT8 ConvRot: 256-element 2D Walsh-Hadamard (16x16) + one scale per row | `rf_convrot_smoke`: exact code/scale match against CPU |
| `i8_rowwise_gemm` | rocWMMA INT8 16x16x32 WMMA + per-row scales, bf16 output | `rf_convrot_smoke`: max_rel 0.0033 |

The INT8 kernel is the correctness path for H3 INT8 ConvRot. It is deliberately
simple; the optimized WMMA/dot4 path replaces it after the end-to-end engine is
correct.

## Port map

The upstream engine is 99 CUDA sources plus 27 CUDA headers. The port proceeds
in this order:

1. **Core runtime** (`src/core`): CUDA runtime → HIP, `cudaStream_t`, events,
   host/device copies, safetensors, pinned uploader, unified-memory allocator.
2. **Elementwise kernels** (`norm`, `rope`, `conv`, `rope`, `quantize`,
   `convrot`): direct HIP ports; no NVIDIA tensor-core dependency.
3. **Linear** (`src/kernels/linear`): bf16 via rocWMMA/hipBLASLt; INT8
   groupwise via the gfx1151 WMMA or `v_dot4_i32_i8` path; W4A8 after INT8.
4. **Attention** (`src/kernels/attn`): replace `mma.sync`/`ldmatrix`/PTX with
   gfx1151 WMMA plus a wave32 online-softmax flash attention.
5. **H3 models** (`src/models/h3`): DiT, Qwen3-VL encoder, video/audio VAEs,
   DWD head, pipeline.
6. **NVFP4 / `_120a`**: not applicable to gfx1151. These Blackwell-only paths
   are excluded; INT8/W4A8/bf16 cover the P0/P1 checkpoints.

## Deliberately excluded on gfx1151

- `*_120a.cu` (sm_120a Blackwell NVFP4 / fp4 attention)
- `w4a4_c.cu`
- CUTLASS/CuTe NVFP4 GEMM paths
- NVIDIA `mma.sync`, `ldmatrix`, `cp.async`, and PTX cache-policy asm

None of these are silently emulated. The AMD path implements the same math with
gfx1151 instructions or hipBLASLt/rocWMMA, and the engine reports the actual
backend.

## Remaining for the first generated video + synchronized audio

The HIP kernels and core runtime are working and numerically checked, but the
full H3 pipeline is not yet wired. Remaining work:

1. **Linear dispatch + fused epilogues**: bind `tela::linear` to `i8_rowwise_gemm`
   / `convrot_quantize_bf16` / `bf16_gemm_nt`; add fused RMSNorm+ConvRot
   (`quantize_norm`), SwiGLU GEMM, residual/gate epilogues and LoRA fold/branch.
2. **Remaining kernels**: conv1d/conv3d, video/audio VAE attention and quant,
   Qwen3-VL ops, sampler/DWD/upscaler kernels, codec helpers.
3. **Host model layer**: hipify `src/nn`, `src/models/h3`, `src/models/qwen3vl`,
   `src/plan`, `src/lora` and `src/engine`; replace the CUDA CUTLASS/`int8.cu`
   dispatch with the HIP linear path; exclude `_120a`, `w4a4_c`, NVFP4 and the
   NVIDIA-only Spark/fp4 PTX paths on gfx1151.
4. **CLI/pipeline**: build `apps/tela`, load `minimax_h3_ref2va_pruned_int8_convrot`
   + the existing Qwen3-VL / video VAE / audio VAE checkpoints, run one Ref2VA
   render and check video/audio frame alignment.

No generated video has been produced yet. The existing ComfyUI, Riverfield and
BlackRiver Workspace installations are untouched; the real checkpoints were
only mmap-read by `rf_core_smoke`.

## Notes

- `--disable-dynamic-vram` and unified-memory residency are first-class design
  constraints, not CUDA defaults.
- Model weights are read from the caller's checkpoint paths; this backend does
  not download or relicense model files. See `../MODELS.md`.
