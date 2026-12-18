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
  -DCMAKE_CXX_COMPILER=/opt/rocm/core-10.0/lib/llvm/bin/clang++ \
  -DCMAKE_HIP_COMPILER=/opt/rocm/core-10.0/lib/llvm/bin/clang++
cmake --build hip/build -j
./hip/build/rf_smoke
./hip/build/engine/rf_flash_smoke
./hip/build/engine/rf_conv_smoke
./hip/build/engine/rf_linear_smoke
./hip/build/engine/rf_attn_smoke
```

The first complete native H3 Ref2VA render (832x480, 73 frames, synchronized
32 kHz stereo audio) is documented in [RESULTS.md](RESULTS.md).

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
| `tela::linear` INT8 ConvRot + BF16 | hipBLAS INT8 GEMM (`HIPBLAS_COMPUTE_32I`) + fused dequant/bias epilogue; BF16 via rocWMMA; seeded stochastic ConvRot rounding for LoRA fold | `rf_linear_smoke`: int8 out_rel 0.00344; real H3 `blocks.0.attn.qkv_proj` max_rel 0.00274; hipBLAS INT8 ≈40 TFLOPS on gfx1151 |
| H3 DiT dense attention | rocWMMA bf16 flash attention (128 query rows/block, 32-key tiles, online softmax), full non-causal, exact QK RMSNorm + packed bf16 RoPE | `rf_attn_smoke`: max_abs 0.00159; causal reference differs by 1.03; ≈8.4 TFLOPS/layer at 9457 rows / 56 heads |
| `flash::attend` | HIP flash attention for Qwen3-VL / video VAE: GQA, causal/full, segments, prefix KV, key_bias, QK RMSNorm/RoPE, head_dim 64/72/128 | `rf_flash_smoke`: max_abs ≈0.0019 across all modes, prefix KV exact |
| conv3d | HIP im2col + hipBLAS GEMM/exact int32 epilogue; FP16 & INT8 ConvRot weight preparation | `rf_conv_smoke`: fp16 max_abs 0.00191, int8_rot max_abs 0.00257 |
| Video VAE kernels | ported patch/quant kernels, BF16 attention via `flash::attend`, encoder/decoder wired | used in verified end-to-end render |
| Audio VAE | conv1d/audio_vae kernels + hipBLAS dense GEMM | decoded synchronized 32 kHz stereo AAC in verified render |
| Full host engine + CLI | all `nn`, `models/h3`, `models/qwen3vl`, `plan`, `lora` fold, `engine`, `apps/tela` compiled as HIP; `rf_cli render` produces MP4 | complete Ref2VA run verified (see RESULTS.md) |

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

## Verified end-to-end render (first native gfx1151 H3 video)

`rf_cli render` completed a real dense INT8 Ref2VA generation using the local
model stack (DiT, Qwen3-VL 8B INT8 + Plato key, official INT8 video VAE, audio
VAE, Pika Ref2VA LoRA folded with `:fold`) and produced:

- `832x480`, H.264 High/yuv420p, `24 fps`, `73` frames, `3.041667 s`
- AAC-LC `32000 Hz` stereo, `3.042 s`, non-silent (RMS `0.1236`, peak `0.7007`)
- Wall time `4:16.77` (256.5 s); DiT `187.58 s`; VAE decode `62.03 s`; encode `2.46 s`
- Peak pipeline VRAM `23.71 GiB`; max host RSS `3.53 GB`
- Recognizable reference character animation with mouth movement during the
  English dialogue line `<d>[English] Hello there! It is so nice to meet you today!</d>`

See [RESULTS.md](RESULTS.md) for the exact command, measurements, hashes and
verification details. The generated MP4 (`.gitignore`d) is kept outside the git
tree at `/home/zardoz/riverflash-artifacts/riverflash_ref2va_832x480_73f.mp4`.

## Explicitly unsupported on gfx1151 (fail-fast)

These paths are not silently emulated; they throw a clear error if requested:
Spark routed/listed attention, KV reuse, chunked QKV attention (`--qkv-chunk`),
runtime `:branch` LoRA adapters (folded LoRA works), INT4/W4A8/NVFP4 DiT and
video-VAE paths, INT4 calibration/quantisation, DWD head, TAE preview decoder,
BF16 latent upscaler conv3d, and auxiliary model families (SeedVR2, RelayVSR,
Ideogram 4.6). Use `--spark off --qkv-chunk off --lora <file>:1.0:fold` and the
INT8/INT8-ConvRot checkpoints for the verified dense path.

## Notes

- `--disable-dynamic-vram` and unified-memory residency are first-class design
  constraints, not CUDA defaults.
- Model weights are read from the caller's checkpoint paths; this backend does
  not download or relicense model files. See `../MODELS.md`.
