# RiverFlash HIP backend

This directory is the AMD ROCm/HIP backend for RiverFlash. The upstream CUDA
tree under `native/` is retained unmodified as the reference implementation.
See the top-level [README](../README.md) for installation, supported hardware,
model requirements, production benchmarks and licensing/provenance, and
[MODELS.md](../MODELS.md) for checkpoint requirements and weight licensing.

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
./hip/build/rf_ops_smoke
./hip/build/rf_convrot_smoke
./hip/build/rf_core_smoke
./hip/build/engine/rf_flash_smoke
./hip/build/engine/rf_conv_smoke
./hip/build/engine/rf_linear_smoke
./hip/build/engine/rf_attn_smoke
./hip/build/engine/rf_dwd_smoke
./hip/build/engine/rf_spark_smoke
./hip/build/engine/rf_relayvsr_smoke
```

Complete native H3 renders are documented in [RESULTS.md](RESULTS.md): the
Ref2VA 6-step video-VAE run, the FL2VA + pi-H3 1.5 2-step DWD run, the hybrid
FL2VA + Ref2VA-conditioned DWD run, the Spark sparse-attention hybrid render
(all 832x480, 73 frames, synchronized 32 kHz stereo audio, DWD paths without
video VAE decode), and native RelayVSR x2/x4 upscaling (standalone and chained
after H3 DWD).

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
| H3 V8 INT8 dense attention | vendored Comfy Kitchen v0.2.44 HIP SageAttention (`ck.int8_attention`): per-row Q/K scales, per-16-key K scales, per-head V scales, `cta_q=128`/`cta_k=64`, INT8 WMMA QK + PV, bf16 in/out; logical row order scattered to the engine order and back | `rf_attn_smoke`: V8 reordered-row path max_abs 0.00351; standalone kernel cos 0.9969 at 8192 rows |
| H3 V8 SLA + BlockSparse | `H3SLAAttentionROCM` equivalent: sparse top-k SLA override on DiT blocks 0/1 and all blocks for 8192≤S<12288, BlockSparse `ck.sol_attn_chunked` on blocks 2..49 for S≥12288, dense fallback below 8192 | `rf_attn_smoke` SLA/BlockSparse oracles; 56-frame dialogue render transcribes identically to ComfyUI |
| Qwen3.8 27B text encoder | native hybrid GDN/GatedAttention W4A8 ConvRot: chunked delta rule (chunk 64, padded, inclusive Sklansky cumsum, triangular solve, hipBLASLt FP32 GEMMs), causal prefill math path (hipBLASLt) and flash fp32, per-kernel FMA-contracted RMSNorm, on-device mRoPE, Plato LoRA + CPU OpenBLAS projection + token0 sink | layer-by-layer and final conditioning bit-exact to ComfyUI on the 17-token fixture (0 FP32/BF16 diffs) |
| H3 pi-H3 1.5 DWD head | native HIP projection/expand/RoPE/QKV-split/unpatchify + rocWMMA indexed window attention (64 query rows/block, 32-key tiles, online softmax); FL2VA base + pi-H3 2/4-step adapter overlay/LoRA fold; 8-layer INT8/BF16 pixel refiner; bypasses video VAE decode | `rf_dwd_smoke`: all 7 kernels match CPU; indexed attention max_abs `0.00195` with tail masking and multi-tile queries; 832x480 73-frame 2-step render verified (see RESULTS.md) |
| H3 Spark sparse attention | native HIP port: rocWMMA BF16 reblock, FP16 reblock scoring, quantize/summarize, INT8 route score restricted to sparse tiles, exact INT8 QK + native INT8 WMMA PV (`P-128` exact correction) with register-state 2-lane/row softmax, summary keys/dense suffix; HIP Graph capture of Spark + cached reblock permutations; gfx1151 reports `mma_int8`, FP8/FP4 rejected | `rf_spark_smoke`: reblock factor/project, 8580-token bijection, large-dim route oracle 0 mismatches, quantize/summarize oracle, exact sparse/dense oracle max_abs `0.00195`; 311-frame production Spark hybrid optimized from 520.1 s to 318.4 s wall (see RESULTS.md) |
| `flash::attend` | HIP flash attention for Qwen3-VL / video VAE: GQA, causal/full, segments, prefix KV, key_bias, QK RMSNorm/RoPE, head_dim 64/72/128 | `rf_flash_smoke`: max_abs ≈0.0019 across all modes, prefix KV exact |
| conv3d | HIP im2col + hipBLAS GEMM/exact int32 epilogue; FP16 & INT8 ConvRot weight preparation; BF16 `kt=1` Conv3d via im2col + bf16 GEMM (`conv3d_bf16_hip.cpp`) | `rf_conv_smoke`: fp16 max_abs 0.00191, int8_rot max_abs 0.00257; RelayVSR DiT/Flash VAE end-to-end verified |
| RelayVSR window attention | rocWMMA BF16 2D-window flash attention (`window2d.cu`): 4 warps/block, 8x8 query tiles, per-plane union key boxes with exact per-query masks, GQA, online softmax, explicit planes and self-attention causal windows | `rf_relayvsr_smoke`: 4 CPU-oracle cases max_abs ≤ `0.0039` (D64/D128, clamp/clip, GQA, causal/self) |
| RelayVSR pipeline | native RelayVSR DiT (INT8 ConvRot) + Flash VAE (FP32) host pipeline and kernels; standalone `--upscaler relayvsr-x2/x4:detail=...` and chained after H3 DWD; original FPS, frame count and audio preserved | 311-frame 832x480 → 1664x960 x2 production artifact in 86.7 s wall; 73-frame H3 DWD + x2 chain in 106.8 s wall; 4-frame x4 smoke |
| Video VAE kernels | ported patch/quant kernels, BF16 attention via `flash::attend`, encoder/decoder wired | used in verified end-to-end render |
| Audio VAE | conv1d/audio_vae kernels + hipBLAS dense GEMM | decoded synchronized 32 kHz stereo AAC in verified render |
| Full host engine + CLI | all `nn`, `models/h3`, `models/qwen3vl`, `plan`, `lora` fold, `engine`, `apps/tela` compiled as HIP; `rf_cli render` produces MP4 | complete Ref2VA video-VAE run and pi-H3 1.5 DWD 2-step run verified (see RESULTS.md) |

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
5. **H3 models** (`src/models/h3`, `src/models/qwen35`): DiT, Qwen3.8 27B
   (GDN/GatedAttention) and Qwen3-VL encoders, video/audio VAEs, DWD head
   (ported), pipeline.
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
tree and is not redistributed.

## Verified end-to-end render (native gfx1151 pi-H3 1.5 DWD, no video VAE)

`rf_cli render` completed a real 2-step pi-Flow DWD generation from the local
FL2VA INT8 ConvRot base and the local pi-H3 1.5 2-step DWD adapter (73 applied
weight overrides + folded LoRAs), bypassing the video VAE decoder entirely:

- `832x480`, H.264 High/yuv420p, `24 fps`, `73` frames, `3.041667 s`
- AAC-LC `32000 Hz` stereo, `3.042 s`, non-silent (RMS `0.0772`, peak `0.4746`)
- Wall time `1:05.52` (65.52 s); pipeline `64.97 s`; DiT 2-step `56.15 s`;
  DWD head path + latent readback `3.65 s`; audio decode `0.22 s`
- Peak pipeline VRAM `21.16 GiB`; max host RSS `1.24 GB`
- No video VAE load or decode occurred (`decode dwd_head: SolH3DWDHead`)
- Visually inspected: consistent orange cartoon fox, waving paw and talking
  mouth motion, clean frames, no blank/corrupt frames or visible block seams

The 4-step pi-H3 1.5 DWD adapter was also smoke-tested end-to-end (320x512,
5 frames, piflow 4-step schedule, synchronized audio). See
[RESULTS.md](RESULTS.md) for exact commands, kernel checks, measurements and
verification details.

## Verified hybrid render (FL2VA DiT + true Ref2VA conditioning + pi-H3 DWD)

`rf_cli render` also completed a reference-conditioned hybrid render while
retaining the **FL2VA** DiT checkpoint (no checkpoint substitution):

- `--checkpoint minimax_h3_fl2va_pruned_int8_convrot.safetensors`
- `--ref ref_character.png` — true H3 Ref2VA conditioning: both Qwen3-VL vision
  prompt tokens and a video-VAE-encoded reference latent segment
  (`kind=ref_img`), plus the same path supports multiple `--ref` images
  (two-reference smoke run verified)
- `--dwd-adapter pi_h3_1_5_2step_dwd_adapter_int8_convrot.safetensors` (73
  weight overrides + folded LoRAs), `--lora none`
- pi-Flow `--steps 2 --shift 12/3 --cfg 1.0`, direct pixel DWD decode, native
  32 kHz stereo audio generation

Result: `832x480`, H.264 High, `73` frames, `24 fps`, `3.041667 s`; AAC-LC
`32000 Hz` stereo `3.042 s` non-silent (RMS `0.0858`, peak `0.5699`).
Wall `1:12.49` (pipeline `71.99 s`; DiT `62.49 s`; DWD head path `3.79 s`;
encode `0.42 s`; audio decode `0.23 s`; peak VRAM `21.44 GiB`; max RSS
`1.30 GB`; output `448,922 bytes`; SHA-256
`282b71f8e5e7a1ad5bf9c6f9e77a6522b872b8511f93a12c6b1b5db615200aa7`).
The reference image was encoded through the video VAE **encoder** only; the
video VAE decoder was never loaded or executed on the DWD path
(`dwd_adapter conditioning=ref2va refs=1 dit=checkpoint
video_vae_encoder=used video_vae_decoder=bypass`, `decode dwd_head:
SolH3DWDHead`, `vae SolH3DWDHead`). The generated flat-vector orange fox,
background and waving/talking motion closely match `ref_character.png`
(unlike the prompt-only FL2VA DWD render).

## Spark sparse attention render (FL2VA + Ref2VA + pi-H3 DWD)

`rf_cli render` completed the same hybrid FL2VA + true Ref2VA-conditioned
pi-H3 1.5 2-step DWD render with Spark sparse attention enabled on both steps
(`--spark on --spark-min-rows 4096 --spark-warmup 0`):

- `832x480`, H.264 High/yuv420p, `24 fps`, `73` frames, `3.041667 s`
- AAC-LC `32000 Hz` stereo, `3.042 s`, non-silent (RMS `0.0841`, peak `0.5278`)
- Wall `0:59.26` (pipeline `58.74 s`; DiT `49.43 s`; DWD head path `3.70 s`;
  encode `0.42 s`; audio decode `0.23 s`; peak VRAM `21.44 GiB`; max RSS
  `1.41 GB`; output `433,870 bytes`; SHA-256
  `af211171cc90f1e51febe078098746c5ec9155af52d17317712d538f7c761823`)
- Log: `gpu ... | int8.base.mma_int8.mma_int8`,
  `attention Spark fidelity | top-k 20 % | 0 dense steps`; FL2VA checkpoint
  retained, video VAE encoder used for `--ref`, video VAE decoder bypassed,
  `decode dwd_head: SolH3DWDHead`
- Frames inspected: clean flat-vector orange fox, waving/talking animation,
  no blank/corrupt frames or black blocks (max 4 black pixels/frame = eyes);
  mean adjacent-frame pixel diff `1.66`

A production-scale run of the same Spark + FL2VA + Ref2VA + DWD 2-step stack
was also verified with **4 reference images**, two interacting characters
(orange fox and lavender-grey raccoon) with alternating spoken dialogue, and
`--frames 311` (`832x480`, 24 fps, `12.958 s`). The recovery baseline
(`recovery-baseline-20261218`, commit `6e47b78`) rendered in `8:40.09` (DiT
`497.06 s`); profiling showed `spark_exact_kernel` at 66.8% and INT8 hipBLAS
GEMMs at 26.9% of kernel time. After native INT8 WMMA PV + register-state
softmax, tiled INT8 ConvRot WMMA for `out_proj`/`fc2`, and HIP Graph support
for Spark reblock permutation capture, the optimized production run completed
in **`5:18.43`** (pipeline `317.14 s`, DiT **`296.09 s`**, DWD head path
`13.35 s`, peak VRAM `21.88 GiB`, max RSS `1.76 GB`, output `1,894,001 bytes`,
SHA-256
`01e64ccdc4655d238839a6bb88f2590b7a45a17d44d699c04e3329aece42595b`) with
`cuda_graph=ON(nodes=5950,replays=1)` — **38.8% faster wall** with unchanged
resolution/frames/weights/4 refs/Spark top-k 20%, no video VAE decode, both
characters present, native audio non-silent (RMS `0.1179`, peak `0.9992`).
The baseline artifact/log are preserved alongside as `*_baseline.mp4`; see
[RESULTS.md](RESULTS.md) for the profile, Oracle checks and integrity details.

## Native RelayVSR upscale (standalone and chained after H3 DWD)

`rf_cli render` also runs RelayVSR x2/x4 natively on `gfx1151`:

- Standalone: `rf_cli render -i input.mp4 --upscaler relayvsr-x2:detail=1 -o out.mp4`
  (or `relayvsr-x4`). On the 311-frame production artifact (832x480, 24 fps,
  12.958 s, stereo AAC), x2 produced `1664x960`, 311 frames, 24 fps and
  preserved the audio stream in `1:26.68` wall (`28.35 s` DiT / `55.68 s`
  Flash VAE decode, peak `7.11 GiB`). A 4-frame 128x128 x4 smoke produced
  `512x512` with the same 4 frames, 24 fps and audio.
- Chained after H3 DWD: append `--upscaler relayvsr-x2:detail=1` to the H3
  render command. A 73-frame FL2VA + 4-ref Ref2VA + DWD 2-step render chained
  with x2 completed in `1:46.78` wall and produced `1664x960`, 73 frames,
  24 fps and `3.042 s` stereo AAC; the base H3 stage reported
  `cuda_graph=ON(nodes=2550,replays=1)`.
- `TELA_PROGRESS=1` emits line-oriented `[tela:progress] stage=... step=...
  steps=... block=... blocks=... frames=... width=... height=... stage_ms=...`
  events on stderr for both H3 and RelayVSR renders without changing output.

See [RESULTS.md](RESULTS.md) Milestone 7 for exact commands, hashes, frame,
audio and quality checks.

## Explicitly unsupported on gfx1151 (fail-fast)

These paths are not silently emulated; they throw a clear error if requested:
Spark listed key tiles and chunked-QKV Spark paths, KV reuse, chunked QKV
attention (`--qkv-chunk`), runtime `:branch` LoRA adapters (folded LoRA works),
INT4/W4A8/NVFP4 DiT and video-VAE paths, INT4 calibration/quantisation, TAE
preview decoder, H3 latent-upscaler conv3d (`kt=3`; the `kt=1` BF16 Conv3d
used by RelayVSR is implemented), and other auxiliary model families
(SeedVR2, Ideogram 4.6). Full non-chunked Spark routed attention is supported
on gfx1151; explicit FP8/FP4 attention requests are rejected.
Use `--qkv-chunk off --lora <file>:1.0:fold` and the INT8/INT8-ConvRot
checkpoints for the verified paths; DWD decoding uses
`--dwd-adapter <pi_h3_1_5_*step_dwd_adapter.safetensors>` on the compatible
FL2VA base.

## Notes

- `--disable-dynamic-vram` and unified-memory residency are first-class design
  constraints, not CUDA defaults.
- Model weights are read from the caller's checkpoint paths; this backend does
  not download, bundle or relicense model files. See [MODELS.md](../MODELS.md).
