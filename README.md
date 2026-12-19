# RiverFlash

Native C++20/HIP multimedia inference for AMD Strix Halo (`gfx1151`), derived
from Sfumato AI's [Tela](https://github.com/sfumato-ai/tela). RiverFlash runs
MiniMax-H3 video + synchronized audio generation, true multi-reference Ref2VA
conditioning, pi-H3 1.5 DWD decoding and Spark sparse attention in a native
HIP engine — no PyTorch, no ComfyUI runtime and no CPU fallback.

- **Source:** https://github.com/BlackRiver-AI/RiverFlash
- **Model card, configs and manifests:** https://huggingface.co/BlackRiverAI/RiverFlash
- **License:** Business Source License 1.1 (see [`LICENSE`](LICENSE)); not an
  official Sfumato AI release.
- **Model weights:** not included or redistributed here; see
  [`MODELS.md`](MODELS.md).

## Local console

`console/riverflash_console.py` is an independent local-only graphical console for RiverFlash and
Riverfield-scheduled generations. Start it beside a local Riverfield server:

```bash
python3 console/riverflash_console.py --riverfield http://127.0.0.1:3100 --port 8790
# open http://127.0.0.1:8790
```

It shows live inference stage/progress/ETA, hardware metrics with explicit unavailable states, the
creative brief and compiled H3 prompt with compiler provenance/references/settings/receipt,
structured native logs and media, H3 DWD vs RelayVSR stage timings, and safe cancellation through
the Riverfield scheduler. It binds loopback only, validates IDs/media names, and is not exposed by
the public MCP endpoint. See [`console/README.md`](console/README.md) and run
`python3 console/test_console.py`.

## Supported hardware

Only the configuration below has been validated end to end. Explicitly
unsupported paths fail with an error instead of silently falling back.

| Item | Validated configuration |
|---|---|
| GPU | AMD Radeon 8060S iGPU (`gfx1151`, RDNA 3.5, wave32, 20 CUs) in Ryzen AI Max+ 395 |
| Memory | 128 GB unified LPDDR5X (112 GiB visible to HIP) |
| OS / toolchain | Ubuntu 26.04; ROCm core-10.0 / HIP 7.15; clang 23; rocWMMA 2.2.1; hipBLAS; CMake 4.2 + Ninja |
| ROCm layout | `/opt/rocm/core-10.0` is the tested path; adjust `ROCWMMA_INCLUDE` / `RF_HIPBLAS_LIB` for a different ROCm installation |

Other AMD GPUs are not validated by this port. The upstream CUDA tree under
`native/` is kept only as the unmodified reference implementation; the
RiverFlash backend is `hip/` and builds for `gfx1151`. There are no prebuilt
RiverFlash binaries yet — build from source.

## Installation

Requirements: a working ROCm 10 / HIP 7 installation with rocWMMA 2.2.1,
hipBLAS, CMake ≥ 3.28, Ninja and a C++20 clang compiler.

```bash
git clone https://github.com/BlackRiver-AI/RiverFlash.git
cd RiverFlash

cmake -S hip -B hip/build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER=/opt/rocm/core-10.0/lib/llvm/bin/clang++
  -DCMAKE_HIP_COMPILER=/opt/rocm/core-10.0/lib/llvm/bin/clang++

cmake --build hip/build -j
```

Run the native smoke checks:

```bash
./hip/build/rf_smoke
./hip/build/rf_ops_smoke
./hip/build/rf_convrot_smoke
./hip/build/rf_core_smoke
./hip/build/engine/rf_linear_smoke
./hip/build/engine/rf_attn_smoke
./hip/build/engine/rf_dwd_smoke
./hip/build/engine/rf_flash_smoke
./hip/build/engine/rf_conv_smoke
./hip/build/engine/rf_spark_smoke
./hip/build/engine/rf_relayvsr_smoke
```

The engine binary is `hip/build/engine/rf_cli`. See [`hip/README.md`](hip/README.md)
and [`hip/RESULTS.md`](hip/RESULTS.md) for kernel details, verified commands
and full log/quality evidence. A verified V8 parity render command (short
known dialogue, 5 frames) is:

```bash
export TELA_MODELS=/path/to/riverflash-models
./hip/build/engine/rf_cli render \
  --checkpoint minimax_h3_fl2va_pruned_int8_convrot.safetensors \
  --quant dit=int8 --quant text=int8 --quant vae-video-dec=int8 \
  --lora none \
  --dwd-adapter pi_h3_1_5_2step_dwd_adapter_int8_convrot.safetensors \
  --sampler piflow --steps 2 --shift 12/3 --cfg 1.0 \
  --text-encoder qwen3.8_27b_uncensored_heretic_w4a8_convrot_v2.safetensors \
  --plato-key "$TELA_MODELS/plato_keys/minimax_h3_32b_pk_lora_vision_qwen3.8_27b.safetensors" \
  --video-vae minimax_h3_lynnreal_light_vae_int8_convrot.safetensors \
  --attention-profile v8 \
  --size 320x192 --frames 5 --audio generate --seed 42 \
  --prompt "A young woman says: 'Hello, it's so good to see you again.'" \
  --preview off -o riverflash_v8_5f.mp4
```

The token0 sink (`plato_keys/h3_qwen32b_token0_sink.safetensors`) is loaded
automatically from the Plato key directory for the Qwen3.8 encoder.

## Model requirements

RiverFlash hosts no checkpoints in this repository or in the Hugging Face
repository; the Hugging Face repo contains only documentation, configs and
tensor-layout manifests. Obtain every checkpoint from its upstream source
under its own license (see [`MODELS.md`](MODELS.md)). The verified V8 native
stack is:

| Role | Checkpoint file | Size | Notes |
|---|---|---:|---|
| DiT (FL2VA, DWD base) | `minimax_h3_fl2va_pruned_int8_convrot.safetensors` | 20,970,379,616 B (19.5 GiB) | INT8 ConvRot; same base for the FL2VA and Ref2VA V8 apps; SHA-256 `e889202c...`; manifest on HF |
| Text encoder | `qwen3.8_27b_uncensored_heretic_w4a8_convrot_v2.safetensors` | 17,898,990,032 B (16.7 GiB) | Native Qwen3.8 27B hybrid GDN/GatedAttention W4A8 ConvRot, vision tower + Plato LoRA/taps |
| Plato key | `plato_keys/minimax_h3_32b_pk_lora_vision_qwen3.8_27b.safetensors` | 859,268,668 B (820 MiB) | Qwen3.8→H3 5120-d projection, vision LoRA and taps |
| Plato token0 sink | `plato_keys/h3_qwen32b_token0_sink.safetensors` | 20,648 B | Forced-segmentation token-0 sink; loaded automatically |
| Video VAE | `minimax_h3_lynnreal_light_vae_int8_convrot.safetensors` | 2,137,493,384 B (2.0 GiB) | LynnReal Light INT8 ConvRot; reference encoder, decoder bypassed on the DWD path |
| Audio VAE | `minimax_h3_audio_vae_fp32.safetensors` | 605,254,808 B (577 MiB) | 32 kHz stereo audio |
| DWD adapter | `pi_h3_1_5_2step_dwd_adapter_int8_convrot.safetensors` (also 4-step variant) | 2,192,176,240 B (2.0 GiB) each | pi-H3 1.5; 8-layer DWD head bypasses video VAE decode |

The V8 stack (one 19.5 GiB DiT, Qwen3.8 encoder, Plato key + sink, LynnReal
Light VAE, audio VAE and both DWD adapters) occupies about **45 GiB** on disk.
The legacy Qwen3-VL 8B + ridge-key + official video VAE stack remains available
for the older Ref2VA/video-VAE profiles (`minimax_h3_ref2va_pruned_int8_convrot`
and `pika_h3_flex_ref2va_v1_bf16`), but the V8 Riverfield apps do not use them.
The 311-frame legacy production run peaked at **21.88 GiB** pipeline VRAM
(unified memory on this host) and **1.76 GiB** host RSS; smaller-memory hosts
have not been validated. Model checkpoint formats, tensor layouts and SHA-256
hashes are documented in [`MODELS.md`](MODELS.md) and the
[Hugging Face compatibility manifest](https://huggingface.co/BlackRiverAI/RiverFlash/blob/main/model-compatibility.md).

## Production benchmarks

### V8 native workflow (current)

The V8 workflow uses the FL2VA INT8 ConvRot DiT with the pi-H3 1.5 DWD
adapter selected by step count (2-step or 4-step), pi-Flow (`euler`,
`shift 12/3`, `cfg 1.0`), Qwen3.8 27B W4A8 + Plato key/token0 sink, LynnReal
Light VAE and the native V8 attention stack. Below `min_seq_len=8192` rows the
DiT uses the vendored Comfy Kitchen HIP SageAttention INT8 dense kernel
(`ck.int8_attention`); at or above it the V8 SLA + BlockSparse stack applies.
On a 320x192, 5-frame, seed-42 fixture with
`A young woman says: 'Hello, it's so good to see you again.'`, the generated
audio is transcribed identically by `whisper-turbo` for RiverFlash and
ComfyUI (`Hello, it's so good to see you again.`). Latent cosine similarity
against the ComfyUI V8 graph is **0.9599 video / 0.9849 audio**; against the
ComfyUI graph forced to the PyTorch dense backend it is **0.9765 / 0.9659**.
The 56-frame dialogue render also transcribes identically on both engines.

### Legacy Qwen3-VL 8B benchmark (historical)

Measured single-run results on the validated host above. The production
workload is **832x480, 24 fps, 311 frames (12.958333 s)** with 4 reference
images, two characters with alternating dialogue, FL2VA INT8 ConvRot DiT,
Qwen3-VL 8B INT8 + Plato key, pi-H3 1.5 2-step DWD adapter, pi-Flow 2-step
(`shift 12/3`, `cfg 1.0`), Spark top-k 20% (`0 dense steps`), native 32 kHz
stereo audio, seed 42, DWD head decode and **no video VAE decoder**. No
resolution, frame count, weights, reference count or Spark fidelity was
reduced.

Recovery baseline tag `recovery-baseline-20261218` (`6e47b78`) vs optimized
build (`9619ccc`):

| Metric | Baseline | Optimized | Change |
|---|---:|---:|---:|
| Wall clock (`/usr/bin/time`) | 8:40.09 (520.09 s) | **5:18.43 (318.43 s)** | **-38.8%** |
| Pipeline total | 518.83 s | **317.14 s** | -38.9% |
| DiT 2-step sampling | 497.06 s | **296.09 s** | **-40.4%** |
| DWD head + latent readback | 13.95 s | 13.35 s | |
| Encode / audio decode | 1.41 s / 1.19 s | 1.40 s / 1.14 s | |
| Peak pipeline VRAM | 21.87 GiB | 21.88 GiB | +0.01 GiB |
| Max host RSS | 1.73 GiB | 1.76 GiB | +0.03 GiB |
| Output size / SHA-256 | 1,901,870 B / `b300ec7d...ef59a` | 1,894,001 B / `01e64ccd...42595b` | |

Optimized output: H.264 High `832x480` `24 fps`, 311 frames, `12.958333 s`,
AAC-LC `32 kHz` stereo `12.958 s`, non-silent (RMS `0.11788`, peak `0.9992`,
0 clipped samples), `cuda_graph=ON(nodes=5950,replays=1)`. Both characters are
present and animated throughout, no blank/corrupt frames; quality and integrity
checks are in [`hip/RESULTS.md`](hip/RESULTS.md). The baseline artifact and
optimized artifact are SHA-256
`b300ec7d44c8b20284e2fed3b3bb2b90fd123ab1e9732ee78f7107cf720ef59a` and
`01e64ccdc4655d238839a6bb88f2590b7a45a17d44d699c04e3329aece42595b`.

Real 311-frame production profiling (`rocprofv3 --kernel-trace --summary
--stats`) measured 525.77 s traced kernel time: `spark_exact_kernel` 351.25 s
(66.81%), hipBLAS INT8 GEMMs 141.23 s (26.86%), dequant epilogue 8.95 s
(1.70%), and Spark route/reblock/quantize/summarize 5.25 s (1.00%). The
accepted optimizations were native INT8 WMMA PV with exact `P-128` correction
and register-state softmax in Spark attention, a tiled 128x128x64 INT8 ConvRot
WMMA GEMM with fused epilogue for `out_proj`/`fc2`, sparse-tile route scoring,
and HIP Graph capture for Spark reblock permutations.

Additional 73-frame verified runs on the same `gfx1151` host (832x480, 24 fps,
native 32 kHz stereo audio, actual measured wall/DiT/peak pipeline VRAM):

| Workload | Wall | DiT | Peak VRAM |
|---|---:|---:|---:|
| Ref2VA dense 6-step + video VAE decode | 4:16.77 (256.77 s) | 187.58 s | 23.71 GiB |
| pi-H3 1.5 DWD 2-step (FL2VA, prompt-only) | 1:05.52 (65.52 s) | 56.15 s | 21.16 GiB |
| FL2VA + true Ref2VA conditioning + DWD 2-step | 1:12.49 (72.49 s) | 62.49 s | 21.44 GiB |
| Spark hybrid (pre-graph build) | 0:59.26 (59.26 s) | 49.43 s | 21.44 GiB |

Native RelayVSR upscaling (`--upscaler relayvsr-x2:detail=1` or `x4`) is also
ported to `gfx1151`. On the same 311-frame production artifact, RelayVSR x2
produced `1664x960`, 311 frames, 24 fps with the original stereo audio in
**`1:26.68`** wall (`28.35 s` DiT, `55.68 s` Flash VAE decode, peak `7.11 GiB`);
a 73-frame H3 DWD render chained with RelayVSR x2 completed in `1:46.78` wall
and `1664x960` output. See [Milestone 7](hip/RESULTS.md) for integrity and
quality details.

## Scope and known limitations

Verified on `gfx1151`: dense INT8 ConvRot inference with folded LoRA (Ref2VA,
video VAE decode), FL2VA + pi-H3 1.5 2/4-step DWD decode without video VAE
decoder, true multi-reference `--ref` conditioning, full non-chunked Spark
routed sparse attention, HIP Graph capture, native synchronized audio, and
native RelayVSR x2/x4 video upscaling (standalone or chained after H3 DWD).

Unsupported paths fail explicitly: Spark listed/chunked key-tile and chunked-QKV
paths, KV reuse, chunked QKV (`--qkv-chunk`), runtime `:branch` LoRA adapters,
INT4/W4A8/NVFP4 DiT or video VAE paths, INT4 calibration, TAE preview decoder,
H3 latent-upscaler conv3d (`kt=3`), other model families (SeedVR2, Ideogram
4.6), and explicit FP8/FP4 attention requests. See
[`hip/README.md`](hip/README.md) for details.

## Licensing, attribution and provenance

RiverFlash is derived from **Tela**, Copyright © 2026 ScrapeGraphAI Inc.
(d/b/a Sfumato AI), at upstream revision
`3fe81c80b3816c9b7093b0194d58de0f2c18cdc5` (2026-12-17). Upstream license and
redistribution terms were verified before publication:

- The upstream [`LICENSE`](LICENSE) is **Business Source License 1.1**
  (BUSL-1.1), unchanged and included verbatim at the repository root and in the
  Hugging Face repo. It permits copying, modifying, creating derivative works,
  redistributing and making non-production use of the Licensed Work, subject
  to its terms. Production use is governed by the Additional Use Grant;
  commercial/hosted-API licensing is available from ScrapeGraphAI Inc. /
  Sfumato AI (`enterprise@scrapegraphai.com`). Change Date: 2030-12-07; Change
  License: Apache-2.0. The full [`LICENSE`](LICENSE) is the binding text.
- RiverFlash's HIP backend and modifications are derivative works distributed
  under the same BUSL-1.1 terms; RiverFlash does not relicense upstream code.
  Upstream `CLA.md`, `THIRD_PARTY_NOTICES.txt`, `UPSTREAM.md`, the unmodified
  CUDA reference tree under `native/`, and the upstream Tela README preserved as
  [`UPSTREAM_TELA_README.md`](UPSTREAM_TELA_README.md) are retained.
- Third-party components retain their own notices in
  [`THIRD_PARTY_NOTICES.txt`](THIRD_PARTY_NOTICES.txt) (CUTLASS BSD-3-Clause,
  nlohmann/json MIT, cpp-httplib MIT, Qwen tokenizer assets Apache-2.0, FFmpeg
  CodecOPSD build LGPL-2.1+ where applicable). ROCm, HIP, rocWMMA and hipBLAS
  are external runtime/build dependencies under their own licenses and are not
  bundled here.
- **Model checkpoints are not redistributed.** They remain subject to their own
  upstream licenses; see [`MODELS.md`](MODELS.md). The Hugging Face repo contains
  only docs, configs and tensor metadata manifests — no weight files.
- RiverFlash is an independent project and is not affiliated with or endorsed
  by Sfumato AI / ScrapeGraphAI Inc. Tela and its marks belong to their owner.

The Git history and Hugging Face commit history were audited before public
release for credentials, tokens, private keys, accidental model weights and
private data: none were found; only intentional placeholder test keys in
upstream tests exist. The only `.safetensors` files tracked in Git are small
upstream activation-scale calibration tables under `native/assets/` and tiny
fuzzing fixtures, not pretrained model checkpoints. See
[`UPSTREAM.md`](UPSTREAM.md) for the audit and license verification record.
