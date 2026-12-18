# RiverFlash native gfx1151 H3 renders

Host: AMD Radeon 8060S Graphics (`gfx1151`), 112 GiB visible unified memory,
ROCm core-10.0 / HIP 7.15 / clang 23 / rocWMMA 2.2.1.
Date: 2026-12-18.

## Milestone 7: native RelayVSR x2/x4 upscaling and H3 DWD chaining

Ported RelayVSR to the `gfx1151` HIP backend while keeping the upstream CUDA
tree under `native/` untouched:

- `kernels/attn/window2d.cu` replaced by a native rocWMMA BF16 2D-window
  attention kernel: four warps per block over an 8x8 spatial query tile, union
  key boxes per plane with exact per-query masks, GQA head mapping, online
  softmax, explicit-plane and self-attention causal-window modes, head dim 64
  and 128.
- `kernels/conv/conv3d_bf16_hip.cpp` implements the BF16 `kt=1` 3D convolution
  used by RelayVSR's DiT `lq_conv2` and Flash VAE `lr_conv2`/`lr_conv4` via
  HIP im2col + the native bf16 GEMM path and a float bias/residual epilogue
  (the former fail-fast stub is gone; `kt=3` H3 latent upscaler still fails
  explicitly).
- Registered the RelayVSR host model family (`models/relayvsr/*`) and its
  kernels in `rf_cli`. `kernels/attn/window2d.cu` and RelayVSR ops are built
  into `rf_kernels`.
- Added `tests/relayvsr_smoke.hip` (`rf_relayvsr_smoke`): CPU-oracle checks
  for explicit planes, clamp/clip windows, self-attention causal windows, GQA
  and D64/D128 (all 4 cases `max_abs` ≤ `0.00390625`).
- `TELA_PROGRESS=1` now emits stderr `[tela:progress]` stage/step/block events
  for `rf_cli render` (H3 and RelayVSR), with no effect when unset.

Validation artifacts (kept outside the git tree, not redistributed):

- **x2 on the 311-frame production artifact**: input
  `riverflash_prod_dwd2step_ref2va_spark_4ref_832x480_311f.mp4` (832x480,
  24 fps, 311 frames, 12.958 s, AAC 32 kHz stereo) →
  `--upscaler relayvsr-x2:detail=1` output `1664x960`, H.264 High/yuv420p,
  24 fps, **311 frames**, 12.958 s, AAC 32 kHz stereo 12.960 s, 7,781,937 bytes,
  SHA-256 `8e4da0b416b7ed4698b2e304f7d54962aefc3cc6e50ec4950643c6e5843c1d6e`.
  Wall `1:26.68` (pipeline `84.55 s`; RelayVSR DiT `28.35 s`, Flash VAE decode
  `55.68 s`, peak VRAM `7.11 GiB`; load `0.50 s`). Decoded audio sample count
  matched the input (829,440 samples); after re-encoding, max abs PCM delta
  was `0.0467`. Downscaled x2 output vs input mean abs pixel difference was
  `5.64` (p99 `27.5`), confirming a restored upscale rather than a resized
  copy; sampled frames 0/155/310 inspected clean, brightness `80.1–84.1`,
  mean adjacent-frame diff `1.60`, no blank/corrupt frames.
- **x4 smoke**: 4-frame 128x128 clip → `--upscaler relayvsr-x4:detail=1`
  produced `512x512`, 4 frames, 24 fps, AAC 32 kHz stereo (input preserved);
  wall `3.41 s`, peak VRAM `5.06 GiB`.
- **Chained H3 DWD + RelayVSR x2**: FL2VA DiT + 4 independent `--ref`
  references + pi-H3 1.5 2-step DWD + Spark top-k 20% + HIP Graph + native
  audio at 832x480 / 73 frames, with `--upscaler relayvsr-x2:detail=1`:
  base H3 stage `cuda_graph=ON(nodes=2550,replays=1)` finished in `84.5 s`
  (DiT `67.07 s`, DWD head decode `0.22 s`, no video VAE decode), then the
  upscaler deloaded the base generator (`upscaler_deload_base_mib=20515`) and
  completed in `21.65 s` (RelayVSR DiT `7.71 s`, Flash VAE `13.45 s`); total
  wall `1:46.78` (`106.8 s`). Output: `1664x960`, H.264 High/yuv420p, 24 fps,
  73 frames, 3.041667 s, AAC 32 kHz stereo 3.042 s, 2,080,376 bytes;
  SHA-256 `5db5fe42a335e7c8f76aaf518b5bdb68a04c703fd2b76bc823fe0c22da9b4d82`;
  both characters/audio preserved.

## Milestone 6: gfx1151 inference performance optimization (recovery baseline -> optimized)

Recovery baseline frozen at tag `recovery-baseline-20261218` (commit `6e47b78`);
its production artifact remains alongside the optimized one as
`riverflash_prod_dwd2step_ref2va_spark_4ref_832x480_311f_baseline.mp4`
(SHA-256 `b300ec7d44c8b20284e2fed3b3bb2b90fd123ab1e9732ee78f7107cf720ef59a`).

### Real production profile (311-frame workload)

Profiled the real 311-frame production render (same 4-ref Spark hybrid
command) with `rocprofv3 --kernel-trace --summary --stats` (instrumented wall
505.7 s, DiT 482.8 s). Total traced kernel time 525.77 s across 87 kernel
variants; top costs:

| Kernel group | Kernel time | Share | Notes |
|---|---:|---:|---|
| `spark_exact_kernel` (100 calls) | 351.25 s | 66.81% | avg 3.512 s/call; dominant |
| hipBLAS INT8 `Cijk_Alik_Bljk_I8II...` (all shapes) | 141.23 s | 26.86% | qkv/fc1 23–28 TFLOP/s; out/fc2 only 14–17 TFLOP/s |
| `int8_dequant_epilogue_kernel` (5484 calls) | 8.95 s | 1.70% | separate int32→bf16 scale/bias pass |
| `bf16_gemm_nt` (DWD/VAF) | 5.46 s | 1.04% | |
| norm / activation / gate / rope kernels | 5.11 s | 0.97% | |
| `convrot_quantize_kernel` | 3.76 s | 0.72% | |
| Spark route/reblock/quantize/summarize | 5.25 s | 1.00% | routing itself (`score_keys` 0.09 s, `select_keys` 0.17 s) is <0.1% |
| DWD kernels (indexed attention + projections) | 2.64 s | 0.50% | |
| linear misc / LoRA / other | 2.13 s | 0.41% | |

Memory/bandwidth observations: the exact attention kernel repeatedly stages
8 KB K + 8 KB V per 64-query-tile × key-tile step (plus bf16 conversion of V
and redundant P fragment loads/barriers), and the out/fc2 INT8 GEMMs were
compute-starved in hipBLAS while also paying a separate 1.7% dequant epilogue.
Routing/reblocking are compute-light relative to exact attention.

### Implemented optimizations (highest impact first)

1. **Spark exact attention (`spark/exact.cu`)**:
   - Replaced BF16 PV with native INT8 rocWMMA PV: signed activation
     `P' = P - 128` fits int8, `sum(P'*V) + 128*sum(V)` restores exact
     unsigned-P × signed-V integer sums (masked P=0 keys stored as -128 so
     their V cancels too); V is staged as int8 (half shared bytes, no bf16
     conversion) with per-dim tile sums computed during staging.
   - Preload P fragments once per key tile (2 fragments for K=64) and use
     16x16x32 fragments for QK/PV, halving fragment-load count.
   - Softmax rewritten to two lanes per query row with running `m/l/c` in
     registers: conflict-free staggered 32-key scan per lane, one shuffle per
     reduction, no per-row shared temp state, guarded-only `has` reduction.
   - Dense-suffix query tiles launched first to shorten the grid tail.
2. **INT8 ConvRot WMMA GEMM (`hip/src/gemm_i8_rowwise.hip`, `linear_hip.cpp`)**:
   - Added a 128x128x64 shared-memory tiled rocWMMA INT8 kernel with 8 warps
     (64x32 warp tile), supertile block swizzle for L2 reuse, and fused
     per-row/per-column scale + bias BF16 epilogue.
   - Dispatched for large-K/moderate-N ConvRot shapes (`out_proj`, `fc2`),
     where it measured ~16–21% faster than hipBLAS + epilogue (e.g. out:
     464 ms vs 588 ms; fc2: 284 ms vs 342 ms for M=38000); wide-N `qkv`/`fc1`
     keep hipBLAS (28/25 vs 24 TFLOP/s). Verified exact against CPU reference
     on sampled elements (`maxdiff=0`).
3. **Spark route scoring (`spark/route.cu`)**:
   - `score_keys` now computes only the sparse `sink_first × sink_first` video
     tile block instead of all query/key tiles; route oracle remains 0
     mismatches. (Profiling showed routing is <1% total, so no deeper route
     rewrite.)
4. **HIP Graph support for Spark reblock (`dit_graph.cpp`, `plan/spark.cpp`,
   `plan/cache.*`)**:
   - Removed the unconditional Spark graph exclusion for the warmup-0 Spark
     path; added capture-safe `ReblockCache::load_async_capture` (direct
     captured H2D memcpy from the cached pinned permutation slot, no copy-stream
     events), skipped `wait_d2h` during capture, and capture reblock kernels
     when no cached permutation is reusable.
   - Production log: `cuda_graph captured nodes=5950 rows=40756`,
     `cuda_graph=ON(nodes=5950,replays=1)`. On the 73-frame 4-ref Spark render,
     graph-on and graph-off outputs were bitwise identical (mean abs diff 0).

### Production validation (same 311-frame 4-ref Spark command)

Command: identical to Milestone 5 (FL2VA DiT + 4 pair-composition references +
pi-H3 1.5 2-step DWD + Spark top-k 20% + pi-Flow 2-step + native audio +
`--frames 311`); no change to resolution, frame count, weights, reference count
or Spark fidelity.

| Metric | Baseline (`6e47b78`) | Optimized | Change |
|---|---:|---:|---:|
| Wall clock (`/usr/bin/time`) | `8:40.09` (520.09 s) | `5:18.43` (318.43 s) | **-38.8%** |
| Pipeline total | 518.83 s | 317.14 s | -38.9% |
| DiT 2-step sampling | 497.06 s | 296.09 s | -40.4% |
| DWD head load + decode + readback | 13.95 s | 13.35 s | |
| Encode / audio decode | 1.41 s / 1.19 s | 1.40 s / 1.14 s | |
| Peak pipeline VRAM | 21.87 GiB | 21.88 GiB | +0.01 GiB |
| Max host RSS | 1.73 GiB | 1.76 GiB | +0.03 GiB |
| Output size | 1,901,870 bytes | 1,894,001 bytes | |
| Output SHA-256 | `b300ec7d...` | `01e64ccd...` | |

Optimized artifact (kept outside the git tree, not redistributed):
`riverflash_prod_dwd2step_ref2va_spark_4ref_832x480_311f.mp4`, SHA-256
`01e64ccdc4655d238839a6bb88f2590b7a45a17d44d699c04e3329aece42595b`.

Output integrity:
- Video: H.264 High `yuv420p`, `832x480`, `24/1` fps, `311` decoded frames,
  duration `12.958333 s`, stream `957,337 bps`; container
  `1,894,001 bytes` (`1,169,286 bps`).
- Audio: AAC-LC `32000 Hz` stereo, stream `12.950 s` / container `12.958 s`,
  `202,225 bps`; decoded PCM 829,440 samples `12.96 s`, peak `0.9992`, RMS
  `0.11788`, 0 clipped samples (`>=1.0`); `volumedetect` mean `-18.6 dB`,
  max `-0.0 dB`; per-second RMS `0.059–0.172` (non-silent all 13 s).
- Log: `dwd_adapter conditioning=ref2va refs=4 dit=checkpoint
  video_vae_encoder=used video_vae_decoder=bypass`, `attention Spark fidelity |
  top-k 20 % | 0 dense steps`, `int8.base.mma_int8.mma_int8`, `decode
  dwd_head: SolH3DWDHead`; no video VAE decoder.
- Frames inspected (0, 104, 208, 310 + full-motion scan): both characters present
  on matching sides, clean flat-vector identities and alternating speech/paw
  motion; no blank/corrupt frames or black blocks (`max 8` black pixels/frame,
  eyes); brightness `82.97–86.02`; mean adjacent-frame pixel diff `1.426`, max
  per-frame mean `7.279`. New vs baseline frame mean abs diff `6.82/255` (same
  composition/quality; small rounding-driven motion drift after 2 steps).
- All smoke suites pass after the changes (`rf_spark_smoke` exact oracle
  `max_abs 0.00195`, large-dim route `0` mismatches, quantize/summarize oracle
  exact; `rf_linear_smoke`, `rf_convrot_smoke`, `rf_attn_smoke`, `rf_dwd_smoke`,
  `rf_flash_smoke`, `rf_conv_smoke`, `rf_smoke`, `rf_ops_smoke`, `rf_core_smoke`).

## Milestone 5: production-scale multi-reference Spark render (4 refs, 311 frames, 13 s)

Production-length validation of the verified Spark + FL2VA + Ref2VA + pi-H3
1.5 DWD stack:
- FL2VA DiT retained (no checkpoint switch), true multi-reference Ref2VA
  conditioning with **4 reference images** (`refs=4`).
- Four pair-composition reference sheets (`refs_pair_1..4.png`: fox left,
  lavender-grey raccoon right, in neutral/speaking/waving variants) and a
  six-section two-character prompt (`prompt_prod_refs_pair.txt`) with two
  alternating English dialogue lines.
- pi-H3 1.5 2-step DWD adapter, 2-step pi-Flow, Spark top-k 20%, native audio,
  direct DWD pixel decode; no video VAE decoder.
- `832x480` at 24 fps; `--frames 311` is the nearest valid temporal frame
  count to 13 s (H3 frames satisfy `frames % 17 == 5`: `311 = 17*18 + 5`,
  duration `12.958333 s`, latent video frames `92`, DWD output `311`).

### Command

```bash
TELA_MODELS=/path/to/riverflash-models TELA_OFFLINE=1 TELA_OVERWRITE=1 \
/usr/bin/time -v ./hip/build/engine/rf_cli render \
  --checkpoint minimax_h3_fl2va_pruned_int8_convrot.safetensors \
  --quant dit=int8 --quant text=int8 --quant vae-video-dec=int8 \
  --lora none \
  --dwd-adapter pi_h3_1_5_2step_dwd_adapter_int8_convrot.safetensors \
  --sampler piflow --steps 2 --shift 12/3 --cfg 1.0 \
  --text-encoder qwen3vl_8b_int8_convrot.safetensors \
  --plato-key "$TELA_MODELS/plato_keys/qwen3vl_8b_to_h3_32b_ridge.safetensors" \
  --video-vae minimax_h3_video_vae_int8_convrot.safetensors \
  --ref prod_refs/refs_pair_1.png --ref prod_refs/refs_pair_2.png \
  --ref prod_refs/refs_pair_3.png --ref prod_refs/refs_pair_4.png \
  --size 832x480 --frames 311 --audio generate --seed 42 \
  --prompt @prompt_prod_refs_pair.txt --preview off \
  --spark on --spark-min-rows 4096 --spark-warmup 0 --qkv-chunk off \
  -o riverflash_prod_dwd2step_ref2va_spark_4ref_832x480_311f.mp4
```

Log evidence:
- `dwd_adapter conditioning=ref2va refs=4 dit=checkpoint
  video_vae_encoder=used video_vae_decoder=bypass`
- `gpu ... | int8.base.mma_int8.mma_int8`
- `attention Spark fidelity | top-k 20 % | 0 dense steps`
- `weights minimax_h3_fl2va_pruned_int8_convrot | 19.5 GiB resident (50/50)`
- `dwd_head loaded SolH3DWDHead layers=8 format=int8_convrot
  weights_mib=612.9`, `decode dwd_head: SolH3DWDHead` (no video VAE decoder)
- `sheet_ms=1308.5` for the 4 reference sheets; `text_encoder prompt_cache=hit`
  on prompt re-run, `sheet=miss` confirms fresh reference encode.

### Measured execution

| Metric | Value |
|---|---|
| Wall clock (`/usr/bin/time`) | `8:40.09` (520.09 s) |
| Pipeline total | `518.83 s` |
| DiT 2-step sampling | `497.06 s` |
| DWD head load + decode + latent readback (`sample_ms - DiT`) | `13.95 s` (`511.007 - 497.06 s`) |
| Encode (4 reference sheets + prompt cache hit) | `1.41 s` (`sheet_ms=1308.5`, prompt `32.5 ms`) |
| Audio VAE decode (`decode_ms`) | `1.19 s` |
| Peak pipeline VRAM | `21.87 GiB` (`24735 MiB`) |
| Max resident host RSS | `1,815,848 kB` (1.73 GiB) |
| Final output size | `1,901,870 bytes` |
| Output SHA-256 | `b300ec7d44c8b20284e2fed3b3bb2b90fd123ab1e9732ee78f7107cf720ef59a` |

### Output verification

`ffprobe` / `ffmpeg` checks:
- Video: `h264` High, `yuv420p`, `832x480`, `24/1` fps, `311` decoded frames,
  duration `12.958333 s`, `962,295 bps`; container `1,901,870 bytes`
  (`1,174,144 bps`).
- Audio: `aac` LC, `32000 Hz`, stereo, `406` packets, duration `12.950 s`
  (stream) / `12.958 s` (container), `202,126 bps`; decoded PCM 829,440
  samples `12.96 s`, peak `0.8692`, RMS `0.11285`; `volumedetect` mean
  `-18.9 dB`, max `-1.2 dB`; per-second RMS `0.058–0.165` across all 13
  seconds (non-silent speech/room tone).
- A/V sync: video `12.9583 s`, audio `12.9583 s`, container `12.958 s`.
- Visual inspection (frames 0, 104, 208, 310 and full-motion scan): both
  characters are present throughout on matching sides (`<Subject 1>` orange
  fox left, `<Subject 2>` lavender-grey raccoon right); mouths and paws animate
  in alternating speaking/waving beats (fox open mouth at frame 104, raccoon
  open mouth at frame 208); clean flat-vector edges, consistent identities and
  background; no blank/corrupt frames or black blocks (`max 4` black
  pixels/frame = dark eyes); frame mean brightness `82.4–86.1`; mean adjacent
  frame pixel diff `1.407`, max per-frame mean `6.825`.

Note on reference composition: an initial 4-reference pass using separate
single-character reference sheets generated only the first character (the
second character appeared only as a color bleed on one arm). Replacing the
four references with four pair-composition sheets showing both characters in
the requested side-by-side layout, and wording the prompt around that layout,
produced both characters interacting consistently; the engine itself required
no production-length code fixes and no fallback.

## Milestone 4: Spark sparse attention port for gfx1151 (RDNA 3.5)

Full non-chunked Spark routed attention is now native HIP on gfx1151:
- reblock factor fitting + K projection (`reblock_project.cu`) via rocWMMA BF16;
- reblock scoring/routing via rocWMMA FP16 (`reblock.cu`);
- Q/K/V quantization and KV summarization (`quantize.cu`, `summarize.cu`);
- route scoring (`score_keys`) via rocWMMA INT8 and key selection (`route.cu`);
- exact sparse/dense attention (`exact.cu`) implementing upstream `mma_int8`
  semantics: INT8 QK rocWMMA dot products, uint8 P quantization with
  `log2(255)` reference and per-tile rescaling / PV skip (`pv_tau=-11`),
  uint8-P x int8-V PV (exactly representable in bf16 rocWMMA with fp32
  accumulation), summary groups for unrouted video key tiles and exact
  dense-suffix key handling;
- gfx1151 reports no CUDA FP8/FP4 tensor-core support: the profile selects
  `int8.base.mma_int8.mma_int8` and explicit `attn=fp8`/`fp4` requests fail
  loudly instead of silently falling back. Spark FP8/FP4 paths are rejected.

### Command

Same verified hybrid FL2VA + Ref2VA conditioning + pi-H3 1.5 2-step DWD stack
as Milestone 3, with Spark enabled for both steps (the default
`--spark-min-rows=12288` is above this layout's 9601 rows, so the threshold is
lowered explicitly and `--spark-warmup 0` selects Spark on both steps):

```bash
TELA_MODELS=/path/to/riverflash-models TELA_OFFLINE=1 TELA_OVERWRITE=1 \
/usr/bin/time -v ./hip/build/engine/rf_cli render \
  --checkpoint minimax_h3_fl2va_pruned_int8_convrot.safetensors \
  --quant dit=int8 --quant text=int8 --quant vae-video-dec=int8 \
  --lora none \
  --dwd-adapter pi_h3_1_5_2step_dwd_adapter_int8_convrot.safetensors \
  --sampler piflow --steps 2 --shift 12/3 --cfg 1.0 \
  --text-encoder qwen3vl_8b_int8_convrot.safetensors \
  --plato-key "$TELA_MODELS/plato_keys/qwen3vl_8b_to_h3_32b_ridge.safetensors" \
  --video-vae minimax_h3_video_vae_int8_convrot.safetensors \
  --ref ref_character.png \
  --size 832x480 --frames 73 --audio generate --seed 42 \
  --prompt @prompt.txt --preview off \
  --spark on --spark-min-rows 4096 --spark-warmup 0 --qkv-chunk off \
  -o riverflash_dwd2step_ref2va_spark_832x480_73f.mp4
```

Log evidence:
- `gpu ... | int8.base.mma_int8.mma_int8` (no emulated FP8 path).
- `attention Spark fidelity | top-k 20 % | 0 dense steps` (both pi-Flow steps
  routed through Spark; no dense fallback).
- FL2VA DiT retained (`weights minimax_h3_fl2va_pruned_int8_convrot | 19.5 GiB
  resident (50/50)`), `dwd_adapter conditioning=ref2va refs=1
  dit=checkpoint video_vae_encoder=used video_vae_decoder=bypass`, DWD head
  decode `SolH3DWDHead`, no video VAE decoder load/decode.
- `cuda_graph=OFF(spark_reblock)` is the upstream intentional Spark reblock
  graph-exclusion marker, not a fallback.
- Spark route/exact plan used `tiles=151`, `sparse_rows=8580` video tokens
  (`sink_first=134`), 56 heads, top-k 27 video tiles per sparse query tile
  plus all dense-suffix key tiles and summary groups for unrouted tiles.

### Measured execution

| Metric | Value |
|---|---|
| Wall clock (`/usr/bin/time`) | `59.26 s` (`0:59.26`) |
| Pipeline total | `58.74 s` |
| DiT 2-step sampling | `49.43 s` (vs `62.49 s` dense hybrid; ~21% faster) |
| DWD head load + decode + latent readback (`sample_ms - DiT`) | `3.70 s` (`53.132 - 49.43 s`) |
| Reference sheet encode (video VAE encoder) | `0.38 s` (`sheet_ms=378.9`; total encode `0.42 s`) |
| Audio VAE decode (`decode_ms`) | `0.23 s` |
| Peak pipeline VRAM | `21.44 GiB` (`21469 MiB`) |
| Max resident host RSS | `1,410,296 kB` (1.41 GB) |
| Final output size | `433,870 bytes` |
| Output SHA-256 | `af211171cc90f1e51febe078098746c5ec9155af52d17317712d538f7c761823` |

### Output verification

`ffprobe` / `ffmpeg` checks:
- Video: `h264` High, `yuv420p`, `832x480`, `24/1` fps, `73` decoded frames,
  duration `3.041667 s`, `923,622 bps`, container size `433,870 bytes`.
- Audio: `aac` LC, `32000 Hz`, stereo, `3.042000 s`, `200,121 bps`;
  decoded PCM peak `0.5278`, RMS `0.08411`; `volumedetect` mean `-21.5 dB`,
  max `-5.6 dB`.
- A/V sync: video `3.0417 s`, audio `3.0420 s`, container `3.042 s`.
- All 73 frames extracted and inspected: flat-vector orange fox character with
  dark outline, pink inner ears, cream muzzle and dark blue-to-purple
  background; waving paw and speaking mouth animation; clean edges, no
  blank/corrupt frames, no black blocks or DWD seams. Black-pixel counts match
  the dense hybrid (only the fox's dark eyes: max 4 black pixels/frame vs dense
  max 5). Mean adjacent-frame pixel difference `1.66` (max per-frame mean
  `6.96`). The Spark output differs from the dense hybrid render by mean
  absolute pixel error `5.60/255` (top-k 20% approximation), while matching its
  CPU Spark oracle to `max_abs=0.00195` bf16.

### Spark kernel verification (`rf_spark_smoke`)

- `reblock factor/project`: factor max diff `0.00168`, kp max diff
  `0.00781` (1 bf16 ulp on ~1-scale values), norms max rel `1.17e-6`.
- `reblock` permutations: bijective for 1088 tokens x 2 heads and 8580 tokens
  x 2 heads; two-cluster synthetic routing separates clusters in 1 transition.
- `route` large dims (`rows=9601`, `video=8580`, `tiles=151`, `sink_first=134`,
  `topk=27`, `words=5`, `groups=3`): `0` mismatches vs CPU scoring/selection
  and `0` invalid key ids; small-dim oracle also `0` mismatches.
- `quantize/summarize` on qkv path: vscale_rel `0`, anchor_diff `1.4e-5`,
  kmean_diff `2.6e-5`, qscale_rel `0`, qcode max `0`, kscale_rel `0`,
  kcode max `0`, poolscale_rel `5.3e-7`, poolcode max `0`, summary scale rel
  `0`, slm diff `4.8e-7`, summary K/V code max diff `0`.
- exact sparse/dense attention vs CPU oracle implementing upstream mma_int8
  semantics (including summary groups, masked/unrouted keys, dense suffix,
  partial tail tiles, non-identity layout order): `max_abs=0.00195`,
  `max_rel=0.00407`.
- `run_spark_ordered` full dispatch vs manual quantize/summarize/route/exact
  pipeline: `0` difference.
- Existing dense smoke binaries (`rf_smoke`, `rf_ops_smoke`,
  `rf_convrot_smoke`, `rf_core_smoke`, `rf_flash_smoke`, `rf_conv_smoke`,
  `rf_linear_smoke`, `rf_attn_smoke`, `rf_dwd_smoke`) all still pass; dense
  hybrid re-render reproduced the exact previous SHA-256.

## Milestone 3: hybrid FL2VA DiT + true Ref2VA conditioning + pi-H3 1.5 DWD 2-step

This run retains the FL2VA DiT checkpoint and supplies real H3 Ref2VA
conditioning via `--ref` (reference-image VAE latent tokens plus Qwen3-VL
vision prompt tokens). Conditioning mode is input-driven and independent of
the DiT checkpoint type; the checkpoint is never swapped to Ref2VA.

### Command

```bash
TELA_MODELS=/path/to/riverflash-models TELA_OFFLINE=1 TELA_OVERWRITE=1 \
/usr/bin/time -v ./hip/build/engine/rf_cli render \
  --checkpoint minimax_h3_fl2va_pruned_int8_convrot.safetensors \
  --quant dit=int8 --quant text=int8 --quant vae-video-dec=int8 \
  --lora none \
  --dwd-adapter pi_h3_1_5_2step_dwd_adapter_int8_convrot.safetensors \
  --sampler piflow --steps 2 --shift 12/3 --cfg 1.0 \
  --text-encoder qwen3vl_8b_int8_convrot.safetensors \
  --plato-key "$TELA_MODELS/plato_keys/qwen3vl_8b_to_h3_32b_ridge.safetensors" \
  --video-vae minimax_h3_video_vae_int8_convrot.safetensors \
  --ref ref_character.png \
  --size 832x480 --frames 73 --audio generate --seed 42 \
  --prompt @prompt.txt --preview off --spark off --qkv-chunk off \
  -o riverflash_dwd2step_ref2va_832x480_73f.mp4
```

Conditioning / checkpoint evidence from the render log:
- `weights minimax_h3_fl2va_pruned_int8_convrot | 19.5 GiB resident (50/50)`
  (FL2VA DiT retained; no Ref2VA checkpoint substitution).
- `dwd_adapter conditioning=ref2va refs=1 dit=checkpoint
  video_vae_encoder=used video_vae_decoder=bypass`.
- `sheet_ms=370.6`: reference image encoded to latent tokens through the
  video VAE encoder (`kind=ref_img`). `sheet=miss` confirms a fresh sheet
  encode; the cached prompt hit (`prompt_cache=hit`) is keyed by the exact
  reference pixels and clip.
- Layout rows increased from `9081` (prompt-only DWD) to `9601` including the
  reference tokens; the adapter still applied `73 weight overrides` and folded
  LoRAs.
- `decode dwd_head: SolH3DWDHead`, `vae SolH3DWDHead`; no video VAE decoder
  load/decode (`video_vae_decoder=bypass`).
- Multiple-reference support verified with a 320x512, 5-frame, 2-step DWD smoke
  run using two `--ref` images (`refs=2`, synchronized audio, direct DWD
  output).

### Measured execution

| Metric | Value |
|---|---|
| Wall clock (`/usr/bin/time`) | `1:12.49` (72.49 s) |
| Pipeline total | `71.99 s` |
| DiT 2-step sampling | `62.49 s` |
| DWD head load + decode + latent readback (`sample_ms - DiT`) | `3.79 s` (`66.282 - 62.49 s`) |
| Reference sheet encode (video VAE encoder) | `0.37 s` (`sheet_ms=370.6`; total encode `0.42 s`) |
| Audio VAE decode (`decode_ms`) | `0.23 s` |
| Peak pipeline VRAM | `21.44 GiB` (`21463 MiB`) |
| Max resident host RSS | `1,300,704 kB` (1.30 GB) |
| Final output size | `448,922 bytes` |
| Output SHA-256 | `282b71f8e5e7a1ad5bf9c6f9e77a6522b872b8511f93a12c6b1b5db615200aa7` |

### Output verification

`ffprobe` / `ffmpeg` checks:
- Video: `h264` High, `yuv420p`, `832x480`, `24/1` fps, `73` decoded frames,
  duration `3.041667 s`, bitrate `970,607 bps`.
- Audio: `aac` LC, `32000 Hz`, stereo, `3.042000 s`, bitrate `192,901 bps`;
  decoded PCM peak `0.5699`, RMS `0.08583` (L `0.08603`, R `0.08562`).
  Non-silent; speech activity starts at `0.257 s` with a pause at
  `0.946-1.186 s`.
- A/V sync: video `3.0417 s`, audio `3.0420 s`, container `3.042 s`.
- All 73 frames extracted and inspected: flat-vector orange fox character,
  dark outline, pink inner ears, cream muzzle, dark blue-to-purple background
  and composition match `ref_character.png` (distinct from the prompt-only
  FL2VA DWD render). Frames show clean edges, no blank/corrupt frames, and
  animated paw wave + mouth speech motion. Mean brightness `71.25-72.57`,
  RGB std `55.91-57.04`; mean adjacent-frame pixel difference `1.97`, max
  `8.95` at frame 32->33; DWD block boundaries (frames 18, 35, 52, 69) show no
  visible seams or flicker.

## Milestone 2: native pi-H3 1.5 DWD 2-step render (FL2VA base, prompt-only, no video VAE)

### Command

```bash
TELA_MODELS=/path/to/riverflash-models TELA_OFFLINE=1 \
/usr/bin/time -v ./hip/build/engine/rf_cli render \
  --checkpoint minimax_h3_fl2va_pruned_int8_convrot.safetensors \
  --quant dit=int8 --quant text=int8 --quant vae-video-dec=int8 \
  --lora none \
  --dwd-adapter pi_h3_1_5_2step_dwd_adapter_int8_convrot.safetensors \
  --sampler piflow --steps 2 --shift 12/3 --cfg 1.0 \
  --text-encoder qwen3vl_8b_int8_convrot.safetensors \
  --plato-key "$TELA_MODELS/plato_keys/qwen3vl_8b_to_h3_32b_ridge.safetensors" \
  --video-vae minimax_h3_video_vae_int8_convrot.safetensors \
  --size 832x480 --frames 73 --audio generate --seed 42 \
  --prompt @prompt.txt --preview off --spark off --qkv-chunk off \
  -o riverflash_dwd2step_832x480_73f.mp4
```

Inputs:
- Base: `minimax_h3_fl2va_pruned_int8_convrot.safetensors` (20.97 GB INT8 ConvRot FL2VA checkpoint).
- DWD adapter: `pi_h3_1_5_2step_dwd_adapter_int8_convrot.safetensors` (2.19 GB,
  pi-H3 1.5 2-step DWD). The adapter's 73 DiT overlay weight overrides
  (`blocks.*.adaln_proj`, `blocks.46..49` INT8 out/MLP replacements and
  `final_layer.*`) were applied, and its 138 LoRA pairs on blocks 0..45
  (`attn.out_proj`, `mlp.fc1`, `mlp.fc2`) were folded with seeded stochastic
  ConvRot rounding. Log: `LoRAs ... 1.0 fold` (no skipped tensors),
  `adapter_overlay applied 73 weight overrides`.
- pi-Flow schedule: `--sampler piflow --steps 2 --shift 12/3` produced logged
  `schedule source=--steps + --shift steps=2 shift=12/3 s0=(1.0000,1.0000)
  s1=(0.8571,0.6000)`, i.e. video sigmas `[1.0, 6/7, 0.0]`.
- Prompt/seed: same `prompt.txt` and seed 42 as the Ref2VA milestone (English
  dialogue line `<d>[English] Hello there! It is so nice to meet you today!</d>`).

### Measured execution

| Metric | Value |
|---|---|
| Wall clock (`/usr/bin/time`) | `1:05.52` (65.52 s) |
| Pipeline total | `64.97 s` |
| DiT 2-step sampling | `56.15 s` |
| DWD head load + decode + latent readback (`sample_ms - DiT`) | `3.65 s` (`59.80 - 56.15 s`) |
| Audio VAE decode (`decode_ms`) | `0.22 s` |
| Encode | `0.00 s` (prompt cache hit; no guides) |
| Peak pipeline VRAM | `21.16 GiB` (`21408 MiB`) |
| Max resident host RSS | `1,296,132 kB` (1.24 GB) |
| DWD head | 8 layers, `int8_convrot`, `612.9 MiB` weights |
| Final output size | `1,327,266 bytes` |
| Output SHA-256 | `6f5c5adeb32ef1a3dbbe0a3d83a1f2d4c9296a64302c351472c63a33ee6bf499` |

### Video VAE decode elimination

The render log contains no video VAE load or decode:
`dwd_head loaded SolH3DWDHead layers=8 format=int8_convrot weights_mib=612.9`,
`decode dwd_head: SolH3DWDHead`, and `vae SolH3DWDHead`. The video decode scratch
path is not entered when DWD output frames are present; only the audio VAE is
decoded during the `decode` phase (`0.22 s`).

### Output verification

`ffprobe` / `ffmpeg` checks:
- Video: `h264` High, `yuv420p`, `832x480`, `24/1` fps, `73` decoded frames,
  duration `3.041667 s`, bitrate `3,268,842 bps`.
- Audio: `aac` LC, `32000 Hz`, stereo, duration `3.042000 s`, bitrate
  `204,871 bps`; decoded PCM peak `0.4746`, RMS `0.07722`
  (L `0.07708`, R `0.07736`). Non-silent; speech activity starts at `0.218 s`
  with a brief pause at `0.965-1.265 s`; high-pass (`>300 Hz`) RMS `-23.7 dB`.
- A/V sync: video `3.0417 s`, audio `3.0420 s`, container `3.042 s`.
- All 73 frames were extracted and inspected: no blank or corrupt frames
  (frame mean brightness `103.67-111.03`, RGB std `61.92-64.89`); consistent
  orange cartoon fox identity and blue background, animated waving paw and
  speaking mouth, clean antialiased edges with no pixel artifacts or visible
  DWD block seams (block boundaries at frames 18, 35, 52, 69). Mean adjacent
  frame absolute pixel difference is `5.88`; maximum `29.38` at frame 8->9
  during the rapid paw raise/expression change. Gentle background color drift
  across the clip without flicker or discontinuity.

### DWD kernel and schedule verification

- `rf_dwd_smoke` (CPU oracle per kernel):
  - `project_norm_params`: max_abs `0`
  - `expand_permute`: `0` mismatches
  - `build_block_rope`: max_abs `5.96e-08`
  - `split_rms_rope_qkv`: max_abs `0`, `0` V mismatches
  - `indexed_attend`: max_abs `0.00195312` with multi-query tiles, tail K
    masking (`q_len=70, k_len=45` and `q_len=5, k_len=70`) and `0` stray writes
  - `unpatchify_rgb`: max channel diff `0` for `pt=1` and `pt=4`
- 4-step pi-H3 1.5 DWD adapter smoke run (320x512, 5 frames, seed 42,
  `--sampler piflow --steps 4 --shift 12/3 --cfg 1.0 --audio generate`) also
  completed: schedule `s0=(1.0000,1.0000) s1=(0.9677,0.8824)`, 73 overlay
  overrides applied, `dwd_head loaded SolH3DWDHead layers=8
  format=int8_convrot weights_mib=612.9`, `decode dwd_head: SolH3DWDHead`,
  output H.264 320x512 5 frames + AAC 32 kHz stereo 0.20 s.
- 2-step multi-reference smoke run (320x512, 5 frames, seed 42, two
  `--ref` images, FL2VA base + DWD 2-step adapter): `refs=2`, video VAE
  encoder used, video VAE decoder bypassed, H.264 320x512 5 frames + AAC
  32 kHz stereo 0.20 s.

## Milestone 1: native gfx1151 H3 Ref2VA render

### Command

```bash
TELA_MODELS=/path/to/riverflash-models TELA_OFFLINE=1 \
/usr/bin/time -v ./hip/build/engine/rf_cli render \
  --checkpoint minimax_h3_ref2va_pruned_int8_convrot.safetensors \
  --quant dit=int8 --quant text=int8 --quant vae-video-dec=int8 \
  --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:fold \
  --sampler lcm --knots 1.0,0.972973,0.923077,0.8,0.571429,0.333333,0.0 --cfg 1.0 --shift 6/3 \
  --text-encoder qwen3vl_8b_int8_convrot.safetensors \
  --plato-key "$TELA_MODELS/plato_keys/qwen3vl_8b_to_h3_32b_ridge.safetensors" \
  --video-vae minimax_h3_video_vae_int8_convrot.safetensors \
  --ref ref_character.png --size 832x480 --frames 73 --audio generate --seed 42 \
  --prompt @prompt.txt --preview off --spark off --qkv-chunk off \
  -o riverflash_ref2va_832x480_73f.mp4
```

Inputs (external to the git tree; not redistributed):
- `ref_character.png`: one 512x512 reference image (orange cartoon fox).
- `prompt.txt`: six-section Ref2VA prompt with one English dialogue line:
  `<d>[English] Hello there! It is so nice to meet you today!</d>`.
- Adapter: Pika H3 Flex Ref2VA LoRA folded into the INT8 DiT at load time using
  the upstream seeded stochastic ConvRot rounding. Six-step LCM schedule above
  is the documented Pika H3 Flex Ref2VA schedule.

### Measured execution

| Metric | Value |
|---|---|
| Wall clock (`/usr/bin/time`) | `4:16.77` (256.77 s) |
| Pipeline total | `256.29 s` |
| DiT 6-step sampling | `187.58 s` |
| Video VAE decode | `62.03 s` |
| Encoding (prompt/sheets/pack) | `2.46 s` |
| Prompt encode | `1.744 s` |
| Peak pipeline VRAM | `23.71 GiB` (`23283 MiB`) |
| Max resident host RSS | `3,533,132 kB` (3.53 GB) |
| Final output size | `361,713 bytes` |
| Output SHA-256 | `3761c350af21d1f39d778e03164516243f0441b5aa8038233222b3d20c3889cc` |

### Output verification

`ffprobe` / `ffmpeg` checks:
- Video: `h264` High, `yuv420p`, `832x480`, `24/1` fps, `73` decoded frames,
  duration `3.041667 s`, bitrate `743 kbps`.
- Audio: `aac` LC, `32000 Hz`, stereo, duration `3.042000 s`, bitrate
  `191 kbps`; decoded PCM peak `0.7007`, RMS `0.1236` (L/R `0.1237`/`0.1234`).
- A/V sync: video `3.0417 s`, audio `3.0420 s`, container `3.042 s`.
- Frames were extracted and inspected: the generated clip preserves the
  reference orange fox character, background and composition, animates the
  waving paw, and opens the mouth during the spoken line (frame 37). Mean
  adjacent-frame pixel difference over the 73 frames is `1.14` with max `4.06`.

## Verification of implementation pieces

- `rf_flash_smoke`: packed GQA, causal/full, segments, prefix KV, key_bias,
  QK RMSNorm/RoPE at head_dim 64/72/128; max_abs ~`0.0019`, prefix KV exact.
- `rf_conv_smoke`: FP16 conv3d max_abs `0.00191`; INT8 ConvRot conv3d max_abs
  `0.00257` vs CPU over prepared codes/scales.
- `rf_linear_smoke`: INT8 ConvRot linear out_rel `0.00344`; real H3 checkpoint
  `blocks.0.attn.qkv_proj.weight` `[21504,5376]` M=1 max_rel `0.00274`.
- `rf_attn_smoke`: H3 dense full non-causal attention max_abs `0.00159`,
  max_rel `0.574`; difference vs a causal reference `1.03` proving non-causal.
- `rf_spark_smoke`: Spark reblock factor/project, permutation bijection,
  route oracle, quantize/summarize oracle and exact sparse/dense attention
  oracle all pass; see Milestones 4/5 above.
- `rf_dwd_smoke`: all 7 DWD kernels match CPU; indexed window attention
  max_abs `0.00195`; see Milestone 2 above.
- Benchmarks on gfx1151: hipBLAS INT8 GEMM ~`40 TFLOPS`; rocWMMA H3 attention
  ~`8.4 TFLOPS`/layer at 9457 rows / 56 heads.

## Unsupported paths in this milestone

Fail loudly: Spark listed key tiles and the chunked-QKV Spark path (full
non-chunked Spark routed attention is verified), KV reuse, chunked QKV,
runtime `:branch` LoRA, INT4/W4A8/NVFP4 paths, INT4 calibration, TAE preview,
BF16 latent upscaler conv3d, and non-H3 model families. Explicit FP8/FP4
attention requests are rejected on gfx1151; the profile reports
`mma_int8`/`mma_int8` and never silently emulates FP8/FP4.
