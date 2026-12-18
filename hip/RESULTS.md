# RiverFlash first native gfx1151 H3 Ref2VA render

Date: 2026-12-18
Host: AMD Radeon 8060S Graphics (`gfx1151`), 112 GiB visible unified memory,
ROCm core-10.0 / HIP 7.15 / clang 23 / rocWMMA 2.2.1.

## Command

```bash
TELA_MODELS=/home/zardoz/riverflash-models TELA_OFFLINE=1 \
/usr/bin/time -v ./hip/build/engine/rf_cli render \
  --checkpoint minimax_h3_ref2va_pruned_int8_convrot.safetensors \
  --quant dit=int8 --quant text=int8 --quant vae-video-dec=int8 \
  --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:fold \
  --sampler lcm --knots 1.0,0.972973,0.923077,0.8,0.571429,0.333333,0.0 --cfg 1.0 --shift 6/3 \
  --text-encoder qwen3vl_8b_int8_convrot.safetensors \
  --plato-key /home/zardoz/riverflash-models/plato_keys/qwen3vl_8b_to_h3_32b_ridge.safetensors \
  --video-vae minimax_h3_video_vae_int8_convrot.safetensors \
  --ref ref_character.png --size 832x480 --frames 73 --audio generate --seed 42 \
  --prompt @prompt.txt --preview off --spark off --qkv-chunk off \
  -o riverflash_ref2va_832x480_73f.mp4
```

Inputs (saved alongside the output in `/home/zardoz/riverflash-artifacts/`):
- `ref_character.png`: one 512x512 reference image (orange cartoon fox).
- `prompt.txt`: six-section Ref2VA prompt with one English dialogue line:
  `<d>[English] Hello there! It is so nice to meet you today!</d>`.
- Adapter: Pika H3 Flex Ref2VA LoRA folded into the INT8 DiT at load time using
  the upstream seeded stochastic ConvRot rounding. Six-step LCM schedule above
  is the documented Pika H3 Flex Ref2VA schedule.

## Measured execution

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

## Output verification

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
- Benchmarks on gfx1151: hipBLAS INT8 GEMM ~`40 TFLOPS`; rocWMMA H3 attention
  ~`8.4 TFLOPS`/layer at 9457 rows / 56 heads.

## Unsupported paths in this milestone

Fail loudly: Spark attention, KV reuse, chunked QKV, runtime `:branch` LoRA,
INT4/W4A8/NVFP4 paths, INT4 calibration, DWD head, TAE preview, BF16 latent
upscaler conv3d, and non-H3 model families.
