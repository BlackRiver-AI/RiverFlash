# Model requirements and checkpoint licenses

RiverFlash ships **no pretrained model weights or checkpoints** in the Git
repository or in the Hugging Face repository. The Hugging Face repo contains
only documentation, run configs and tensor-layout manifests (tensor names,
dtypes, shapes and file hashes; no tensor payloads).

Checkpoints must be obtained separately from their upstream publishers and used
under their respective licenses. RiverFlash's BUSL-1.1 software license covers
only the software and grants no rights to third-party model weights, adapters,
datasets or calibration keys. Verify each upstream model card before
downloading or redistributing anything. The links below are the publishers
referenced by upstream Tela; they are not redistributions by RiverFlash.

## Verified checkpoint stack

Checkpoint files are looked up under `$TELA_MODELS` in the role subdirectories
shown below:

| Role | Expected file (`$TELA_MODELS/...`) | Size | Verified hash / notes |
|---|---|---:|---|
| DiT (Ref2VA) | `diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors` | 20,970,379,616 B (19.5 GiB) | INT8 ConvRot, 932 tensors; SHA-256 `9255f52b6677845ad238f20dfaafa94727053694127ab7f255c048f0f9365779`; layout in HF `manifests/h3-ref2va-int8-convrot.json` |
| DiT (FL2VA, DWD base) | `diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors` | 20,970,379,616 B (19.5 GiB) | INT8 ConvRot, 932 tensors; SHA-256 `e889202c41dafb67b10d67b97f0d8541508036a6090af23425a5c2615d03c47a`; layout in HF `manifests/h3-fl2va-int8-convrot.json` |
| Text encoder (V8) | `text_encoders/qwen3.8_27b_uncensored_heretic_w4a8_convrot_v2.safetensors` | 17,898,990,032 B (16.7 GiB) | Native Qwen3.8 27B hybrid GDN/GatedAttention W4A8 ConvRot with vision tower; use with the Qwen3.8 Plato key and token0 sink |
| Plato key (V8) | `plato_keys/minimax_h3_32b_pk_lora_vision_qwen3.8_27b.safetensors` | 859,268,668 B (820 MiB) | Qwen3.8→H3 5120-d projection, vision LoRA and taps; generated/obtained separately under its source terms |
| Plato token0 sink (V8) | `plato_keys/h3_qwen32b_token0_sink.safetensors` | 20,648 B | Forced-segmentation token-0 sink; SHA-256 `164b7dff19ba643afe45664960770e197c39639c29a758d77d1e6df27736f285`; loaded automatically from the Plato key directory |
| Text encoder (legacy compact) | `text_encoders/qwen3vl_8b_int8_convrot.safetensors` | 9,350,798,360 B (8.7 GiB) | Qwen3-VL 8B INT8 donor; use with the legacy ridge key. The official 32B `qwen3vl_32b_minimax_h3_int8_convrot.safetensors` encoder is also supported without a Plato key. |
| Plato key (legacy) | `plato_keys/qwen3vl_8b_to_h3_32b_ridge.safetensors` | 83,981,564 B (80 MiB) | Calibrated 8B→H3 5120-d ridge key; not used by the V8 apps |
| Video VAE (V8) | `vae/minimax_h3_lynnreal_light_vae_int8_convrot.safetensors` | 2,137,493,384 B (2.0 GiB) | LynnReal Light INT8 ConvRot; reference encoder used on `--ref`, decoder bypassed in DWD mode |
| Video VAE (legacy) | `vae/minimax_h3_video_vae_int8_convrot.safetensors` | 2,811,065,184 B (2.6 GiB) | Official 36-layer INT8 ConvRot encoder + decoder; used by the older video-VAE profiles |
| Audio VAE | `vae/minimax_h3_audio_vae_fp32.safetensors` | 605,254,808 B (577 MiB) | 32 kHz stereo audio |
| Ref2VA LoRA | `loras/pika_h3_flex_ref2va_v1_bf16.safetensors` | 1,956,172,304 B (1.8 GiB) | Folded at load (`:fold`); use with the Ref2VA DiT base |
| DWD adapter (2-step) | `loras/pi_h3_1_5_2step_dwd_adapter_int8_convrot.safetensors` | 2,192,176,240 B (2.0 GiB) | 73 weight overrides + 138 folded LoRA pairs; SHA-256 `486ec7a69badeafadc12876c6a45321f83dcbfb55775dd4f222e04657a3a9a5c`; requires FL2VA base |
| DWD adapter (4-step) | `loras/pi_h3_1_5_4step_dwd_adapter_int8_convrot.safetensors` | 2,192,176,240 B (2.0 GiB) | SHA-256 `107f17aa1b6e4e228f0fdfd7620090546c6b23fdc6a90d515a33dcfff7b7f3a6`; smoke-verified at 320x512/5 frames |
| RelayVSR x2 DiT | `diffusion_models/relayvsr_x2_lightx2v_int8_convrot.safetensors` | 5.16 GiB class | Apache-2.0 (`Comfy-Org/RelayVSR`); used for native `--upscaler relayvsr-x2` and chained H3 + RelayVSR x2 |
| RelayVSR x4 DiT | `diffusion_models/relayvsr_x4_int8_convrot.safetensors` | 5.16 GiB class | Apache-2.0 (`Comfy-Org/RelayVSR`); used for native `--upscaler relayvsr-x4` |
| RelayVSR Flash VAE x2 | `vae/relayvsr_flash_vae_x2_fp32.safetensors` | 0.13 GiB class | Apache-2.0 (`Comfy-Org/RelayVSR`); per-frame decoder for x2 |
| RelayVSR Flash VAE x4 | `vae/relayvsr_flash_vae_x4_fp32.safetensors` | 0.13 GiB class | Apache-2.0 (`Comfy-Org/RelayVSR`); per-frame decoder for x4 |

The V8 stack (FL2VA DiT, Qwen3.8 encoder, Qwen3.8 Plato key + token0 sink,
LynnReal Light VAE, audio VAE and both DWD adapters) occupies about **45 GiB**
on disk. The legacy stack (both DiTs, Qwen3-VL encoder, ridge key, official
video VAE, Ref2VA LoRA and both DWD adapters) occupies about **57 GiB**. The
production 311-frame 4-reference Spark run peaked at **21.88 GiB** pipeline
VRAM (unified memory) and **1.76 GiB** host RSS. No smaller-memory
configuration has been validated.

## Where the checkpoints come from

These are external files, not hosted in the RiverFlash GitHub or Hugging Face
repositories:

- **MiniMax-H3 / FL2VA / Ref2VA, video VAE, audio VAE, Qwen3-VL/Qwen3.8
  encoders, LynnReal Light VAE:** obtain from the official MiniMax-H3 and Qwen
  distributions referenced by upstream Tela (for example
  [`Comfy-Org/MiniMax-H3`](https://huggingface.co/Comfy-Org/MiniMax-H3) and
  [`MiniMaxAI/MiniMax-H3`](https://huggingface.co/MiniMaxAI/MiniMax-H3)).
  MiniMax-H3 weights are governed by the MiniMax H3 Community License
  Agreement; Qwen3-VL/Qwen3.8 weights by their upstream Qwen license
  (Apache-2.0 for the upstream Qwen3-VL-32B distribution). Check the exact
  source model card and any quantization-specific terms.
- **pi-H3 1.5 DWD adapters:** obtain from the
  [`Lakonik/pi-H3`](https://huggingface.co/Lakonik/pi-H3) distribution and
  check its model card/license. Do not mix FL2VA and Ref2VA adapters.
- **Pika H3 Flex Ref2VA LoRA:** community adapter; obtain from its publisher and
  check its license before use or redistribution.
- **Plato key:** calibration projection file produced/obtained under the
  upstream Tela Plato-key tooling and source data terms; it is not part of the
  RiverFlash or Tela software license.
- **RelayVSR x2/x4 DiT and Flash VAE:** obtain from
  [`Comfy-Org/RelayVSR`](https://huggingface.co/Comfy-Org/RelayVSR)
  (Apache-2.0). The DiT and Flash VAE must use the same factor; these are the
  native RelayVSR upscaler checkpoints validated on `gfx1151`.
- **Additional 4-bit/latent-upscaler/etc. checkpoints** mentioned in upstream
  Tela documentation are not ported/validated on `gfx1151` and are not required
  for the verified RiverFlash stack.

## Weight redistribution policy

- Do not upload third-party model weights, adapters or calibration keys to the
  RiverFlash GitHub or Hugging Face repositories without explicit redistribution
  permission from their rights holders.
- The Hugging Face repo intentionally hosts only docs, run configs and
  metadata-only manifests. The tensor manifests contain no weight payloads and
  are provided so users can verify the expected layout/hashes of their own
  checkpoints.
- Upstream Tela's [`THIRD_PARTY_NOTICES.txt`](THIRD_PARTY_NOTICES.txt) section 6
  lists the model families whose weights remain separately licensed. See
  [`LICENSE`](LICENSE) for the software license; it does not grant model rights.
