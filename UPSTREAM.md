# RiverFlash — upstream provenance and licensing

RiverFlash is a standalone native C++20/HIP multimedia inference engine derived
from Sfumato AI's Tela.

- Upstream repository: https://github.com/sfumato-ai/tela
- Upstream revision used: **3fe81c80b3816c9b7093b0194d58de0f2c18cdc5**
- Upstream commit date: 2026-12-17 22:05:26 +0100
- Upstream commit subject: Fix Spark + Spectral chunked audio buzzing and chunked attention stats bugs (#458)
- Upstream license: Business Source License 1.1 (see [`LICENSE`](LICENSE))
- Upstream attribution: Tela, Copyright © 2026 ScrapeGraphAI Inc. (d/b/a Sfumato AI)

The upstream source tree is retained unmodified under `native/` (CUDA build) as
the reference implementation. RiverFlash's ROCm/HIP backend lives under `hip/`.
The upstream Tela README is preserved verbatim as
[`UPSTREAM_TELA_README.md`](UPSTREAM_TELA_README.md); the root
[`README.md`](README.md) documents RiverFlash.

RiverFlash does not relicense upstream or derivative code. The upstream
`LICENSE`, `CLA.md`, `THIRD_PARTY_NOTICES.txt` and attribution notices are kept
unchanged at the repository root (and `LICENSE` is included in the Hugging Face
repo). Model checkpoints carry their own licenses and are not distributed; see
[`MODELS.md`](MODELS.md).

This project is independent from BlackRiver Workspace, Riverfield and any
existing ComfyUI installation. It does not modify them.

## Upstream license and redistribution verification

Verified before public release against upstream revision
`3fe81c80b3816c9b7093b0194d58de0f2c18cdc5`:

- `LICENSE` is byte-for-byte identical to upstream at that revision
  (SHA-256 `5240e720645145e6954402270874884196f157c66c2ade168b47352cd67a9db2`).
  It is **Business Source License 1.1 (BUSL-1.1)**, with an Additional Use
  Grant and Change Date **2030-12-07** / Change License **Apache-2.0**.
- BUSL-1.1 grants the right to copy, modify, create derivative works,
  redistribute and make non-production use of the Licensed Work, subject to its
  terms. All copies of the original, modified and derivative works remain
  subject to BUSL-1.1 and must conspicuously display the license; the root
  `LICENSE` and Hugging Face `LICENSE` satisfy this. The license text has not
  been modified.
- Production use is subject to the Additional Use Grant in `LICENSE`
  (individuals, non-commercial/academic use and organizations with Total
  Finances under USD $1M are granted limited production use; hosted-API and
  larger production uses require a commercial license from ScrapeGraphAI Inc.
  / Sfumato AI). Commercial licensing contact:
  enterprise@scrapegraphai.com.
- Upstream third-party notices are preserved in
  [`THIRD_PARTY_NOTICES.txt`](THIRD_PARTY_NOTICES.txt): NVIDIA CUTLASS
  (BSD-3-Clause), nlohmann/json (MIT), Qwen3-VL tokenizer assets (Apache-2.0),
  patched FFmpeg 5.1 codec-gazer (LGPL-2.1-or-later, source/build recipe cited),
  cpp-httplib (MIT), and model-weight notices. RiverFlash additions are
  derivative works under BUSL-1.1; ROCm/HIP/rocWMMA/hipBLAS are external
  dependencies under their own AMD/MIT licenses and are not bundled.
- No upstream code is relicensed, and no third-party pretrained model weights
  are included in the Git repository or Hugging Face repository. The Hugging
  Face manifests contain only checkpoint metadata (names, dtypes, shapes,
  sizes and hashes).

## Pre-publication history audit

Audited before making both repositories public:

- **Git history (all refs; 502 commits / 6,998 blobs at audit time):** scanned
  every blob (text and binary) and commit message for private keys, GitHub /
  Hugging Face / OpenAI / AWS / Google / Slack / npm / PyPI tokens, bearer
  headers, JWTs, password/API-key assignments and model-weight files. No
  credentials, tokens, private keys or pretrained model checkpoints were found.
  The only password-like strings are obvious literal placeholder values in
  upstream HTTP/serve test fixtures.
- **Model-weight scan:** no LFS pointers and no `.bin`/`.pt`/`.pth`/`.ckpt`/
  `.gguf`/`.onnx` checkpoints in history. The only `.safetensors` blobs ever
  tracked are small upstream Tela activation-scale calibration tables under
  `native/assets/` (per-channel BF16 scale metadata, not pretrained model
  weights) and tiny malformed fuzz-test fixtures. RiverFlash's own commits add
  only source and documentation under `hip/`, `UPSTREAM.md`, `MODELS.md` and
  root docs.
- **Hugging Face history (all 12 pre-publication commits):** only `README.md`,
  `LICENSE`, `.gitattributes`, `model-compatibility.md`, `configs/*.json` and
  metadata-only `manifests/*.json`/`*.sha256`; no weights, credentials or
  private data were ever committed. Total repo size is roughly 0.2 MB of text.
- **GitHub metadata:** no releases, deploy keys, webhooks, Pages site or Actions
  secrets configured. Only `main`, `riverflash-hip` and the recovery baseline
  tag `recovery-baseline-20261218` (`6e47b78`) are published.
- Upstream includes public contributor commit metadata and sample paths in
  upstream docs/tests; current RiverFlash documentation uses generic workspace
  paths and contains no credentials or private user data.

## Recovering the exact upstream state

Upstream commit `3fe81c8` is an ancestor of the RiverFlash branch; the CUDA
reference tree is unmodified:

```bash
git diff --stat 3fe81c80b3816c9b7093b0194d58de0f2c18cdc5 -- native   # empty
git show 3fe81c80b3816c9b7093b0194d58de0f2c18cdc5 --stat
git log -1 --format='%H %ci %s' 3fe81c80b3816c9b7093b0194d58de0f2c18cdc5
```
