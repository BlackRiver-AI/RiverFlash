# RiverFlash — upstream provenance

RiverFlash is a standalone native C++20/HIP multimedia inference engine derived
from Sfumato AI's Tela.

- Upstream repository: https://github.com/sfumato-ai/tela
- Upstream revision used: **3fe81c80b3816c9b7093b0194d58de0f2c18cdc5**
- Upstream commit date: 2026-12-17 22:05:26 +0100
- Upstream commit subject: Fix Spark + Spectral chunked audio buzzing and chunked attention stats bugs (#458)
- Upstream license: Business Source License 1.1 (see `LICENSE`)
- Upstream attribution: Tela, Copyright © 2026 ScrapeGraphAI Inc. (d/b/a Sfumato AI)

The upstream source tree is retained unmodified under `native/` (CUDA build) as
the reference implementation. RiverFlash's ROCm/HIP backend lives under `hip/`.

RiverFlash does not relicense upstream or derivative code. The upstream
`LICENSE`, `CLA.md`, `THIRD_PARTY_NOTICES.txt` and attribution notices are kept.
Model checkpoints carry their own licenses; see `MODELS.md`.

This project is independent from BlackRiver Workspace, Riverfield and any
existing ComfyUI installation. It does not modify them.

## Recovering the exact upstream state

```bash
git rev-parse HEAD            # 3fe81c80b3816c9b7093b0194d58de0f2c18cdc5
git log -1 --format='%H %ci %s'
```
