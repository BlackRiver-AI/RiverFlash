# RiverFlash Console

Independent local-only graphical console for RiverFlash and the Riverfield scheduler. It runs as
its own loopback HTTP process and never exposes filesystem administration, logs, or media through
the public Riverfield MCP surface.

## Start

```bash
python3 console/riverflash_console.py \
  --riverfield http://127.0.0.1:3100 \
  --port 8790
```

Open <http://127.0.0.1:8790>. The server refuses non-loopback bind addresses and non-loopback
`Host` headers. Optional environment variables:

- `RIVERFIELD_URL` — local Riverfield API, default `http://127.0.0.1:3100`
- `RIVERFIELD_CONSOLE_HOST` — loopback address only, default `127.0.0.1`
- `RIVERFIELD_CONSOLE_PORT` — default `8790`
- `RIVERFIELD_CONSOLE_AUTH` — optional Authorization value if the local Riverfield endpoint is
  protected by a local token

## What it shows

- Live job stage, progress, queue position, elapsed time, and ETA. Native RiverFlash engine
  stages are parsed from the local `riverflash.log` through Riverfield's local-only
  `/api/history/:id/log` endpoint; ComfyUI and other backends use Riverfield's progress/timings
  and show an explicit unavailable state when no engine log exists.
- Hardware metrics from Riverfield `/api/gpu` plus local host CPU/RAM reads. Metrics the local stack
  does not expose, such as live GPU utilisation, temperature, and disk administration, are shown
  as unavailable with a reason instead of being fabricated.
- A generation inspector with the original creative brief, compiled H3 prompt, compiler
  implementation/version/guide/model/sampling config/hashes/timing/validation, ordered reference
  hashes, effective settings, immutable generation receipt, duration contract, structured native
  log events, engine performance row, and media playback/contact sheet/frame inspection.
- H3 DWD and RelayVSR timings are labelled separately: H3 DWD reports encode, pi-Flow sampling,
  and SolH3DWDHead direct decode; RelayVSR reports input/preprocess, RelayVSR DiT 1-step sampling,
  and RelayVSR Flash VAE decode.
- Safe cancellation sends `POST /api/history/:id/cancel` to the Riverfield scheduler. The console
  never kills a child process itself.

## Privacy and boundaries

- Binds to `127.0.0.1` by default and rejects any non-loopback bind address.
- Validates job IDs and media names; no generic URL or filesystem proxy exists.
- Media is streamed only from whitelisted Riverfield History file, frame, and contact-sheet routes.
- Request bodies are not exposed, and the API does not return host filesystem paths.
- The console is not registered as an MCP tool and is not exposed by the public MCP endpoint.

## Tests

```bash
python3 console/test_console.py
```
