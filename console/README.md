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

## Live updates

The browser client subscribes to `GET /api/events` (an alias `GET /events` is also accepted), a
loopback-only Server-Sent Events stream implemented with the Python standard library. It sends an
initial `snapshot` event covering `overview` (hardware metrics), the filtered `jobs` list/queue, and
the selected job's `detail` (including logs and progress), followed by only changed `overview`,
`jobs`, and `detail` events. Comment keepalives (`: keepalive`) keep idle streams alive, and
disconnects are detected and cleaned up promptly. Optional query parameters mirror the existing
job list filters (`status`, `engine`, `q`, `limit`) plus `job=<validated job id>` for the selected
job detail. If EventSource is unavailable or the stream drops, the client falls back to incremental
polling and reconnects automatically.

The client updates keyed DOM regions in place (hardware metric cards, job cards, live progress,
log rows and tab panels) without replacing stable containers. Mounted `<video>`/`<audio>` elements
reuse their element and `src` across live updates, tabs, and job selection, preserving playback
position, play/pause state, volume, and mute state. Scroll positions and focus are preserved across
updates. The existing JSON API (`/api/health`, `/api/overview`, `/api/jobs`, `/api/jobs/:id`,
`POST /api/jobs/:id/cancel`) and media routes remain unchanged.

## What it shows

- Live job stage, progress, queue position, elapsed time, and ETA. Native RiverFlash engine
  stages are parsed from the local `riverflash.log` through Riverfield's local-only
  `/api/history/:id/log` endpoint; ComfyUI and other backends use Riverfield's progress/timings
  and show an explicit unavailable state when no engine log exists.
- Hardware metrics from Riverfield `/api/gpu` plus local host CPU/RAM reads. Metrics the local stack
  does not expose, such as live GPU utilisation, temperature, and disk administration, are shown
  as unavailable with a reason instead of being fabricated.
- A generation inspector with the original creative brief, compiled H3 prompt (and every ordered
  segment prompt for a SuperPrompt production), compiler
  implementation/version/guide/model/sampling config/hashes/timing/validation, ordered reference
  hashes, effective settings, immutable generation receipt, duration contract, structured native
  log events, engine performance row, and media playback/contact sheet/frame inspection.
- SuperPrompt multi-segment productions show their derived plan (total duration, segment duration,
  segment count), the one-time SuperPrompt compilation time, `Segment k/N` progress, each segment's
  requested/actual duration and frames with a link to its own segment run, and the final assembled
  film measurements — through the same incremental SSE interface as everything else.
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
