(() => {
  "use strict";
  const state = {
    selectedId: null,
    detail: null,
    jobs: [],
    overview: null,
    busy: false,
    timer: null,
    tab: "overview",
  };
  const $ = (id) => document.getElementById(id);
  const esc = (value) => String(value ?? "").replace(/[&<>"']/g, (ch) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  }[ch]));
  const fmtTime = (value) => {
    if (!value) return "—";
    const date = new Date(value);
    return Number.isNaN(date.getTime()) ? String(value) : date.toLocaleString();
  };
  const fmtSeconds = (value) => {
    if (value === null || value === undefined || Number.isNaN(Number(value))) return "—";
    const n = Number(value);
    if (n < 60) return `${n.toFixed(n < 10 ? 1 : 0)} s`;
    const m = Math.floor(n / 60), s = Math.round(n % 60);
    return `${m}m ${String(s).padStart(2, "0")}s`;
  };
  const fmtBytes = (value) => {
    const n = Number(value);
    if (!Number.isFinite(n) || n <= 0) return "—";
    if (n > 1e9) return `${(n / 1e9).toFixed(2)} GB`;
    if (n > 1e6) return `${(n / 1e6).toFixed(1)} MB`;
    if (n > 1e3) return `${(n / 1e3).toFixed(1)} kB`;
    return `${n} B`;
  };
  const statusClass = (status) => {
    if (status === "succeeded") return "pill-ok";
    if (status === "failed" || status === "lost") return "pill-danger";
    if (status === "running") return "pill-info";
    if (status === "queued" || status === "starting") return "pill-warn";
    return "pill-muted";
  };
  const engineLabel = (job) => {
    if (!job) return "—";
    if (job.engine_kind === "relayvsr") return "RelayVSR";
    if (job.engine_kind === "h3-comfyui") return "H3 · ComfyUI";
    if (job.engine_kind === "h3-dwd") return "H3 DWD · RiverFlash";
    return job.engine_kind || "other";
  };

  async function api(path, options) {
    const response = await fetch(path, { cache: "no-store", ...(options || {}) });
    let body = null;
    try { body = await response.json(); } catch { /* ignore */ }
    if (!response.ok) {
      const error = new Error(body?.error || `HTTP ${response.status}`);
      error.status = response.status;
      error.code = body?.code;
      throw error;
    }
    return body;
  }

  function renderHardware(overview) {
    const grid = $("hardware-grid");
    const pill = $("connection-pill");
    if (!overview) {
      grid.innerHTML = `<div class="metric unavailable"><div class="metric-label">Console</div><div class="metric-value">Waiting for overview…</div></div>`;
      return;
    }
    pill.textContent = overview.connected ? "Connected to Riverfield" : "Riverfield unavailable";
    pill.className = `pill ${overview.connected ? "pill-ok" : "pill-danger"}`;
    const m = overview.metrics || {};
    const card = (label, value, sub, opts = {}) => {
      const unavailable = opts.available === false;
      const bar = typeof opts.percent === "number" ? `<div class="bar"><i style="width:${Math.max(0, Math.min(100, opts.percent))}%"></i></div>` : "";
      return `<div class="metric ${unavailable ? "unavailable" : ""}">
        <div class="metric-label">${esc(label)}</div>
        <div class="metric-value">${esc(value)}</div>
        <div class="metric-sub">${esc(sub || "")}</div>${bar}
      </div>`;
    };
    const river = m.riverfield || {};
    const pressure = m.pressure || {};
    const ram = m.ram || {};
    const gtt = m.gtt || {};
    const cpu = m.cpu || {};
    const hostMem = m.host_memory || {};
    const gpuUtil = m.gpu_utilization || {};
    const temp = m.temperature || {};
    const disk = m.disk || {};
    const pressureLevel = pressure.available ? (pressure.level || "ok") : "unavailable";
    const cards = [
      card("Worker", river.available ? (river.worker_health || "unknown") : "Unavailable",
        river.available ? `Scheduler ${river.scheduler_busy ? "busy" : "idle"} · ${river.running ?? 0} running` : river.reason,
        { available: river.available }),
      card("Memory pressure", pressure.available ? String(pressureLevel).toUpperCase() : "Unavailable",
        pressure.available ? `${(pressure.reasons || []).join(", ") || "No pressure reasons"} · ${pressure.samples ?? 0} samples` : pressure.reason,
        { available: pressure.available, percent: pressure.available ? (pressureLevel === "ok" ? 8 : pressureLevel === "warning" ? 55 : 95) : undefined }),
      card("System RAM available", ram.available ? `${Number(ram.available_mb).toFixed(0)} MiB` : "Unavailable",
        ram.available ? ram.source : ram.reason,
        { available: ram.available, percent: ram.available ? Math.min(100, Math.max(0, Number(ram.available_mb) / 131072 * 100)) : undefined }),
      card("GTT used", gtt.available ? `${Number(gtt.used_mb).toFixed(0)} / ${Number(gtt.total_mb).toFixed(0)} MiB` : "Unavailable",
        gtt.available ? `${gtt.percent}% of iGPU GTT · ${gtt.source}` : gtt.reason,
        { available: gtt.available, percent: gtt.available ? gtt.percent : undefined }),
      card("CPU load", cpu.available ? `${cpu.load_1m.toFixed(2)} / ${cpu.load_5m.toFixed(2)}` : "Unavailable",
        cpu.available ? "1m / 5m average · local host" : cpu.reason, { available: cpu.available }),
      card("Host memory", hostMem.available ? `${hostMem.available_mb.toFixed(0)} MiB free` : "Unavailable",
        hostMem.available ? `${hostMem.total_mb.toFixed(0)} MiB total · local /proc` : hostMem.reason, { available: hostMem.available }),
      card("GPU utilization", "Unavailable", gpuUtil.reason, { available: false }),
      card("Temperature", "Unavailable", temp.reason, { available: false }),
      card("Disk / filesystem", "Unavailable", disk.reason, { available: false }),
    ];
    grid.innerHTML = cards.join("");
  }

  function renderJobs() {
    const list = $("job-list");
    const jobs = state.jobs || [];
    $("jobs-count").textContent = `${jobs.length} shown`;
    if (!jobs.length) {
      list.innerHTML = `<div class="empty-mini" style="padding:14px">No generations match the current filters.</div>`;
      return;
    }
    list.innerHTML = jobs.map((job) => {
      const selected = job.id === state.selectedId ? "selected" : "";
      const percent = job.progress?.percent;
      const indeterminate = job.status === "running" && percent === null;
      const barStyle = percent !== null && percent !== undefined ? `style="width:${Math.max(0, Math.min(100, percent))}%"` : "";
      const eta = job.eta?.available ? `ETA ${fmtSeconds(job.eta.seconds)}` : (job.status === "queued" ? (job.queue_position !== null ? `queue #${job.queue_position}` : "queued") : "");
      return `<button class="job-card ${selected}" data-job-id="${esc(job.id)}" role="listitem">
        <div class="job-card-top">
          <span class="job-app">${esc(job.workflow_label || job.app)}</span>
          <span class="pill ${statusClass(job.status)}">${esc(job.status)}</span>
        </div>
        <div class="job-meta"><span class="job-id">${esc(job.id)}</span><span>${esc(engineLabel(job))}</span></div>
        <div class="job-meta"><span>${esc(job.stage)}</span><span>${esc(eta || (job.elapsed_seconds !== null ? fmtSeconds(job.elapsed_seconds) : ""))}</span></div>
        <div class="job-progress ${indeterminate ? "indeterminate" : ""}"><i ${barStyle}></i></div>
      </button>`;
    }).join("");
    list.querySelectorAll("[data-job-id]").forEach((button) => {
      button.addEventListener("click", () => selectJob(button.dataset.jobId));
    });
  }

  function kvRows(rows) {
    return `<dl class="kv">${rows.filter(Boolean).map(([key, value]) =>
      `<dt>${esc(key)}</dt><dd>${value}</dd>`).join("")}</dl>`;
  }

  function renderLive(detail) {
    const job = detail.job;
    const live = $("live-card");
    const isActive = !["succeeded", "failed", "canceled", "expired", "lost"].includes(job.status);
    const eta = job.eta;
    const etaText = eta?.available ? fmtSeconds(eta.seconds) : (eta?.reason || "—");
    const percent = job.progress?.percent;
    const logStage = detail.logs?.available ? detail.logs.latest_progress : null;
    const logInfo = logStage
      ? `${logStage.stage}${logStage.block !== null ? ` · block ${logStage.block}/${logStage.blocks}` : ""}${logStage.step !== null ? ` · step ${logStage.step}/${logStage.steps}` : ""}`
      : null;
    live.innerHTML = `
      <div class="live-row">
        <div><span class="live-stage">${esc(job.stage)}</span>${logInfo ? ` <span class="muted">· ${esc(logInfo)}</span>` : ""}</div>
        <div class="muted">${percent !== null && percent !== undefined ? `${percent.toFixed(1)}%` : (isActive ? "progress not yet reported" : "")}</div>
      </div>
      <div class="bar live-progress"><i style="width:${percent !== null && percent !== undefined ? Math.max(0, Math.min(100, percent)) : 0}%"></i></div>
      <div class="live-stats">
        <span>Stage: <b>${esc(job.stage)}</b></span>
        <span>Engine: <b>${esc(engineLabel(job))}</b></span>
        <span>Elapsed: <b>${fmtSeconds(job.elapsed_seconds)}</b></span>
        <span>ETA: <b>${esc(etaText)}</b></span>
        ${job.queue_position !== null ? `<span>Queue: <b>#${job.queue_position}</b></span>` : ""}
        ${job.error ? `<span style="color:var(--danger)">Error: <b>${esc(job.error.message || job.error)}</b></span>` : ""}
      </div>`;
  }

  function renderOverview(detail) {
    const job = detail.job;
    const receipt = detail.receipt || {};
    const contract = detail.duration_contract;
    const media = detail.media?.[0];
    const refs = detail.references || [];
    const mediaEl = media ? (media.type === "video"
      ? `<video controls preload="metadata" src="${esc(media.url)}"></video>`
      : media.type === "audio"
        ? `<audio controls src="${esc(media.url)}"></audio>`
        : `<img src="${esc(media.url)}" alt="Generated output">`) : `<div class="empty-mini">No media output recorded.</div>`;
    const warnings = [];
    if (detail.duration_contract?.warning) warnings.push(`<div class="warning-box">${esc(detail.duration_contract.warning)}</div>`);
    if (job.status === "failed" && job.error) warnings.push(`<div class="error-box">${esc(job.error.code ? `${job.error.code}: ` : "")}${esc(job.error.message || JSON.stringify(job.error))}</div>`);
    const refHtml = refs.length ? `<div class="ref-grid">${refs.map((ref) => {
      const url = ref.url;
      const thumb = url && (ref.kind === "image" || !ref.kind)
        ? `<img src="${esc(url)}" alt="${esc(ref.label || ref.slot || "reference")}" loading="lazy">`
        : `<div class="empty-mini" style="padding:10px">${esc(ref.kind || "reference")} reference</div>`;
      return `<div class="ref-card">${thumb}<div class="ref-body">
        <b>${esc(ref.order ? `#${ref.order} · ` : "")}${esc(ref.slot || "reference")}</b>
        <span>${esc(ref.label || ref.name || "—")}</span>
        <span class="mono muted" title="${esc(ref.sha256 || "")}">${esc((ref.sha256 || "").slice(0, 16) || "no hash")}${ref.sha256 ? "…" : ""}</span>
        <span class="muted">${esc(ref.bytes ? fmtBytes(ref.bytes) : "")}</span>
      </div></div>`;
    }).join("")}</div>` : `<div class="empty-mini">No reference assets recorded.</div>`;
    $("tab-overview").innerHTML = `
      ${warnings.join("")}
      <div class="grid-2">
        <div class="card"><h3>Job</h3>
          ${kvRows([
            ["Job ID", `<span class="mono">${esc(job.id)}</span>`],
            ["Workflow", `${esc(detail.classification.workflow_label)} <span class="muted">(${esc(job.app)})</span>`],
            ["Status", `<span class="pill ${statusClass(job.status)}">${esc(job.status)}</span>`],
            ["Backend", `<span class="mono">${esc(job.backend)}</span>`],
            ["Profile", `<span class="mono">${esc(job.profile || "—")}</span>`],
            ["Created", esc(fmtTime(job.created))],
            ["Started", esc(fmtTime(job.started))],
            ["Finished", esc(fmtTime(job.finished))],
            ["Elapsed", esc(fmtSeconds(job.elapsed_seconds))],
            ["Engine revision", `<span class="mono">${esc(receipt.engine_revision || "—")}</span>`],
            ["Prompt SHA-256", `<span class="mono" title="${esc(detail.compilation?.compiled_prompt_sha256 || job.prompt_sha256 || "")}">${esc((detail.compilation?.compiled_prompt_sha256 || job.prompt_sha256 || "—").slice(0, 20))}${detail.compilation || job.prompt_sha256 ? "…" : ""}</span>`],
          ])}
        </div>
        <div class="card"><h3>Preview</h3>
          <div class="media-stage">${mediaEl}
          ${contract ? `<div class="muted">Duration contract: <b>${esc(contract.status || "—")}</b> · requested ${esc(contract.requested_seconds ?? "—")} s · actual ${esc(contract.actual_seconds ?? "—")} s · policy ${esc(contract.policy || "—")}</div>` : ""}
          </div>
        </div>
      </div>
      <div class="card"><h3>Ordered references</h3>${refHtml}</div>
      <div class="card"><h3>Settings</h3>
        ${Object.keys(detail.settings || {}).length
          ? `<div class="chip-list">${Object.entries(detail.settings).map(([key, value]) => `<span class="chip"><b>${esc(key)}</b> ${esc(typeof value === "object" ? JSON.stringify(value) : value)}</span>`).join("")}</div>`
          : `<div class="empty-mini">No non-file settings recorded.</div>`}
      </div>`;
  }

  function renderPrompt(detail) {
    const comp = detail.compilation;
    const prompt = detail.compiled_prompt || detail.brief || "";
    const copyId = "copy-prompt";
    const compiler = comp?.compiler;
    const model = comp?.model;
    const briefBlock = comp
      ? `<div class="card"><h3>Original creative brief</h3><div class="copy-row"><span class="muted">Submitted brief · SHA-256 ${esc(comp.brief_sha256 || "")}</span><button class="btn" data-copy="brief">Copy</button></div><div class="prompt-box" id="brief-box">${esc(comp.brief || "")}</div></div>`
      : "";
    const compiledBlock = comp
      ? `<div class="card"><h3>Compiled H3 conditioning prompt</h3><div class="copy-row"><span class="muted">Mandatory SuperPrompt compiler output · SHA-256 ${esc(comp.compiled_prompt_sha256 || "")}</span><button class="btn" id="${copyId}">Copy</button></div><div class="prompt-box" id="compiled-box">${esc(comp.compiled_prompt || "")}</div></div>`
      : `<div class="card"><h3>Workflow prompt</h3><div class="copy-row"><span class="muted">${esc(detail.prompt_source || "direct input")} · this workflow is not H3 SuperPrompt compiled</span><button class="btn" id="${copyId}">Copy</button></div><div class="prompt-box" id="compiled-box">${esc(prompt || "(no prompt recorded)")}</div></div>`;
    const compilerCard = comp ? `<div class="card"><h3>Compiler provenance</h3>
      ${kvRows([
        ["Compiler", `<span class="mono">${esc(compiler?.id)}</span> · ${esc(compiler?.implementation)} ${esc(compiler?.version)}`],
        ["Guide version", esc(compiler?.guide_version || "—")],
        ["Guide source", `<span class="mono">${esc(compiler?.source?.name || "—")} v${esc(compiler?.source?.version || "—")} · ${esc(compiler?.source?.workflow || "—")}</span>`],
        ["Source commit", `<span class="mono">${esc(compiler?.source?.commit || "—")}</span>`],
        ["Mode", esc(compiler?.mode || "—")],
        ["Compiler model", `<span class="mono">${esc(model?.id || comp.compiler_model || "—")}</span>`],
        ["Backend", esc(model?.backend || "—")],
        ["Sampling", `<span class="mono">${esc(JSON.stringify(model?.request_parameters || comp.compiler_config || {}))}</span>`],
        ["Native guide SHA-256", `<span class="mono">${esc(compiler?.native_guide_sha256 || "—")}</span>`],
        ["System prompt SHA-256", `<span class="mono">${esc(compiler?.system_prompt_sha256 || "—")}</span>`],
        ["Brief SHA-256", `<span class="mono">${esc(comp.brief_sha256 || "—")}</span>`],
        ["Augmented brief SHA-256", `<span class="mono">${esc(comp.brief_augmented_sha256 || "—")}</span>`],
        ["Compiled prompt SHA-256", `<span class="mono">${esc(comp.compiled_prompt_sha256 || "—")}</span>`],
        ["Raw output SHA-256", `<span class="mono">${esc(comp.raw_output_sha256 || "—")}</span>`],
        ["Compile timing", esc(`${comp.timing?.compile_ms ?? comp.compile_ms ?? "—"} ms total · ${comp.timing?.model_call_ms ?? "—"} ms model call`)],
        ["Validation", esc(JSON.stringify(comp.validation || {}))],
        ["Normalization", esc(JSON.stringify(comp.normalization || {}))],
      ])}
    </div>` : `<div class="card"><h3>Compiler provenance</h3><div class="empty-mini">No mandatory SuperPrompt compilation record was attached to this run. Non-H3 workflows pass their declared prompt directly; H3 workflows executed through MCP always record one.</div></div>`;
    const refs = detail.references || [];
    const refCard = `<div class="card"><h3>References in conditioning order</h3>${refs.length ? `<div class="timings-list">${refs.map((ref) => `<div class="timing-row"><div><b>${esc(ref.order ? `#${ref.order} · ` : "")}${esc(ref.slot || "reference")}</b> ${esc(ref.label || ref.name || "")}<div class="mono muted">${esc(ref.sha256 || "no hash")}</div><div class="muted">${esc(ref.kind || "")} ${ref.bytes ? `· ${fmtBytes(ref.bytes)}` : ""} ${ref.asset_id ? `· asset ${esc(ref.asset_id)}` : ""}</div></div><span class="pill pill-muted">${esc(ref.source || "input")}</span></div>`).join("")}</div>` : `<div class="empty-mini">No references recorded.</div>`}</div>`;
    $("tab-prompt").innerHTML = `${briefBlock}${compiledBlock}${compilerCard}${refCard}`;
    const copy = async (id, target) => {
      const el = $(id); if (!el) return;
      const value = target === "brief" ? (comp?.brief || "") : (prompt || "");
      try {
        await navigator.clipboard.writeText(value);
        el.textContent = "Copied";
        setTimeout(() => { el.textContent = "Copy"; }, 1400);
      } catch { /* clipboard may be unavailable on plain HTTP; select text instead */ }
    };
    const copyButton = $(copyId);
    if (copyButton) copyButton.addEventListener("click", () => copy(copyId, "compiled"));
    const briefButton = $("tab-prompt").querySelector('[data-copy="brief"]');
    if (briefButton) briefButton.addEventListener("click", () => copy("brief-box", "brief"));
  }

  function renderReceipt(detail) {
    const receipt = detail.receipt || {};
    const contract = detail.duration_contract;
    const contractHtml = contract ? `<div class="card"><h3>Duration contract</h3>
      ${kvRows([
        ["Status", `<span class="pill ${contract.status === "ok" ? "pill-ok" : "pill-warn"}">${esc(contract.status)}</span>`],
        ["Semantics", esc(contract.semantics || "—")],
        ["Policy", esc(contract.policy || "—")],
        ["Requested", esc(contract.requested_seconds !== null && contract.requested_seconds !== undefined ? `${contract.requested_seconds} s` : "—")],
        ["Actual", esc(contract.actual_seconds !== null && contract.actual_seconds !== undefined ? `${contract.actual_seconds} s` : "—")],
        ["Tolerance", esc(contract.tolerance_seconds !== null && contract.tolerance_seconds !== undefined ? `${contract.tolerance_seconds} s` : "—")],
        ["Coverage", esc(contract.coverage_ratio !== null && contract.coverage_ratio !== undefined ? `${Math.round(contract.coverage_ratio * 100)}%` : "—")],
        ["Message", esc(contract.message || "—")],
        ["Recommended action", esc(contract.recommended_action || "—")],
      ])}
      ${contract.warning ? `<div class="warning-box" style="margin-top:8px">${esc(contract.warning)}</div>` : ""}
    </div>` : `<div class="card"><h3>Duration contract</h3><div class="empty-mini">No duration contract was recorded for this job.</div></div>`;
    const receiptHtml = `<div class="card"><h3>Generation receipt</h3>
      ${Object.keys(receipt).length ? `<div class="copy-row"><span class="muted">Immutable backend record</span><button class="btn" id="copy-receipt">Copy JSON</button></div><div class="prompt-box" id="receipt-json">${esc(JSON.stringify(receipt, null, 2))}</div>` : `<div class="empty-mini">No receipt recorded.</div>`}
    </div>`;
    $("tab-receipt").innerHTML = `${contractHtml}${receiptHtml}`;
    const copyButton = $("copy-receipt");
    if (copyButton) copyButton.addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(JSON.stringify(receipt, null, 2));
        copyButton.textContent = "Copied";
        setTimeout(() => { copyButton.textContent = "Copy JSON"; }, 1400);
      } catch { /* noop */ }
    });
  }

  function renderTimings(detail) {
    const timings = detail.timings || {};
    const logs = detail.logs || {};
    const stages = timings.stages || [];
    const stageHtml = stages.length ? `<div class="timings-list">${stages.map((stage) => `<div class="timing-row">
      <div><div class="timing-label">${stage.group ? `<span class="pill pill-engine" style="margin-right:6px">${esc(stage.group)}</span>` : ""}${esc(stage.label)}</div><div class="muted mono">${esc(stage.key)}${stage.source ? ` · ${esc(stage.source)}` : ""}</div></div>
      <div class="timing-seconds">${stage.seconds !== null && stage.seconds !== undefined ? fmtSeconds(stage.seconds) : "unavailable"}</div>
    </div>`).join("")}</div>` : `<div class="empty-mini">No stage timings recorded for this backend yet.</div>`;
    const engineCard = `<div class="card"><h3>${detail.job.engine_kind === "relayvsr" ? "RelayVSR timings" : detail.job.engine_kind === "h3-comfyui" ? "ComfyUI timings" : "H3 DWD timings"}</h3>
      ${kvRows([
        ["Engine kind", esc(timings.engine_kind || detail.job.engine_kind)],
        ["Profile", `<span class="mono">${esc(timings.profile || detail.job.profile || "—")}</span>`],
        ["Queue", esc(timings.queue_ms !== undefined && timings.queue_ms !== null ? fmtSeconds(timings.queue_ms / 1000) : "—")],
        ["Wall", esc(timings.wall_ms !== undefined && timings.wall_ms !== null ? fmtSeconds(timings.wall_ms / 1000) : "—")],
        ["Backend", esc(timings.backend_seconds !== null && timings.backend_seconds !== undefined ? fmtSeconds(timings.backend_seconds) : "—")],
        ["Stage labels", esc(JSON.stringify(timings.stage_labels || {}))],
      ])}
      <div style="margin-top:10px">${stageHtml}</div>
    </div>`;
    let logCard;
    if (logs.available) {
      const events = logs.progress_events || [];
      const eventRows = events.length ? events.map((event) => `<tr>
        <td><span class="pill pill-info">${esc(LOG_LABEL(event.stage))}</span></td>
        <td>step ${esc(event.step ?? "—")}/${esc(event.steps ?? "—")} · block ${esc(event.block ?? "—")}/${esc(event.blocks ?? "—")}</td>
        <td>${event.frames ? `${esc(event.frames)} frames ${esc(event.width ?? "?")}×${esc(event.height ?? "?")}` : "—"}</td>
        <td class="mono">${event.stage_ms !== null && event.stage_ms !== undefined ? `${Number(event.stage_ms).toFixed(0)} ms` : "—"}</td>
      </tr>`).join("") : `<tr><td colspan="4" class="empty-mini">No [tela:progress] records yet.</td></tr>`;
      const perf = logs.perf;
      const perfHtml = perf ? `<div class="chip-list">${Object.entries(perf).map(([key, value]) => `<span class="chip"><b>${esc(key)}</b> ${esc(value)}</span>`).join("")}</div>` : `<div class="empty-mini">No [tela:perf] row yet.</div>`;
      const eventsText = (logs.events || []).slice(-60).map((row) => row.raw || row.text || JSON.stringify(row)).join("\n");
      logCard = `<div class="card"><h3>Structured native logs</h3>
        <div class="muted">Source: ${esc(logs.file || "riverflash.log")} · ${esc(fmtBytes(logs.bytes))} · ${esc(logs.line_count ?? 0)} lines${logs.truncated ? " · tail truncated" : ""}</div>
        <div class="log-wrap" style="margin-top:8px"><table class="log-table"><thead><tr><th>Stage</th><th>Progress</th><th>Geometry</th><th>Stage time</th></tr></thead><tbody>${eventRows}</tbody></table></div>
        <h3 style="margin-top:12px">Engine perf</h3>${perfHtml}
        <h3 style="margin-top:12px">Recent structured events</h3><pre class="prompt-box">${esc(eventsText || "No events")}</pre>
      </div>`;
    } else {
      logCard = `<div class="card"><h3>Structured logs</h3><div class="empty-mini">${esc(logs.reason || "No log available for this job.")}</div></div>`;
    }
    $("tab-timings").innerHTML = `${engineCard}${logCard}`;
  }

  function LOG_LABEL(stage) {
    return ({
      encode_start: "Encoding", encode_done: "Encoded", calibrate: "Loading / calibrating",
      sample_start: "DWD sampling", block: "DWD blocks", step_x0: "DWD step",
      decode_start: "Decoding", decode_done: "Decoded", done: "Done",
    })[stage] || stage || "stage";
  }

  function renderMedia(detail) {
    const media = detail.media || [];
    const primary = media[0];
    const stage = primary ? (primary.type === "video"
      ? `<video controls preload="metadata" src="${esc(primary.url)}"></video>`
      : primary.type === "audio" ? `<audio controls src="${esc(primary.url)}"></audio>`
      : `<img src="${esc(primary.url)}" alt="Output">`) : `<div class="empty-mini">No output media recorded.</div>`;
    const sheet = primary?.contact_sheet_url
      ? `<div class="card"><h3>Contact sheet</h3><img src="${esc(primary.contact_sheet_url)}" alt="Contact sheet of generated video"></div>` : "";
    const frame = primary?.type === "video"
      ? `<div class="card"><h3>Frame inspection</h3><div class="frame-controls">
          <label class="muted">Timestamp (seconds)</label><input id="frame-seconds" type="number" min="0" step="0.1" value="0">
          <button class="btn" id="load-frame">Load frame</button>
        </div><div id="frame-preview" style="margin-top:8px"></div></div>` : "";
    const outputs = media.map((item) => `<div class="timing-row"><div><b>${esc(item.type)}</b> · ${esc(item.file)}<div class="muted">${esc(item.name || "")}</div></div><a href="${esc(item.url)}" target="_blank" rel="noopener">Open</a></div>`).join("");
    $("tab-media").innerHTML = `<div class="card"><h3>Output media</h3><div class="media-stage">${stage}</div></div>${sheet}${frame}
      <div class="card"><h3>Outputs</h3>${outputs ? `<div class="timings-list">${outputs}</div>` : `<div class="empty-mini">No outputs.</div>`}</div>
      <div class="card"><h3>Media probe</h3><div class="prompt-box">${esc(JSON.stringify(detail.media_metadata || {}, null, 2))}</div></div>`;
    const load = $("load-frame");
    if (load) load.addEventListener("click", () => {
      const seconds = Math.max(0, Number($("frame-seconds").value) || 0);
      $("frame-preview").innerHTML = `<img src="/media/${encodeURIComponent(detail.job.id)}/frame?t=${seconds.toFixed(3)}&_=${Date.now()}" alt="Frame at ${seconds.toFixed(3)} s">`;
    });
  }

  function renderInspector() {
    const detail = state.detail;
    if (!detail) {
      $("inspector").classList.add("hidden");
      $("inspector-empty").classList.remove("hidden");
      return;
    }
    $("inspector-empty").classList.add("hidden");
    $("inspector").classList.remove("hidden");
    const job = detail.job;
    $("detail-title").textContent = detail.classification.workflow_label || job.app;
    $("detail-status").textContent = job.status;
    $("detail-status").className = `pill ${statusClass(job.status)}`;
    $("detail-engine").textContent = engineLabel(job);
    $("detail-subtitle").textContent = `${job.id} · ${detail.classification.profile || job.backend} · ${job.app}`;
    const active = !["succeeded", "failed", "canceled", "expired", "lost"].includes(job.status);
    const cancel = $("cancel-job");
    cancel.classList.toggle("hidden", !active);
    cancel.disabled = !active;
    renderLive(detail);
    renderOverview(detail);
    renderPrompt(detail);
    renderReceipt(detail);
    renderTimings(detail);
    renderMedia(detail);
    document.querySelectorAll("#tabs .tab").forEach((tab) => {
      tab.classList.toggle("active", tab.dataset.tab === state.tab);
    });
    document.querySelectorAll(".tab-panel").forEach((panel) => {
      panel.classList.toggle("hidden", panel.id !== `tab-${state.tab}`);
    });
  }

  async function loadJobsAndOverview() {
    const params = new URLSearchParams();
    params.set("status", $("status-filter").value);
    params.set("engine", $("engine-filter").value);
    const query = $("search").value.trim();
    if (query) params.set("q", query);
    params.set("limit", "160");
    const [overview, jobsBody] = await Promise.all([
      api("/api/overview"),
      api(`/api/jobs?${params.toString()}`),
    ]);
    state.overview = overview;
    state.jobs = jobsBody.jobs || [];
    renderHardware(overview);
    renderJobs();
  }

  async function selectJob(jobId) {
    state.selectedId = jobId;
    renderJobs();
    try {
      state.detail = await api(`/api/jobs/${encodeURIComponent(jobId)}`);
      renderInspector();
    } catch (error) {
      $("inspector-empty").classList.remove("hidden");
      $("inspector-empty").innerHTML = `<h2>Could not load generation</h2><p>${esc(error.message)}</p>`;
      $("inspector").classList.add("hidden");
    }
  }

  async function refresh() {
    if (state.busy) return;
    state.busy = true;
    try {
      await loadJobsAndOverview();
      if (state.selectedId) {
        // Keep the selection if it is still in the catalog; otherwise load its detail directly.
        try {
          state.detail = await api(`/api/jobs/${encodeURIComponent(state.selectedId)}`);
          renderInspector();
        } catch (error) {
          if (error.status === 404) {
            state.selectedId = null;
            state.detail = null;
            renderInspector();
          } else {
            throw error;
          }
        }
      }
      if (!state.selectedId && state.jobs.length) {
        const preferred = state.jobs.find((job) => !["succeeded", "failed", "canceled"].includes(job.status)) || state.jobs[0];
        await selectJob(preferred.id);
      }
    } catch (error) {
      $("connection-pill").textContent = `Console error: ${error.message}`;
      $("connection-pill").className = "pill pill-danger";
    } finally {
      state.busy = false;
    }
  }

  function schedule() {
    if (state.timer) clearInterval(state.timer);
    if ($("auto-refresh").checked) state.timer = setInterval(refresh, 2000);
  }

  async function cancelSelected() {
    if (!state.selectedId) return;
    const button = $("cancel-job");
    button.disabled = true;
    try {
      const result = await api(`/api/jobs/${encodeURIComponent(state.selectedId)}/cancel`, {
        method: "POST", headers: { "Content-Type": "application/json" }, body: "{}",
      });
      button.textContent = result.cancel_requested ? "Cancel requested" : "No active job";
      await refresh();
      setTimeout(() => { button.textContent = "Cancel via scheduler"; }, 1800);
    } catch (error) {
      button.textContent = "Cancel failed";
      $("live-card").insertAdjacentHTML("beforeend", `<div class="error-box">${esc(error.message)}</div>`);
      setTimeout(() => { button.textContent = "Cancel via scheduler"; button.disabled = false; }, 1800);
    }
  }

  document.addEventListener("DOMContentLoaded", () => {
    $("refresh-now").addEventListener("click", refresh);
    $("auto-refresh").addEventListener("change", schedule);
    $("search").addEventListener("input", refresh);
    $("status-filter").addEventListener("change", refresh);
    $("engine-filter").addEventListener("change", refresh);
    $("cancel-job").addEventListener("click", cancelSelected);
    document.querySelectorAll("#tabs .tab").forEach((tab) => {
      tab.addEventListener("click", () => {
        state.tab = tab.dataset.tab;
        renderInspector();
      });
    });
    refresh().then(schedule);
    document.addEventListener("visibilitychange", () => {
      if (!document.hidden) refresh();
    });
  });
})();
