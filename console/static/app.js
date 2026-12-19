(() => {
  "use strict";

  const TERMINAL_STATUSES = ["succeeded", "failed", "canceled", "expired", "lost"];
  const DEFAULT_EMPTY_TITLE = "Select a generation";
  const DEFAULT_EMPTY_MESSAGE = "Inspect the creative brief, compiled H3 prompt, compiler provenance, reference hashes, settings, receipt, structured logs and media. Cancellation goes through the Riverfield scheduler.";
  const MEDIA_CACHE_LIMIT = 32;
  const MEDIA_STATE_LIMIT = 128;

  const state = {
    selectedId: null,
    detail: null,
    jobs: [],
    overview: null,
    tab: "overview",
    renderedJobId: null,
    eventSource: null,
    eventGeneration: 0,
    reconnectTimer: null,
    fallbackTimer: null,
    fallbackActive: false,
    sseFailures: 0,
    polling: false,
    refreshQueued: false,
    cancelBusy: false,
    filterTimer: null,
    bootComplete: false,
  };

  const mediaCache = new Map();
  const mediaState = new Map();

  const $ = (id) => document.getElementById(id);

  function appendChildren(node, children) {
    for (const child of children) {
      if (child === null || child === undefined || child === false) continue;
      if (Array.isArray(child)) appendChildren(node, child);
      else if (child instanceof Node) node.appendChild(child);
      else node.appendChild(document.createTextNode(String(child)));
    }
  }

  function h(tag, props, ...children) {
    const node = document.createElement(tag);
    if (props) {
      for (const [key, value] of Object.entries(props)) {
        if (value === null || value === undefined || value === false) continue;
        if (key === "class") node.className = value;
        else if (key === "text") node.textContent = String(value);
        else if (key === "style" && typeof value === "object") Object.assign(node.style, value);
        else if (key === "dataset") Object.assign(node.dataset, value);
        else if (key === "value") node.value = value;
        else if (key === "checked") node.checked = !!value;
        else if (key === "disabled") node.disabled = !!value;
        else if (key.startsWith("on") && typeof value === "function") {
          node.addEventListener(key.slice(2).toLowerCase(), value);
        } else node.setAttribute(key, value === true ? "" : String(value));
      }
    }
    appendChildren(node, children);
    return node;
  }

  function setText(node, value) {
    if (!node) return;
    const next = value === null || value === undefined ? "" : String(value);
    if (node.textContent !== next) node.textContent = next;
  }

  function setAttr(node, name, value) {
    if (!node) return;
    if (value === null || value === undefined) {
      if (node.hasAttribute(name)) node.removeAttribute(name);
      return;
    }
    const next = String(value);
    if (node.getAttribute(name) !== next) node.setAttribute(name, next);
  }

  function setClass(node, value) {
    if (node && node.className !== value) node.className = value;
  }

  function setHidden(node, hidden) {
    if (!node) return;
    node.classList.toggle("hidden", !!hidden);
  }

  function ensurePlaceholder(container, className, text) {
    let placeholder = container._placeholder;
    if (!placeholder || !container.contains(placeholder)) {
      placeholder = h("div", { class: className });
      placeholder.dataset.role = "placeholder";
      container.appendChild(placeholder);
      container._placeholder = placeholder;
    }
    setText(placeholder, text);
    return placeholder;
  }

  function reconcileKeyed(container, items, keyFn, createFn, updateFn) {
    const existing = new Map();
    for (const child of Array.from(container.children)) {
      if (child.dataset && child.dataset.key) existing.set(child.dataset.key, child);
    }
    const desired = [];
    const used = new Set();
    items.forEach((item, index) => {
      const baseKey = String(keyFn(item, index));
      let key = baseKey;
      let suffix = 1;
      while (used.has(key)) key = `${baseKey}#${suffix++}`;
      used.add(key);
      let node = existing.get(key);
      if (!node) {
        node = createFn(item, key, index);
        node.dataset.key = key;
      } else {
        existing.delete(key);
      }
      updateFn(node, item, index);
      desired.push(node);
    });
    for (const node of existing.values()) node.remove();
    let cursor = container.firstChild;
    for (const node of desired) {
      while (cursor && !(cursor.dataset && cursor.dataset.key)) cursor = cursor.nextSibling;
      if (cursor === node) {
        cursor = cursor.nextSibling;
      } else {
        container.insertBefore(node, cursor || null);
      }
    }
    return desired;
  }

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
  const isActiveStatus = (status) => !TERMINAL_STATUSES.includes(status);
  const errorText = (error) => {
    if (!error) return "";
    if (typeof error === "string") return error;
    return `${error.code ? `${error.code}: ` : ""}${error.message || JSON.stringify(error)}`;
  };
  const LOG_LABEL = (stage) => ({
    encode_start: "Encoding", encode_done: "Encoded", calibrate: "Loading / calibrating",
    sample_start: "DWD sampling", block: "DWD blocks", step_x0: "DWD step",
    decode_start: "Decoding", decode_done: "Decoded", done: "Done",
  })[stage] || stage || "stage";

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

  // ---------------------------------------------------------------------------
  // Scroll and media persistence helpers
  // ---------------------------------------------------------------------------

  function captureScrollState() {
    const nodes = [];
    const seen = new Set();
    const add = (node) => {
      if (!node || seen.has(node)) return;
      seen.add(node);
      nodes.push({ node, top: node.scrollTop, left: node.scrollLeft });
    };
    add($("job-list"));
    document.querySelectorAll("#inspector .tab-panel, #inspector .log-wrap, #inspector .prompt-box").forEach(add);
    return { nodes, windowX: window.scrollX, windowY: window.scrollY };
  }

  function restoreScrollState(snapshot) {
    for (const item of snapshot.nodes) {
      if (!document.contains(item.node)) continue;
      if (item.node.scrollTop !== item.top) item.node.scrollTop = item.top;
      if (item.node.scrollLeft !== item.left) item.node.scrollLeft = item.left;
    }
    if (window.scrollX !== snapshot.windowX || window.scrollY !== snapshot.windowY) {
      window.scrollTo(snapshot.windowX, snapshot.windowY);
    }
  }

  function preserveScroll(fn) {
    const snapshot = captureScrollState();
    try { return fn(); } finally { restoreScrollState(snapshot); }
  }

  function mediaContentKey(jobId, media) {
    return `${jobId}|${media.type || "image"}|${media.url || ""}`;
  }

  function mediaCacheKey(surface, jobId, media) {
    return `${surface}|${mediaContentKey(jobId, media)}`;
  }

  function rememberMediaState(el, contentKey) {
    if (!el || !contentKey || !("currentTime" in el)) return;
    if (el._rfSuppressRemember) return;
    mediaState.set(contentKey, {
      currentTime: Number.isFinite(el.currentTime) ? el.currentTime : 0,
      paused: !!el.paused,
      volume: Number.isFinite(el.volume) ? el.volume : 1,
      muted: !!el.muted,
      playbackRate: Number.isFinite(el.playbackRate) ? el.playbackRate : 1,
    });
    if (mediaState.size > MEDIA_STATE_LIMIT) {
      const oldest = mediaState.keys().next().value;
      if (oldest && oldest !== contentKey) mediaState.delete(oldest);
    }
  }

  function isElementVisibleActive(el) {
    const panel = el.closest(".tab-panel");
    if (!panel || panel.classList.contains("hidden")) return false;
    if (el.dataset.jobId && state.selectedId && el.dataset.jobId !== state.selectedId) return false;
    return true;
  }

  function pauseMediaElement(el) {
    if (!el || typeof el.pause !== "function") return;
    el._rfSuppressRemember = true;
    if (!el.paused) el.pause();
    Promise.resolve().then(() => { el._rfSuppressRemember = false; });
  }

  function restoreMediaState(el, contentKey, allowPlay) {
    if (!el || !contentKey || !("currentTime" in el)) return;
    const saved = mediaState.get(contentKey);
    if (!saved) return;
    if (Number.isFinite(saved.volume)) el.volume = Math.max(0, Math.min(1, saved.volume));
    el.muted = !!saved.muted;
    if (Number.isFinite(saved.playbackRate) && saved.playbackRate > 0) el.playbackRate = saved.playbackRate;
    const applyPosition = () => {
      try {
        if (Number.isFinite(saved.currentTime) && saved.currentTime > 0
            && Math.abs(el.currentTime - saved.currentTime) > 0.05) {
          el.currentTime = saved.currentTime;
        }
      } catch { /* metadata may not be ready yet */ }
    };
    const applyPlayback = () => {
      if (allowPlay) {
        if (!saved.paused && el.paused) {
          const promise = el.play();
          if (promise && typeof promise.catch === "function") promise.catch(() => {});
        } else if (saved.paused && !el.paused) {
          pauseMediaElement(el);
        }
      } else if (!el.paused) {
        pauseMediaElement(el);
      }
    };
    if (el.readyState >= 1) {
      applyPosition();
      applyPlayback();
    } else {
      applyPlayback();
      el.addEventListener("loadedmetadata", () => {
        applyPosition();
        applyPlayback();
      }, { once: true });
    }
  }

  function bindMediaRemember(el, contentKey) {
    const remember = () => {
      if (isElementVisibleActive(el)) rememberMediaState(el, contentKey);
    };
    ["timeupdate", "play", "pause", "volumechange", "seeked", "ratechange"].forEach((name) => {
      el.addEventListener(name, remember);
    });
  }

  function createMediaElement(jobId, media) {
    const contentKey = mediaContentKey(jobId, media);
    let el;
    if (media.type === "video") {
      el = h("video", { controls: true, preload: "metadata" });
      el.playsInline = true;
      el.src = media.url;
    } else if (media.type === "audio") {
      el = h("audio", { controls: true, preload: "metadata" });
      el.src = media.url;
    } else {
      el = h("img", { alt: media.name || "Generated output", loading: "lazy" });
      el.src = media.url;
    }
    el.dataset.jobId = jobId;
    el.dataset.contentKey = contentKey;
    if ("currentTime" in el) bindMediaRemember(el, contentKey);
    return el;
  }

  function trimMediaCache() {
    if (mediaCache.size <= MEDIA_CACHE_LIMIT) return;
    for (const [key, el] of Array.from(mediaCache.entries())) {
      if (mediaCache.size <= MEDIA_CACHE_LIMIT) break;
      if (el.isConnected) continue;
      if ("pause" in el) pauseMediaElement(el);
      mediaCache.delete(key);
    }
  }

  function isSurfaceActive(surface) {
    return state.tab === surface && !$("inspector").classList.contains("hidden");
  }

  function mountMediaSlot(slot, jobId, media, surface) {
    const hasMedia = !!(media && media.url);
    const contentKey = hasMedia ? mediaContentKey(jobId, media) : null;
    const desiredKey = hasMedia ? mediaCacheKey(surface, jobId, media) : `empty|${surface}|${jobId}`;
    if (slot.dataset.mediaKey === desiredKey && (!hasMedia || slot._mediaEl)) return;
    const previous = slot._mediaEl || null;
    if (previous) {
      if (previous.dataset && previous.dataset.contentKey && isElementVisibleActive(previous)) {
        rememberMediaState(previous, previous.dataset.contentKey);
      }
      if ("pause" in previous) pauseMediaElement(previous);
      if (previous.parentNode === slot) slot.removeChild(previous);
    }
    slot._mediaEl = null;
    slot.dataset.mediaKey = desiredKey;
    if (!hasMedia) {
      let placeholder = slot._placeholder;
      if (!placeholder) {
        placeholder = h("div", { class: "empty-mini" });
        slot._placeholder = placeholder;
      }
      placeholder.textContent = surface === "overview" ? "No media output recorded." : "No output media recorded.";
      if (placeholder.parentNode !== slot) slot.appendChild(placeholder);
      return;
    }
    if (slot._placeholder && slot._placeholder.parentNode === slot) slot.removeChild(slot._placeholder);
    let el = mediaCache.get(desiredKey);
    if (!el) {
      el = createMediaElement(jobId, media);
      mediaCache.set(desiredKey, el);
      trimMediaCache();
    }
    slot._mediaEl = el;
    slot.appendChild(el);
    const allowPlay = isSurfaceActive(surface) && state.selectedId === jobId;
    restoreMediaState(el, contentKey, allowPlay);
  }

  function captureActiveMedia() {
    const panel = $(`tab-${state.tab}`);
    if (!panel || panel.classList.contains("hidden")) return;
    panel.querySelectorAll("[data-media-slot]").forEach((slot) => {
      const el = slot._mediaEl;
      if (el && el.dataset && el.dataset.contentKey) rememberMediaState(el, el.dataset.contentKey);
    });
  }

  function pauseAllMountedMedia() {
    document.querySelectorAll("#inspector [data-media-slot]").forEach((slot) => {
      const el = slot._mediaEl;
      if (!el || !("pause" in el)) return;
      if (el.dataset && el.dataset.contentKey && isElementVisibleActive(el)) {
        rememberMediaState(el, el.dataset.contentKey);
      }
      pauseMediaElement(el);
    });
  }

  function ensureInactiveMediaPaused() {
    document.querySelectorAll("#inspector .tab-panel.hidden [data-media-slot]").forEach((slot) => {
      const el = slot._mediaEl;
      if (el && "pause" in el && !el.paused) pauseMediaElement(el);
    });
  }

  function syncActiveMedia() {
    if (!state.detail) return;
    const activePanel = $(`tab-${state.tab}`);
    document.querySelectorAll("#inspector .tab-panel").forEach((panel) => {
      const active = panel === activePanel && !panel.classList.contains("hidden");
      panel.querySelectorAll("[data-media-slot]").forEach((slot) => {
        const el = slot._mediaEl;
        if (!el || !el.dataset || !el.dataset.contentKey) return;
        if (active && el.dataset.jobId === state.selectedId) {
          restoreMediaState(el, el.dataset.contentKey, true);
        } else if ("pause" in el) {
          pauseMediaElement(el);
        }
      });
    });
  }

  // ---------------------------------------------------------------------------
  // Connection pill and hardware metrics (keyed by metric key)
  // ---------------------------------------------------------------------------

  function setConnectionPill(text, kind = "ok") {
    const pill = $("connection-pill");
    setText(pill, text);
    setClass(pill, `pill pill-${kind}`);
  }

  const HARDWARE_DEFS = [
    { key: "worker", label: "Worker" },
    { key: "pressure", label: "Memory pressure" },
    { key: "ram", label: "System RAM available" },
    { key: "gtt", label: "GTT used" },
    { key: "cpu", label: "CPU load" },
    { key: "host_memory", label: "Host memory" },
    { key: "gpu_utilization", label: "GPU utilization" },
    { key: "temperature", label: "Temperature" },
    { key: "disk", label: "Disk / filesystem" },
  ];
  const hardwareRefs = new Map();

  function ensureHardwareSkeleton() {
    const grid = $("hardware-grid");
    if (hardwareRefs.size) return;
    for (const def of HARDWARE_DEFS) {
      const value = h("div", { class: "metric-value", text: "…" });
      const sub = h("div", { class: "metric-sub" });
      const fill = h("i");
      const bar = h("div", { class: "bar" }, fill);
      const card = h("div", { class: "metric", dataset: { metricKey: def.key } },
        h("div", { class: "metric-label", text: def.label }), value, sub, bar);
      card._refs = { value, sub, bar, fill };
      hardwareRefs.set(def.key, card);
      grid.appendChild(card);
    }
  }

  function renderHardware(overview) {
    ensureHardwareSkeleton();
    if (!overview) {
      setConnectionPill("Waiting for overview…", "muted");
      return;
    }
    setConnectionPill(overview.connected ? "Connected to Riverfield" : "Riverfield unavailable",
      overview.connected ? "ok" : "danger");
    const m = overview.metrics || {};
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
    const cards = {
      worker: {
        value: river.available ? (river.worker_health || "unknown") : "Unavailable",
        sub: river.available ? `Scheduler ${river.scheduler_busy ? "busy" : "idle"} · ${river.running ?? 0} running` : river.reason,
        available: river.available,
      },
      pressure: {
        value: pressure.available ? String(pressureLevel).toUpperCase() : "Unavailable",
        sub: pressure.available ? `${(pressure.reasons || []).join(", ") || "No pressure reasons"} · ${pressure.samples ?? 0} samples` : pressure.reason,
        available: pressure.available,
        percent: pressure.available ? (pressureLevel === "ok" ? 8 : pressureLevel === "warning" ? 55 : 95) : undefined,
      },
      ram: {
        value: ram.available ? `${Number(ram.available_mb).toFixed(0)} MiB` : "Unavailable",
        sub: ram.available ? ram.source : ram.reason,
        available: ram.available,
        percent: ram.available ? Math.min(100, Math.max(0, Number(ram.available_mb) / 131072 * 100)) : undefined,
      },
      gtt: {
        value: gtt.available ? `${Number(gtt.used_mb).toFixed(0)} / ${Number(gtt.total_mb).toFixed(0)} MiB` : "Unavailable",
        sub: gtt.available ? `${gtt.percent}% of iGPU GTT · ${gtt.source}` : gtt.reason,
        available: gtt.available,
        percent: gtt.available ? gtt.percent : undefined,
      },
      cpu: {
        value: cpu.available ? `${cpu.load_1m.toFixed(2)} / ${cpu.load_5m.toFixed(2)}` : "Unavailable",
        sub: cpu.available ? "1m / 5m average · local host" : cpu.reason,
        available: cpu.available,
      },
      host_memory: {
        value: hostMem.available ? `${hostMem.available_mb.toFixed(0)} MiB free` : "Unavailable",
        sub: hostMem.available ? `${hostMem.total_mb.toFixed(0)} MiB total · local /proc` : hostMem.reason,
        available: hostMem.available,
      },
      gpu_utilization: { value: "Unavailable", sub: gpuUtil.reason, available: false },
      temperature: { value: "Unavailable", sub: temp.reason, available: false },
      disk: { value: "Unavailable", sub: disk.reason, available: false },
    };
    for (const def of HARDWARE_DEFS) {
      const card = hardwareRefs.get(def.key);
      const refs = card._refs;
      const data = cards[def.key];
      setText(refs.value, data.value);
      setText(refs.sub, data.sub || "");
      card.classList.toggle("unavailable", data.available === false);
      const hasBar = typeof data.percent === "number" && Number.isFinite(data.percent);
      refs.bar.classList.toggle("hidden", !hasBar);
      if (hasBar) {
        const width = `${Math.max(0, Math.min(100, data.percent))}%`;
        if (refs.fill.style.width !== width) refs.fill.style.width = width;
      }
    }
  }

  // ---------------------------------------------------------------------------
  // Job list (keyed by job id)
  // ---------------------------------------------------------------------------

  function createJobCard(job) {
    const app = h("span", { class: "job-app" });
    const status = h("span", { class: "pill" });
    const idSpan = h("span", { class: "job-id" });
    const engine = h("span");
    const stage = h("span");
    const eta = h("span");
    const fill = h("i");
    const progress = h("div", { class: "job-progress" }, fill);
    const card = h("button", { class: "job-card", type: "button", role: "listitem", dataset: { jobId: job.id } },
      h("div", { class: "job-card-top" }, app, status),
      h("div", { class: "job-meta" }, idSpan, engine),
      h("div", { class: "job-meta" }, stage, eta),
      progress);
    card._refs = { app, status, idSpan, engine, stage, eta, fill, progress };
    return card;
  }

  function updateJobCard(card, job) {
    const refs = card._refs;
    const selected = job.id === state.selectedId;
    setClass(card, `job-card${selected ? " selected" : ""}`);
    setAttr(card, "aria-selected", selected ? "true" : "false");
    setText(refs.app, job.workflow_label || job.app);
    setText(refs.status, job.status);
    setClass(refs.status, `pill ${statusClass(job.status)}`);
    setText(refs.idSpan, job.id);
    setText(refs.engine, engineLabel(job));
    setText(refs.stage, job.stage);
    const percent = job.progress?.percent;
    const indeterminate = job.status === "running" && (percent === null || percent === undefined);
    const eta = job.eta?.available ? `ETA ${fmtSeconds(job.eta.seconds)}`
      : (job.status === "queued" ? (job.queue_position !== null ? `queue #${job.queue_position}` : "queued") : "");
    setText(refs.eta, eta || (job.elapsed_seconds !== null && job.elapsed_seconds !== undefined ? fmtSeconds(job.elapsed_seconds) : ""));
    setClass(refs.progress, `job-progress${indeterminate ? " indeterminate" : ""}`);
    const width = percent !== null && percent !== undefined
      ? `${Math.max(0, Math.min(100, percent))}%` : "";
    if (refs.fill.style.width !== width) refs.fill.style.width = width;
  }

  function renderJobs() {
    const list = $("job-list");
    const jobs = state.jobs || [];
    setText($("jobs-count"), `${jobs.length} shown`);
    const placeholder = ensurePlaceholder(list, "empty-mini", "No generations match the current filters.");
    placeholder.style.padding = "14px";
    const savedTop = list.scrollTop;
    const pageX = window.scrollX;
    const pageY = window.scrollY;
    reconcileKeyed(list, jobs, (job) => job.id, createJobCard, updateJobCard);
    setHidden(placeholder, jobs.length > 0);
    if (list.scrollTop !== savedTop) list.scrollTop = savedTop;
    if (window.scrollX !== pageX || window.scrollY !== pageY) window.scrollTo(pageX, pageY);
  }

  // ---------------------------------------------------------------------------
  // Live progress card (stable skeleton updated in place)
  // ---------------------------------------------------------------------------

  let liveRefs = null;

  function ensureLiveSkeleton() {
    if (liveRefs) return liveRefs;
    const container = $("live-card");
    const stage = h("span", { class: "live-stage" });
    const logInfo = h("span", { class: "muted" });
    const percent = h("div", { class: "muted" });
    const fill = h("i");
    const bar = h("div", { class: "bar live-progress" }, fill);
    const stageStat = h("b");
    const engineStat = h("b");
    const elapsedStat = h("b");
    const etaStat = h("b");
    const queueWrap = h("span", {}, "Queue: ", h("b"));
    const queueStat = queueWrap.lastChild;
    const errorWrap = h("span", { style: { color: "var(--danger)" } }, "Error: ", h("b"));
    const errorStat = errorWrap.lastChild;
    const stats = h("div", { class: "live-stats" },
      h("span", {}, "Stage: ", stageStat),
      h("span", {}, "Engine: ", engineStat),
      h("span", {}, "Elapsed: ", elapsedStat),
      h("span", {}, "ETA: ", etaStat),
      queueWrap, errorWrap);
    const cancelError = h("div", { class: "error-box hidden" });
    container.append(
      h("div", { class: "live-row" }, h("div", {}, stage, " ", logInfo), percent),
      bar, stats, cancelError
    );
    liveRefs = {
      stage, logInfo, percent, fill, bar, stageStat, engineStat, elapsedStat, etaStat,
      queueWrap, queueStat, errorWrap, errorStat, cancelError, cancelErrorTimer: null,
    };
    return liveRefs;
  }

  function showLiveError(message) {
    const refs = ensureLiveSkeleton();
    setText(refs.cancelError, message);
    refs.cancelError.classList.remove("hidden");
    if (refs.cancelErrorTimer) clearTimeout(refs.cancelErrorTimer);
    refs.cancelErrorTimer = setTimeout(() => {
      if (refs.cancelError.textContent === String(message ?? "")) refs.cancelError.classList.add("hidden");
    }, 2600);
  }

  function renderLive(detail) {
    const job = detail.job;
    const refs = ensureLiveSkeleton();
    const active = isActiveStatus(job.status);
    const eta = job.eta;
    const etaText = eta?.available ? fmtSeconds(eta.seconds) : (eta?.reason || "—");
    const percent = job.progress?.percent;
    const logStage = detail.logs?.available ? detail.logs.latest_progress : null;
    const logInfo = logStage
      ? `${logStage.stage}${logStage.block !== null && logStage.block !== undefined ? ` · block ${logStage.block}/${logStage.blocks}` : ""}${logStage.step !== null && logStage.step !== undefined ? ` · step ${logStage.step}/${logStage.steps}` : ""}`
      : "";
    setText(refs.stage, job.stage);
    setText(refs.logInfo, logInfo ? `· ${logInfo}` : "");
    setHidden(refs.logInfo, !logInfo);
    setText(refs.percent, percent !== null && percent !== undefined
      ? `${Number(percent).toFixed(1)}%` : (active ? "progress not yet reported" : ""));
    const width = percent !== null && percent !== undefined
      ? `${Math.max(0, Math.min(100, Number(percent)))}%` : "0%";
    if (refs.fill.style.width !== width) refs.fill.style.width = width;
    setText(refs.stageStat, job.stage);
    setText(refs.engineStat, engineLabel(job));
    setText(refs.elapsedStat, fmtSeconds(job.elapsed_seconds));
    setText(refs.etaStat, etaText);
    setHidden(refs.queueWrap, job.queue_position === null || job.queue_position === undefined);
    if (job.queue_position !== null && job.queue_position !== undefined) {
      setText(refs.queueStat, `#${job.queue_position}`);
    }
    const hasError = !!job.error;
    setHidden(refs.errorWrap, !hasError);
    if (hasError) setText(refs.errorStat, errorText(job.error));
  }

  // ---------------------------------------------------------------------------
  // Overview tab (keyed cards, persistent preview media slot)
  // ---------------------------------------------------------------------------

  function createKvTable(rows) {
    const dl = h("dl", { class: "kv" });
    const refs = {};
    for (const row of rows) {
      const dd = h("dd");
      dl.appendChild(h("dt", { text: row.label }));
      dl.appendChild(dd);
      refs[row.key] = dd;
    }
    return { el: dl, refs };
  }

  function createRefCard() {
    const img = h("img", { alt: "", loading: "lazy" });
    const fallback = h("div", { class: "empty-mini", style: { padding: "10px" } });
    const heading = h("b");
    const label = h("span");
    const hash = h("span", { class: "mono muted" });
    const bytes = h("span", { class: "muted" });
    const card = h("div", { class: "ref-card" },
      img, fallback,
      h("div", { class: "ref-body" }, heading, label, hash, bytes));
    card._refs = { img, fallback, heading, label, hash, bytes };
    return card;
  }

  function updateRefCard(card, ref) {
    const refs = card._refs;
    const url = ref.url;
    const hasThumb = !!(url && (ref.kind === "image" || !ref.kind));
    setHidden(refs.img, !hasThumb);
    setHidden(refs.fallback, hasThumb);
    if (hasThumb) {
      setAttr(refs.img, "src", url);
      setAttr(refs.img, "alt", ref.label || ref.slot || "reference");
    } else {
      setText(refs.fallback, `${ref.kind || "reference"} reference`);
    }
    setText(refs.heading, `${ref.order ? `#${ref.order} · ` : ""}${ref.slot || "reference"}`);
    setText(refs.label, ref.label || ref.name || "—");
    const digest = ref.sha256 || "";
    setText(refs.hash, `${digest.slice(0, 16) || "no hash"}${digest ? "…" : ""}`);
    setAttr(refs.hash, "title", digest);
    setText(refs.bytes, ref.bytes ? fmtBytes(ref.bytes) : "");
  }

  let overviewRefs = null;

  function ensureOverviewSkeleton() {
    if (overviewRefs) return overviewRefs;
    const panel = $("tab-overview");
    const warningContract = h("div", { class: "warning-box hidden" });
    const warningError = h("div", { class: "error-box hidden" });
    const warnings = h("div", {}, warningContract, warningError);

    const jobKv = createKvTable([
      { key: "id", label: "Job ID" },
      { key: "workflow", label: "Workflow" },
      { key: "status", label: "Status" },
      { key: "backend", label: "Backend" },
      { key: "profile", label: "Profile" },
      { key: "created", label: "Created" },
      { key: "started", label: "Started" },
      { key: "finished", label: "Finished" },
      { key: "elapsed", label: "Elapsed" },
      { key: "engine_revision", label: "Engine revision" },
      { key: "prompt_sha", label: "Prompt SHA-256" },
    ]);
    const jobIdSpan = h("span", { class: "mono" });
    const workflowSpan = h("span");
    const appSpan = h("span", { class: "muted" });
    const statusPill = h("span", { class: "pill" });
    const backendSpan = h("span", { class: "mono" });
    const profileSpan = h("span", { class: "mono" });
    const engineRevSpan = h("span", { class: "mono" });
    const promptShaSpan = h("span", { class: "mono" });
    jobKv.refs.id.appendChild(jobIdSpan);
    jobKv.refs.workflow.append(workflowSpan, " ", appSpan);
    jobKv.refs.status.appendChild(statusPill);
    jobKv.refs.backend.appendChild(backendSpan);
    jobKv.refs.profile.appendChild(profileSpan);
    jobKv.refs.engine_revision.appendChild(engineRevSpan);
    jobKv.refs.prompt_sha.appendChild(promptShaSpan);

    const previewSlot = h("div", { dataset: { mediaSlot: "overview" } });
    const contractLine = h("div", { class: "muted" });
    const previewStage = h("div", { class: "media-stage" }, previewSlot, contractLine);

    const refsBody = h("div");
    const refsPlaceholder = h("div", { class: "empty-mini", text: "No reference assets recorded." });
    refsBody._placeholder = refsPlaceholder;
    refsBody.appendChild(refsPlaceholder);

    const settingsBody = h("div");
    const settingsPlaceholder = h("div", { class: "empty-mini", text: "No non-file settings recorded." });
    settingsBody._placeholder = settingsPlaceholder;
    settingsBody.appendChild(settingsPlaceholder);

    panel.append(
      warnings,
      h("div", { class: "grid-2" },
        h("div", { class: "card", dataset: { panelKey: "overview-job" } }, h("h3", { text: "Job" }), jobKv.el),
        h("div", { class: "card", dataset: { panelKey: "overview-preview" } }, h("h3", { text: "Preview" }), previewStage)),
      h("div", { class: "card", dataset: { panelKey: "overview-references" } }, h("h3", { text: "Ordered references" }), refsBody),
      h("div", { class: "card", dataset: { panelKey: "overview-settings" } }, h("h3", { text: "Settings" }), settingsBody));

    overviewRefs = {
      warningContract, warningError,
      job: {
        id: jobIdSpan, workflow: workflowSpan, app: appSpan, status: statusPill,
        backend: backendSpan, profile: profileSpan,
        created: jobKv.refs.created, started: jobKv.refs.started, finished: jobKv.refs.finished,
        elapsed: jobKv.refs.elapsed, engine_revision: engineRevSpan, prompt_sha: promptShaSpan,
      },
      previewSlot, contractLine, refsBody, settingsBody,
    };
    return overviewRefs;
  }

  function updateOverview(refs, detail) {
    const job = detail.job;
    const receipt = detail.receipt || {};
    const contract = detail.duration_contract;
    const jobError = job.status === "failed" && job.error;
    setHidden(refs.warningContract, !contract?.warning);
    if (contract?.warning) setText(refs.warningContract, contract.warning);
    setHidden(refs.warningError, !jobError);
    if (jobError) setText(refs.warningError, errorText(job.error));

    setText(refs.job.id, job.id);
    setText(refs.job.workflow, detail.classification?.workflow_label || job.app);
    setText(refs.job.app, `(${job.app})`);
    setText(refs.job.status, job.status);
    setClass(refs.job.status, `pill ${statusClass(job.status)}`);
    setText(refs.job.backend, job.backend);
    setText(refs.job.profile, job.profile || "—");
    setText(refs.job.created, fmtTime(job.created));
    setText(refs.job.started, fmtTime(job.started));
    setText(refs.job.finished, fmtTime(job.finished));
    setText(refs.job.elapsed, fmtSeconds(job.elapsed_seconds));
    setText(refs.job.engine_revision, receipt.engine_revision || "—");
    const promptHash = detail.compilation?.compiled_prompt_sha256 || job.prompt_sha256 || "";
    setAttr(refs.job.prompt_sha, "title", promptHash);
    setText(refs.job.prompt_sha, promptHash
      ? `${promptHash.slice(0, 20)}${detail.compilation || job.prompt_sha256 ? "…" : ""}` : "—");

    const media = (detail.media || [])[0] || null;
    mountMediaSlot(refs.previewSlot, job.id, media, "overview");
    setHidden(refs.contractLine, !contract);
    if (contract) {
      setText(refs.contractLine,
        `Duration contract: ${contract.status || "—"} · requested ${contract.requested_seconds ?? "—"} s · actual ${contract.actual_seconds ?? "—"} s · policy ${contract.policy || "—"}`);
    }

    const refsList = detail.references || [];
    reconcileKeyed(refs.refsBody, refsList,
      (ref, index) => `${ref.slot || "ref"}|${ref.order || ""}|${ref.sha256 || ref.file || ref.url || index}|${ref.kind || ""}`,
      createRefCard, updateRefCard);
    setHidden(refs.refsBody._placeholder, refsList.length > 0);

    const settings = Object.entries(detail.settings || {});
    reconcileKeyed(refs.settingsBody, settings,
      ([key]) => key,
      () => {
        const label = h("b");
        const value = h("span");
        const chip = h("span", { class: "chip" }, label, " ", value);
        chip._refs = { label, value };
        return chip;
      },
      (chip, [key, value]) => {
        setText(chip._refs.label, key);
        setText(chip._refs.value, typeof value === "object" ? JSON.stringify(value) : value);
      });
    setHidden(refs.settingsBody._placeholder, settings.length > 0);
  }

  // ---------------------------------------------------------------------------
  // Prompt & compiler tab
  // ---------------------------------------------------------------------------

  let promptRefs = null;

  function copyButtonHandler(button, getText) {
    button.addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(getText() || "");
        setText(button, "Copied");
        setTimeout(() => setText(button, "Copy"), 1400);
      } catch { /* clipboard may be unavailable on plain HTTP; select text instead */ }
    });
  }

  function ensurePromptSkeleton() {
    if (promptRefs) return promptRefs;
    const panel = $("tab-prompt");

    const briefHash = h("span", { class: "muted" });
    const briefCopy = h("button", { class: "btn", type: "button", dataset: { copy: "brief" }, text: "Copy" });
    const briefBox = h("div", { class: "prompt-box", id: "brief-box" });
    const briefCard = h("div", { class: "card", dataset: { panelKey: "prompt-brief" } },
      h("h3", { text: "Original creative brief" }),
      h("div", { class: "copy-row" }, briefHash, briefCopy),
      briefBox);

    const compiledTitle = h("h3", { text: "Compiled H3 conditioning prompt" });
    const compiledHint = h("span", { class: "muted" });
    const compiledCopy = h("button", { class: "btn", type: "button", id: "copy-prompt", text: "Copy" });
    const compiledBox = h("div", { class: "prompt-box", id: "compiled-box" });
    const compiledCard = h("div", { class: "card", dataset: { panelKey: "prompt-compiled" } },
      compiledTitle,
      h("div", { class: "copy-row" }, compiledHint, compiledCopy),
      compiledBox);

    const compilerRows = createKvTable([
      { key: "compiler", label: "Compiler" },
      { key: "guide_version", label: "Guide version" },
      { key: "guide_source", label: "Guide source" },
      { key: "source_commit", label: "Source commit" },
      { key: "mode", label: "Mode" },
      { key: "compiler_model", label: "Compiler model" },
      { key: "backend", label: "Backend" },
      { key: "sampling", label: "Sampling" },
      { key: "native_guide_sha256", label: "Native guide SHA-256" },
      { key: "system_prompt_sha256", label: "System prompt SHA-256" },
      { key: "brief_sha256", label: "Brief SHA-256" },
      { key: "brief_augmented_sha256", label: "Augmented brief SHA-256" },
      { key: "compiled_prompt_sha256", label: "Compiled prompt SHA-256" },
      { key: "raw_output_sha256", label: "Raw output SHA-256" },
      { key: "compile_timing", label: "Compile timing" },
      { key: "validation", label: "Validation" },
      { key: "normalization", label: "Normalization" },
    ]);
    const compilerEmpty = h("div", { class: "empty-mini",
      text: "No mandatory SuperPrompt compilation record was attached to this run. Non-H3 workflows pass their declared prompt directly; H3 workflows executed through MCP always record one." });
    const compilerCard = h("div", { class: "card", dataset: { panelKey: "prompt-compiler" } },
      h("h3", { text: "Compiler provenance" }), compilerRows.el, compilerEmpty);

    const refsList = h("div", { class: "timings-list" });
    const refsEmpty = h("div", { class: "empty-mini", text: "No references recorded." });
    const refsCard = h("div", { class: "card", dataset: { panelKey: "prompt-references" } },
      h("h3", { text: "References in conditioning order" }), refsList, refsEmpty);

    const productionRows = createKvTable([
      { key: "mode", label: "Production mode" },
      { key: "total", label: "Total duration (s)" },
      { key: "segment", label: "Segment duration (s)" },
      { key: "count", label: "Segments" },
      { key: "compile", label: "SuperPrompt compilation" },
      { key: "assembled", label: "Assembled film" },
    ]);
    const productionProgress = h("div", { class: "muted" });
    const productionList = h("div", { class: "timings-list" });
    const productionEmpty = h("div", { class: "empty-mini",
      text: "This run is not a SuperPrompt production. One creative brief compiled into ordered native segments appears here." });
    const productionCard = h("div", { class: "card", dataset: { panelKey: "prompt-production" } },
      h("h3", { text: "SuperPrompt multi-segment production" }), productionRows.el,
      productionProgress, productionList, productionEmpty);

    panel.append(productionCard, briefCard, compiledCard, compilerCard, refsCard);

    copyButtonHandler(briefCopy, () => state.detail?.compilation?.brief || "");
    copyButtonHandler(compiledCopy, () => {
      const detail = state.detail;
      return detail?.compiled_prompt || detail?.brief || "";
    });

    promptRefs = {
      productionCard, productionRows: productionRows.refs, productionProgress, productionList, productionEmpty,
      briefCard, briefHash, briefBox,
      compiledCard, compiledTitle, compiledHint, compiledBox,
      compilerRows: compilerRows.refs, compilerCard, compilerEmpty,
      refsList, refsEmpty,
    };
    return promptRefs;
  }

  function updatePrompt(refs, detail) {
    const comp = detail.compilation;
    const prompt = detail.compiled_prompt || detail.brief || "";
    const compiler = comp?.compiler;
    const model = comp?.model;
    // SuperPrompt multi-segment production: plan, one-time compilation, segment progress,
    // individual segment outputs and the final assembled film.
    const production = detail.superprompt_production;
    setHidden(refs.productionCard, !production);
    if (production) {
      setText(refs.productionRows.mode, production.mode === "superprompt-multi-segment"
        ? "SuperPrompt multi-segment (native RiverFlash)" : production.mode || "—");
      setText(refs.productionRows.total, production.requested_total_seconds ?? "—");
      setText(refs.productionRows.segment, production.segment_requested_seconds ?? "—");
      setText(refs.productionRows.count, production.segment_count ?? "—");
      const compileMs = detail.job?.superprompt_compile_ms;
      setText(refs.productionRows.compile, compileMs !== null && compileMs !== undefined
        ? `${compileMs} ms — one compilation for the whole production` : "—");
      const assembly = production.assembly;
      setText(refs.productionRows.assembled, assembly && assembly.seconds !== null && assembly.seconds !== undefined
        ? `${Number(assembly.seconds).toFixed(3)} s · ${assembly.frames ?? "?"} frames · ${assembly.audio ? "native audio preserved" : "no audio"}`
        : "—");
      setText(refs.productionProgress, production.segment_progress
        ? `${production.segment_progress} rendered · ordered lossless assembly` : "");
      setHidden(refs.productionProgress, !production.segment_progress);
      const segments = Array.isArray(production.segments) ? production.segments : [];
      const segmentPrompts = Array.isArray(comp?.compiled_prompts) ? comp.compiled_prompts : [];
      reconcileKeyed(refs.productionList, segments,
        (segment, index) => `segment|${segment.index ?? index}|${segment.history_id ?? ""}`,
        () => {
          const heading = h("b");
          const stats = h("div", { class: "muted" });
          const view = h("button", { class: "mini", type: "button", text: "View segment run" });
          const details = h("details");
          const summary = h("summary", { text: "Native segment prompt" });
          const promptBox = h("div", { class: "prompt-box" });
          details.append(summary, promptBox);
          const row = h("div", { class: "timing-row" }, h("div", {}, heading, stats), view, details);
          row._refs = { heading, stats, view, promptBox };
          return row;
        },
        (row, segment, index) => {
          setText(row._refs.heading, `Segment ${segment.index ?? index + 1}`);
          const actual = segment.actual_seconds !== null && segment.actual_seconds !== undefined
            ? `${Number(segment.actual_seconds).toFixed(3)} s actual` : "pending";
          setText(row._refs.stats, `requested ${segment.requested_segment_seconds ?? "?"} s · ${actual} · ${segment.planned_frames ?? "?"} planned frames`
            + (segment.engine_revision ? ` · engine ${String(segment.engine_revision).slice(0, 8)}` : ""));
          const historyId = segment.history_id;
          row._refs.view.disabled = !historyId;
          row._refs.view.onclick = historyId ? () => { void selectJob(historyId); } : null;
          setText(row._refs.promptBox, segmentPrompts[index] || "(segment prompt not recorded)");
        });
      setHidden(refs.productionList, segments.length === 0);
      setHidden(refs.productionEmpty, segments.length > 0);
    }
    setHidden(refs.briefCard, !comp);
    if (comp) {
      setText(refs.briefHash, `Submitted brief · SHA-256 ${comp.brief_sha256 || ""}`);
      setText(refs.briefBox, comp.brief || "");
    }
    if (comp) {
      setText(refs.compiledTitle, "Compiled H3 conditioning prompt");
      setText(refs.compiledHint, `Mandatory SuperPrompt compiler output · SHA-256 ${comp.compiled_prompt_sha256 || ""}`);
      setText(refs.compiledBox, comp.compiled_prompt || "");
    } else {
      setText(refs.compiledTitle, "Workflow prompt");
      setText(refs.compiledHint, `${detail.prompt_source || "direct input"} · this workflow is not H3 SuperPrompt compiled`);
      setText(refs.compiledBox, prompt || "(no prompt recorded)");
    }
    const kvTable = refs.compilerRows.compiler.closest("dl");
    setHidden(kvTable, !comp);
    setHidden(refs.compilerEmpty, !!comp);
    if (comp) {
      const c = compiler || {};
      const src = c.source || {};
      setText(refs.compilerRows.compiler, `${c.id || "—"} · ${c.implementation || "—"} ${c.version || ""}`);
      setText(refs.compilerRows.guide_version, c.guide_version || "—");
      setText(refs.compilerRows.guide_source, `${src.name || "—"} v${src.version || "—"} · ${src.workflow || "—"}`);
      setText(refs.compilerRows.source_commit, src.commit || "—");
      setText(refs.compilerRows.mode, c.mode || "—");
      setText(refs.compilerRows.compiler_model, model?.id || comp.compiler_model || "—");
      setText(refs.compilerRows.backend, model?.backend || "—");
      setText(refs.compilerRows.sampling, JSON.stringify(model?.request_parameters || comp.compiler_config || {}));
      setText(refs.compilerRows.native_guide_sha256, c.native_guide_sha256 || "—");
      setText(refs.compilerRows.system_prompt_sha256, c.system_prompt_sha256 || "—");
      setText(refs.compilerRows.brief_sha256, comp.brief_sha256 || "—");
      setText(refs.compilerRows.brief_augmented_sha256, comp.brief_augmented_sha256 || "—");
      setText(refs.compilerRows.compiled_prompt_sha256, comp.compiled_prompt_sha256 || "—");
      setText(refs.compilerRows.raw_output_sha256, comp.raw_output_sha256 || "—");
      setText(refs.compilerRows.compile_timing, `${comp.timing?.compile_ms ?? comp.compile_ms ?? "—"} ms total · ${comp.timing?.model_call_ms ?? "—"} ms model call`);
      setText(refs.compilerRows.validation, JSON.stringify(comp.validation || {}));
      setText(refs.compilerRows.normalization, JSON.stringify(comp.normalization || {}));
    }

    const refsList = detail.references || [];
    reconcileKeyed(refs.refsList, refsList,
      (ref, index) => `${ref.order || ""}|${ref.slot || "ref"}|${ref.sha256 || ref.file || index}|${ref.source || ""}`,
      () => {
        const heading = h("b");
        const labelText = h("span");
        const hash = h("div", { class: "mono muted" });
        const meta = h("div", { class: "muted" });
        const pill = h("span", { class: "pill pill-muted" });
        const row = h("div", { class: "timing-row" },
          h("div", {}, h("div", {}, heading, " ", labelText), hash, meta), pill);
        row._refs = { heading, labelText, hash, meta, pill };
        return row;
      },
      (row, ref) => {
        setText(row._refs.heading, `${ref.order ? `#${ref.order} · ` : ""}${ref.slot || "reference"}`);
        setText(row._refs.labelText, ref.label || ref.name || "");
        setText(row._refs.hash, ref.sha256 || "no hash");
        setText(row._refs.meta, `${ref.kind || ""}${ref.bytes ? ` · ${fmtBytes(ref.bytes)}` : ""}${ref.asset_id ? ` · asset ${ref.asset_id}` : ""}`);
        setText(row._refs.pill, ref.source || "input");
      });
    setHidden(refs.refsList, refsList.length === 0);
    setHidden(refs.refsEmpty, refsList.length > 0);
  }

  // ---------------------------------------------------------------------------
  // Receipt & duration tab
  // ---------------------------------------------------------------------------

  let receiptRefs = null;

  function ensureReceiptSkeleton() {
    if (receiptRefs) return receiptRefs;
    const panel = $("tab-receipt");
    const contractKv = createKvTable([
      { key: "status", label: "Status" },
      { key: "semantics", label: "Semantics" },
      { key: "policy", label: "Policy" },
      { key: "requested", label: "Requested" },
      { key: "actual", label: "Actual" },
      { key: "tolerance", label: "Tolerance" },
      { key: "coverage", label: "Coverage" },
      { key: "message", label: "Message" },
      { key: "recommended", label: "Recommended action" },
    ]);
    const contractStatusPill = h("span", { class: "pill" });
    contractKv.refs.status.appendChild(contractStatusPill);
    const contractWarning = h("div", { class: "warning-box", style: { marginTop: "8px" } });
    const contractEmpty = h("div", { class: "empty-mini", text: "No duration contract was recorded for this job." });
    const contractCard = h("div", { class: "card", dataset: { panelKey: "receipt-contract" } },
      h("h3", { text: "Duration contract" }), contractKv.el, contractWarning, contractEmpty);

    const receiptLabel = h("span", { class: "muted", text: "Immutable backend record" });
    const copyReceipt = h("button", { class: "btn", type: "button", id: "copy-receipt", text: "Copy JSON" });
    const receiptJson = h("pre", { class: "prompt-box", id: "receipt-json" });
    const receiptEmpty = h("div", { class: "empty-mini", text: "No receipt recorded." });
    const receiptCard = h("div", { class: "card", dataset: { panelKey: "receipt-record" } },
      h("h3", { text: "Generation receipt" }),
      h("div", { class: "copy-row" }, receiptLabel, copyReceipt),
      receiptJson, receiptEmpty);

    panel.append(contractCard, receiptCard);
    copyReceipt.addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(JSON.stringify(state.detail?.receipt || {}, null, 2));
        setText(copyReceipt, "Copied");
        setTimeout(() => setText(copyReceipt, "Copy JSON"), 1400);
      } catch { /* noop */ }
    });
    receiptRefs = {
      contractKv: contractKv.refs, contractStatusPill, contractWarning, contractEmpty, contractCard,
      receiptJson, receiptEmpty, receiptCard, copyReceipt, receiptLabel,
    };
    return receiptRefs;
  }

  function updateReceipt(refs, detail) {
    const receipt = detail.receipt || {};
    const contract = detail.duration_contract;
    setHidden(refs.contractKv.status.closest("dl"), !contract);
    setHidden(refs.contractEmpty, !!contract);
    if (contract) {
      setText(refs.contractStatusPill, contract.status || "—");
      setClass(refs.contractStatusPill, `pill ${contract.status === "ok" ? "pill-ok" : "pill-warn"}`);
      setText(refs.contractKv.semantics, contract.semantics || "—");
      setText(refs.contractKv.policy, contract.policy || "—");
      setText(refs.contractKv.requested, contract.requested_seconds !== null && contract.requested_seconds !== undefined ? `${contract.requested_seconds} s` : "—");
      setText(refs.contractKv.actual, contract.actual_seconds !== null && contract.actual_seconds !== undefined ? `${contract.actual_seconds} s` : "—");
      setText(refs.contractKv.tolerance, contract.tolerance_seconds !== null && contract.tolerance_seconds !== undefined ? `${contract.tolerance_seconds} s` : "—");
      setText(refs.contractKv.coverage, contract.coverage_ratio !== null && contract.coverage_ratio !== undefined ? `${Math.round(contract.coverage_ratio * 100)}%` : "—");
      setText(refs.contractKv.message, contract.message || "—");
      setText(refs.contractKv.recommended, contract.recommended_action || "—");
    }
    setHidden(refs.contractWarning, !contract?.warning);
    if (contract?.warning) setText(refs.contractWarning, contract.warning);

    const hasReceipt = Object.keys(receipt).length > 0;
    setHidden(refs.receiptJson, !hasReceipt);
    setHidden(refs.copyReceipt, !hasReceipt);
    setHidden(refs.receiptLabel, !hasReceipt);
    setHidden(refs.receiptEmpty, hasReceipt);
    if (hasReceipt) setText(refs.receiptJson, JSON.stringify(receipt, null, 2));
  }

  // ---------------------------------------------------------------------------
  // Timings & logs tab (stable log panel; keyed progress rows and perf chips)
  // ---------------------------------------------------------------------------

  let timingsRefs = null;

  function ensureTimingsSkeleton() {
    if (timingsRefs) return timingsRefs;
    const panel = $("tab-timings");
    const engineTitle = h("h3", { text: "H3 DWD timings" });
    const engineKv = createKvTable([
      { key: "engine_kind", label: "Engine kind" },
      { key: "profile", label: "Profile" },
      { key: "queue", label: "Queue" },
      { key: "wall", label: "Wall" },
      { key: "backend", label: "Backend" },
      { key: "stage_labels", label: "Stage labels" },
    ]);
    const stagesList = h("div", { class: "timings-list", style: { marginTop: "10px" } });
    const stagesEmpty = h("div", { class: "empty-mini", text: "No stage timings recorded for this backend yet." });
    const engineCard = h("div", { class: "card", dataset: { panelKey: "timings-engine" } },
      engineTitle, engineKv.el, stagesList, stagesEmpty);

    const logTitle = h("h3", { text: "Structured native logs" });
    const logMeta = h("div", { class: "muted" });
    const logTbody = h("tbody");
    const progressEmptyRow = h("tr", {}, h("td", { colspan: "4", class: "empty-mini", text: "No [tela:progress] records yet." }));
    progressEmptyRow.dataset.role = "placeholder";
    logTbody.appendChild(progressEmptyRow);
    const logWrap = h("div", { class: "log-wrap", style: { marginTop: "8px" } },
      h("table", { class: "log-table" },
        h("thead", {}, h("tr", {},
          h("th", { text: "Stage" }), h("th", { text: "Progress" }),
          h("th", { text: "Geometry" }), h("th", { text: "Stage time" }))),
        logTbody));
    const perfChips = h("div", { class: "chip-list" });
    const perfEmpty = h("div", { class: "empty-mini", text: "No [tela:perf] row yet." });
    const eventsPre = h("pre", { class: "prompt-box" });
    const logBody = h("div", {},
      logMeta, logWrap,
      h("h3", { style: { marginTop: "12px" }, text: "Engine perf" }), perfChips, perfEmpty,
      h("h3", { style: { marginTop: "12px" }, text: "Recent structured events" }), eventsPre);
    const logUnavailable = h("div", { class: "empty-mini" });
    const logCard = h("div", { class: "card", dataset: { panelKey: "timings-logs" } },
      logTitle, logBody, logUnavailable);

    panel.append(engineCard, logCard);
    timingsRefs = {
      engineTitle, engineKv: engineKv.refs, stagesList, stagesEmpty,
      logTitle, logMeta, logBody, logTbody, progressEmptyRow, logWrap, logUnavailable,
      perfChips, perfEmpty, eventsPre,
    };
    return timingsRefs;
  }

  function createProgressRow() {
    const stagePill = h("span", { class: "pill pill-info" });
    const progressCell = h("td");
    const geometryCell = h("td");
    const timeCell = h("td", { class: "mono" });
    const row = h("tr", {}, h("td", {}, stagePill), progressCell, geometryCell, timeCell);
    row._refs = { stagePill, progressCell, geometryCell, timeCell };
    return row;
  }

  function updateProgressRow(row, event) {
    const refs = row._refs;
    setText(refs.stagePill, LOG_LABEL(event.stage));
    setText(refs.progressCell,
      `step ${event.step ?? "—"}/${event.steps ?? "—"} · block ${event.block ?? "—"}/${event.blocks ?? "—"}`);
    setText(refs.geometryCell, event.frames
      ? `${event.frames} frames ${event.width ?? "?"}×${event.height ?? "?"}` : "—");
    setText(refs.timeCell, event.stage_ms !== null && event.stage_ms !== undefined
      ? `${Number(event.stage_ms).toFixed(0)} ms` : "—");
  }

  function updateTimings(refs, detail) {
    const timings = detail.timings || {};
    const logs = detail.logs || {};
    const job = detail.job;
    setText(refs.engineTitle, job.engine_kind === "relayvsr" ? "RelayVSR timings"
      : job.engine_kind === "h3-comfyui" ? "ComfyUI timings" : "H3 DWD timings");
    setText(refs.engineKv.engine_kind, timings.engine_kind || job.engine_kind);
    setText(refs.engineKv.profile, timings.profile || job.profile || "—");
    setText(refs.engineKv.queue, timings.queue_ms !== undefined && timings.queue_ms !== null ? fmtSeconds(timings.queue_ms / 1000) : "—");
    setText(refs.engineKv.wall, timings.wall_ms !== undefined && timings.wall_ms !== null ? fmtSeconds(timings.wall_ms / 1000) : "—");
    setText(refs.engineKv.backend, timings.backend_seconds !== null && timings.backend_seconds !== undefined ? fmtSeconds(timings.backend_seconds) : "—");
    setText(refs.engineKv.stage_labels, JSON.stringify(timings.stage_labels || {}));

    const stages = timings.stages || [];
    reconcileKeyed(refs.stagesList, stages,
      (stage, index) => `${stage.group || ""}|${stage.key || stage.label || index}|${stage.kind || ""}`,
      () => {
        const groupPill = h("span", { class: "pill pill-engine", style: { marginRight: "6px" } });
        const labelText = h("span");
        const sub = h("div", { class: "muted mono" });
        const seconds = h("div", { class: "timing-seconds" });
        const row = h("div", { class: "timing-row" },
          h("div", {}, h("div", { class: "timing-label" }, groupPill, labelText), sub), seconds);
        row._refs = { groupPill, labelText, sub, seconds };
        return row;
      },
      (row, stage) => {
        setHidden(row._refs.groupPill, !stage.group);
        if (stage.group) setText(row._refs.groupPill, stage.group);
        setText(row._refs.labelText, stage.label);
        setText(row._refs.sub, `${stage.key}${stage.source ? ` · ${stage.source}` : ""}`);
        setText(row._refs.seconds, stage.seconds !== null && stage.seconds !== undefined ? fmtSeconds(stage.seconds) : "unavailable");
      });
    setHidden(refs.stagesList, stages.length === 0);
    setHidden(refs.stagesEmpty, stages.length > 0);

    const logScroll = { wrap: refs.logWrap.scrollTop, wrapLeft: refs.logWrap.scrollLeft, events: refs.eventsPre.scrollTop, eventsLeft: refs.eventsPre.scrollLeft };
    if (logs.available) {
      setText(refs.logTitle, "Structured native logs");
      setHidden(refs.logBody, false);
      setHidden(refs.logUnavailable, true);
      setText(refs.logMeta,
        `Source: ${logs.file || "riverflash.log"} · ${fmtBytes(logs.bytes)} · ${logs.line_count ?? 0} lines${logs.truncated ? " · tail truncated" : ""}`);
      const events = logs.progress_events || [];
      reconcileKeyed(refs.logTbody, events,
        (event, index) => event.raw || `${event.stage || ""}|${event.step ?? ""}|${event.block ?? ""}|${event.stage_ms ?? ""}|${index}`,
        createProgressRow, updateProgressRow);
      setHidden(refs.progressEmptyRow, events.length > 0);
      const perf = logs.perf;
      const perfEntries = perf ? Object.entries(perf) : [];
      reconcileKeyed(refs.perfChips, perfEntries,
        ([key]) => key,
        () => {
          const label = h("b");
          const value = h("span");
          const chip = h("span", { class: "chip" }, label, " ", value);
          chip._refs = { label, value };
          return chip;
        },
        (chip, [key, value]) => {
          setText(chip._refs.label, key);
          setText(chip._refs.value, value);
        });
      setHidden(refs.perfChips, perfEntries.length === 0);
      setHidden(refs.perfEmpty, perfEntries.length > 0);
      const eventsText = (logs.events || []).slice(-60)
        .map((row) => row.raw || row.text || JSON.stringify(row)).join("\n");
      setText(refs.eventsPre, eventsText || "No events");
    } else {
      setText(refs.logTitle, "Structured logs");
      setHidden(refs.logBody, true);
      setHidden(refs.logUnavailable, false);
      setText(refs.logUnavailable, logs.reason || "No log available for this job.");
    }
    if (refs.logWrap.scrollTop !== logScroll.wrap) refs.logWrap.scrollTop = logScroll.wrap;
    if (refs.logWrap.scrollLeft !== logScroll.wrapLeft) refs.logWrap.scrollLeft = logScroll.wrapLeft;
    if (refs.eventsPre.scrollTop !== logScroll.events) refs.eventsPre.scrollTop = logScroll.events;
    if (refs.eventsPre.scrollLeft !== logScroll.eventsLeft) refs.eventsPre.scrollLeft = logScroll.eventsLeft;
  }

  // ---------------------------------------------------------------------------
  // Media tab (persistent media slot, stable frame preview and controls)
  // ---------------------------------------------------------------------------

  let mediaRefs = null;

  function ensureMediaSkeleton() {
    if (mediaRefs) return mediaRefs;
    const panel = $("tab-media");
    const outputSlot = h("div", { dataset: { mediaSlot: "media" } });
    const outputCard = h("div", { class: "card", dataset: { panelKey: "media-output" } },
      h("h3", { text: "Output media" }),
      h("div", { class: "media-stage" }, outputSlot));

    const contactImg = h("img", { alt: "Contact sheet of generated video" });
    const contactCard = h("div", { class: "card", dataset: { panelKey: "media-contact" } },
      h("h3", { text: "Contact sheet" }), contactImg);

    const frameSeconds = h("input", { id: "frame-seconds", type: "number", min: "0", step: "0.1", value: "0" });
    const loadFrame = h("button", { class: "btn", id: "load-frame", type: "button", text: "Load frame" });
    const frameImg = h("img", { class: "hidden", style: { maxWidth: "100%", borderRadius: "8px", border: "1px solid var(--border)" } });
    const framePreview = h("div", { id: "frame-preview", style: { marginTop: "8px" } }, frameImg);
    const frameControls = h("div", { class: "frame-controls" },
      h("label", { class: "muted", text: "Timestamp (seconds)" }),
      frameSeconds, loadFrame);
    const frameCard = h("div", { class: "card", dataset: { panelKey: "media-frame" } },
      h("h3", { text: "Frame inspection" }), frameControls, framePreview);
    loadFrame.addEventListener("click", () => {
      const detail = state.detail;
      if (!detail) return;
      const seconds = Math.max(0, Number(frameSeconds.value) || 0);
      frameImg.src = `/media/${encodeURIComponent(detail.job.id)}/frame?t=${seconds.toFixed(3)}&_=${Date.now()}`;
      frameImg.alt = `Frame at ${seconds.toFixed(3)} s`;
      frameImg.classList.remove("hidden");
    });

    const outputsList = h("div", { class: "timings-list" });
    const outputsEmpty = h("div", { class: "empty-mini", text: "No outputs." });
    const outputsCard = h("div", { class: "card", dataset: { panelKey: "media-outputs" } },
      h("h3", { text: "Outputs" }), outputsList, outputsEmpty);

    const probePre = h("pre", { class: "prompt-box" });
    const probeCard = h("div", { class: "card", dataset: { panelKey: "media-probe" } },
      h("h3", { text: "Media probe" }), probePre);

    panel.append(outputCard, contactCard, frameCard, outputsCard, probeCard);
    mediaRefs = {
      outputSlot, outputCard, contactImg, contactCard, frameImg, frameCard, frameSeconds, loadFrame,
      outputsList, outputsEmpty, outputsCard, probePre, probeCard, frameJobId: null,
    };
    return mediaRefs;
  }

  function updateMedia(refs, detail) {
    const job = detail.job;
    const media = detail.media || [];
    const primary = media[0] || null;
    mountMediaSlot(refs.outputSlot, job.id, primary, "media");

    const sheetUrl = primary?.contact_sheet_url || null;
    setHidden(refs.contactCard, !sheetUrl);
    if (sheetUrl) setAttr(refs.contactImg, "src", sheetUrl);
    else setAttr(refs.contactImg, "src", null);

    const hasVideo = primary?.type === "video";
    setHidden(refs.frameCard, !hasVideo);
    if (refs.frameJobId !== job.id) {
      refs.frameJobId = job.id;
      refs.frameImg.classList.add("hidden");
      setAttr(refs.frameImg, "src", null);
    }

    const outputs = media;
    reconcileKeyed(refs.outputsList, outputs,
      (item, index) => `${item.type || "output"}|${item.file || index}|${item.url || ""}`,
      () => {
        const heading = h("b");
        const name = h("div", { class: "muted" });
        const link = h("a", { target: "_blank", rel: "noopener", text: "Open" });
        const row = h("div", { class: "timing-row" }, h("div", {}, heading, name), link);
        row._refs = { heading, name, link };
        return row;
      },
      (row, item) => {
        setText(row._refs.heading, `${item.type || "output"} · ${item.file || ""}`);
        setText(row._refs.name, item.name || "");
        setHidden(row._refs.link, !item.url);
        if (item.url) setAttr(row._refs.link, "href", item.url);
      });
    setHidden(refs.outputsList, outputs.length === 0);
    setHidden(refs.outputsEmpty, outputs.length > 0);
    setText(refs.probePre, JSON.stringify(detail.media_metadata || {}, null, 2));
  }

  // ---------------------------------------------------------------------------
  // Inspector and tabs
  // ---------------------------------------------------------------------------

  function updateTabVisibility() {
    document.querySelectorAll("#tabs .tab").forEach((tab) => {
      tab.classList.toggle("active", tab.dataset.tab === state.tab);
    });
    document.querySelectorAll(".tab-panel").forEach((panel) => {
      panel.classList.toggle("hidden", panel.id !== `tab-${state.tab}`);
    });
  }

  function setTab(tab) {
    if (!tab || tab === state.tab) return;
    captureActiveMedia();
    const oldPanel = $(`tab-${state.tab}`);
    if (oldPanel) {
      oldPanel.querySelectorAll("[data-media-slot]").forEach((slot) => {
        const el = slot._mediaEl;
        if (el && "pause" in el) pauseMediaElement(el);
      });
    }
    state.tab = tab;
    updateTabVisibility();
    syncActiveMedia();
  }

  function setInspectorEmpty(title, message) {
    const empty = $("inspector-empty");
    setHidden(empty, false);
    setHidden($("inspector"), true);
    const heading = empty.querySelector("h2");
    const paragraph = empty.querySelector("p");
    if (heading) setText(heading, title);
    if (paragraph) setText(paragraph, message);
  }

  function renderInspector() {
    const detail = state.detail;
    if (!detail) {
      setHidden($("inspector"), true);
      setHidden($("inspector-empty"), false);
      return;
    }
    const job = detail.job;
    if (state.renderedJobId && state.renderedJobId !== job.id) captureActiveMedia();
    setHidden($("inspector-empty"), true);
    setHidden($("inspector"), false);
    preserveScroll(() => {
      setText($("detail-title"), detail.classification?.workflow_label || job.app);
      setText($("detail-status"), job.status);
      setClass($("detail-status"), `pill ${statusClass(job.status)}`);
      setText($("detail-engine"), engineLabel(job));
      setText($("detail-subtitle"), `${job.id} · ${detail.classification?.profile || job.backend} · ${job.app}`);
      const active = isActiveStatus(job.status);
      const cancel = $("cancel-job");
      setHidden(cancel, !active);
      if (!state.cancelBusy) cancel.disabled = !active;

      renderLive(detail);
      updateOverview(ensureOverviewSkeleton(), detail);
      updatePrompt(ensurePromptSkeleton(), detail);
      updateReceipt(ensureReceiptSkeleton(), detail);
      updateTimings(ensureTimingsSkeleton(), detail);
      updateMedia(ensureMediaSkeleton(), detail);
    });
    state.renderedJobId = job.id;
    updateTabVisibility();
    ensureInactiveMediaPaused();
  }

  // ---------------------------------------------------------------------------
  // Incremental data application
  // ---------------------------------------------------------------------------

  function applyOverview(overview) {
    if (!overview) return;
    state.overview = overview;
    preserveScroll(() => renderHardware(overview));
  }

  function applyJobs(body, options = {}) {
    if (!body) return;
    state.jobs = Array.isArray(body.jobs) ? body.jobs : [];
    renderJobs();
    if (options.autoSelect !== false && !state.selectedId && state.jobs.length) {
      const preferred = state.jobs.find((job) => isActiveStatus(job.status)) || state.jobs[0];
      if (preferred) selectJob(preferred.id);
    }
  }

  function applyDetail(detail) {
    if (!detail || !detail.job) return;
    if (state.selectedId && detail.job.id !== state.selectedId) return;
    if (!state.selectedId) state.selectedId = detail.job.id;
    state.detail = detail;
    renderInspector();
    renderJobs();
  }

  function clearSelection() {
    if (!state.selectedId && !state.detail) return;
    captureActiveMedia();
    state.selectedId = null;
    state.detail = null;
    state.renderedJobId = null;
    pauseAllMountedMedia();
    renderInspector();
    renderJobs();
    setInspectorEmpty(DEFAULT_EMPTY_TITLE, DEFAULT_EMPTY_MESSAGE);
    if (state.bootComplete && liveEnabled() && typeof window.EventSource === "function") {
      connectEventStream();
    }
  }

  async function selectJob(jobId) {
    if (!jobId) return;
    const previous = state.selectedId;
    state.selectedId = jobId;
    renderJobs();
    try {
      const detail = await api(`/api/jobs/${encodeURIComponent(jobId)}`);
      if (state.selectedId !== jobId) return;
      applyDetail(detail);
    } catch (error) {
      if (state.selectedId !== jobId) return;
      if (error.status === 404 || error.status === 400) {
        clearSelection();
        setInspectorEmpty("Could not load generation", error.message);
      } else {
        state.selectedId = previous || null;
        renderJobs();
        setConnectionPill(`Console error: ${error.message}`, "danger");
      }
    }
    if (previous !== jobId && state.bootComplete && liveEnabled()
        && typeof window.EventSource === "function") {
      connectEventStream();
    }
  }

  // ---------------------------------------------------------------------------
  // SSE stream with incremental polling fallback
  // ---------------------------------------------------------------------------

  function filtersParams() {
    const params = new URLSearchParams();
    params.set("status", $("status-filter").value);
    params.set("engine", $("engine-filter").value);
    const query = $("search").value.trim();
    if (query) params.set("q", query);
    params.set("limit", "160");
    return params;
  }

  function eventsUrl() {
    const params = filtersParams();
    if (state.selectedId) params.set("job", state.selectedId);
    return `/api/events?${params.toString()}`;
  }

  function parseEvent(event) {
    try { return JSON.parse(event.data); } catch { return null; }
  }

  function handleSnapshot(payload) {
    if (!payload) return;
    if (payload.overview) applyOverview(payload.overview);
    if (payload.jobs) applyJobs(payload.jobs);
    if (Array.isArray(payload.errors)) {
      for (const err of payload.errors) {
        if (err.scope === "detail" && err.job_id === state.selectedId
            && (err.status === 404 || err.status === 400)) {
          clearSelection();
        } else {
          setConnectionPill(`Console error: ${err.message || err.code}`, "danger");
        }
      }
    }
    if (payload.selected_job_id && payload.selected_job_id === state.selectedId && payload.detail) {
      applyDetail(payload.detail);
    }
  }

  function handleConsoleError(payload) {
    if (!payload) return;
    if (payload.scope === "detail" && payload.job_id && payload.job_id === state.selectedId) {
      if (payload.status === 404 || payload.status === 400) {
        clearSelection();
        setInspectorEmpty("Could not load generation", payload.message || "Unknown job");
        return;
      }
    }
    setConnectionPill(`Console error: ${payload.message || payload.code || "request failed"}`, "danger");
  }

  function liveEnabled() {
    const toggle = $("auto-refresh");
    return !!(toggle && toggle.checked) && !document.hidden;
  }

  function closeEventStream() {
    state.eventGeneration += 1;
    if (state.eventSource) {
      const old = state.eventSource;
      state.eventSource = null;
      old.close();
    }
    if (state.reconnectTimer) {
      clearTimeout(state.reconnectTimer);
      state.reconnectTimer = null;
    }
  }

  function stopFallbackPolling() {
    state.fallbackActive = false;
    if (state.fallbackTimer) {
      clearTimeout(state.fallbackTimer);
      state.fallbackTimer = null;
    }
  }

  function stopLive() {
    closeEventStream();
    stopFallbackPolling();
  }

  function scheduleReconnect() {
    if (!liveEnabled() || state.reconnectTimer) return;
    const delay = Math.min(10000, 1000 * Math.pow(2, Math.min(state.sseFailures, 3)));
    state.reconnectTimer = setTimeout(() => {
      state.reconnectTimer = null;
      if (liveEnabled()) connectEventStream();
    }, delay);
  }

  function startFallbackPolling() {
    if (!liveEnabled()) return;
    state.fallbackActive = true;
    if (state.fallbackTimer) return;
    const tick = async () => {
      state.fallbackTimer = null;
      if (!state.fallbackActive || !liveEnabled()) return;
      await refreshIncremental();
      if (state.fallbackActive && liveEnabled()) {
        state.fallbackTimer = setTimeout(tick, 3000);
      }
    };
    state.fallbackTimer = setTimeout(tick, 50);
  }

  function connectEventStream() {
    if (!liveEnabled()) { stopLive(); return; }
    if (typeof window.EventSource !== "function") {
      startFallbackPolling();
      return;
    }
    closeEventStream();
    const generation = state.eventGeneration;
    let source;
    try {
      source = new EventSource(eventsUrl());
    } catch {
      state.sseFailures += 1;
      startFallbackPolling();
      scheduleReconnect();
      return;
    }
    state.eventSource = source;
    source.addEventListener("open", () => {
      if (generation !== state.eventGeneration) return;
      state.sseFailures = 0;
      stopFallbackPolling();
      if (state.reconnectTimer) {
        clearTimeout(state.reconnectTimer);
        state.reconnectTimer = null;
      }
      if (!state.overview) setConnectionPill("Connected to Riverfield", "ok");
    });
    source.addEventListener("snapshot", (event) => {
      if (generation !== state.eventGeneration) return;
      handleSnapshot(parseEvent(event));
    });
    source.addEventListener("overview", (event) => {
      if (generation !== state.eventGeneration) return;
      const payload = parseEvent(event);
      if (payload) applyOverview(payload);
    });
    source.addEventListener("jobs", (event) => {
      if (generation !== state.eventGeneration) return;
      const payload = parseEvent(event);
      if (payload) applyJobs(payload);
    });
    source.addEventListener("detail", (event) => {
      if (generation !== state.eventGeneration) return;
      const payload = parseEvent(event);
      if (payload) applyDetail(payload);
    });
    source.addEventListener("console_error", (event) => {
      if (generation !== state.eventGeneration) return;
      handleConsoleError(parseEvent(event));
    });
    source.addEventListener("error", () => {
      if (generation !== state.eventGeneration) return;
      if (state.eventSource === source) state.eventSource = null;
      source.close();
      state.sseFailures += 1;
      startFallbackPolling();
      scheduleReconnect();
    });
  }

  async function refreshIncremental() {
    if (state.polling) {
      state.refreshQueued = true;
      return;
    }
    state.polling = true;
    try {
      const params = filtersParams();
      const [overview, jobsBody] = await Promise.all([
        api("/api/overview"),
        api(`/api/jobs?${params.toString()}`),
      ]);
      applyOverview(overview);
      applyJobs(jobsBody, { autoSelect: false });
      if (state.selectedId) {
        try {
          const detail = await api(`/api/jobs/${encodeURIComponent(state.selectedId)}`);
          if (state.selectedId && detail?.job?.id === state.selectedId) applyDetail(detail);
        } catch (error) {
          if (error.status === 404 || error.status === 400) clearSelection();
          else throw error;
        }
      }
      if (!state.selectedId && state.jobs.length) {
        const preferred = state.jobs.find((job) => isActiveStatus(job.status)) || state.jobs[0];
        if (preferred) await selectJob(preferred.id);
      }
    } catch (error) {
      setConnectionPill(`Console error: ${error.message}`, "danger");
    } finally {
      state.polling = false;
      if (state.refreshQueued) {
        state.refreshQueued = false;
        refreshIncremental();
      }
    }
  }

  function scheduleFilterUpdate() {
    if (state.filterTimer) clearTimeout(state.filterTimer);
    state.filterTimer = setTimeout(() => {
      state.filterTimer = null;
      if (liveEnabled() && typeof window.EventSource === "function") {
        connectEventStream();
      } else {
        refreshIncremental();
      }
    }, 250);
  }

  async function cancelSelected() {
    if (!state.selectedId || state.cancelBusy) return;
    const jobId = state.selectedId;
    const button = $("cancel-job");
    state.cancelBusy = true;
    button.disabled = true;
    try {
      const result = await api(`/api/jobs/${encodeURIComponent(jobId)}/cancel`, {
        method: "POST", headers: { "Content-Type": "application/json" }, body: "{}",
      });
      if (state.selectedId === jobId) {
        setText(button, result.cancel_requested ? "Cancel requested" : "No active job");
      }
      await refreshIncremental();
      setTimeout(() => {
        if (button.textContent === "Cancel requested" || button.textContent === "No active job") {
          setText(button, "Cancel via scheduler");
        }
      }, 1800);
    } catch (error) {
      setText(button, "Cancel failed");
      showLiveError(error.message);
      setTimeout(() => {
        if (button.textContent === "Cancel failed") setText(button, "Cancel via scheduler");
        state.cancelBusy = false;
        const active = state.detail ? isActiveStatus(state.detail.job.status) : false;
        button.disabled = !active;
      }, 1800);
    } finally {
      state.cancelBusy = false;
    }
  }

  // ---------------------------------------------------------------------------
  // Boot
  // ---------------------------------------------------------------------------

  document.addEventListener("DOMContentLoaded", () => {
    const jobList = $("job-list");
    jobList.addEventListener("click", (event) => {
      const card = event.target.closest(".job-card");
      if (card && card.dataset.jobId) selectJob(card.dataset.jobId);
    });
    $("refresh-now").addEventListener("click", () => { refreshIncremental(); });
    $("auto-refresh").addEventListener("change", () => {
      if (liveEnabled()) {
        connectEventStream();
        if (!state.overview) refreshIncremental();
      } else {
        stopLive();
      }
    });
    $("search").addEventListener("input", scheduleFilterUpdate);
    $("status-filter").addEventListener("change", scheduleFilterUpdate);
    $("engine-filter").addEventListener("change", scheduleFilterUpdate);
    $("cancel-job").addEventListener("click", cancelSelected);
    document.querySelectorAll("#tabs .tab").forEach((tab) => {
      tab.addEventListener("click", () => setTab(tab.dataset.tab));
    });
    document.addEventListener("visibilitychange", () => {
      if (document.hidden) stopLive();
      else if (liveEnabled()) connectEventStream();
    });
    updateTabVisibility();
    refreshIncremental().finally(() => {
      state.bootComplete = true;
      if (liveEnabled()) connectEventStream();
    });
  });
})();
