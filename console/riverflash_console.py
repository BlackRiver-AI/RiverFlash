#!/usr/bin/env python3
"""RiverFlash Console — independent local-only graphical console for RiverFlash jobs.

The console is intentionally a separate process from Riverfield and from RiverFlash's native
engine. It binds to loopback only, reads Riverfield's local HTTP scheduler API, and never exposes
filesystem administration, arbitrary paths, or logs through the public MCP surface. Cancellation
is a POST to Riverfield's scheduler endpoint; the console never kills a child process directly.
"""
from __future__ import annotations

import argparse
import hashlib
import ipaddress
import json
import os
import re
import select
import socket
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

VERSION = "1.0.0"
STATIC_DIR = Path(__file__).resolve().parent / "static"
JOB_ID_RE = re.compile(r"^\d{8}-\d{9}-[a-f0-9]{4}$")
FILE_RE = re.compile(r"^(?:out|input)-[A-Za-z0-9_.-]+\.[A-Za-z0-9]{1,5}$")
LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1", "[::1]"}
TERMINAL = {"succeeded", "failed", "canceled", "expired", "lost"}
SSE_POLL_INTERVAL = 1.0
SSE_KEEPALIVE_INTERVAL = 15.0
SSE_EVENT_SCHEMA = "riverflash-console-events-v1"

H3_STAGE_LABELS = {
    "dit_s": "H3 DWD pi-Flow sampling",
    "vae_s": "SolH3DWDHead direct decode",
    "enc_s": "H3 text + reference encode",
    "total_s": "H3 DWD total engine time",
}
RELAYVSR_STAGE_LABELS = {
    "dit_s": "RelayVSR DiT 1-step sampling",
    "vae_s": "RelayVSR Flash VAE decode",
    "enc_s": "Input/preprocess",
    "total_s": "RelayVSR total engine time",
}
LOG_STAGE_LABELS = {
    "encode_start": "Encoding prompt and references",
    "encode_done": "Encoding complete",
    "calibrate": "Loading / calibrating weights",
    "sample_start": "DWD sampling started",
    "block": "DWD sampling (transformer blocks)",
    "step_x0": "DWD sampling step",
    "decode_start": "Decoding pixels",
    "decode_done": "Decode complete",
    "done": "Done",
}


class ConsoleError(Exception):
    def __init__(self, status: int, message: str, code: str = "CONSOLE_ERROR", details=None):
        super().__init__(message)
        self.status = status
        self.message = message
        self.code = code
        self.details = details or {}


def parse_time(value):
    if not isinstance(value, str) or not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


def now_utc() -> datetime:
    return datetime.now(timezone.utc)


def iso(dt):
    return dt.astimezone(timezone.utc).isoformat().replace("+00:00", "Z") if dt else None


def safe_float(value, default=None):
    try:
        result = float(value)
        return result if result == result else default
    except (TypeError, ValueError):
        return default


def safe_int(value, default=None):
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def parse_kv(line: str) -> dict:
    values = {}
    for token in line.split():
        if "=" in token:
            key, value = token.split("=", 1)
            values[key] = value
    return values


def parse_riverflash_log(text: str) -> dict:
    """Turn the native engine's line log into bounded structured events."""
    lines = text.splitlines()
    progress = []
    perf = None
    events = []
    latest_progress = None
    for raw in lines:
        line = raw.strip()
        if not line:
            continue
        if line.startswith("[tela:progress]"):
            fields = parse_kv(line)
            row = {
                "kind": "progress",
                "stage": fields.get("stage"),
                "step": safe_int(fields.get("step")),
                "steps": safe_int(fields.get("steps")),
                "block": safe_int(fields.get("block")),
                "blocks": safe_int(fields.get("blocks")),
                "frames": safe_int(fields.get("frames")),
                "width": safe_int(fields.get("width")),
                "height": safe_int(fields.get("height")),
                "stage_ms": safe_float(fields.get("stage_ms")),
                "raw": line,
            }
            latest_progress = row
            # Keep stage transitions and coarse block increments; the full log tail remains available.
            previous = progress[-1] if progress else None
            if not previous or previous.get("stage") != row["stage"] or (
                row["stage"] in ("calibrate", "block") and (row["block"] or 0) % 5 == 0
            ) or row["stage"] in ("step_x0", "decode_done", "done"):
                progress.append(row)
        elif line.startswith("[tela:perf]"):
            fields = parse_kv(line)
            perf = fields
            events.append({"kind": "perf", "fields": fields, "raw": line})
        elif line.startswith("render ·"):
            events.append({"kind": "render", "text": line})
        elif any(token in line for token in ("dwd_adapter", "dwd_head", "cuda_graph", "decode dwd_head", "adapter_overlay")):
            events.append({"kind": "engine", "text": line})
        elif re.search(r"\b(error|failed|exception|panic|fatal)\b", line, re.IGNORECASE):
            events.append({"kind": "error", "text": line})
        else:
            events.append({"kind": "log", "text": line})
    return {
        "progress_events": progress[-160:],
        "latest_progress": latest_progress,
        "perf": perf,
        "events": events[-200:],
        "line_count": len(lines),
        "tail": lines[-80:],
    }


def classify_job(entry: dict) -> dict:
    app = str(entry.get("app") or "")
    values = entry.get("values") if isinstance(entry.get("values"), dict) else {}
    receipt = entry.get("receipt") if isinstance(entry.get("receipt"), dict) else {}
    profile = receipt.get("profile") or values.get("backend") or ""
    backend = receipt.get("backend") or values.get("backend") or "unknown"
    if app == "relayvsr-upscale":
        engine_kind = "relayvsr"
        label = "RelayVSR x2/x4 upscale"
        default_labels = RELAYVSR_STAGE_LABELS
    elif app.startswith("h3-"):
        if backend == "comfyui":
            engine_kind = "h3-comfyui"
            label = "H3 Ref2VA (explicit ComfyUI backend)"
            default_labels = {
                "dit_s": "ComfyUI sampler / diffusion",
                "vae_s": "ComfyUI VAE/DWD decode",
                "enc_s": "ComfyUI encoder nodes",
                "total_s": "ComfyUI total wall time",
            }
        else:
            engine_kind = "h3-dwd"
            label = "H3 DWD + Ref2VA (native RiverFlash)"
            default_labels = H3_STAGE_LABELS
    else:
        engine_kind = "other"
        label = app or "Unknown workflow"
        default_labels = {}
    timing_labels = default_labels
    timing_block = receipt.get("timings") if isinstance(receipt.get("timings"), dict) else {}
    if isinstance(timing_block.get("stage_labels"), dict):
        timing_labels = {**default_labels, **timing_block["stage_labels"]}
    return {
        "app": app,
        "profile": profile or None,
        "backend": backend,
        "engine_kind": engine_kind,
        "workflow_label": label,
        "stage_labels": timing_labels,
    }


def compute_eta(entry: dict, normalized_progress: dict, stage: str) -> dict:
    status = entry.get("status")
    if status in TERMINAL:
        return {"available": False, "seconds": None, "finish_at": None, "reason": f"Job is {status}"}
    if status == "queued" or entry.get("queue") is not None:
        return {"available": False, "seconds": None, "finish_at": None, "reason": "Waiting in the Riverfield queue"}
    if status != "running":
        return {"available": False, "seconds": None, "finish_at": None, "reason": "Job has not started running"}
    value = normalized_progress.get("value")
    if value is None or value < 0.02 or value >= 0.995:
        return {"available": False, "seconds": None, "finish_at": None, "reason": "Not enough progress data yet"}
    started = parse_time(entry.get("started")) or parse_time(entry.get("created"))
    if not started:
        return {"available": False, "seconds": None, "finish_at": None, "reason": "No start timestamp recorded"}
    elapsed = max(0.0, (now_utc() - started).total_seconds())
    if elapsed <= 0:
        return {"available": False, "seconds": None, "finish_at": None, "reason": "No elapsed time yet"}
    remaining = max(0.0, elapsed * (1.0 - value) / value)
    return {
        "available": True,
        "seconds": round(remaining, 1),
        "finish_at": iso(now_utc() + timedelta(seconds=remaining)),
        "reason": None,
    }


def normalize_job(entry: dict) -> dict:
    classification = classify_job(entry)
    status = str(entry.get("status") or "unknown")
    progress = entry.get("progress") if isinstance(entry.get("progress"), dict) else None
    value = safe_float(progress.get("value")) if progress else None
    if value is not None:
        value = max(0.0, min(1.0, value))
    if status == "succeeded":
        display_stage = "Completed"
        display_value = 1.0
    elif status == "failed":
        display_stage = "Failed"
        display_value = value
    elif status == "canceled":
        display_stage = "Canceled"
        display_value = value
    elif status == "queued" or entry.get("queue") is not None:
        display_stage = f"Queued · position {entry.get('queue')}" if entry.get("queue") is not None else "Queued"
        display_value = None
    elif status == "starting":
        display_stage = "Starting"
        display_value = value
    elif progress and progress.get("node"):
        display_stage = str(progress["node"])
        display_value = value
    else:
        display_stage = "Running" if status == "running" else status
        display_value = value
    step = safe_int(progress.get("step")) if progress else None
    steps = safe_int(progress.get("steps")) if progress else None
    normalized_progress = {
        "value": display_value,
        "percent": round(display_value * 100, 1) if display_value is not None else None,
        "step": step,
        "steps": steps,
        "stage": display_stage,
        "raw_node": progress.get("node") if progress else None,
    }
    eta = compute_eta(entry, normalized_progress, display_stage)
    started = parse_time(entry.get("started"))
    finished = parse_time(entry.get("finished"))
    created = parse_time(entry.get("created"))
    elapsed = None
    if started:
        elapsed = round(max(0.0, ((finished or now_utc()) - started).total_seconds()), 1)
    outputs = entry.get("outputs") if isinstance(entry.get("outputs"), list) else []
    media_outputs = []
    for output in outputs:
        if not isinstance(output, dict):
            continue
        file_name = output.get("file")
        media_outputs.append({
            "type": output.get("type"),
            "file": file_name,
            "name": output.get("name"),
            "bytes": output.get("bytes"),
            "duration": output.get("duration"),
            "width": output.get("width"),
            "height": output.get("height"),
            "fps": output.get("fps"),
            "url": f"/media/{entry.get('id')}/{file_name}" if isinstance(file_name, str) and FILE_RE.match(file_name) else None,
        })
    receipt = entry.get("receipt") if isinstance(entry.get("receipt"), dict) else {}
    compilation = entry.get("compilation") if isinstance(entry.get("compilation"), dict) else None
    contract = entry.get("duration_contract") if isinstance(entry.get("duration_contract"), dict) else None
    values = entry.get("values") if isinstance(entry.get("values"), dict) else {}
    render = entry.get("render") if isinstance(entry.get("render"), dict) else {}
    plan = render.get("riverFlashProduction") if isinstance(render.get("riverFlashProduction"), dict) else None
    superprompt_enabled = values.get("superprompt") is True or values.get("superprompt") == "true"
    # A compilation record may be incomplete (a canceled/aborted compile stores a failure
    # record without timing; legacy records predate these fields). Never let a missing or
    # null sub-record break the whole job list.
    compile_ms = None
    compiler_model_ref = None
    if compilation:
        timing = compilation.get("timing")
        if isinstance(timing, dict) and isinstance(timing.get("compile_ms"), (int, float)):
            compile_ms = timing["compile_ms"]
        model = compilation.get("model")
        compiler_model_ref = compilation.get("compiler_model") or (model.get("id") if isinstance(model, dict) else None)
    riverflash_production = None
    if plan:
        plan_segments = plan.get("segments") if isinstance(plan.get("segments"), list) else []
        total = plan.get("segment_count") if isinstance(plan.get("segment_count"), (int, float)) else None
        riverflash_production = {
            "mode": plan.get("mode"),
            "enabled": True,
            "requested_total_seconds": plan.get("requested_total_seconds"),
            "segment_requested_seconds": plan.get("segment_requested_seconds"),
            "segment_count": total,
            "completed_segments": len(plan_segments),
            "segment_progress": f"Segment {len(plan_segments)}/{total}" if total else None,
            "assembled_frames": plan.get("assembled_frames"),
            "assembled_seconds": plan.get("assembled_seconds"),
            "assembly": plan.get("assembly") if isinstance(plan.get("assembly"), dict) else None,
            "segments": [
                {
                    "index": row.get("index"),
                    "history_id": row.get("history_id"),
                    "file": row.get("file"),
                    "requested_segment_seconds": row.get("requested_segment_seconds"),
                    "planned_frames": row.get("planned_frames"),
                    "actual_seconds": row.get("actual_seconds"),
                    "actual_frames": row.get("actual_frames"),
                    "engine_revision": row.get("engine_revision"),
                    "status": row.get("status"),
                }
                for row in plan_segments if isinstance(row, dict)
            ],
        }
    elif superprompt_enabled:
        riverflash_production = {
            "enabled": True,
            "requested_total_seconds": values.get("duration") if isinstance(values.get("duration"), (int, float)) else None,
            "segment_requested_seconds": values.get("segment_duration") if isinstance(values.get("segment_duration"), (int, float)) else None,
            "segment_count": values.get("segment_count") if isinstance(values.get("segment_count"), (int, float)) else None,
        }
    return {
        "id": entry.get("id"),
        "app": classification["app"],
        "workflow_label": classification["workflow_label"],
        "engine_kind": classification["engine_kind"],
        "backend": classification["backend"],
        "profile": classification["profile"],
        "status": status,
        "stage": display_stage,
        "progress": normalized_progress,
        "eta": eta,
        "queue_position": entry.get("queue") if entry.get("queue") is not None else None,
        "created": entry.get("created"),
        "started": entry.get("started"),
        "finished": entry.get("finished"),
        "elapsed_seconds": elapsed,
        "seconds": entry.get("seconds"),
        "total_seconds": entry.get("total"),
        "outputs": media_outputs,
        "error": entry.get("error"),
        "compilation_available": bool(compilation),
        "compiler_model": compiler_model_ref,
        "duration_status": contract.get("status") if contract else None,
        "duration_contract": contract,
        "receipt_profile": receipt.get("profile") or classification["profile"],
        "engine_revision": receipt.get("engine_revision"),
        "prompt_sha256": (receipt.get("inputs", {}).get("prompt_sha256") if isinstance(receipt.get("inputs"), dict) else None)
            or ((receipt.get("parameters", {}) or {}).get("prompt_sha256") if isinstance(receipt.get("parameters"), dict) else None),
        "has_log": bool(receipt.get("logs")) or classification["engine_kind"] == "h3-dwd" or classification["engine_kind"] == "relayvsr",
        "superprompt_enabled": superprompt_enabled,
        "total_duration_seconds": values.get("duration") if isinstance(values.get("duration"), (int, float)) else None,
        "segment_duration_seconds": values.get("segment_duration") if isinstance(values.get("segment_duration"), (int, float)) else None,
        "segment_count": plan.get("segment_count") if plan and isinstance(plan.get("segment_count"), (int, float))
            else (values.get("segment_count") if isinstance(values.get("segment_count"), (int, float)) else None),
        "superprompt_compile_ms": compile_ms,
        "riverflash_production": riverflash_production,
    }


def stage_timings(entry: dict, classification: dict) -> dict:
    receipt = entry.get("receipt") if isinstance(entry.get("receipt"), dict) else {}
    timing_block = receipt.get("timings") if isinstance(receipt.get("timings"), dict) else {}
    perf = timing_block.get("engine_perf") if isinstance(timing_block.get("engine_perf"), dict) else None
    perf_runs = timing_block.get("engine_perf_runs") if isinstance(timing_block.get("engine_perf_runs"), list) else None
    labels = classification["stage_labels"]
    stages = []
    if perf_runs and len(perf_runs) > 1:
        for index, run in enumerate(perf_runs):
            if not isinstance(run, dict):
                continue
            run_kind = run.get("engine_kind") or ("h3-dwd" if index == 0 else "relayvsr")
            base_labels = H3_STAGE_LABELS if run_kind == "h3-dwd" else RELAYVSR_STAGE_LABELS if run_kind == "relayvsr" else labels
            run_labels = {**base_labels, **(run.get("stage_labels") if isinstance(run.get("stage_labels"), dict) else {})}
            group = "H3 DWD" if run_kind == "h3-dwd" else "RelayVSR" if run_kind == "relayvsr" else str(run_kind)
            for key in ("enc_s", "dit_s", "vae_s", "total_s"):
                if key in run and isinstance(run[key], (int, float)):
                    stages.append({
                        "key": f"run{index + 1}.{key}",
                        "group": group,
                        "engine_kind": run_kind,
                        "label": run_labels.get(key, key),
                        "seconds": run[key],
                        "kind": "engine_perf_run",
                    })
    elif perf:
        for key in ("enc_s", "dit_s", "vae_s", "total_s"):
            if key in perf and isinstance(perf[key], (int, float)):
                stages.append({
                    "key": key, "label": labels.get(key, key),
                    "seconds": perf[key], "kind": "engine_perf",
                })
    parsed_stages = timing_block.get("stages") if isinstance(timing_block.get("stages"), dict) else None
    if parsed_stages:
        names = {
            "prompt_ms": "Prompt preparation", "sheet_ms": "Reference sheet",
            "sample_ms": "Sampling", "decode_ms": "Decode",
        }
        for key, value in parsed_stages.items():
            if isinstance(value, (int, float)):
                stages.append({
                    "key": key, "label": names.get(key, key.replace("_ms", "").replace("_", " ")),
                    "seconds": round(value / 1000.0, 3) if key.endswith("_ms") else value,
                    "kind": "parsed_stage",
                })
    history_nodes = entry.get("timings") if isinstance(entry.get("timings"), dict) else None
    nodes = history_nodes.get("nodes") if history_nodes and isinstance(history_nodes.get("nodes"), list) else []
    if not stages and nodes:
        for node in nodes:
            seconds = node.get("ms")
            if seconds is None and node.get("lastKnownMs") is not None:
                seconds = node.get("lastKnownMs")
            stages.append({
                "key": str(node.get("id") or "node"),
                "label": f"{node.get('class') or 'node'} · {node.get('state') or 'observed'}",
                "seconds": round(seconds / 1000.0, 3) if isinstance(seconds, (int, float)) else None,
                "kind": "history_node",
                "source": node.get("source"),
            })
    # A SuperPrompt production records its one-time compilation on the parent receipt; show it
    # next to the recorded production wall time so total generation time stays auditable.
    compile_ms = timing_block.get("superprompt_compile_ms")
    if isinstance(compile_ms, (int, float)):
        stages.append({
            "key": "superprompt_compile_ms", "label": "SuperPrompt compilation (one per production)",
            "seconds": round(float(compile_ms) / 1000.0, 3), "kind": "compile",
        })
        wall = timing_block.get("wall_ms")
        if isinstance(wall, (int, float)):
            stages.append({
                "key": "wall_ms", "label": "Recorded production wall time",
                "seconds": round(float(wall) / 1000.0, 2), "kind": "wall",
            })
    if not stages and timing_block.get("wall_ms"):
        stages.append({
            "key": "wall_ms", "label": "Recorded job wall time",
            "seconds": round(float(timing_block["wall_ms"]) / 1000.0, 2), "kind": "wall",
        })
    return {
        "engine_kind": timing_block.get("engine_kind") or classification["engine_kind"],
        "profile": timing_block.get("profile") or classification["profile"],
        "stage_labels": labels,
        "stages": stages,
        "engine_perf": perf,
        "engine_perf_runs": timing_block.get("engine_perf_runs"),
        "history_timings": history_nodes,
        "created_at": timing_block.get("created_at"),
        "started_at": timing_block.get("started_at"),
        "finished_at": timing_block.get("finished_at"),
        "queue_ms": timing_block.get("queue_ms"),
        "wall_ms": timing_block.get("wall_ms"),
        "backend_seconds": timing_block.get("backend_seconds"),
    }


def sanitize_settings(values: dict) -> dict:
    out = {}
    for key, value in (values or {}).items():
        if key in ("prompt", "global_prompt", "window_prompt", "segment_windows", "segment_prompts"):
            continue
        if isinstance(value, (str, int, float, bool)) or value is None:
            out[key] = value
        elif isinstance(value, list) and all(isinstance(row, (str, int, float, bool)) for row in value):
            out[key] = value
        elif isinstance(value, dict):
            out[key] = {k: v for k, v in value.items() if isinstance(v, (str, int, float, bool)) or v is None}
    return out


def build_media_metadata(entry: dict, outputs: list) -> list:
    media = []
    for output in outputs:
        if output.get("type") in ("video", "audio", "image"):
            media.append({
                "type": output.get("type"),
                "file": output.get("file"),
                "name": output.get("name"),
                "url": output.get("url"),
                "contact_sheet_url": f"/media/{entry.get('id')}/contact-sheet?frames=6" if output.get("type") == "video" else None,
                "frame_url_template": f"/media/{entry.get('id')}/frame?t={{seconds}}" if output.get("type") == "video" else None,
            })
    return media


class RiverfieldClient:
    def __init__(self, base_url: str, timeout: float = 10.0):
        self.base = base_url.rstrip("/")
        self.timeout = timeout
        self.auth = os.environ.get("RIVERFIELD_CONSOLE_AUTH", "").strip()

    def _headers(self, extra=None):
        headers = {"Accept": "application/json"}
        if self.auth:
            headers["Authorization"] = self.auth if " " in self.auth else f"Bearer {self.auth}"
        if extra:
            headers.update(extra)
        return headers

    def request_json(self, path: str, method: str = "GET", body=None):
        data = json.dumps(body).encode("utf-8") if body is not None else None
        headers = self._headers({"Content-Type": "application/json"} if data is not None else None)
        req = urllib.request.Request(self.base + path, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as response:
                raw = response.read()
                return json.loads(raw.decode("utf-8")) if raw else {}
        except urllib.error.HTTPError as error:
            raw = error.read().decode("utf-8", "replace")
            try:
                payload = json.loads(raw)
            except ValueError:
                payload = {"error": raw[:500]}
            raise ConsoleError(502 if error.code >= 500 else error.code,
                               payload.get("error") or f"Riverfield answered HTTP {error.code}",
                               payload.get("code") or f"RIVERFIELD_HTTP_{error.code}", payload) from error
        except (urllib.error.URLError, TimeoutError, OSError) as error:
            raise ConsoleError(503, f"Riverfield local API is unavailable at {self.base}: {error}", "RIVERFIELD_UNAVAILABLE") from error

    def open_path(self, path: str, method: str = "GET", headers=None):
        req_headers = {}
        if headers:
            req_headers.update(headers)
        if self.auth:
            req_headers["Authorization"] = self.auth if " " in self.auth else f"Bearer {self.auth}"
        req = urllib.request.Request(self.base + path, headers=req_headers, method=method)
        try:
            return urllib.request.urlopen(req, timeout=self.timeout)
        except urllib.error.HTTPError as error:
            raise ConsoleError(error.code if error.code < 500 else 502,
                               f"Riverfield media request failed with HTTP {error.code}", "MEDIA_UPSTREAM_ERROR") from error
        except (urllib.error.URLError, TimeoutError, OSError) as error:
            raise ConsoleError(503, f"Riverfield local API is unavailable: {error}", "RIVERFIELD_UNAVAILABLE") from error


def event_fingerprint(payload) -> str:
    """Stable digest of an SSE payload, ignoring the top-level timestamp."""
    if isinstance(payload, dict):
        stable = {key: value for key, value in payload.items() if key != "generated_at"}
    else:
        stable = payload
    raw = json.dumps(stable, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def error_event(scope: str, error: ConsoleError, job_id: str | None = None) -> dict:
    payload = {
        "scope": scope,
        "status": error.status,
        "code": error.code,
        "message": error.message,
    }
    if job_id is not None:
        payload["job_id"] = job_id
    return payload


def read_proc_metrics() -> dict:
    cpu = {"available": False, "reason": "Could not read /proc/loadavg"}
    try:
        load1, load5, load15 = [float(value) for value in Path("/proc/loadavg").read_text().split()[:3]]
        cpu = {"available": True, "load_1m": load1, "load_5m": load5, "load_15m": load15, "source": "local /proc/loadavg"}
    except (OSError, ValueError):
        pass
    memory = {"available": False, "reason": "Could not read /proc/meminfo"}
    try:
        info = {}
        for line in Path("/proc/meminfo").read_text().splitlines():
            key, _, rest = line.partition(":")
            parts = rest.strip().split()
            if parts:
                info[key] = int(parts[0]) * 1024 if len(parts) > 1 and parts[1] == "kB" else int(parts[0])
        if info.get("MemTotal"):
            memory = {
                "available": True,
                "total_mb": round(info["MemTotal"] / 1048576, 1),
                "available_mb": round(info.get("MemAvailable", 0) / 1048576, 1),
                "source": "local /proc/meminfo",
            }
    except (OSError, ValueError):
        pass
    return {"cpu": cpu, "memory": memory}


class ConsoleService:
    def __init__(self, riverfield_url: str, riverfield_out: str | None = None):
        self.riverfield = RiverfieldClient(riverfield_url)
        self.riverfield_url = riverfield_url.rstrip("/")
        self.riverfield_out = riverfield_out
        self._stream_lock = threading.Lock()
        self._active_streams = 0

    def stream_opened(self):
        with self._stream_lock:
            self._active_streams += 1

    def stream_closed(self):
        with self._stream_lock:
            self._active_streams = max(0, self._active_streams - 1)

    def active_streams(self) -> int:
        with self._stream_lock:
            return self._active_streams

    def overview(self) -> dict:
        gpu = None
        gpu_error = None
        try:
            gpu = self.riverfield.request_json("/api/gpu")
        except ConsoleError as error:
            gpu_error = error.message
        entries = []
        history_error = None
        try:
            body = self.riverfield.request_json("/api/history?windows=1")
            entries = body.get("entries", body) if isinstance(body, dict) else body
            if not isinstance(entries, list):
                entries = []
        except ConsoleError as error:
            history_error = error.message
        jobs = [normalize_job(entry) for entry in entries if isinstance(entry, dict)]
        active = [job for job in jobs if job["status"] not in TERMINAL]
        local = read_proc_metrics()
        metrics = {
            "riverfield": {
                "available": gpu is not None,
                "reason": gpu_error,
                "worker_health": gpu.get("worker_health") if gpu else None,
                "scheduler_busy": gpu.get("scheduler_busy") if gpu else None,
                "inference_blocked": gpu.get("inference_blocked") if gpu else None,
                "running": gpu.get("running") if gpu else None,
            },
            "pressure": {
                "available": bool(gpu and isinstance(gpu.get("pressure"), dict)),
                "reason": None if gpu and isinstance(gpu.get("pressure"), dict) else (gpu_error or "Riverfield did not report pressure"),
                **({k: v for k, v in gpu["pressure"].items() if k in ("level", "sustained", "reasons", "samples", "sampledAt")}
                   if gpu and isinstance(gpu.get("pressure"), dict) else {}),
            },
            "ram": {
                "available": bool(gpu and (safe_float((gpu.get("pressure") or {}).get("ramAvailableMb")) is not None or safe_float(gpu.get("ram_available_mb")) is not None)),
                "reason": None if gpu else gpu_error,
                "available_mb": safe_float((gpu.get("pressure") or {}).get("ramAvailableMb")) if gpu else None,
                "source": "Riverfield /api/gpu" if gpu else None,
            },
            "gtt": {
                "available": bool(gpu and safe_float((gpu.get("pressure") or {}).get("gttUsedMb")) is not None and safe_float((gpu.get("pressure") or {}).get("gttTotalMb")) is not None),
                "reason": None if gpu else gpu_error,
                "used_mb": safe_float((gpu.get("pressure") or {}).get("gttUsedMb")) if gpu else None,
                "total_mb": safe_float((gpu.get("pressure") or {}).get("gttTotalMb")) if gpu else None,
                "percent": (round(safe_float((gpu.get("pressure") or {}).get("gttUsedMb"), 0.0) / safe_float((gpu.get("pressure") or {}).get("gttTotalMb"), 1.0) * 100, 1)
                            if gpu and safe_float((gpu.get("pressure") or {}).get("gttTotalMb")) else None),
                "source": "Riverfield /api/gpu" if gpu else None,
            },
            "cpu": local["cpu"],
            "host_memory": local["memory"],
            "gpu_utilization": {
                "available": False,
                "reason": "Riverfield /api/gpu exposes memory pressure and worker state, not live GPU utilization",
            },
            "temperature": {
                "available": False,
                "reason": "No validated local sensor endpoint is exposed to the console",
            },
            "disk": {
                "available": False,
                "reason": "Filesystem administration is intentionally not exposed by the console API",
            },
        }
        counts = {}
        for job in jobs:
            counts[job["status"]] = counts.get(job["status"], 0) + 1
        return {
            "schema": "riverflash-console-overview-v1",
            "service": {"name": "RiverFlash Console", "version": VERSION, "local_only": True},
            "riverfield_url": self.riverfield_url,
            "generated_at": iso(now_utc()),
            "connected": gpu is not None or history_error is None,
            "history_error": history_error,
            "metrics": metrics,
            "summary": {
                "total_jobs": len(jobs),
                "active_jobs": len(active),
                "by_status": counts,
            },
            "active_jobs": active[:12],
            "recent_jobs": jobs[:40],
        }

    def list_jobs(self, query: dict) -> dict:
        try:
            body = self.riverfield.request_json("/api/history?windows=1")
        except ConsoleError as error:
            raise error
        entries = body.get("entries", body) if isinstance(body, dict) else body
        if not isinstance(entries, list):
            entries = []
        jobs = [normalize_job(entry) for entry in entries if isinstance(entry, dict)]
        status_filter = (query.get("status") or ["all"])[0]
        engine_filter = (query.get("engine") or ["all"])[0]
        search = (query.get("q") or [""])[0].strip().lower()
        limit = min(300, max(1, safe_int((query.get("limit") or ["120"])[0], 120)))
        if status_filter == "active":
            jobs = [job for job in jobs if job["status"] not in TERMINAL]
        elif status_filter != "all":
            jobs = [job for job in jobs if job["status"] == status_filter]
        if engine_filter != "all":
            jobs = [job for job in jobs if job["engine_kind"] == engine_filter]
        if search:
            jobs = [job for job in jobs if search in json.dumps(job, ensure_ascii=False).lower()]
        # Active jobs first, then newest creation order as returned by Riverfield.
        jobs.sort(key=lambda job: (0 if job["status"] not in TERMINAL else 1))
        return {
            "schema": "riverflash-console-jobs-v1",
            "generated_at": iso(now_utc()),
            "count": len(jobs),
            "total": len(entries),
            "jobs": jobs[:limit],
        }

    def job_detail(self, job_id: str) -> dict:
        if not JOB_ID_RE.match(job_id):
            raise ConsoleError(400, "Invalid job id", "INVALID_JOB_ID")
        entry = self.riverfield.request_json(f"/api/history/{job_id}")
        if not isinstance(entry, dict):
            raise ConsoleError(404, "Unknown job", "UNKNOWN_JOB")
        normalized = normalize_job(entry)
        classification = classify_job(entry)
        receipt = entry.get("receipt") if isinstance(entry.get("receipt"), dict) else {}
        compilation = entry.get("compilation") if isinstance(entry.get("compilation"), dict) else None
        values = entry.get("values") if isinstance(entry.get("values"), dict) else {}
        brief = None
        compiled_prompt = None
        prompt_source = None
        if compilation:
            brief = compilation.get("brief")
            compiled_prompt = compilation.get("compiled_prompt")
            prompt_source = "mandatory_superprompt_compiler"
        elif isinstance(values.get("prompt"), str):
            brief = values.get("prompt")
            prompt_source = "direct_workflow_prompt"
        elif isinstance(values.get("global_prompt"), str):
            brief = values.get("global_prompt")
            prompt_source = "direct_workflow_prompt"
        elif isinstance(values.get("style"), str):
            brief = values.get("style")
            prompt_source = "direct_workflow_style"
        references = []
        if compilation and isinstance(compilation.get("references"), list):
            for ref in compilation["references"]:
                references.append({
                    "slot": ref.get("slot"), "label": ref.get("label"), "kind": ref.get("kind"),
                    "order": ref.get("order"), "sha256": ref.get("sha256"), "bytes": ref.get("bytes"),
                    "asset_id": ref.get("asset_id"), "production_id": ref.get("production_id"),
                    "source": "compilation",
                })
        if not references:
            receipt_inputs = receipt.get("inputs") if isinstance(receipt.get("inputs"), dict) else {}
            for ref in (receipt_inputs.get("references") or []):
                if isinstance(ref, dict):
                    references.append({**ref, "source": "receipt"})
        input_media = []
        for item in entry.get("inputs") or []:
            if not isinstance(item, dict):
                continue
            file_name = item.get("file")
            input_media.append({
                "slot": item.get("id"), "type": item.get("type"), "name": item.get("name"), "file": file_name,
                "url": f"/media/{job_id}/{file_name}" if isinstance(file_name, str) and FILE_RE.match(file_name) else None,
            })
            if not references or not any(ref.get("slot") == item.get("id") for ref in references):
                references.append({
                    "slot": item.get("id"), "label": item.get("name"), "kind": item.get("type"),
                    "file": file_name,
                    "url": f"/media/{job_id}/{file_name}" if isinstance(file_name, str) and FILE_RE.match(file_name) else None,
                    "source": "history_input",
                })
        for ref in references:
            slot = ref.get("slot")
            match = next((item for item in input_media if item.get("slot") == slot), None)
            if match and match.get("url"):
                ref.setdefault("url", match["url"])
        logs = {
            "available": False, "reason": "No backend log was requested for this job", "events": [],
            "progress_events": [], "latest_progress": None, "perf": None, "tail": [],
        }
        try:
            log_response = self.riverfield.request_json(f"/api/history/{job_id}/log")
            if log_response.get("available"):
                parsed = parse_riverflash_log(log_response.get("text") or "")
                logs = {
                    "available": True,
                    "file": log_response.get("file"),
                    "bytes": log_response.get("bytes"),
                    "truncated": log_response.get("truncated"),
                    **parsed,
                }
            else:
                logs = {
                    "available": False,
                    "reason": log_response.get("reason") or "No engine log is recorded for this run",
                    "events": [], "progress_events": [], "latest_progress": None, "perf": None, "tail": [],
                }
        except ConsoleError as error:
            logs["reason"] = error.message
        if logs.get("available") and logs.get("latest_progress"):
            latest = logs["latest_progress"]
            stage = LOG_STAGE_LABELS.get(latest.get("stage"), latest.get("stage") or normalized["stage"])
            normalized["log_stage"] = {
                "stage": latest.get("stage"),
                "label": stage,
                "block": latest.get("block"), "blocks": latest.get("blocks"),
                "step": latest.get("step"), "steps": latest.get("steps"),
                "frames": latest.get("frames"), "width": latest.get("width"), "height": latest.get("height"),
                "stage_ms": latest.get("stage_ms"),
            }
            if normalized["status"] == "running" and latest.get("stage"):
                normalized["stage"] = f"{stage} · {latest.get('stage')}"
        if normalized.get("status") == "running" and "log_stage" in normalized:
            normalized["eta"] = compute_eta(entry, normalized["progress"], normalized["stage"])
        media_metadata = None
        try:
            media_metadata = self.riverfield.request_json(f"/api/history/{job_id}/media-metadata")
        except ConsoleError as error:
            media_metadata = {"available": False, "reason": error.message}
        return {
            "schema": "riverflash-console-job-v1",
            "job": normalized,
            "classification": classification,
            "brief": brief,
            "compiled_prompt": compiled_prompt,
            "prompt_source": prompt_source,
            "compilation": compilation,
            "compiler": compilation.get("compiler") if compilation else None,
            "compiler_model": compilation.get("model") if compilation else None,
            "references": references,
            "input_media": input_media,
            "settings": sanitize_settings(values),
            "receipt": receipt,
            "duration_contract": entry.get("duration_contract"),
            "timings": stage_timings(entry, classification),
            "logs": logs,
            "media": build_media_metadata(entry, normalized["outputs"]),
            "media_metadata": media_metadata if isinstance(media_metadata, dict) else None,
            "error": entry.get("error"),
            "production": entry.get("production"),
            "lineage": entry.get("lineage"),
            "superprompt_production": normalized.get("riverflash_production"),
        }

    def cancel_job(self, job_id: str) -> dict:
        if not JOB_ID_RE.match(job_id):
            raise ConsoleError(400, "Invalid job id", "INVALID_JOB_ID")
        try:
            response = self.riverfield.request_json(f"/api/history/{job_id}/cancel", method="POST", body={})
        except ConsoleError as error:
            # Riverfield returns 404 for unknown jobs or no live controller; surface it honestly.
            raise error
        return {
            "schema": "riverflash-console-cancel-v1",
            "job_id": job_id,
            "cancel_requested": bool(response.get("canceled")),
            "scheduler_response": response,
            "message": "Cancellation was forwarded to the Riverfield scheduler." if response.get("canceled")
                else "Riverfield found no active job to cancel (it may already be terminal).",
        }


def make_handler(service: ConsoleService, static_dir: Path):
    class Handler(BaseHTTPRequestHandler):
        server_version = f"RiverFlashConsole/{VERSION}"
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            sys.stderr.write("[riverflash-console] " + fmt % args + "\n")

        def _host_ok(self) -> bool:
            host_header = self.headers.get("Host") or ""
            try:
                parsed = urllib.parse.urlsplit("http://" + host_header)
                hostname = (parsed.hostname or "").lower()
            except ValueError:
                return False
            return hostname in LOOPBACK_HOSTS

        def _origin_ok(self) -> bool:
            origin = self.headers.get("Origin")
            if not origin:
                return True
            try:
                origin_host = (urllib.parse.urlsplit(origin).hostname or "").lower()
            except ValueError:
                return False
            return origin_host in LOOPBACK_HOSTS

        def _send_json(self, status: int, payload, extra_headers=None):
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self._security_headers()
            for key, value in (extra_headers or {}).items():
                self.send_header(key, value)
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(data)

        def _send_error(self, status: int, message: str, code: str = "CONSOLE_ERROR", details=None):
            self._send_json(status, {"error": message, "status": status, "code": code, "details": details or {}})

        def _security_headers(self):
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Content-Security-Policy",
                             "default-src 'self'; img-src 'self' data: blob:; media-src 'self' blob:; "
                             "style-src 'self' 'unsafe-inline'; script-src 'self'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'")

        def _route(self, parsed):
            path = parsed.path
            if path == "/api/health":
                self._send_json(200, {"ok": True, "name": "RiverFlash Console", "version": VERSION, "local_only": True})
                return
            if path == "/api/overview":
                self._send_json(200, service.overview())
                return
            if path in ("/api/events", "/events"):
                if self.command != "GET":
                    self._send_error(405, "Method not allowed", "METHOD_NOT_ALLOWED")
                    return
                query = urllib.parse.parse_qs(parsed.query)
                job_id = (query.get("job") or [None])[0]
                if isinstance(job_id, str):
                    job_id = job_id.strip() or None
                if job_id is not None and not JOB_ID_RE.match(job_id):
                    raise ConsoleError(400, "Invalid job id", "INVALID_JOB_ID")
                self._serve_events(query, job_id)
                return
            if path == "/api/jobs":
                self._send_json(200, service.list_jobs(urllib.parse.parse_qs(parsed.query)))
                return
            match = re.fullmatch(r"/api/jobs/([^/]+)", path)
            if match:
                if self.command not in ("GET", "HEAD"):
                    self._send_error(405, "Method not allowed", "METHOD_NOT_ALLOWED")
                    return
                self._send_json(200, service.job_detail(match.group(1)))
                return
            match = re.fullmatch(r"/api/jobs/([^/]+)/cancel", path)
            if match:
                if self.command != "POST":
                    self._send_error(405, "Use POST to request safe scheduler cancellation", "METHOD_NOT_ALLOWED")
                    return
                if not self._origin_ok():
                    self._send_error(403, "Cross-origin console requests are not allowed", "FORBIDDEN_ORIGIN")
                    return
                length = safe_int(self.headers.get("Content-Length"), 0)
                if length and length > 4096:
                    self._send_error(413, "Request body too large", "PAYLOAD_TOO_LARGE")
                    return
                if length:
                    self.rfile.read(length)
                self._send_json(200, service.cancel_job(match.group(1)))
                return
            match = re.fullmatch(r"/media/([^/]+)/(contact-sheet|frame)", path)
            if match:
                if self.command not in ("GET", "HEAD"):
                    self._send_error(405, "Method not allowed", "METHOD_NOT_ALLOWED")
                    return
                job_id, kind = match.group(1), match.group(2)
                if not JOB_ID_RE.match(job_id):
                    self._send_error(400, "Invalid job id", "INVALID_JOB_ID")
                    return
                query = urllib.parse.parse_qs(parsed.query)
                if kind == "contact-sheet":
                    frames = min(12, max(1, safe_int((query.get("frames") or ["6"])[0], 6)))
                    upstream = f"/api/history/{job_id}/contact-sheet?frames={frames}"
                else:
                    t = safe_float((query.get("t") or ["0"])[0], 0.0)
                    t = max(0.0, min(99999.0, t if t is not None else 0.0))
                    upstream = f"/api/history/{job_id}/frame?t={t:.3f}"
                self._proxy_media(upstream, "image/jpeg")
                return
            match = re.fullmatch(r"/media/([^/]+)/([^/]+)", path)
            if match:
                if self.command not in ("GET", "HEAD"):
                    self._send_error(405, "Method not allowed", "METHOD_NOT_ALLOWED")
                    return
                job_id, file_name = match.group(1), urllib.parse.unquote(match.group(2))
                if not JOB_ID_RE.match(job_id):
                    self._send_error(400, "Invalid job id", "INVALID_JOB_ID")
                    return
                if not FILE_RE.match(file_name):
                    self._send_error(400, "Invalid media file name", "INVALID_MEDIA_FILE")
                    return
                self._proxy_media(f"/api/history/{job_id}/files/{urllib.parse.quote(file_name)}")
                return
            if path in ("/", "/index.html"):
                self._send_static("index.html", "text/html; charset=utf-8")
                return
            if path.startswith("/static/"):
                name = path[len("/static/"):]
                if "/" in name or "\\" in name or name.startswith("."):
                    self._send_error(404, "Not found", "NOT_FOUND")
                    return
                mime = {"app.js": "text/javascript; charset=utf-8", "style.css": "text/css; charset=utf-8"}.get(name)
                if not mime:
                    self._send_error(404, "Not found", "NOT_FOUND")
                    return
                self._send_static(name, mime)
                return
            self._send_error(404, "Not found", "NOT_FOUND")

        def _send_static(self, name: str, content_type: str):
            if self.command not in ("GET", "HEAD"):
                self._send_error(405, "Method not allowed", "METHOD_NOT_ALLOWED")
                return
            target = (static_dir / name).resolve()
            if target.parent != static_dir.resolve() or not target.is_file():
                self._send_error(404, "Not found", "NOT_FOUND")
                return
            data = target.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-cache")
            self._security_headers()
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(data)

        def _write_sse(self, event_name: str, payload) -> None:
            data = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
            chunk = f"event: {event_name}\ndata: {data}\n\n".encode("utf-8")
            self.wfile.write(chunk)
            self.wfile.flush()

        def _write_sse_comment(self, text: str) -> None:
            self.wfile.write(f": {text}\n\n".encode("utf-8"))
            self.wfile.flush()

        def _sse_wait(self, seconds: float) -> bool:
            """Sleep up to *seconds*; return True when the SSE client disconnected."""
            deadline = time.monotonic() + max(0.0, seconds)
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                try:
                    readable, _, _ = select.select([self.connection], [], [], remaining)
                except (OSError, ValueError):
                    return True
                if not readable:
                    continue
                try:
                    data = self.connection.recv(1, socket.MSG_PEEK)
                except (BlockingIOError, InterruptedError):
                    continue
                except (OSError, ValueError):
                    return True
                if not data:
                    return True
                # Drain unexpected client bytes so select() does not spin.
                try:
                    self.connection.recv(256)
                except OSError:
                    return True

        def _serve_events(self, query: dict, job_id: str | None):
            interval = max(0.05, float(getattr(self.server, "sse_interval", SSE_POLL_INTERVAL)))
            keepalive = max(0.05, float(getattr(self.server, "sse_keepalive", SSE_KEEPALIVE_INTERVAL)))
            service.stream_opened()
            self._sse_started = True
            try:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache, no-store, must-revalidate")
                self.send_header("Connection", "keep-alive")
                self.send_header("X-Accel-Buffering", "no")
                self._security_headers()
                self.end_headers()
                self.wfile.write(b"retry: 2000\n\n")
                self.wfile.flush()

                overview = service.overview()
                jobs_body = None
                jobs_error = None
                try:
                    jobs_body = service.list_jobs(query)
                except ConsoleError as error:
                    jobs_error = error_event("jobs", error)
                detail = None
                detail_error = None
                if job_id:
                    try:
                        detail = service.job_detail(job_id)
                    except ConsoleError as error:
                        detail_error = error_event("detail", error, job_id)
                snapshot = {
                    "schema": SSE_EVENT_SCHEMA,
                    "type": "snapshot",
                    "generated_at": iso(now_utc()),
                    "selected_job_id": job_id,
                    "overview": overview,
                    "jobs": jobs_body,
                    "detail": detail,
                    "errors": [row for row in (jobs_error, detail_error) if row],
                }
                self._write_sse("snapshot", snapshot)
                last_write = time.monotonic()
                last_overview = event_fingerprint(overview)
                last_jobs = event_fingerprint(jobs_body) if jobs_body is not None else None
                last_detail = event_fingerprint(detail) if detail is not None else None
                last_jobs_error = event_fingerprint(jobs_error) if jobs_error else None
                last_detail_error = event_fingerprint(detail_error) if detail_error else None
                next_poll = time.monotonic() + interval

                while True:
                    now = time.monotonic()
                    wake_at = min(next_poll, last_write + keepalive)
                    if self._sse_wait(max(0.0, wake_at - now)):
                        break
                    now = time.monotonic()
                    wrote = False
                    if now >= next_poll:
                        overview = service.overview()
                        fingerprint = event_fingerprint(overview)
                        if fingerprint != last_overview:
                            self._write_sse("overview", overview)
                            last_overview = fingerprint
                            wrote = True

                        jobs_recovered = last_jobs_error is not None
                        try:
                            jobs_body = service.list_jobs(query)
                        except ConsoleError as error:
                            payload = error_event("jobs", error)
                            fingerprint = event_fingerprint(payload)
                            if fingerprint != last_jobs_error:
                                self._write_sse("console_error", payload)
                                last_jobs_error = fingerprint
                                wrote = True
                        else:
                            last_jobs_error = None
                            fingerprint = event_fingerprint(jobs_body)
                            if fingerprint != last_jobs or jobs_recovered:
                                self._write_sse("jobs", jobs_body)
                                last_jobs = fingerprint
                                wrote = True

                        if job_id:
                            detail_recovered = last_detail_error is not None
                            try:
                                detail = service.job_detail(job_id)
                            except ConsoleError as error:
                                payload = error_event("detail", error, job_id)
                                fingerprint = event_fingerprint(payload)
                                if fingerprint != last_detail_error:
                                    self._write_sse("console_error", payload)
                                    last_detail_error = fingerprint
                                    wrote = True
                            else:
                                last_detail_error = None
                                fingerprint = event_fingerprint(detail)
                                if fingerprint != last_detail or detail_recovered:
                                    self._write_sse("detail", detail)
                                    last_detail = fingerprint
                                    wrote = True
                        next_poll = time.monotonic() + interval

                    if wrote:
                        last_write = time.monotonic()
                    elif time.monotonic() - last_write >= keepalive:
                        self._write_sse_comment("keepalive")
                        last_write = time.monotonic()
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, TimeoutError, OSError):
                pass
            finally:
                service.stream_closed()
                self.close_connection = True

        def _proxy_media(self, upstream_path: str, fallback_type: str = "application/octet-stream"):
            headers = {}
            if self.headers.get("Range"):
                headers["Range"] = self.headers["Range"]
            try:
                response = service.riverfield.open_path(upstream_path, method="GET", headers=headers)
            except ConsoleError as error:
                self._send_error(error.status, error.message, error.code)
                return
            with response:
                status = response.status
                self.send_response(status)
                content_type = response.headers.get("Content-Type") or fallback_type
                self.send_header("Content-Type", content_type)
                for key in ("Content-Length", "Content-Range", "Accept-Ranges", "Last-Modified", "ETag"):
                    if response.headers.get(key):
                        self.send_header(key, response.headers[key])
                self.send_header("Cache-Control", "private, max-age=3600")
                self._security_headers()
                self.end_headers()
                if self.command == "HEAD":
                    return
                try:
                    while True:
                        chunk = response.read(65536)
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                except (BrokenPipeError, ConnectionResetError):
                    pass

        def _dispatch(self):
            if not self._host_ok():
                self._send_error(403, "Console accepts loopback Host headers only", "FORBIDDEN_HOST")
                return
            parsed = urllib.parse.urlsplit(self.path)
            try:
                self._route(parsed)
            except ConsoleError as error:
                if getattr(self, "_sse_started", False):
                    self.close_connection = True
                else:
                    self._send_error(error.status, error.message, error.code, error.details)
            except Exception as error:  # pragma: no cover - defensive boundary
                sys.stderr.write(f"[riverflash-console] internal error: {error!r}\n")
                if getattr(self, "_sse_started", False):
                    self.close_connection = True
                else:
                    self._send_error(500, "Internal console error", "INTERNAL_ERROR")

        def do_GET(self):
            self._dispatch()

        def do_HEAD(self):
            self._dispatch()

        def do_POST(self):
            self._dispatch()

    return Handler


def loopback_host(host: str) -> str:
    cleaned = host.strip().strip("[]")
    if cleaned == "localhost":
        return "127.0.0.1"
    try:
        address = ipaddress.ip_address(cleaned)
    except ValueError as error:
        raise SystemExit(f"RiverFlash Console requires a loopback host, got {host!r}") from error
    if not address.is_loopback:
        raise SystemExit(f"RiverFlash Console refuses to bind non-loopback address {host!r}")
    return str(address)


def create_server(host: str, port: int, riverfield_url: str, static_dir: Path = STATIC_DIR,
                  riverfield_out: str | None = None, sse_interval: float = SSE_POLL_INTERVAL,
                  sse_keepalive: float = SSE_KEEPALIVE_INTERVAL) -> ThreadingHTTPServer:
    bind_host = loopback_host(host)
    service = ConsoleService(riverfield_url, riverfield_out)
    server = ThreadingHTTPServer((bind_host, port), make_handler(service, static_dir))
    server.service = service
    server.sse_interval = sse_interval
    server.sse_keepalive = sse_keepalive
    return server


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="RiverFlash Console — local-only graphical job console")
    parser.add_argument("--host", default=os.environ.get("RIVERFIELD_CONSOLE_HOST", "127.0.0.1"),
                        help="Loopback bind address only (default 127.0.0.1)")
    parser.add_argument("--port", type=int, default=safe_int(os.environ.get("RIVERFIELD_CONSOLE_PORT"), 8790),
                        help="Local console HTTP port (default 8790)")
    parser.add_argument("--riverfield", default=os.environ.get("RIVERFIELD_URL", "http://127.0.0.1:3100"),
                        help="Local Riverfield HTTP API (default http://127.0.0.1:3100)")
    args = parser.parse_args(argv)
    server = create_server(args.host, args.port, args.riverfield)
    host, port = server.server_address[:2]
    print(f"RiverFlash Console {VERSION} on http://{host}:{port} → Riverfield {args.riverfield.rstrip('/')}")
    print("Local loopback only. Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
