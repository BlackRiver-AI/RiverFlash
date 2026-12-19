import http.client
import json
import sys
import threading
import time
import unittest
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import riverflash_console as console  # noqa: E402


JOB_ID = "20261218-203533463-d34e"
RUNNING_ID = "20261218-210000000-abcd"
RELAY_ID = "20261218-171921358-769c"
COMFY_ID = "20261218-203657722-9fb0"
LOG_TEXT = """[tela:progress] stage=encode_start step=0 steps=2 block=0 blocks=50 frames=73 width=864 height=480 stage_ms=0.000
[tela:progress] stage=encode_done step=0 steps=2 block=0 blocks=50 frames=73 width=864 height=480 stage_ms=7535.014
[tela:progress] stage=calibrate step=0 steps=0 block=0 blocks=50 frames=0 width=0 height=0 stage_ms=0.000
[tela:progress] stage=calibrate step=0 steps=0 block=5 blocks=50 frames=0 width=0 height=0 stage_ms=1050.034
[tela:progress] stage=sample_start step=0 steps=2 block=0 blocks=50 frames=73 width=864 height=480 stage_ms=0.000
[tela:progress] stage=block step=0 steps=2 block=50 blocks=50 frames=73 width=864 height=480 stage_ms=0.000
[tela:progress] stage=step_x0 step=1 steps=2 block=0 blocks=50 frames=73 width=864 height=480 stage_ms=0.000
[tela:progress] stage=decode_done step=0 steps=2 block=0 blocks=50 frames=73 width=864 height=480 stage_ms=225.203
[tela:progress] stage=done step=0 steps=2 block=0 blocks=50 frames=73 width=864 height=480 stage_ms=78682.030
[tela:perf] cuda_graph=ON(nodes=2350,replays=1) load=0.04s enc=7.54s dit=57.51s vae=0.23s total=78.68s peak_vram=22.09GiB
render · render · 3.0 s at 0.40 MP · 78.7 s (DiT 57.5 · encode 7.5 · decode 0.2 · other 13.4) · 25.9 s per output second · vae SolH3DWDHead
dwd_head loaded SolH3DWDHead layers=8 format=int8_convrot weights_mib=612.9
"""


def compiled_entry():
    return {
        "id": JOB_ID,
        "app": "h3-ref2va-riverflash",
        "status": "succeeded",
        "created": "2026-12-18T20:35:33.466Z",
        "started": "2026-12-18T20:35:35.553Z",
        "finished": "2026-12-18T20:36:55.362Z",
        "seconds": 79.8,
        "values": {"backend": "riverflash", "prompt": "compiled prompt text", "seed": 424242, "duration": 3},
        "inputs": [
            {"id": "image1", "type": "image", "file": "input-image1.png", "name": "ref1.png"},
            {"id": "image2", "type": "image", "file": "input-image2.png", "name": "ref2.png"},
        ],
        "outputs": [{"type": "video", "file": "out-01.mp4", "name": "out.mp4"}],
        "error": None,
        "compilation": {
            "schema": "riverfield-prompt-compilation-v1",
            "brief": "Elias waits on a rainy mountain platform and quietly says in English, \"I thought I'd never come back.\"",
            "brief_sha256": "a" * 64,
            "compiled_prompt": "subject_definitions: compiled H3 prompt",
            "compiled_prompt_sha256": "b" * 64,
            "compiler": {
                "id": "superprompt-h3", "implementation": "riverfield-superprompt-compiler", "version": "1.0.0",
                "guide_version": "ComfyUI-Riverfield-SuperPrompt v0.4.0 / V7 Production / pi-H3 1.5 DWD Control Center V7",
                "source": {"name": "ComfyUI-Riverfield-SuperPrompt", "version": "0.4.0",
                           "workflow": "V7 Production / pi-H3 1.5 DWD Control Center V7", "commit": "9c8b33a"},
                "mode": "ref2va", "native_guide_sha256": "c" * 64, "system_prompt_sha256": "d" * 64,
            },
            "model": {"id": "qwen3.8_27b_uncensored_heretic_w4a8_convrot_v2.safetensors",
                      "backend": "comfyui-prompt-enhancer-graph", "request_parameters": {"temperature": 0.7}},
            "references": [
                {"slot": "image1", "label": "Elias", "kind": "image", "order": 1, "sha256": "e" * 64, "bytes": 4532764},
                {"slot": "image2", "label": "Station", "kind": "image", "order": 2, "sha256": "f" * 64, "bytes": 6376748},
            ],
            "timing": {"compile_ms": 338910.9, "model_call_ms": 338908.5},
            "validation": {"valid": True, "dialogue_required": 1, "dialogue_found": 1},
            "normalization": {"guard_changed": [], "dialogue_attribution": []},
        },
        "receipt": {
            "schema": "riverfield-generation-receipt-v1", "engine": "riverflash", "backend": "riverflash-native",
            "profile": "h3-ref2va-dwd2step-spark", "engine_revision": "c827ff97905e2bd7b22d1dd7cd318e45d62cd7cb",
            "parameters": {"frames": 73, "seed": 424242, "duration": 3},
            "inputs": {"prompt_sha256": "b" * 64, "references": [{"slot": "image1", "sha256": "e" * 64}]},
            "timings": {
                "profile": "h3-ref2va-dwd2step-spark", "engine_kind": "h3-dwd",
                "stage_labels": {"dit_s": "H3 DWD pi-Flow sampling", "vae_s": "SolH3DWDHead direct decode",
                                 "enc_s": "H3 text + reference encode", "total_s": "H3 DWD total engine time"},
                "engine_perf": {"dit_s": 57.51, "vae_s": 0.23, "enc_s": 7.54, "total_s": 78.68},
                "queue_ms": 2087, "wall_ms": 79809,
            },
        },
        "duration_contract": {
            "schema": "riverfield-duration-contract-v1", "status": "ok", "semantics": "exact", "policy": "strict",
            "requested_seconds": 3, "actual_seconds": 3.042, "tolerance_seconds": 0.15, "coverage_ratio": 1.014,
            "message": "Requested 3.000 s; actual 3.042 s within tolerance 0.150 s.", "warning": None,
        },
    }


def relay_entry():
    return {
        "id": RELAY_ID, "app": "relayvsr-upscale", "status": "succeeded",
        "created": "2026-12-18T17:19:21.358Z", "started": "2026-12-18T17:24:27.795Z",
        "finished": "2026-12-18T17:24:28.892Z", "seconds": 1.097, "values": {"backend": "riverflash", "detail": 1, "seed": 43},
        "inputs": [{"id": "video", "type": "video", "file": "input-video.mp4", "name": "in.mp4"}],
        "outputs": [{"type": "video", "file": "out-01.mp4", "name": "out.mp4"}], "error": None,
        "receipt": {
            "backend": "riverflash-native", "profile": "relayvsr-upscale", "engine_revision": "c827ff97",
            "inputs": {"input": {"name": "in.mp4", "sha256": "1" * 64}},
            "parameters": {"factor": "x2", "detail": 1, "seed": 43},
            "timings": {
                "profile": "relayvsr-upscale", "engine_kind": "relayvsr",
                "stage_labels": {"dit_s": "RelayVSR DiT 1-step sampling", "vae_s": "RelayVSR Flash VAE decode",
                                 "enc_s": "Input/preprocess", "total_s": "RelayVSR total engine time"},
                "engine_perf": {"dit_s": 0.2, "vae_s": 0.1, "enc_s": 0, "total_s": 0.82},
                "wall_ms": 1097,
            },
        },
    }


def comfy_entry():
    return {
        "id": COMFY_ID, "app": "h3-ref2va-riverflash", "status": "succeeded",
        "created": "2026-12-18T20:36:57.730Z", "started": "2026-12-18T20:37:00.733Z",
        "finished": "2026-12-18T20:39:06.921Z", "seconds": 126.8,
        "values": {"backend": "comfyui", "prompt": "compiled prompt text"},
        "inputs": [{"id": "image1", "type": "image", "file": "input-image1.png", "name": "ref1.png"}],
        "outputs": [{"type": "video", "file": "out-01.mp4", "name": "out.mp4"}], "error": None,
        "receipt": {
            "backend": "comfyui", "profile": "h3-ref2va-dwd2step-spark",
            "parameters": {"selected_backend": "comfyui", "target_app": "h3-piflow-r2v", "prompt_sha256": "b" * 64},
            "timings": {"wall_ms": 126800},
        },
    }


def running_entry():
    return {
        "id": "20261218-210000000-abcd", "app": "h3-ref2va-riverflash", "status": "running",
        "created": "2026-12-18T19:00:00.000Z",
        "started": "2026-12-18T19:00:02.000Z", "finished": None,
        "values": {"backend": "riverflash", "prompt": "brief"},
        "outputs": [], "error": None,
        "progress": {"value": 0.5, "step": 1, "steps": 2, "node": "H3 DWD pi-Flow sampling"},
    }


PRODUCTION_ID = "20261219-101500000-prod1"


def production_entry():
    """One 60 s brief compiled once into four ordered 15 s native segments (362 frames each)."""
    segments = [
        {"index": i, "history_id": f"20261219-10150000{i:02d}-seg{i}", "file": "out-01.mp4",
         "prompt_sha256": str(i) * 64, "prompt_chars": 400 + i,
         "requested_segment_seconds": 15, "planned_frames": 362, "planned_seconds": 15.083333333333334,
         "actual_seconds": 15.083333333333334, "actual_frames": 362,
         "engine_revision": "c827ff97905e2bd7b22d1dd7cd318e45d62cd7cb", "status": "succeeded"}
        for i in (1, 2, 3, 4)
    ]
    return {
        "id": PRODUCTION_ID, "app": "h3-fl2va-riverflash", "status": "succeeded",
        "created": "2026-12-19T10:15:00.000Z", "started": "2026-12-19T10:15:02.000Z",
        "finished": "2026-12-19T10:26:00.000Z", "seconds": 658.0, "total": 660.0,
        "values": {"backend": "riverflash", "prompt": "One 60-second brief.", "duration": 60,
                   "superprompt": True, "segment_duration": 15, "segment_count": 4},
        "inputs": [],
        "outputs": [{"type": "video", "file": "out-01.mp4", "name": "final.mp4"}],
        "error": None,
        "render": {"riverFlashProduction": {
            "mode": "superprompt-multi-segment",
            "requested_total_seconds": 60, "episode_seconds": 60,
            "segment_requested_seconds": 15, "segment_frames": 362, "segment_seconds": 15.083333333333334,
            "segment_count": 4, "completed_segments": 4, "final_clip_remaining_seconds": 14.75,
            "assembled_frames": 1448, "assembled_seconds": 60.333333333333336,
            "assembly": {"mode": "concat-copy", "frames": 1448, "seconds": 60.333333333333336,
                         "width": 928, "height": 544, "fps": 24, "audio": True, "format": "mov,mp4,m4a,3gp,3g2,mj4"},
            "segments": segments,
        }},
        "compilation": {
            "schema": "riverfield-prompt-compilation-v1",
            "brief": "One 60-second brief.",
            "compiled_prompt": "segment one prompt",
            "compiled_prompt_sha256": "a" * 64,
            "compiled_prompts": ["segment one prompt", "segment two prompt", "segment three prompt", "segment four prompt"],
            "segments": [{"index": row["index"], "prompt_sha256": row["prompt_sha256"], "prompt_chars": row["prompt_chars"],
                          "requested_segment_seconds": 15, "planned_frames": 362, "planned_seconds": 15.083333333333334}
                         for row in segments],
            "timeline": {"requested_seconds": 60, "frame_count": 362, "fps": 24, "compiled_clip_seconds": 15.083333333333334,
                         "clip_count": 4, "expected_segments": 4, "episode_seconds": 60,
                         "segment_requested_seconds": 15, "segment_duration_seconds": 15.083333333333334,
                         "final_clip_remaining_seconds": 14.75, "assembled_frame_count": 1448,
                         "assembled_seconds": 60.333333333333336},
            "compiler": {"id": "superprompt-h3", "implementation": "riverfield-superprompt-compiler",
                         "version": "1.0.0", "mode": "t2va", "guide_node": 226},
            "model": {"id": "qwen3.8_27b_uncensored_heretic_w4a8_convrot_v2.safetensors",
                      "backend": "comfyui-prompt-enhancer-graph"},
            "timing": {"compile_ms": 338910.9, "model_call_ms": 338908.5},
        },
        "receipt": {
            "schema": "riverfield-generation-receipt-v1", "engine": "riverflash-native",
            "backend": "riverflash-native", "profile": "h3-fl2va-dwd2step-v8",
            "engine_revision": "c827ff97905e2bd7b22d1dd7cd318e45d62cd7cb",
            "production": {"mode": "superprompt-multi-segment", "superprompt_compilations": 1, "segment_count": 4},
            "inputs": {"brief_sha256": "b" * 64},
            "segments": [{"index": row["index"], "history_id": row["history_id"], "file": row["file"]} for row in segments],
            "output": {"file": "out-01.mp4", "history_id": PRODUCTION_ID},
            "timings": {"profile": "h3-fl2va-dwd2step-v8", "engine_kind": "h3-dwd",
                        "superprompt_compile_ms": 338910.9, "wall_ms": 658000},
        },
        "duration_contract": {"schema": "riverfield-duration-contract-v1", "status": "ok", "semantics": "exact",
                              "policy": "strict", "requested_seconds": 60, "actual_seconds": 60.333333333333336,
                              "tolerance_seconds": 0.15, "message": "production plan assembled"},
    }


def read_sse_event(response):
    """Read one SSE event or keepalive comment from an http.client response."""
    event = None
    data = []
    while True:
        raw = response.readline()
        if not raw:
            return None, None
        line = raw.decode("utf-8", "replace").rstrip("\r\n")
        if line == "":
            if event is not None or data:
                payload = json.loads("\n".join(data)) if data else None
                return event, payload
            continue
        if line.startswith(":"):
            return "__comment__", line
        if line.startswith("event:"):
            event = line.split(":", 1)[1].strip()
        elif line.startswith("data:"):
            data.append(line.split(":", 1)[1].lstrip())
        # retry: and other fields are ignored


def wait_active_streams(service, expected=0, timeout=3.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if service.active_streams() == expected:
            return True
        time.sleep(0.02)
    return service.active_streams() == expected


class StubRiverfield(BaseHTTPRequestHandler):
    entries = [running_entry(), compiled_entry(), relay_entry(), comfy_entry()]
    canceled = []
    saw_log_request = False

    def log_message(self, *args):
        pass

    def _json(self, status, body):
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path = self.path.split("?")[0]
        if path == "/api/gpu":
            return self._json(200, {
                "worker_health": "ok", "scheduler_busy": False, "inference_blocked": None, "running": 1,
                "pressure": {"level": "ok", "sustained": False, "reasons": [], "samples": 20,
                             "ramAvailableMb": 102400.0, "gttUsedMb": 2000.0, "gttTotalMb": 114688.0},
            })
        if path == "/api/history":
            return self._json(200, {"entries": self.entries})
        if path.startswith("/api/history/") and path.endswith("/log"):
            job_id = path.split("/")[3]
            if job_id == JOB_ID:
                StubRiverfield.saw_log_request = True
                return self._json(200, {"run_id": job_id, "available": True, "file": "riverflash.log",
                                        "bytes": len(LOG_TEXT), "text": LOG_TEXT, "truncated": False})
            return self._json(200, {"run_id": job_id, "available": False, "reason": "No RiverFlash engine log is recorded for this run."})
        if path.startswith("/api/history/") and path.endswith("/media-metadata"):
            return self._json(200, {"width": 864, "height": 480, "fps": 24, "duration": 3.041667, "audio": True})
        if path.startswith("/api/history/") and "/files/" in path:
            file_name = urllib.parse.unquote(path.rsplit("/", 1)[-1])
            if file_name == "out-01.mp4":
                data = b"0123456789abcdef"
                ranged = self.headers.get("Range") == "bytes=4-7"
                self.send_response(206 if ranged else 200)
                self.send_header("Content-Type", "video/mp4")
                self.send_header("Accept-Ranges", "bytes")
                if ranged:
                    self.send_header("Content-Range", "bytes 4-7/16")
                    self.send_header("Content-Length", "4")
                    self.end_headers()
                    self.wfile.write(data[4:8])
                else:
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                return
            return self._json(404, {"error": "unknown file"})
        if path.startswith("/api/history/"):
            job_id = path.split("/")[3]
            entry = next((row for row in self.entries if row["id"] == job_id), None)
            if entry:
                return self._json(200, entry)
            return self._json(404, {"error": "unknown run"})
        return self._json(404, {"error": "unexpected " + path})

    def do_POST(self):
        path = self.path.split("?")[0]
        if path.startswith("/api/history/") and path.endswith("/cancel"):
            job_id = path.split("/")[3]
            StubRiverfield.canceled.append(job_id)
            return self._json(200, {"canceled": True})
        return self._json(404, {"error": "unexpected post " + path})

    def do_HEAD(self):
        path = self.path.split("?")[0]
        if path.startswith("/api/history/") and "/files/" in path:
            self.send_response(200)
            self.send_header("Content-Type", "video/mp4")
            self.send_header("Content-Length", "16")
            self.end_headers()
            return
        return self._json(404, {"error": "not found"})


class ConsoleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        StubRiverfield.entries = [running_entry(), compiled_entry(), relay_entry(), comfy_entry()]
        cls.river = ThreadingHTTPServer(("127.0.0.1", 0), StubRiverfield)
        cls.river_port = cls.river.server_address[1]
        cls.river_thread = threading.Thread(target=cls.river.serve_forever, daemon=True)
        cls.river_thread.start()
        cls.console = console.create_server("127.0.0.1", 0, f"http://127.0.0.1:{cls.river_port}")
        cls.console_port = cls.console.server_address[1]
        cls.console_thread = threading.Thread(target=cls.console.serve_forever, daemon=True)
        cls.console_thread.start()
        cls.base = f"http://127.0.0.1:{cls.console_port}"

    @classmethod
    def tearDownClass(cls):
        cls.console.shutdown()
        cls.console.server_close()
        cls.river.shutdown()
        cls.river.server_close()

    def get_json(self, path):
        with urllib.request.urlopen(self.base + path) as response:
            return json.loads(response.read().decode())

    def test_parse_riverflash_log_structures_stage_progress_and_perf(self):
        parsed = console.parse_riverflash_log(LOG_TEXT)
        self.assertEqual(parsed["latest_progress"]["stage"], "done")
        self.assertEqual(parsed["latest_progress"]["stage_ms"], 78682.03)
        self.assertEqual(parsed["perf"]["dit"], "57.51s")
        stages = [row["stage"] for row in parsed["progress_events"]]
        self.assertEqual(stages[0], "encode_start")
        self.assertIn("sample_start", stages)
        self.assertIn("step_x0", stages)
        self.assertEqual(stages[-1], "done")
        self.assertTrue(any(event["kind"] == "perf" for event in parsed["events"]))
        self.assertTrue(any(event["kind"] == "engine" for event in parsed["events"]))

    def test_chained_h3_and_relayvsr_timings_are_labelled_separately(self):
        entry = {
            "app": "h3-ref2va-riverflash",
            "values": {"backend": "riverflash"},
            "receipt": {
                "profile": "h3-ref2va-dwd2step-spark",
                "timings": {
                    "engine_perf_runs": [
                        {"dit_s": 245.84, "vae_s": 0.95, "enc_s": 6.6, "total_s": 271.51},
                        {"dit_s": 30.25, "vae_s": 57.08, "enc_s": 0.01, "total_s": 87.87},
                    ],
                },
            },
        }
        stages = console.stage_timings(entry, console.classify_job(entry))["stages"]
        h3 = [stage for stage in stages if stage.get("group") == "H3 DWD"]
        relay = [stage for stage in stages if stage.get("group") == "RelayVSR"]
        self.assertEqual(len(h3), 4)
        self.assertEqual(len(relay), 4)
        self.assertIn("H3 DWD pi-Flow sampling", {s["label"] for s in h3})
        self.assertIn("H3 text + reference encode", {s["label"] for s in h3})
        self.assertIn("RelayVSR DiT 1-step sampling", {s["label"] for s in relay})
        self.assertIn("RelayVSR Flash VAE decode", {s["label"] for s in relay})
        self.assertTrue(all(stage.get("engine_kind") in ("h3-dwd", "relayvsr") for stage in stages))

    def test_superprompt_production_exposes_plan_segments_progress_and_compile_timing(self):
        entry = production_entry()
        normalized = console.normalize_job(entry)
        self.assertTrue(normalized["superprompt_enabled"])
        self.assertEqual(normalized["total_duration_seconds"], 60)
        self.assertEqual(normalized["segment_duration_seconds"], 15)
        self.assertEqual(normalized["segment_count"], 4)
        self.assertEqual(normalized["superprompt_compile_ms"], 338910.9)
        production = normalized["riverflash_production"]
        self.assertEqual(production["segment_progress"], "Segment 4/4")
        self.assertEqual(len(production["segments"]), 4)
        self.assertEqual(production["segments"][0]["actual_frames"], 362)
        self.assertEqual(production["segments"][3]["history_id"], "20261219-1015000004-seg4")
        self.assertTrue(production["assembly"]["audio"])
        self.assertAlmostEqual(production["assembled_seconds"], 1448 / 24)
        stages = console.stage_timings(entry, console.classify_job(entry))["stages"]
        keys = [row["key"] for row in stages]
        self.assertIn("superprompt_compile_ms", keys)
        self.assertIn("wall_ms", keys)
        # A plain single-clip compiled run keeps its previous shape: no production panel data.
        plain = console.normalize_job(compiled_entry())
        self.assertFalse(plain["superprompt_enabled"])
        self.assertIsNone(plain["riverflash_production"])
        self.assertIsNone(plain["segment_count"])

    def test_normalize_job_survives_incomplete_compilation_child_and_legacy_records(self):
        # A canceled/aborted compile stores a failure record WITHOUT timing: the whole job list
        # must not 500 (this crashed the console on the first real production).
        canceled = compiled_entry()
        canceled["id"] = "20261219-024248195-4f79"
        canceled["status"] = "canceled"
        canceled["compilation"] = {
            "schema": "riverfield-prompt-compilation-v1", "status": "failed",
            "error": "This operation was aborted", "brief": "a brief",
            "compiler_implementation": "riverfield-superprompt-compiler", "compiler_version": "1.0.0",
            "compiler_model": "qwen3.8_27b_uncensored_heretic_w4a8_convrot_v2.safetensors", "mode": "t2va",
        }
        canceled["receipt"] = {}
        canceled["duration_contract"] = None
        normalized = console.normalize_job(canceled)
        self.assertTrue(normalized["compilation_available"])
        self.assertIsNone(normalized["superprompt_compile_ms"])
        self.assertEqual(normalized["compiler_model"],
                         "qwen3.8_27b_uncensored_heretic_w4a8_convrot_v2.safetensors")
        self.assertIsNone(normalized["duration_status"])
        stages = console.stage_timings(canceled, console.classify_job(canceled))
        self.assertEqual(stages["stages"], [])

        # A running compilation without any timing yet must also normalize safely.
        running = compiled_entry()
        running["id"] = "20261219-024330795-1616"
        running["status"] = "running"
        running["compilation"] = {"schema": "riverfield-prompt-compilation-v1", "status": "running",
                                   "brief": "a brief", "model": None, "compiler": None}
        running["receipt"] = None
        running["outputs"] = []
        running["duration_contract"] = None
        running["progress"] = {"value": 0.2, "step": 0, "steps": 1, "node": "Compiling H3 production brief (SuperPrompt)"}
        normalized = console.normalize_job(running)
        self.assertIsNone(normalized["superprompt_compile_ms"])
        self.assertIsNone(normalized["compiler_model"])

        # A child segment job: native receipt + segment lineage + segment render meta.
        child = compiled_entry()
        child["id"] = "20261219-113612357-8966"
        child["values"] = {"backend": "riverflash", "prompt": "segment prompt", "duration": 15,
                           "superprompt": False, "segment_count": 4}
        child["render"] = {"riverFlashSegment": {"index": 1, "of": 4, "parent": production_entry()["id"]}}
        child["receipt"] = {"schema": "riverfield-generation-receipt-v1", "engine": "riverflash",
                            "backend": "riverflash-native", "profile": "h3-fl2va-dwd2step-v8",
                            "engine_revision": "c827ff97", "inputs": {"prompt_sha256": "b" * 64},
                            "parameters": {"frames": 362, "seed": 42},
                            "timings": {"profile": "h3-fl2va-dwd2step-v8", "engine_kind": "h3-dwd",
                                        "stage_labels": {}}}
        normalized = console.normalize_job(child)
        self.assertEqual(normalized["status"], "succeeded")
        self.assertFalse(normalized["superprompt_enabled"])
        self.assertIsNone(normalized["riverflash_production"])
        self.assertEqual(normalized["segment_count"], 4)
        stages = console.stage_timings(child, console.classify_job(child))
        self.assertEqual(stages["stages"], [])  # a child receipt without perf rows yields none
        child_receipt = dict(child["receipt"])
        child_receipt["timings"] = dict(child["receipt"]["timings"])
        child_receipt["timings"]["superprompt_compile_ms"] = 1234.5
        child_receipt["timings"]["wall_ms"] = 900000
        child["receipt"] = child_receipt
        stages = console.stage_timings(child, console.classify_job(child))
        self.assertEqual([row["key"] for row in stages["stages"]], ["superprompt_compile_ms", "wall_ms"])

        # A legacy entry (no render, no compilation, no receipt) still normalizes.
        legacy = {"id": "20261218-120000000-abcd", "app": "h3-ref2va-riverflash", "status": "succeeded",
                  "created": "2026-12-18T12:00:00.000Z", "started": None, "finished": None,
                  "values": {}, "inputs": [], "outputs": [], "error": None}
        normalized = console.normalize_job(legacy)
        self.assertFalse(normalized["superprompt_enabled"])
        self.assertIsNone(normalized["riverflash_production"])
        self.assertIsNone(normalized["superprompt_compile_ms"])

    def test_loopback_only_binding(self):
        self.assertEqual(console.loopback_host("localhost"), "127.0.0.1")
        self.assertEqual(console.loopback_host("127.0.0.1"), "127.0.0.1")
        with self.assertRaises(SystemExit):
            console.loopback_host("0.0.0.0")
        with self.assertRaises(SystemExit):
            console.loopback_host("192.168.1.10")

    def test_overview_has_live_jobs_and_explicit_unavailable_metrics(self):
        overview = self.get_json("/api/overview")
        self.assertTrue(overview["connected"])
        self.assertEqual(overview["summary"]["active_jobs"], 1)
        self.assertTrue(overview["metrics"]["pressure"]["available"])
        self.assertEqual(overview["metrics"]["gtt"]["percent"], 1.7)
        self.assertFalse(overview["metrics"]["gpu_utilization"]["available"])
        self.assertIn("not live GPU utilization", overview["metrics"]["gpu_utilization"]["reason"])
        self.assertFalse(overview["metrics"]["disk"]["available"])
        active = overview["active_jobs"][0]
        self.assertEqual(active["id"], "20261218-210000000-abcd")
        self.assertEqual(active["progress"]["percent"], 50.0)
        self.assertTrue(active["eta"]["available"])
        self.assertGreater(active["eta"]["seconds"], 0)

    def test_jobs_list_filters_by_engine_and_status(self):
        relay = self.get_json("/api/jobs?engine=relayvsr")
        self.assertEqual(relay["count"], 1)
        self.assertEqual(relay["jobs"][0]["id"], RELAY_ID)
        self.assertEqual(relay["jobs"][0]["engine_kind"], "relayvsr")
        active = self.get_json("/api/jobs?status=active")
        self.assertEqual(active["count"], 1)
        self.assertEqual(active["jobs"][0]["status"], "running")
        comfy = self.get_json("/api/jobs?engine=h3-comfyui")
        self.assertEqual(comfy["jobs"][0]["id"], COMFY_ID)

    def test_detail_exposes_brief_compiled_prompt_compiler_refs_settings_receipt_logs_media(self):
        detail = self.get_json(f"/api/jobs/{JOB_ID}")
        self.assertEqual(detail["prompt_source"], "mandatory_superprompt_compiler")
        self.assertIn("Elias waits", detail["brief"])
        self.assertIn("subject_definitions: compiled H3 prompt", detail["compiled_prompt"])
        self.assertEqual(detail["compiler"]["id"], "superprompt-h3")
        self.assertEqual(detail["compiler"]["version"], "1.0.0")
        self.assertEqual(detail["compiler_model"]["id"], "qwen3.8_27b_uncensored_heretic_w4a8_convrot_v2.safetensors")
        self.assertEqual([ref["slot"] for ref in detail["references"]], ["image1", "image2"])
        self.assertEqual(detail["references"][0]["url"], f"/media/{JOB_ID}/input-image1.png")
        self.assertEqual(detail["references"][1]["sha256"], "f" * 64)
        self.assertEqual(detail["settings"]["seed"], 424242)
        self.assertNotIn("prompt", detail["settings"])
        self.assertEqual(detail["duration_contract"]["status"], "ok")
        self.assertEqual(detail["receipt"]["backend"], "riverflash-native")
        self.assertTrue(detail["logs"]["available"])
        self.assertEqual(detail["logs"]["latest_progress"]["stage"], "done")
        self.assertEqual(detail["logs"]["perf"]["total"], "78.68s")
        self.assertEqual(detail["timings"]["engine_kind"], "h3-dwd")
        labels = {row["key"]: row["label"] for row in detail["timings"]["stages"]}
        self.assertEqual(labels["dit_s"], "H3 DWD pi-Flow sampling")
        self.assertEqual(labels["vae_s"], "SolH3DWDHead direct decode")
        self.assertEqual(detail["media"][0]["url"], f"/media/{JOB_ID}/out-01.mp4")
        self.assertEqual(detail["media_metadata"]["width"], 864)

    def test_relayvsr_and_comfyui_are_distinguished(self):
        relay = self.get_json(f"/api/jobs/{RELAY_ID}")
        self.assertEqual(relay["job"]["engine_kind"], "relayvsr")
        labels = {row["key"]: row["label"] for row in relay["timings"]["stages"]}
        self.assertEqual(labels["dit_s"], "RelayVSR DiT 1-step sampling")
        self.assertEqual(labels["vae_s"], "RelayVSR Flash VAE decode")
        self.assertEqual(labels["enc_s"], "Input/preprocess")
        comfy = self.get_json(f"/api/jobs/{COMFY_ID}")
        self.assertEqual(comfy["job"]["engine_kind"], "h3-comfyui")
        self.assertFalse(comfy["logs"]["available"])
        self.assertIn("No RiverFlash engine log", comfy["logs"]["reason"])
        self.assertEqual(comfy["prompt_source"], "direct_workflow_prompt")

    def test_cancel_goes_through_riverfield_scheduler_and_rejects_cross_origin(self):
        StubRiverfield.canceled.clear()
        request = urllib.request.Request(self.base + f"/api/jobs/{JOB_ID}/cancel", data=b"{}",
                                         headers={"Content-Type": "application/json", "Origin": self.base}, method="POST")
        with urllib.request.urlopen(request) as response:
            body = json.loads(response.read().decode())
        self.assertTrue(body["cancel_requested"])
        self.assertEqual(StubRiverfield.canceled, [JOB_ID])
        cross = urllib.request.Request(self.base + f"/api/jobs/{JOB_ID}/cancel", data=b"{}",
                                       headers={"Content-Type": "application/json", "Origin": "https://evil.example"}, method="POST")
        with self.assertRaises(urllib.error.HTTPError) as context:
            urllib.request.urlopen(cross)
        self.assertEqual(context.exception.code, 403)

    def test_media_proxy_streams_ranges_and_rejects_invalid_paths(self):
        request = urllib.request.Request(self.base + f"/media/{JOB_ID}/out-01.mp4", headers={"Range": "bytes=4-7"})
        with urllib.request.urlopen(request) as response:
            self.assertEqual(response.status, 206)
            self.assertEqual(response.read(), b"4567")
            self.assertEqual(response.headers.get("Content-Range"), "bytes 4-7/16")
            self.assertEqual(response.headers.get("Content-Type"), "video/mp4")
        for path, expected in [
            ("/media/not-an-id/out-01.mp4", 400),
            (f"/media/{JOB_ID}/%2e%2e%2fsecret.txt", 400),
            ("/api/jobs/bad", 400),
            ("/static/../riverflash_console.py", 404),
            ("/api/unknown", 404),
        ]:
            with self.assertRaises(urllib.error.HTTPError) as context:
                urllib.request.urlopen(self.base + path)
            self.assertEqual(context.exception.code, expected, path)

    def test_non_loopback_host_header_is_rejected(self):
        # Send a request with a non-loopback Host header directly over the local socket.
        import http.client
        connection = http.client.HTTPConnection("127.0.0.1", self.console_port)
        connection.request("GET", "/api/health", headers={"Host": "evil.example"})
        response = connection.getresponse()
        self.assertEqual(response.status, 403)
        body = json.loads(response.read().decode())
        self.assertEqual(body["code"], "FORBIDDEN_HOST")
        connection.close()

    def test_static_ui_is_served_with_security_headers(self):
        with urllib.request.urlopen(self.base + "/") as response:
            html = response.read().decode()
        self.assertIn("RiverFlash Console", html)
        self.assertIn("default-src 'self'", response.headers.get("Content-Security-Policy", ""))
        with urllib.request.urlopen(self.base + "/static/app.js") as response:
            script = response.read().decode()
        self.assertIn("Cancel via scheduler", script)
        self.assertIn("compiled-box", script)

    def test_sse_snapshot_headers_payload_and_disconnect_cleanup(self):
        connection = http.client.HTTPConnection("127.0.0.1", self.console_port, timeout=5)
        connection.request("GET", f"/api/events?job={JOB_ID}&status=all&engine=all")
        response = connection.getresponse()
        try:
            self.assertEqual(response.status, 200)
            self.assertTrue(response.headers.get("Content-Type", "").startswith("text/event-stream"))
            self.assertIn("no-cache", response.headers.get("Cache-Control", ""))
            self.assertIn("keep-alive", response.headers.get("Connection", "").lower())
            self.assertEqual(response.headers.get("X-Content-Type-Options"), "nosniff")
            self.assertEqual(response.headers.get("X-Frame-Options"), "DENY")
            self.assertIn("connect-src 'self'", response.headers.get("Content-Security-Policy", ""))
            self.assertGreaterEqual(self.console.service.active_streams(), 1)
            event, payload = read_sse_event(response)
            self.assertEqual(event, "snapshot")
            self.assertEqual(payload["schema"], "riverflash-console-events-v1")
            self.assertEqual(payload["type"], "snapshot")
            self.assertEqual(payload["selected_job_id"], JOB_ID)
            self.assertEqual(payload["overview"]["schema"], "riverflash-console-overview-v1")
            self.assertTrue(payload["overview"]["connected"])
            self.assertIn("metrics", payload["overview"])
            self.assertEqual(payload["jobs"]["schema"], "riverflash-console-jobs-v1")
            self.assertGreaterEqual(payload["jobs"]["count"], 1)
            self.assertEqual(payload["detail"]["job"]["id"], JOB_ID)
            self.assertTrue(payload["detail"]["logs"]["available"])
            self.assertEqual(payload["detail"]["logs"]["latest_progress"]["stage"], "done")
            self.assertEqual(payload["detail"]["media"][0]["url"], f"/media/{JOB_ID}/out-01.mp4")
            self.assertEqual(payload["errors"], [])
        finally:
            response.close()
            connection.close()
        self.assertTrue(wait_active_streams(self.console.service))

    def test_sse_keepalive_and_incremental_events(self):
        server = console.create_server(
            "127.0.0.1", 0, f"http://127.0.0.1:{self.river_port}",
            sse_interval=0.1, sse_keepalive=0.25,
        )
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        connection = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        original_entries = StubRiverfield.entries
        try:
            StubRiverfield.entries = [running_entry(), compiled_entry()]
            connection.request("GET", f"/api/events?job={RUNNING_ID}")
            response = connection.getresponse()
            try:
                self.assertEqual(response.status, 200)
                event, payload = read_sse_event(response)
                self.assertEqual(event, "snapshot")
                self.assertEqual(payload["selected_job_id"], RUNNING_ID)
                self.assertEqual(payload["detail"]["job"]["id"], RUNNING_ID)
                # Mutate the upstream job to force incremental overview/jobs/detail events.
                running = next(row for row in StubRiverfield.entries if row["id"] == RUNNING_ID)
                running["progress"] = {"value": 0.75, "step": 2, "steps": 2, "node": "Step 2"}
                seen = {}
                deadline = time.monotonic() + 4.0
                while time.monotonic() < deadline and len(seen) < 3:
                    event, payload = read_sse_event(response)
                    if event == "overview":
                        active = payload.get("active_jobs") or []
                        if active and active[0].get("progress", {}).get("percent") == 75.0:
                            seen["overview"] = payload
                    elif event == "jobs":
                        row = next((j for j in payload.get("jobs", []) if j.get("id") == RUNNING_ID), None)
                        if row and row.get("progress", {}).get("percent") == 75.0:
                            seen["jobs"] = payload
                    elif event == "detail":
                        if payload.get("job", {}).get("progress", {}).get("percent") == 75.0:
                            self.assertIn("logs", payload)
                            seen["detail"] = payload
                self.assertEqual(set(seen), {"overview", "jobs", "detail"})
            finally:
                response.close()
                connection.close()
            self.assertTrue(wait_active_streams(server.service))
        finally:
            connection.close()
            server.shutdown()
            server.server_close()
            StubRiverfield.entries = original_entries

    def test_sse_keeps_streaming_keepalive_comments(self):
        server = console.create_server(
            "127.0.0.1", 0, f"http://127.0.0.1:{self.river_port}",
            sse_interval=5.0, sse_keepalive=0.05,
        )
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        connection = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        try:
            connection.request("GET", "/api/events")
            response = connection.getresponse()
            try:
                self.assertEqual(response.status, 200)
                event, payload = read_sse_event(response)
                self.assertEqual(event, "snapshot")
                self.assertIsNone(payload["selected_job_id"])
                comment = None
                deadline = time.monotonic() + 2.0
                while time.monotonic() < deadline:
                    event, payload = read_sse_event(response)
                    if event == "__comment__":
                        comment = payload
                        break
                self.assertEqual(comment, ": keepalive")
            finally:
                response.close()
                connection.close()
            self.assertTrue(wait_active_streams(server.service))
        finally:
            connection.close()
            server.shutdown()
            server.server_close()

    def test_sse_route_rejects_non_loopback_host_invalid_job_and_wrong_method(self):
        connection = http.client.HTTPConnection("127.0.0.1", self.console_port, timeout=5)
        connection.request("GET", "/api/events", headers={"Host": "evil.example"})
        response = connection.getresponse()
        self.assertEqual(response.status, 403)
        body = json.loads(response.read().decode())
        self.assertEqual(body["code"], "FORBIDDEN_HOST")
        connection.close()
        for path in (f"/api/events?job=bad", "/events?job=not-valid"):
            with self.assertRaises(urllib.error.HTTPError) as context:
                urllib.request.urlopen(self.base + path)
            self.assertEqual(context.exception.code, 400, path)
            self.assertEqual(json.loads(context.exception.read().decode())["code"], "INVALID_JOB_ID")
        request = urllib.request.Request(self.base + "/api/events", data=b"{}", method="POST")
        with self.assertRaises(urllib.error.HTTPError) as context:
            urllib.request.urlopen(request)
        self.assertEqual(context.exception.code, 405)

    def test_static_js_uses_sse_incremental_dom_and_persistent_media(self):
        with urllib.request.urlopen(self.base + "/static/app.js") as response:
            script = response.read().decode()
        self.assertIn("new EventSource", script)
        self.assertIn("/api/events", script)
        self.assertIn("scheduleReconnect", script)
        self.assertIn("startFallbackPolling", script)
        self.assertIn("refreshIncremental", script)
        self.assertIn("console_error", script)
        self.assertNotIn("setInterval", script)
        self.assertNotIn("innerHTML", script)
        self.assertNotIn("insertAdjacentHTML", script)
        self.assertIn("reconcileKeyed", script)
        self.assertIn("metricKey", script)
        self.assertIn("data-media-slot", script)
        self.assertIn("mediaCache", script)
        self.assertIn("mediaState", script)
        self.assertIn("rememberMediaState", script)
        self.assertIn("restoreMediaState", script)
        self.assertIn("pauseMediaElement", script)
        self.assertIn("preserveScroll", script)
        self.assertIn("setTab", script)
        self.assertIn("h(\"video\"", script)
        self.assertIn("h(\"audio\"", script)


if __name__ == "__main__":
    unittest.main(verbosity=2)
