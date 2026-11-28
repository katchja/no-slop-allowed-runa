"""Trace_Writer (Requirement 17).

Steps are recorded through a context manager. After every step the partial
trace is flushed with an atomic write to artifacts/traces.partial.json inside
the run staging directory. The published traces.json is written by
history.publish() only when the Run finishes.
"""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from . import config
from .util import Redactor, atomic_write_json, clip_obj, iso_utc, utc_now

REQUIRED_TOP = ("brief", "output_video", "started_at", "finished_at", "steps")
REQUIRED_STEP = ("id", "name", "model", "inputs", "prompt", "tool_calls", "outputs", "duration_ms")


class StepRecorder:
    def __init__(self, trace: "Trace", step_id: str, name: str, model: Optional[str],
                 inputs: Optional[Dict[str, Any]], prompt: Optional[str]):
        self.trace = trace
        self.id = step_id
        self.name = name
        self.model = model
        self.inputs = inputs or {}
        self.prompt = prompt
        self.tool_calls: List[Dict[str, Any]] = []
        self.outputs: Any = {}
        self.error: Optional[str] = None
        self.started_at = iso_utc()
        self._t0 = time.monotonic()
        self._lock = threading.Lock()

    # -- recording ---------------------------------------------------------
    def tool_call(self, tool: str, arguments: Any, result: Any) -> None:
        red = self.trace.redactor
        entry = {
            "tool": tool,
            "arguments": clip_obj(red.obj(arguments), config.TOOL_RESULT_CHAR_LIMIT),
            "result": clip_obj(red.obj(result), config.TOOL_RESULT_CHAR_LIMIT),
        }
        with self._lock:
            self.tool_calls.append(entry)

    def set_prompt(self, prompt: str) -> None:
        self.prompt = prompt

    def set_model(self, model: Optional[str]) -> None:
        self.model = model

    def set_outputs(self, outputs: Any) -> None:
        self.outputs = outputs

    def fail(self, message: str) -> None:
        self.error = message

    # -- context manager ---------------------------------------------------
    def __enter__(self) -> "StepRecorder":
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        if exc is not None and self.error is None:
            self.error = "%s: %s" % (exc_type.__name__, exc)
        self.trace._finish_step(self)
        return False


class Trace:
    def __init__(self, run_dir: Path, brief_path: str, run_id: str, seed: int, redactor: Redactor):
        self.run_dir = Path(run_dir)
        self.artifacts_dir = self.run_dir / "artifacts"
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        self.redactor = redactor
        self.started_dt = utc_now()
        self.started_at = iso_utc(self.started_dt)
        self.brief = brief_path
        self.steps: List[Dict[str, Any]] = []
        self.extra: Dict[str, Any] = {
            "run_id": run_id,
            "run_seed": seed,
            "run_status": "running",
            "source_status": None,
            "creative_angle": None,
            "design_system": None,
            "quality_status": None,
            "fallbacks_used": [],
            "blocked_claims": [],
            "model_registry": None,
        }
        self.output_video: Optional[str] = None
        self.finished_at: Optional[str] = None
        self.failure: Optional[Dict[str, Any]] = None
        self._lock = threading.Lock()

    # -- steps -------------------------------------------------------------
    def step(self, step_id: str, name: str, model: Optional[str] = None,
             inputs: Optional[Dict[str, Any]] = None, prompt: Optional[str] = None) -> StepRecorder:
        return StepRecorder(self, step_id, name, model, inputs, prompt)

    def _finish_step(self, rec: StepRecorder) -> None:
        duration_ms = int((time.monotonic() - rec._t0) * 1000)
        outputs = self._spill(rec.id, self.redactor.obj(rec.outputs))
        entry: Dict[str, Any] = {
            "id": rec.id,
            "name": rec.name,
            "model": rec.model,
            "inputs": clip_obj(self.redactor.obj(rec.inputs), 6000),
            "prompt": self.redactor.text(rec.prompt) if isinstance(rec.prompt, str) else rec.prompt,
            "tool_calls": rec.tool_calls,
            "outputs": outputs,
            "duration_ms": duration_ms,
            "started_at": rec.started_at,
        }
        if rec.error:
            entry["error"] = self.redactor.text(rec.error)
        with self._lock:
            self.steps.append(entry)
        self.flush_partial()

    def _spill(self, step_id: str, outputs: Any) -> Any:
        """Outputs above 20 KB go to the Artifacts_Directory, referenced by relative path."""
        try:
            blob = json.dumps(outputs, ensure_ascii=False, default=str)
        except (TypeError, ValueError):
            blob = json.dumps(str(outputs))
        if len(blob.encode("utf-8")) <= config.TRACE_INLINE_LIMIT_BYTES:
            return outputs
        safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in step_id)
        target = self.artifacts_dir / ("%s.outputs.json" % safe)
        atomic_write_json(target, outputs)
        return {"$ref": "artifacts/%s" % target.name, "bytes": len(blob.encode("utf-8"))}

    # -- run-level fields -------------------------------------------------
    def set(self, **fields: Any) -> None:
        with self._lock:
            for key, value in fields.items():
                self.extra[key] = value

    def add_fallback(self, name: str, detail: str = "") -> None:
        with self._lock:
            self.extra["fallbacks_used"].append({"fallback": name, "detail": detail})

    # -- serialisation -----------------------------------------------------
    def document(self, run_status: Optional[str] = None) -> Dict[str, Any]:
        with self._lock:
            doc: Dict[str, Any] = {
                "brief": self.brief,
                "output_video": self.output_video,
                "started_at": self.started_at,
                "finished_at": self.finished_at or iso_utc(),
                "steps": list(self.steps),
            }
            doc.update(json.loads(json.dumps(self.extra, default=str)))
            if run_status:
                doc["run_status"] = run_status
            if self.failure:
                doc["failure"] = self.failure
        return self.redactor.obj(doc)

    def flush_partial(self) -> None:
        try:
            atomic_write_json(self.artifacts_dir / "traces.partial.json", self.document())
        except OSError:
            pass


def validate_trace_document(doc: Any) -> List[str]:
    """Returns a list of problems. An empty list means the shape is valid."""
    problems: List[str] = []
    if not isinstance(doc, dict):
        return ["trace is not a JSON object"]
    for key in REQUIRED_TOP:
        if key not in doc:
            problems.append("missing top-level field %s" % key)
    for key in ("started_at", "finished_at"):
        value = doc.get(key)
        if not (isinstance(value, str) and len(value) == 20 and value.endswith("Z") and value[10] == "T"):
            problems.append("%s is not an ISO 8601 UTC timestamp: %r" % (key, value))
    if not isinstance(doc.get("steps"), list):
        problems.append("steps is not a list")
        return problems
    for i, step in enumerate(doc["steps"]):
        for key in REQUIRED_STEP:
            if key not in step:
                problems.append("step %d (%s) is missing %s" % (i, step.get("id"), key))
        for j, call in enumerate(step.get("tool_calls", []) or []):
            for key in ("tool", "arguments", "result"):
                if key not in call:
                    problems.append("step %s tool_call %d is missing %s" % (step.get("id"), j, key))
    for key in ("run_id", "run_seed", "run_status", "source_status", "creative_angle", "design_system",
                "quality_status", "fallbacks_used", "blocked_claims", "model_registry"):
        if key not in doc:
            problems.append("missing extra field %s" % key)
    return problems
