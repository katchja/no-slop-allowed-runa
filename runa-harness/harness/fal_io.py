"""fal access layer (Requirements 12 and 16).

Every fal call in the Harness goes through FalGateway. It
  * reads endpoints and parameter sets from the Model_Registry only,
  * validates arguments against the documented input schema,
  * submits through the fal queue (fal_client.subscribe polls status and fetches the result),
  * limits requests in flight, enforces the per-Run image and video budgets and per-call timeouts,
  * retries 429, 5xx and network timeouts with exponential backoff and jitter, honouring Retry-After,
  * never repeats a request that failed with another client error.
"""
from __future__ import annotations

import random
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import httpx

from . import config
from .registry import Registry, SchemaError
from .trace import StepRecorder

try:  # fal_client is a hard requirement of the Harness, but import lazily for clear errors.
    import fal_client
    from fal_client.client import FalClientHTTPError, FalClientTimeoutError
except ImportError:  # pragma: no cover
    fal_client = None  # type: ignore
    FalClientHTTPError = FalClientTimeoutError = Exception  # type: ignore


class DeadlineExceeded(Exception):
    """The Run_Deadline passed; no new generation is requested."""


class BudgetExceeded(Exception):
    """The per-Run image or video request budget is used up."""


class SafetyRejected(Exception):
    """fal content safety filtering rejected the request."""


class FalRejected(Exception):
    """A client error other than 429. The same request is not repeated."""

    def __init__(self, message: str, status: Optional[int] = None):
        super().__init__(message)
        self.status = status


class FalFailed(Exception):
    """Retries are exhausted for a retryable failure."""


class FalResponse:
    def __init__(self, data: Dict[str, Any], request_id: Optional[str], endpoint: str, attempts: int):
        self.data = data
        self.request_id = request_id
        self.endpoint = endpoint
        self.attempts = attempts


_SAFETY_WORDS = ("safety", "nsfw", "content policy", "content_policy", "flagged", "moderation",
                 "prohibited", "violat", "sensitive", "blocked")

ROLE_KIND = {"image": "image", "video": "video", "speech": "speech", "music": "music",
             "language": "language", "vision": "vision"}


def _dig(data: Any, path: str) -> Any:
    """Resolves paths such as 'images[0]' or 'video' inside a result dict."""
    cur = data
    for part in path.split("."):
        name, idx = part, None
        if "[" in part and part.endswith("]"):
            name, _, rest = part.partition("[")
            idx = int(rest[:-1])
        if not isinstance(cur, dict) or name not in cur:
            return None
        cur = cur[name]
        if idx is not None:
            if not isinstance(cur, list) or idx >= len(cur):
                return None
            cur = cur[idx]
    return cur


class FalGateway:
    def __init__(self, registry: Registry, deadline_at: float):
        self.registry = registry
        self.deadline_at = deadline_at  # time.monotonic() value
        self._sem = threading.BoundedSemaphore(config.MAX_INFLIGHT)
        self._lock = threading.Lock()
        self._counts = {"image": 0, "video": 0}
        self.request_log: List[Dict[str, Any]] = []

    # ---- time and budget ---------------------------------------------------
    def remaining(self) -> float:
        return self.deadline_at - time.monotonic()

    def deadline_reached(self) -> bool:
        return time.monotonic() >= self.deadline_at

    def budget_left(self, kind: str) -> int:
        limit = config.MAX_IMAGE_REQUESTS if kind == "image" else config.MAX_VIDEO_REQUESTS
        with self._lock:
            return limit - self._counts.get(kind, 0)

    def _take_budget(self, kind: str) -> None:
        if kind not in self._counts:
            return
        limit = config.MAX_IMAGE_REQUESTS if kind == "image" else config.MAX_VIDEO_REQUESTS
        with self._lock:
            if self._counts[kind] >= limit:
                raise BudgetExceeded("%s request budget of %d is used up" % (kind, limit))
            self._counts[kind] += 1

    # ---- low level calls (overridden by offline drivers) ---------------------
    def _raw_subscribe(self, endpoint: str, arguments: Dict[str, Any], timeout: float,
                       on_enqueue: Callable[[str], None]) -> Dict[str, Any]:
        return fal_client.subscribe(endpoint, arguments=arguments, with_logs=False,
                                    on_enqueue=on_enqueue, client_timeout=timeout)

    def _raw_upload(self, path: Path) -> str:
        return fal_client.upload_file(str(path))

    # ---- public API --------------------------------------------------------
    def build_arguments(self, role: str, arguments: Dict[str, Any], variant: str = "primary") -> Dict[str, Any]:
        merged = self.registry.defaults(role, variant)
        for key, value in arguments.items():
            if isinstance(value, dict) and isinstance(merged.get(key), dict):
                merged[key] = {**merged[key], **value}
            else:
                merged[key] = value
        self.registry.validate(role, merged, variant)
        return merged

    def call(self, role: str, arguments: Dict[str, Any], *, variant: str = "primary",
             step: Optional[StepRecorder] = None, timeout: Optional[float] = None,
             attempts: Optional[int] = None) -> FalResponse:
        endpoint = self.registry.endpoint(role, variant)
        kind = ROLE_KIND[role]
        merged = self.build_arguments(role, arguments, variant)  # raises SchemaError before any request
        timeout = float(timeout or config.TIMEOUTS_S[kind])
        attempt = 0
        last_error = "unknown error"
        max_attempts = attempts or config.RETRY_ATTEMPTS
        while attempt < max_attempts:
            attempt += 1
            if self.deadline_reached():
                raise DeadlineExceeded("Run_Deadline reached before %s request" % endpoint)
            self._take_budget(kind)
            holder: Dict[str, Any] = {}
            started = time.monotonic()
            # never wait past the Run_Deadline plus a short grace period
            effective_timeout = max(5.0, min(timeout, self.remaining() + 5.0))
            try:
                with self._sem:
                    data = self._raw_subscribe(endpoint, merged, effective_timeout,
                                               lambda rid, h=holder: h.__setitem__("rid", rid))
                if not isinstance(data, dict):
                    raise FalRejected("unexpected non-object result from %s" % endpoint)
                if isinstance(data.get("error"), str) and data["error"] and role in ("language", "vision"):
                    raise FalRejected("model error: %s" % data["error"][:300])
                self._record(step, endpoint, merged, data, holder.get("rid"), attempt, started, None)
                return FalResponse(data, holder.get("rid"), endpoint, attempt)
            except FalClientHTTPError as exc:  # type: ignore[misc]
                status = int(getattr(exc, "status_code", 0) or 0)
                message = str(getattr(exc, "message", exc))[:400]
                error_type = str(getattr(exc, "error_type", "") or "")
                last_error = "HTTP %s: %s" % (status, message)
                self._record(step, endpoint, merged, {"error": last_error, "error_type": error_type},
                             holder.get("rid"), attempt, started, last_error)
                if status == 429 or status >= 500 or status == 408:
                    self._backoff(attempt, getattr(exc, "response_headers", {}) or {}, max_attempts)
                    continue
                if any(w in (message + " " + error_type).lower() for w in _SAFETY_WORDS) and status in (400, 403, 422):
                    raise SafetyRejected(last_error)
                raise FalRejected(last_error, status)
            except (FalClientTimeoutError, TimeoutError, httpx.TransportError) as exc:  # type: ignore[misc]
                last_error = "%s: %s" % (type(exc).__name__, str(exc)[:300])
                self._record(step, endpoint, merged, {"error": last_error}, holder.get("rid"), attempt, started, last_error)
                self._backoff(attempt, {}, max_attempts)
                continue
            except (DeadlineExceeded, BudgetExceeded, SchemaError):
                raise
            except FalRejected:
                raise
            except Exception as exc:  # unknown client failure: treat as non-retryable
                last_error = "%s: %s" % (type(exc).__name__, str(exc)[:300])
                self._record(step, endpoint, merged, {"error": last_error}, holder.get("rid"), attempt, started, last_error)
                raise FalRejected(last_error)
        raise FalFailed("%s failed after %d attempts: %s" % (endpoint, max_attempts, last_error))

    def _backoff(self, attempt: int, headers: Dict[str, str], max_attempts: int = config.RETRY_ATTEMPTS) -> None:
        if attempt >= max_attempts:
            return
        delay = config.RETRY_BASE_S * (2 ** (attempt - 1)) + random.uniform(0, 1.0)
        retry_after = None
        for key, value in headers.items():
            if key.lower() == "retry-after":
                try:
                    retry_after = float(value)
                except (TypeError, ValueError):
                    retry_after = None
        if retry_after is not None:
            delay = max(delay, retry_after)
        if time.monotonic() + delay >= self.deadline_at:
            raise DeadlineExceeded("Run_Deadline reached while waiting to retry")
        time.sleep(delay)

    def _record(self, step: Optional[StepRecorder], endpoint: str, arguments: Dict[str, Any],
                result: Dict[str, Any], request_id: Optional[str], attempt: int, started: float,
                error: Optional[str]) -> None:
        entry = {"endpoint": endpoint, "request_id": request_id, "attempt": attempt,
                 "seconds": round(time.monotonic() - started, 2), "error": error}
        with self._lock:
            self.request_log.append(entry)
        if step is not None:
            step.tool_call(endpoint, dict(arguments, _attempt=attempt, _request_id=request_id), result)

    # ---- files -------------------------------------------------------------
    def upload(self, path: Path, step: Optional[StepRecorder] = None) -> str:
        last: Optional[Exception] = None
        for attempt in range(1, 3):
            try:
                url = self._raw_upload(Path(path))
                if step is not None:
                    step.tool_call("fal.upload_file", {"path": str(path)}, {"url": url})
                return url
            except Exception as exc:
                last = exc
                time.sleep(1.0 + random.random())
        raise FalFailed("upload failed: %s" % last)

    def download(self, url: str, dest: Path, step: Optional[StepRecorder] = None, timeout: float = 90.0) -> Path:
        dest = Path(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        last: Optional[Exception] = None
        for attempt in range(1, 4):
            try:
                if url.startswith("data:"):
                    import base64
                    payload = url.split(",", 1)[1]
                    dest.write_bytes(base64.b64decode(payload))
                else:
                    with httpx.stream("GET", url, timeout=timeout, follow_redirects=True) as resp:
                        resp.raise_for_status()
                        with open(dest, "wb") as fh:
                            for chunk in resp.iter_bytes():
                                fh.write(chunk)
                if dest.stat().st_size == 0:
                    raise IOError("empty download")
                if step is not None:
                    step.tool_call("download", {"url": url if not url.startswith("data:") else "data-uri"},
                                   {"path": dest.name, "bytes": dest.stat().st_size})
                return dest
            except Exception as exc:
                last = exc
                time.sleep(1.0 * attempt)
        raise FalFailed("download failed for %s: %s" % (url[:120], last))

    # ---- result helpers ------------------------------------------------------
    def result_file(self, role: str, data: Dict[str, Any], variant: str = "primary") -> Tuple[Optional[str], Dict[str, Any]]:
        path = self.registry.role(role, variant).get("output_fields", {}).get("file")
        node = _dig(data, path) if path else None
        if isinstance(node, dict):
            return node.get("url"), node
        if isinstance(node, str):
            return node, {"url": node}
        return None, {}

    def result_text(self, role: str, data: Dict[str, Any]) -> str:
        key = self.registry.role(role).get("output_fields", {}).get("text", "output")
        value = data.get(key)
        return value if isinstance(value, str) else ""


# --------------------------------------------------------------------------- parallel helper
def run_parallel(jobs: Dict[str, Callable[[], Any]], max_workers: int,
                 wait_until: Optional[float] = None) -> Dict[str, Tuple[str, Any]]:
    """Runs jobs on daemon threads. Returns key -> ("ok", value) | ("error", exc) | ("timeout", None).

    Daemon threads let the process exit even when a job is still blocked in a network call.
    """
    results: Dict[str, Tuple[str, Any]] = {}
    pending = list(jobs.items())
    lock = threading.Lock()
    done = threading.Event()
    remaining = [len(pending)]
    if not pending:
        return results

    def worker() -> None:
        while True:
            with lock:
                if not pending:
                    return
                key, fn = pending.pop(0)
            try:
                value: Tuple[str, Any] = ("ok", fn())
            except BaseException as exc:  # noqa: BLE001
                value = ("error", exc)
            with lock:
                results[key] = value
                remaining[0] -= 1
                if remaining[0] == 0:
                    done.set()

    threads = [threading.Thread(target=worker, daemon=True) for _ in range(max(1, min(max_workers, len(jobs))))]
    for t in threads:
        t.start()
    timeout = None if wait_until is None else max(0.0, wait_until - time.monotonic())
    done.wait(timeout)
    with lock:
        pending.clear()  # stop workers from starting new jobs
        snapshot = dict(results)
    for key in jobs:
        snapshot.setdefault(key, ("timeout", None))
    return snapshot
