"""Output locations, publishing and the History_Archive (Requirement 18)."""
from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from . import config
from .util import atomic_write_json, dir_stamp, iso_utc, read_json


class RunPaths:
    def __init__(self, brief_name: str, run_id: str, outputs_dir: Optional[Path] = None):
        self.outputs_dir = Path(outputs_dir or config.OUTPUTS_DIR)
        self.brief_name = brief_name
        self.run_id = run_id
        self.brand_dir = self.outputs_dir / brief_name
        self.history_dir = self.brand_dir / "history"
        self.stage_dir = self.brand_dir / (".staging-%s" % run_id)
        self.artifacts_dir = self.stage_dir / "artifacts"
        self.final_stage = self.stage_dir / "final.mp4"
        self.trace_stage = self.stage_dir / "traces.json"

    def prepare(self) -> None:
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)

    @property
    def final_rel(self) -> str:
        return "outputs/%s/final.mp4" % self.brief_name


def _unique(path: Path) -> Path:
    if not path.exists():
        return path
    i = 2
    while Path("%s-%d" % (path, i)).exists():
        i += 1
    return Path("%s-%d" % (path, i))


def _archive_previous(paths: RunPaths) -> Optional[Path]:
    prev_trace = paths.brand_dir / "traces.json"
    prev_video = paths.brand_dir / "final.mp4"
    prev_art = paths.brand_dir / "artifacts"
    if not (prev_trace.exists() or prev_video.exists() or prev_art.exists()):
        return None
    doc = read_json(prev_trace, {}) or {}
    stamp = dir_stamp(doc.get("started_at") or iso_utc())
    dest = _unique(paths.history_dir / stamp)
    dest.mkdir(parents=True, exist_ok=True)
    for item in (prev_trace, prev_video, prev_art):
        if item.exists():
            shutil.move(str(item), str(dest / item.name))
    return dest


def publish(paths: RunPaths, trace_doc: Dict[str, Any]) -> None:
    """Moves the finished Run into outputs/<Brief_Name>/. Both files are complete before anything is replaced."""
    if not paths.final_stage.exists():
        raise FileNotFoundError("final video is missing from the staging directory")
    atomic_write_json(paths.trace_stage, trace_doc)
    _archive_previous(paths)
    paths.brand_dir.mkdir(parents=True, exist_ok=True)
    if paths.artifacts_dir.exists():
        shutil.move(str(paths.artifacts_dir), str(paths.brand_dir / "artifacts"))
    os.replace(str(paths.final_stage), str(paths.brand_dir / "final.mp4"))
    os.replace(str(paths.trace_stage), str(paths.brand_dir / "traces.json"))
    _cleanup(paths.stage_dir)


def archive_failed(paths: RunPaths, trace_doc: Dict[str, Any]) -> Path:
    """A failed Run leaves the published files alone and is archived under its own started_at."""
    atomic_write_json(paths.trace_stage, trace_doc)
    dest = _unique(paths.history_dir / dir_stamp(trace_doc.get("started_at") or iso_utc()))
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(paths.stage_dir), str(dest))
    published = paths.brand_dir / "traces.json"
    if not published.exists():
        # Nothing was published before: expose the failure reason where an operator looks first.
        atomic_write_json(published, trace_doc)
    return dest


def _cleanup(path: Path) -> None:
    try:
        shutil.rmtree(str(path), ignore_errors=True)
    except OSError:
        pass


def _ids(doc: Dict[str, Any]) -> Tuple[Optional[str], Optional[str]]:
    angle = doc.get("creative_angle")
    design = doc.get("design_system")
    a = angle.get("id") if isinstance(angle, dict) else (angle if isinstance(angle, str) else None)
    d = design.get("id") if isinstance(design, dict) else (design if isinstance(design, str) else None)
    return a, d


def recent_runs(paths: RunPaths, n: int = config.RECENT_HISTORY_WINDOW) -> List[Dict[str, Optional[str]]]:
    """The n most recent earlier runs of this Brief_Name, newest first. The currently published run counts,
    because it moves into the History_Archive when this Run publishes."""
    docs: List[Tuple[str, Dict[str, Any]]] = []
    published = read_json(paths.brand_dir / "traces.json")
    if isinstance(published, dict):
        docs.append((published.get("started_at", ""), published))
    if paths.history_dir.exists():
        for sub in paths.history_dir.iterdir():
            doc = read_json(sub / "traces.json")
            if isinstance(doc, dict):
                docs.append((doc.get("started_at", sub.name), doc))
    docs.sort(key=lambda x: x[0], reverse=True)
    runs: List[Dict[str, Optional[str]]] = []
    for started, doc in docs:
        a, d = _ids(doc)
        if a or d:
            runs.append({"angle": a, "design": d, "started_at": started})
        if len(runs) >= n:
            break
    return runs


def other_pairs(paths: RunPaths) -> Set[Tuple[str, str]]:
    """(angle, design) pairs used by the latest published run of every other brief under outputs/."""
    pairs: Set[Tuple[str, str]] = set()
    if not paths.outputs_dir.exists():
        return pairs
    for sub in paths.outputs_dir.iterdir():
        if not sub.is_dir() or sub.name == paths.brief_name or sub.name.startswith("."):
            continue
        doc = read_json(sub / "traces.json")
        if isinstance(doc, dict) and doc.get("run_status") in ("complete", "degraded"):
            a, d = _ids(doc)
            if a and d:
                pairs.add((a, d))
    return pairs
