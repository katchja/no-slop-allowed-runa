"""ffmpeg helpers: probing, loudness, silence detection and frame extraction."""
from __future__ import annotations

import json
import re
import subprocess
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


class MediaError(Exception):
    pass


@lru_cache(maxsize=1)
def ffmpeg_exe() -> str:
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        import shutil
        exe = shutil.which("ffmpeg")
        if exe:
            return exe
    raise MediaError("ffmpeg was not found. Install the requirements (imageio-ffmpeg) or put ffmpeg on PATH.")


def run(args: List[str], timeout: float = 300, check: bool = True) -> subprocess.CompletedProcess:
    cmd = [ffmpeg_exe(), "-hide_banner", "-nostdin"] + [str(a) for a in args]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout)
    if check and proc.returncode != 0:
        tail = proc.stderr.decode("utf-8", "replace")[-1500:]
        raise MediaError("ffmpeg failed (%d): %s" % (proc.returncode, tail))
    return proc


def _stderr(proc: subprocess.CompletedProcess) -> str:
    return proc.stderr.decode("utf-8", "replace")


def probe(path: Path) -> Dict[str, Any]:
    proc = run(["-i", str(path)], check=False)
    text = _stderr(proc)
    info: Dict[str, Any] = {"duration": None, "width": None, "height": None, "fps": None, "vcodec": None,
                            "acodec": None, "has_audio": False, "has_video": False}
    m = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", text)
    if m:
        info["duration"] = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3))
    v = re.search(r"Stream #\d+:\d+[^\n]*Video:\s*([a-zA-Z0-9_]+)[^\n]*?(\d{2,5})x(\d{2,5})", text)
    if v:
        info.update(vcodec=v.group(1).lower(), width=int(v.group(2)), height=int(v.group(3)), has_video=True)
        fps = re.search(r"(\d+(?:\.\d+)?)\s*fps", text)
        if fps:
            info["fps"] = float(fps.group(1))
    a = re.search(r"Stream #\d+:\d+[^\n]*Audio:\s*([a-zA-Z0-9_]+)", text)
    if a:
        info.update(acodec=a.group(1).lower(), has_audio=True)
    return info


def duration_of(path: Path) -> float:
    d = probe(path).get("duration")
    if not d:
        raise MediaError("cannot read duration of %s" % path)
    return float(d)


def measure_loudness(path: Path) -> Dict[str, Optional[float]]:
    proc = run(["-i", str(path), "-af", "ebur128=peak=true", "-f", "null", "-"], check=False, timeout=180)
    text = _stderr(proc)
    summary = text[text.rfind("Summary:"):] if "Summary:" in text else text
    i = re.findall(r"\bI:\s+(-?\d+(?:\.\d+)?)\s+LUFS", summary)
    p = re.findall(r"\bPeak:\s+(-?\d+(?:\.\d+)?)\s+dBFS", summary)
    return {"integrated_lufs": float(i[-1]) if i else None, "true_peak_dbfs": float(p[-1]) if p else None}


def detect_speech_bounds(path: Path, noise_db: int = -38, min_silence: float = 0.12) -> Dict[str, Any]:
    """Finds where speech starts and ends inside a narration clip, plus internal pauses."""
    total = duration_of(path)
    proc = run(["-i", str(path), "-af", "silencedetect=noise=%ddB:d=%s" % (noise_db, min_silence), "-f", "null", "-"],
               check=False, timeout=120)
    text = _stderr(proc)
    starts = [float(x) for x in re.findall(r"silence_start:\s*(-?\d+(?:\.\d+)?)", text)]
    ends = [float(x) for x in re.findall(r"silence_end:\s*(-?\d+(?:\.\d+)?)", text)]
    speech_start = 0.0
    speech_end = total
    if starts and starts[0] <= 0.02 and ends:
        speech_start = ends[0]
    if starts and (len(starts) > len(ends)):
        speech_end = starts[-1]
    pauses: List[Tuple[float, float]] = []
    for idx, s in enumerate(starts):
        e = ends[idx] if idx < len(ends) else total
        if s > speech_start + 0.05 and e < speech_end - 0.02 and e - s >= 0.15:
            pauses.append((round(s, 3), round(e, 3)))
    speech_end = max(speech_end, speech_start + 0.2)
    return {"duration": total, "speech_start": round(max(0.0, speech_start), 3), "speech_end": round(min(total, speech_end), 3),
            "pauses": pauses}


def make_silence(path: Path, seconds: float) -> None:
    run(["-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo", "-t", "%.3f" % seconds, "-c:a", "pcm_s16le", str(path)])


def loudnorm_two_pass(src: Path, dst: Path, target: float, true_peak: float = -1.5) -> Dict[str, Any]:
    first = run(["-i", str(src), "-af", "loudnorm=I=%s:TP=%s:LRA=11:print_format=json" % (target, true_peak), "-f", "null", "-"],
                check=False, timeout=180)
    text = _stderr(first)
    blob = text[text.rfind("{"):text.rfind("}") + 1]
    try:
        m = json.loads(blob)
        measured = ("measured_I=%s:measured_TP=%s:measured_LRA=%s:measured_thresh=%s:offset=%s:linear=true"
                    % (m["input_i"], m["input_tp"], m["input_lra"], m["input_thresh"], m["target_offset"]))
        flt = "loudnorm=I=%s:TP=%s:LRA=11:%s" % (target, true_peak, measured)
    except (ValueError, KeyError):
        m = {}
        flt = "loudnorm=I=%s:TP=%s:LRA=11" % (target, true_peak)
    run(["-i", str(src), "-af", flt, "-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le", str(dst)], timeout=180)
    return {"first_pass": m, "filter": flt}


def extract_contact_sheets(video: Path, out_dir: Path, per_sheet: int = 10, cols: int = 5, cell: str = "216:384") -> List[Path]:
    """One frame per second, tiled into sheets of `per_sheet` frames."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = max(1, per_sheet // cols)
    pattern = out_dir / "sheet_%02d.jpg"
    run(["-i", str(video), "-vf", "fps=1,scale=%s,tile=%dx%d" % (cell, cols, rows), "-vsync", "0", "-q:v", "3", str(pattern)],
        timeout=240)
    return sorted(out_dir.glob("sheet_*.jpg"))


def extract_frame(video: Path, t: float, dest: Path, width: int = 540) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    run(["-ss", "%.3f" % max(0.0, t), "-i", str(video), "-frames:v", "1", "-vf", "scale=%d:-2" % width, "-q:v", "3", str(dest)])
    return dest
