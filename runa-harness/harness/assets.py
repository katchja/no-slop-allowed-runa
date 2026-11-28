"""Asset_Generator (Requirements 9, 12, 14 and 16): images, image-to-video, narration and music through fal."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from . import config, media
from .fal_io import (BudgetExceeded, DeadlineExceeded, FalFailed, FalGateway, FalRejected, SafetyRejected, run_parallel)
from .registry import SchemaError
from .storyboard import abstract_prompt
from .trace import Trace
from .util import rel

RECOVERABLE = (FalRejected, FalFailed, SafetyRejected, DeadlineExceeded, BudgetExceeded, SchemaError, media.MediaError)


class AssetGenerator:
    def __init__(self, gateway: FalGateway, trace: Trace, run_dir: Path, design: Dict[str, Any],
                 angle: Dict[str, Any], seed: int):
        self.gw = gateway
        self.trace = trace
        self.run_dir = Path(run_dir)
        self.art = self.run_dir / "artifacts"
        self.design = design
        self.angle = angle
        self.seed = seed
        self.reg = gateway.registry

    # ------------------------------------------------------------------ images
    def _image_attempt(self, scene: Dict[str, Any], prompt: str, tag: str) -> Dict[str, Any]:
        endpoint = self.reg.endpoint("image")
        step_id = "generate-image-%s%s" % (scene["id"], tag)
        with self.trace.step(step_id, "fal image for scene %s" % scene["id"], model=endpoint, prompt=prompt,
                             inputs={"scene": scene["id"], "visual_kind": scene["visual_kind"]}) as step:
            n = int(scene["id"].lstrip("SA") or 0) if scene["id"][1:].isdigit() else 0
            args = {"prompt": prompt, "seed": (self.seed + 31 * n + (7 if tag else 0)) % (2 ** 31 - 1)}
            try:
                try:
                    resp = self.gw.call("image", args, step=step)
                except SafetyRejected:
                    prompt = abstract_prompt(self.design)  # Requirement 16.4: more abstract, retry once
                    step.set_prompt(prompt)
                    resp = self.gw.call("image", dict(args, prompt=prompt), step=step)
                    scene["fallbacks"].append("safety_rewrite")
                url, meta = self.gw.result_file("image", resp.data)
                if not url:
                    raise FalRejected("image result has no file url")
                ext = {"image/jpeg": "jpg", "image/webp": "webp"}.get(str(meta.get("content_type", "")).lower(), "png")
                dest = self.art / "images" / ("%s%s.%s" % (scene["id"], tag, ext))
                self.gw.download(url, dest, step)
            except RECOVERABLE as exc:
                step.set_outputs({"failed": str(exc)})
                raise
            result = {"path": rel(dest, self.run_dir), "url": url, "request_id": resp.request_id, "prompt": prompt}
            step.set_outputs(result)
            return result

    def generate_images(self, scenes: List[Dict[str, Any]]) -> None:
        todo = [s for s in scenes if s["visual_kind"] == "generated_symbolic" and not s["assets"].get("image")]
        jobs: Dict[str, Callable[[], Any]] = {
            s["id"]: (lambda sc=s: self._image_attempt(sc, sc["image_prompt"], "")) for s in todo
        }
        results = run_parallel(jobs, config.MAX_INFLIGHT, wait_until=self.gw.deadline_at)
        for s in todo:
            status, value = results[s["id"]]
            if status == "ok":
                s["assets"]["image"] = value["path"]
                s["assets"]["image_url"] = value["url"]
                s["assets"]["image_request_id"] = value["request_id"]
            else:
                self._image_failed(s, value if status == "error" else "deadline reached")

    def regenerate_image(self, scene: Dict[str, Any], abstract: bool, tag: str) -> bool:
        prompt = abstract_prompt(self.design) if abstract else scene["image_prompt"]
        try:
            value = self._image_attempt(scene, prompt, tag)
        except RECOVERABLE as exc:
            self._image_failed(scene, exc)
            return False
        scene["assets"]["image"] = value["path"]
        scene["assets"]["image_url"] = value["url"]
        scene["assets"]["image_request_id"] = value["request_id"]
        scene["image_prompt"] = prompt
        scene["assets"]["video"] = None  # a new still needs a new clip; the scene keeps its video flag
        return True

    def _image_failed(self, scene: Dict[str, Any], reason: Any) -> None:
        """Requirement 16.6: no image and no Source_Image for the Scene gives a typographic Scene."""
        scene["visual_kind"] = "typographic"
        scene["video"] = False
        scene["assets"]["image"] = None
        scene["assets"].pop("image_url", None)
        scene["fallbacks"].append("image_to_typographic")
        if scene["layout"] not in ("end_card", "statement_center") and scene["role"] != "atmosphere":
            scene["layout"] = "typographic_full" if not scene["overlay"].get("support") else "statement_center"
        self.trace.add_fallback("image_to_typographic", "scene %s: %s" % (scene["id"], str(reason)[:200]))

    # ------------------------------------------------------------------ video
    def _video_job(self, scene: Dict[str, Any]) -> Dict[str, Any]:
        endpoint = self.reg.endpoint("video")
        step_id = "generate-video-%s" % scene["id"]
        with self.trace.step(step_id, "fal image-to-video for scene %s" % scene["id"], model=endpoint,
                             prompt=scene["video_prompt"], inputs={"scene": scene["id"], "scene_seconds": scene["duration"]}) as step:
            try:
                url = scene["assets"].get("image_url")
                if not url:
                    url = self.gw.upload(self.run_dir / scene["assets"]["image"], step)
                seconds = int(min(15, max(3, math.ceil(scene["duration"] + 0.6))))
                args = {"start_image_url": url, "prompt": scene["video_prompt"], "duration": str(seconds), "generate_audio": False,
                        "negative_prompt": "blur, distort, low quality, text, letters, watermark, logo, subtitles, faces"}
                resp = self.gw.call("video", args, step=step)
                vurl, _meta = self.gw.result_file("video", resp.data)
                if not vurl:
                    raise FalRejected("video result has no file url")
                dest = self.art / "video" / ("%s.mp4" % scene["id"])
                self.gw.download(vurl, dest, step, timeout=180)
                info = media.probe(dest)
                if not info.get("has_video"):
                    raise FalRejected("downloaded clip is not a readable video")
            except RECOVERABLE as exc:
                step.set_outputs({"failed": str(exc)})
                raise
            out = {"path": rel(dest, self.run_dir), "request_id": resp.request_id, "seconds": info.get("duration"), "requested_seconds": seconds}
            step.set_outputs(out)
            return out

    def generate_videos(self, scenes: List[Dict[str, Any]]) -> None:
        todo = [s for s in scenes if s.get("video") and s["assets"].get("image") and not s["assets"].get("video")]
        if not todo:
            return
        jobs = {s["id"]: (lambda sc=s: self._video_job(sc)) for s in todo}
        results = run_parallel(jobs, config.MAX_INFLIGHT, wait_until=self.gw.deadline_at)
        for s in todo:
            status, value = results[s["id"]]
            if status == "ok":
                s["assets"]["video"] = value["path"]
                s["assets"]["video_request_id"] = value["request_id"]
                s["assets"]["video_seconds"] = value["seconds"]
            else:
                s["video"] = False  # Requirement 16.5: still image with deterministic pan and zoom
                s["fallbacks"].append("video_to_still")
                self.trace.add_fallback("video_to_still", "scene %s: %s" % (s["id"], str(value if status == "error" else "deadline reached")[:200]))

    # ------------------------------------------------------------------ speech
    def _speech_job(self, line_id: str, text: str, variant: str) -> Dict[str, Any]:
        endpoint = self.reg.endpoint("speech", variant)
        voice = self.design["voice"]["speech" if variant == "primary" else "alternate"]
        step_id = "generate-speech-%s%s" % (line_id, "" if variant == "primary" else "-alt")
        with self.trace.step(step_id, "fal narration for %s" % line_id, model=endpoint, prompt=text,
                             inputs={"line": line_id, "voice": voice, "variant": variant}) as step:
            try:
                if variant == "primary":
                    args: Dict[str, Any] = {"text": text, voice_key(self.reg): voice}
                else:
                    args = {"text": text, "voice_setting": {"voice_id": voice, "speed": 1.0}}
                resp = self.gw.call("speech", args, variant=variant, step=step)
                url, _ = self.gw.result_file("speech", resp.data, variant)
                if not url:
                    raise FalRejected("speech result has no file url")
                dest = self.art / "audio" / ("%s%s.mp3" % (line_id, "" if variant == "primary" else "-alt"))
                self.gw.download(url, dest, step)
                bounds = media.detect_speech_bounds(dest)
            except RECOVERABLE as exc:
                step.set_outputs({"failed": str(exc)})
                raise
            info = {"path": dest, "rel": rel(dest, self.run_dir), "request_id": resp.request_id, "tempo": 1.0, **bounds}
            step.set_outputs({k: (v if k != "path" else rel(v, self.run_dir)) for k, v in info.items()})
            return info

    def generate_speech(self, lines: List[Dict[str, Any]]) -> Tuple[Dict[str, Dict[str, Any]], str]:
        """One voice for every line. Returns (audio by line id, mode) where mode is primary, alternate or captions_only."""
        lines = [l for l in lines if l["text"].strip()]
        if not lines:
            return {}, "primary"
        for variant in ("primary", "alternate"):
            if variant == "alternate" and not self.reg.has_alternate("speech"):
                break
            jobs = {l["id"]: (lambda ln=l, v=variant: self._speech_job(ln["id"], ln["text"], v)) for l in lines}
            results = run_parallel(jobs, config.MAX_INFLIGHT, wait_until=self.gw.deadline_at)
            if all(results[l["id"]][0] == "ok" for l in lines):
                return {l["id"]: results[l["id"]][1] for l in lines}, variant
            failures = {k: str(v[1]) if v[0] == "error" else "deadline reached" for k, v in results.items() if v[0] != "ok"}
            self.trace.add_fallback("speech_%s_failed" % variant, str(failures)[:300])
        self.trace.add_fallback("captions_only", "narration unavailable; captions follow a reading pace of 3 words per second")
        return {}, "captions_only"

    # ------------------------------------------------------------------ music
    def generate_music(self, prompt: str, seconds: float = 32.0) -> Optional[Path]:
        endpoint = self.reg.endpoint("music")
        with self.trace.step("generate-music", "fal music bed", model=endpoint, prompt=prompt, inputs={"seconds": seconds}) as step:
            try:
                resp = self.gw.call("music", {"prompt": prompt, "duration": float(seconds), "seed": self.seed % (2 ** 31 - 1)}, step=step)
                url, meta = self.gw.result_file("music", resp.data)
                if not url:
                    raise FalRejected("music result has no file url")
                ext = "wav" if str(meta.get("content_type", "")).endswith("wav") else "mp3"
                dest = self.art / "audio" / ("music.%s" % ext)
                self.gw.download(url, dest, step)
                media.duration_of(dest)
            except RECOVERABLE as exc:
                step.set_outputs({"failed": str(exc)})
                self.trace.add_fallback("music_omitted", str(exc)[:200])
                return None
            step.set_outputs({"path": rel(dest, self.run_dir), "request_id": resp.request_id})
            return dest


def voice_key(registry: Any) -> str:
    return registry.role("speech").get("voice_argument", "voice")
