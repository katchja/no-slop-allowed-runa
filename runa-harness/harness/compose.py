"""Compositor (Requirement 13): deterministic layout, rendering, audio mix and final assembly.

No generative model is called here. Text is drawn from bundled font files, character for character as it stands in the
verified Script. Scenes render in parallel worker processes as short H.264 segments; a retry re-renders only the Scenes that
changed (and the following Scene, whose opening transition shows the changed one).
"""
from __future__ import annotations

import concurrent.futures
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from . import audio as audio_mod
from . import config, media
from .render_core import (BOTTOM_ROWS, H, W, FPS, SceneRenderer, bottom_profile, fit_text, hex_rgb, load_font, luminance, lum_of,
                          render_segment)
from .storyboard import caption_plan
from .util import rel, squash

CX0, CW = 96, 888
CAP_W = 860
CAP_BOTTOM = 1490


class ComposeError(Exception):
    pass


def _bbox_union(boxes: List[List[float]]) -> Optional[List[float]]:
    if not boxes:
        return None
    return [min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)]


def _inside_safe(b: List[float]) -> bool:
    x0, y0, x1, y1 = config.SAFE_RECT
    return b[0] >= x0 and b[1] >= y0 and b[2] <= x1 and b[3] <= y1


def _worst_ratio(samples: List[np.ndarray], bbox: List[float], text_rgb: Tuple[int, int, int], scrim_rgb: Tuple[int, int, int],
                 alpha: float, alpha_rows: Optional[np.ndarray] = None) -> float:
    """Worst-case WCAG contrast of text against the background it sits on, after a scrim of the given strength."""
    x0, y0, x1, y1 = [int(round(v)) for v in bbox]
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
    if x1 <= x0 or y1 <= y0:
        return 99.0
    lt = lum_of(text_rgb)
    scrim = np.array(scrim_rgb, dtype=np.float32)
    worst = 99.0
    for frame in samples:
        region = frame[y0:y1:4, x0:x1:4].astype(np.float32)
        if alpha_rows is not None:
            a = (alpha * alpha_rows[y0:y1:4])[:, None, None]
        else:
            a = alpha
        mixed = region * (1 - a) + scrim * a
        lum = luminance(np.clip(mixed, 0, 255))
        if lt >= 0.4:
            ratio = (lt + 0.05) / (float(np.percentile(lum, 97)) + 0.05)
        else:
            ratio = (float(np.percentile(lum, 3)) + 0.05) / (lt + 0.05)
        worst = min(worst, ratio)
    return worst


def _solve_alpha(samples: List[np.ndarray], bbox: List[float], text_rgb, scrim_rgb, floor: float, cap: float = 0.94,
                 alpha_rows: Optional[np.ndarray] = None, target: float = config.CONTRAST_MIN + 0.35) -> Tuple[float, float]:
    alpha = floor
    ratio = _worst_ratio(samples, bbox, text_rgb, scrim_rgb, alpha, alpha_rows)
    while ratio < target and alpha < cap:
        alpha = min(cap, alpha + 0.04)
        ratio = _worst_ratio(samples, bbox, text_rgb, scrim_rgb, alpha, alpha_rows)
    return round(alpha, 3), round(ratio, 2)


class Compositor:
    def __init__(self, run_dir: Path, design: Dict[str, Any], angle: Dict[str, Any], seed: int,
                 source_images: Dict[str, Dict[str, Any]]):
        self.run_dir = Path(run_dir)
        self.design = design
        self.angle = angle
        self.seed = seed
        self.sources = source_images
        self.work = self.run_dir / "artifacts" / "compose"
        self.work.mkdir(parents=True, exist_ok=True)
        self.pal = {k: hex_rgb(v) for k, v in design["palette"].items()}

    # ------------------------------------------------------------------ specs
    def scene_spec(self, sc: Dict[str, Any], idx: int, body_index: Optional[int], body_count: int) -> Dict[str, Any]:
        assets = sc["assets"]
        bg: Dict[str, Any] = {"mode": "typographic"}
        if sc["visual_kind"] == "source" and sc.get("source_image_id") in self.sources:
            info = self.sources[sc["source_image_id"]]
            w, h = info["width"], info["height"]
            s = max(W / w, H / h)
            visible = min(1.0, (W / s) / w) * min(1.0, (H / s) / h)
            bg = {"mode": "cover" if visible >= 0.85 else "card", "image": info["path"], "size": [w, h]}
        elif sc["visual_kind"] == "generated_symbolic":
            video, image = assets.get("video"), assets.get("image")
            if video and (self.run_dir / video).exists():
                bg = {"mode": "video", "video": video, "video_seconds": assets.get("video_seconds")}
            elif image and (self.run_dir / image).exists():
                bg = {"mode": "cover", "image": image}
        spec = {
            "id": sc["id"], "role": sc["role"], "start": sc["start"], "duration": sc["duration"], "camera": sc["camera"],
            "zoom_progress": sc.get("zoom_progress", 0.0), "transition": sc["transition"], "bg": bg, "seed": (self.seed + idx * 13) % 100000,
            "progress": [body_index, body_count] if (self.angle.get("progress_bar") and body_index is not None) else None,
        }
        return spec

    # ------------------------------------------------------------------ layout planning
    def plan_layout(self, sc: Dict[str, Any], spec: Dict[str, Any], phrases: List[Dict[str, Any]]) -> Dict[str, Any]:
        design = self.design
        mode = spec["bg"]["mode"]
        media_scene = mode != "typographic"
        text_rgb = self.pal[design["on_media"]] if media_scene else self.pal["text"]
        head_font, body_font = design["fonts"]["headline"], design["fonts"]["body"]
        role, layout = sc["role"], sc["layout"]
        headline, support = sc["overlay"]["headline"], sc["overlay"]["support"]
        dur = sc["duration"]
        elements: List[Dict[str, Any]] = []
        violations: List[str] = []
        card: Optional[List[int]] = None
        head_boxes: List[List[float]] = []
        cap_boxes: List[List[float]] = []

        # -- zones
        align = "center"
        anchor = "center"
        if layout == "end_card":
            if mode == "card":
                card, zone = [170, 280, 740, 640], (990, 1340)
                anchor = "top"
            else:
                zone = (480, 1160)
        elif mode == "card":
            card, zone, anchor = [96, 590, 888, 760], (240, 560), "top"
        elif layout == "typographic_full":
            zone = (300, 1200)
        elif layout == "top_anchor":
            zone, align, anchor = (250, 820), "left", "top"
        elif layout == "lower_third":
            zone, align, anchor = (700, 1290), "left", "bottom"
        else:
            zone = (400, 1100)
        zone_h = zone[1] - zone[0]

        # -- headline and support blocks
        head_fit = sup_fit = None
        gap = 30
        if headline:
            max_size = 124 if role == "hook" else 112 if role == "closing" else 150 if layout == "typographic_full" else 100
            max_lines = 5 if layout == "typographic_full" else 3 if layout == "end_card" else 4
            sup_h = 0
            if support and layout != "end_card":
                sup_fit = fit_text(support, body_font, CW, 150, 2, 46, 32, 1.25)
                sup_h = (sup_fit["h"] + gap) if sup_fit else 0
            head_fit = fit_text(headline, head_font, CW, max(120, zone_h - sup_h - (140 if layout == "end_card" else 0)), max_lines,
                                max_size, 52, 1.12)
            if head_fit is None:
                violations.append("headline does not fit its zone at 52 px")
                head_fit = fit_text(headline, head_font, CW, 4000, 8, 52, 40, 1.12)
        if head_fit:
            block_h = head_fit["h"] + ((sup_fit["h"] + gap) if sup_fit else 0)
            if anchor == "top":
                top = zone[0]
            elif anchor == "bottom":
                top = zone[1] - block_h
            else:
                top = zone[0] + (zone_h - block_h) // 2
            reveal = role != "hook"
            start0 = 0.0 if role == "hook" else 0.14
            end = dur if role == "closing" else max(start0 + 0.5, dur - 0.18)
            fade_out = 0.0 if role == "closing" else 0.2
            if ((align == "left" and role != "closing") or (layout == "typographic_full" and role != "closing")) and not spec.get("progress"):
                bar_x = CX0 if align == "left" else CX0 + (CW - 84) // 2
                elements.append({"kind": "bar", "x": bar_x, "y": top - 30, "block_w": 84, "line_h": 8, "color": list(self.pal["accent"]),
                                 "start": start0, "end": end, "reveal": reveal, "travel": 12, "fade_out": fade_out, "lines": [], "text": "",
                                 "bbox": [bar_x, top - 30, bar_x + 84, top - 22], "font": None, "size": 0, "align": "left", "in_s": 0.35})
            for i, line in enumerate(head_fit["lines"]):
                y = top + i * head_fit["line_h"]
                lw = load_font(head_font, head_fit["size"]).getlength(line)
                x0 = CX0 + (CW - lw) / 2 if align == "center" else CX0
                box = [x0, y + 0.06 * head_fit["size"], x0 + lw, y + head_fit["line_h"]]
                head_boxes.append(box)
                elements.append({"kind": "headline", "lines": [line], "text": line, "font": head_font, "size": head_fit["size"],
                                 "color": list(text_rgb), "align": align, "block_w": CW, "line_h": head_fit["line_h"], "x": CX0, "y": y,
                                 "start": round(start0 + 0.07 * i, 3), "end": end, "reveal": reveal, "travel": 26, "fade_out": fade_out,
                                 "shadow": media_scene, "bbox": box})
            cursor = top + head_fit["h"]
            if sup_fit:
                cursor += gap
                for i, line in enumerate(sup_fit["lines"]):
                    y = cursor + i * sup_fit["line_h"]
                    lw = load_font(body_font, sup_fit["size"]).getlength(line)
                    x0 = CX0 + (CW - lw) / 2 if align == "center" else CX0
                    box = [x0, y + 0.08 * sup_fit["size"], x0 + lw, y + sup_fit["line_h"]]
                    head_boxes.append(box)
                    elements.append({"kind": "support", "lines": [line], "text": line, "font": body_font, "size": sup_fit["size"],
                                     "color": list(text_rgb), "align": align, "block_w": CW, "line_h": sup_fit["line_h"], "x": CX0, "y": y,
                                     "start": round(start0 + 0.35 + 0.07 * i, 3), "end": end, "reveal": True, "travel": 16, "fade_out": fade_out,
                                     "shadow": media_scene, "bbox": box})
                cursor += sup_fit["h"]
            if layout == "end_card" and support:
                bar_y = cursor + 26
                elements.append({"kind": "bar", "x": CX0 + (CW - 110) // 2, "y": bar_y, "block_w": 110, "line_h": 6,
                                 "color": list(self.pal["accent"]), "start": start0 + 0.3, "end": end, "reveal": True, "travel": 8,
                                 "fade_out": 0.0, "lines": [], "text": "", "bbox": [CX0 + (CW - 110) // 2, bar_y, CX0 + (CW - 110) // 2 + 110, bar_y + 6],
                                 "font": None, "size": 0, "align": "center", "in_s": 0.35})
                url_fit = fit_text(support, body_font, CW, 90, 1, 42, 22, 1.25)
                if url_fit is None:
                    violations.append("URL does not fit on one line at 22 px")
                    url_fit = fit_text(support, body_font, 4000, 90, 1, 22, 16, 1.25)
                uy = bar_y + 30
                lw = load_font(body_font, url_fit["size"]).getlength(support)
                x0 = CX0 + (CW - lw) / 2
                box = [x0, uy + 0.08 * url_fit["size"], x0 + lw, uy + url_fit["line_h"]]
                head_boxes.append(box)
                elements.append({"kind": "url", "lines": [support], "text": support, "font": body_font, "size": url_fit["size"],
                                 "color": list(text_rgb), "align": "center", "block_w": CW, "line_h": url_fit["line_h"], "x": CX0, "y": uy,
                                 "start": start0 + 0.45, "end": end, "reveal": True, "travel": 10, "fade_out": 0.0, "shadow": media_scene, "bbox": box})
        elif layout == "end_card" and support:
            violations.append("end card has a URL but no title")

        # -- captions
        caption_style = design["caption"]["style"] if media_scene else "plain"
        cap_size = design["caption"]["size"]
        pill_alpha = 0.84
        cap_rows: List[Dict[str, Any]] = []
        for ph in phrases:
            fit = fit_text(ph["text"], body_font, CAP_W, 220, 2, cap_size, 34, 1.22)
            if fit is None:
                violations.append("caption does not fit: %s" % ph["text"][:40])
                continue
            n = len(fit["lines"])
            y = CAP_BOTTOM - fit["line_h"] * n
            lw = max(load_font(body_font, fit["size"]).getlength(l) for l in fit["lines"])
            box = [(W - lw) / 2, y + 0.08 * fit["size"], (W + lw) / 2, y + fit["line_h"] * n]
            if caption_style == "pill":
                box = [box[0] - 34, y - 18, box[2] + 34, y + fit["line_h"] * n + 18]
            cap_boxes.append(box)
            cap_rows.append({"phrase": ph, "fit": fit, "y": y, "box": box})
        if cap_rows:
            union = _bbox_union([r["box"] for r in cap_rows])
        else:
            union = None

        boost = int(sc.get("contrast_boost", 0))  # raised by the review loop after a contrast failure
        target = config.CONTRAST_MIN + 0.35 + 0.6 * boost
        pill_alpha = min(0.95, pill_alpha + 0.04 * boost)
        bottom_alpha = 0.0
        panels: List[Dict[str, Any]] = []
        contrast: Dict[str, Any] = {}
        # -- contrast planning against sampled backgrounds
        bare_layout = {"elements": [], "panels": [], "card": card, "bottom_alpha": 0.0}
        bare = SceneRenderer({**spec, "layout": bare_layout}, design, self.run_dir)
        try:
            times = [min(dur - 0.05, max(0.05, dur * f)) for f in (0.15, 0.5, 0.85)]
            samples = [np.array(bare.frame(t, 0)) for t in times]
        finally:
            bare.close()
        scrim_rgb = self.pal["scrim"]
        head_union = _bbox_union(head_boxes)
        if head_union is not None:
            if media_scene:
                floor = 0.14 + 0.18 * boost
                alpha, ratio = _solve_alpha(samples, head_union, text_rgb, scrim_rgb, floor, target=target)
                fall = 230  # the shade fades out over this many rows above and below the text
                y_top = max(0, int(head_union[1] - 26 - fall))
                y_bot = min(H, int(head_union[3] + 26 + fall))
                plateau = [int(head_union[1] - 26 - y_top), int(head_union[3] + 26 - y_top)]
                panels.append({"bbox": [0, y_top, W, y_bot], "alpha": alpha, "plateau": plateau, "mode": "band"})  # solid behind the text
                contrast["headline"] = ratio
                contrast["headline_scrim_alpha"] = alpha
            else:
                contrast["headline"] = round(_worst_ratio(samples, head_union, text_rgb, scrim_rgb, 0.0), 2)
        if union is not None:
            if caption_style == "pill":
                alpha, ratio = _solve_alpha(samples, union, text_rgb, scrim_rgb, pill_alpha, cap=0.95, target=target)
                pill_alpha = alpha
                contrast["captions"] = ratio
            elif media_scene:
                rows = np.zeros(H, dtype=np.float32)
                rows[H - BOTTOM_ROWS:] = bottom_profile()
                alpha, ratio = _solve_alpha(samples, union, text_rgb, scrim_rgb, 0.30 + 0.12 * boost, alpha_rows=rows, target=target)
                bottom_alpha = alpha
                contrast["captions"] = ratio
            else:
                contrast["captions"] = round(_worst_ratio(samples, union, text_rgb, scrim_rgb, 0.0), 2)
        for key in ("headline", "captions"):
            if key in contrast and contrast[key] < config.CONTRAST_MIN:
                violations.append("%s contrast %.2f is below %.1f" % (key, contrast[key], config.CONTRAST_MIN))

        for r in cap_rows:
            ph, fit = r["phrase"], r["fit"]
            elements.append({"kind": "caption", "lines": fit["lines"], "text": " ".join(fit["lines"]), "font": body_font, "size": fit["size"],
                             "color": list(text_rgb), "align": "center", "block_w": CAP_W, "line_h": fit["line_h"], "x": (W - CAP_W) // 2, "y": r["y"],
                             "start": ph["start"], "end": ph["end"], "reveal": True, "in_s": 0.16, "travel": 8, "fade_out": 0.1,
                             "shadow": media_scene and caption_style != "pill",
                             "pill": [list(scrim_rgb), pill_alpha] if caption_style == "pill" else None, "bbox": r["box"], "phrase_method": ph["method"]})

        # -- safe-zone verdicts
        for el in elements:
            if el["kind"] == "bar":
                continue
            if not _inside_safe(el["bbox"]):
                violations.append("%s '%s' leaves the Safe_Zone: %s" % (el["kind"], el["text"][:30], [round(v) for v in el["bbox"]]))
        return {"elements": elements, "panels": panels, "bottom_alpha": bottom_alpha, "card": card, "bg_mode": mode,
                "violations": violations, "safe_ok": not any("Safe_Zone" in v for v in violations), "contrast": contrast,
                "caption_style": caption_style}

    # ------------------------------------------------------------------ render
    def compose(self, board: Dict[str, Any], audio_infos: Dict[str, Dict[str, Any]], music_path: Optional[Path],
                narration_mode: str, out_path: Path, only: Optional[List[str]] = None) -> Dict[str, Any]:
        scenes = board["scenes"]
        total = board["duration"]
        if not (config.MIN_DURATION_S - 1e-6 <= total <= config.MAX_DURATION_S + 1e-6):
            raise ComposeError("storyboard duration %.2f s is outside 15 to 30 seconds" % total)
        body_scenes = [s for s in scenes if s["role"] == "body"]
        specs: List[Dict[str, Any]] = []
        layouts: List[Dict[str, Any]] = []
        manifest: List[Dict[str, Any]] = []
        for idx, sc in enumerate(scenes):
            body_index = body_scenes.index(sc) if sc in body_scenes else None
            spec = self.scene_spec(sc, idx, body_index, len(body_scenes))
            info = audio_infos.get(sc["line_id"]) if sc.get("line_id") else None
            if sc.get("captions") and squash(sc["overlay"]["headline"]) == squash(sc["narration"]):
                sc["captions"] = False  # the headline already shows the narration word for word
                sc.setdefault("notes", []).append("captions omitted: headline repeats the narration")
            phrases = [] if sc["role"] == "closing" else caption_plan(sc, info if narration_mode != "captions_only" else None)
            layout = self.plan_layout(sc, spec, phrases)
            spec["layout"] = layout
            specs.append(spec)
            layouts.append(layout)
            for el in layout["elements"]:
                if el["kind"] == "bar":
                    continue
                manifest.append({"scene": sc["id"], "kind": el["kind"], "text": el["text"], "bbox": [round(v, 1) for v in el["bbox"]],
                                 "start": round(sc["start"] + el["start"], 3), "end": round(sc["start"] + el["end"], 3),
                                 "font": el["font"], "size": el["size"], "color": el["color"], "pill": bool(el.get("pill"))})
        # -- frame ranges
        bounds = [int(round(s["start"] * FPS)) for s in scenes] + [int(round(total * FPS))]
        jobs = []
        seg_paths: List[Path] = []
        dirty: List[str] = []
        for i, spec in enumerate(specs):
            prev = specs[i - 1] if i > 0 else None
            key_src = json.dumps({"spec": spec, "prev": {k: prev[k] for k in ("id", "duration", "transition", "bg", "layout")} if prev else None,
                                  "design": self.design["id"], "n": [bounds[i], bounds[i + 1]],
                                  "mt": self._mtimes(spec, prev)}, sort_keys=True, default=str)
            digest = hashlib.sha1(key_src.encode("utf-8")).hexdigest()[:12]
            seg = self.work / "segments" / ("%02d-%s-%s.mp4" % (i, spec["id"], digest))
            seg_paths.append(seg)
            if seg.exists() and seg.stat().st_size > 0 and not (only and spec["id"] in only):
                continue
            dirty.append(spec["id"])
            jobs.append({"spec": spec, "prev": prev, "design": self.design, "run_dir": str(self.run_dir), "n0": bounds[i],
                         "n1": bounds[i + 1], "out": str(seg)})
        self._render_jobs(jobs)
        # -- audio
        mix_items: List[Dict[str, Any]] = []
        if narration_mode != "captions_only":
            for sc in scenes:
                info = audio_infos.get(sc["line_id"]) if sc.get("line_id") else None
                if info and sc.get("speech"):
                    mix_items.append({"path": info["path"], "start": sc["start"] + sc["speech"]["lead"], "speech_start": info["speech_start"],
                                      "tempo": sc["speech"].get("tempo", 1.0)})
        mix = audio_mod.build_mix(mix_items, music_path, total, self.work / "audio")
        # -- assemble
        listing = self.work / "segments.txt"
        listing.write_text("".join("file '%s'\n" % str(p).replace("'", "'\\''") for p in seg_paths), encoding="utf-8")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_out = out_path.with_suffix(".tmp.mp4")
        media.run(["-y", "-f", "concat", "-safe", "0", "-i", str(listing), "-i", str(mix["wav"]), "-map", "0:v:0", "-map", "1:a:0",
                   "-c:v", "libx264", "-preset", "medium", "-crf", "17", "-pix_fmt", "yuv420p", "-profile:v", "high", "-r", str(FPS),
                   "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-t", "%.3f" % total, "-movflags", "+faststart", str(tmp_out)], timeout=600)
        os.replace(str(tmp_out), str(out_path))
        info = media.probe(out_path)
        return {"video": rel(out_path, self.run_dir), "probe": info, "layouts": [{"scene": s["id"], **{k: v for k, v in l.items() if k != "elements"}}
                                                                              for s, l in zip(scenes, layouts)],
                "text_manifest": manifest, "rendered_scenes": dirty, "audio": mix["report"],
                "segments": [rel(p, self.run_dir) for p in seg_paths], "specs": [{k: v for k, v in s.items() if k != "layout"} for s in specs]}

    def _mtimes(self, spec: Dict[str, Any], prev: Optional[Dict[str, Any]]) -> List[Any]:
        out = []
        for s in (spec, prev):
            if not s:
                continue
            for key in ("image", "video"):
                p = s["bg"].get(key)
                if p:
                    f = self.run_dir / p
                    out.append([p, f.stat().st_size if f.exists() else -1])
        return out

    def _render_jobs(self, jobs: List[Dict[str, Any]]) -> None:
        if not jobs:
            return
        workers = max(1, min(4, (os.cpu_count() or 2) - 1, len(jobs)))
        if workers > 1:
            try:
                ctx = multiprocessing.get_context("spawn")
                with concurrent.futures.ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
                    futures = [pool.submit(render_segment, j) for j in jobs]
                    for f in futures:
                        f.result()
                return
            except concurrent.futures.process.BrokenProcessPool:
                pass
        for j in jobs:
            render_segment(j)
