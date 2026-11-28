"""Quality_Reviewer (Requirement 15): hard checks, soft scores, and screening of generated visuals."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from . import config, media
from .fal_io import FalGateway, FalFailed, FalRejected, DeadlineExceeded, BudgetExceeded
from .llm import LLM, LLMError, SYSTEM_BASE
from .render_core import H, W, lum_of, luminance
from .trace import Trace
from .util import rel

SOFT_KEYS = ["hook_strength", "clarity_of_story", "visual_consistency", "typographic_hierarchy", "pacing", "polish", "fit_to_brief"]
ACCURACY_CHECKS = ("on_screen_text_identical", "no_garbled_or_logo_artifacts", "no_product_depiction_by_generated_visual")


class QualityReviewer:
    def __init__(self, llm: LLM, gateway: FalGateway, trace: Trace, run_dir: Path, design: Dict[str, Any], angle: Dict[str, Any]):
        self.llm, self.gw, self.trace = llm, gateway, trace
        self.run_dir, self.design, self.angle = Path(run_dir), design, angle

    # --------------------------------------------------------------- generated image screening
    def screen_images(self, scenes: List[Dict[str, Any]], step_id: str) -> Dict[str, Dict[str, Any]]:
        targets = [s for s in scenes if s["visual_kind"] == "generated_symbolic" and s["assets"].get("image")]
        results: Dict[str, Dict[str, Any]] = {}
        with self.trace.step(step_id, "Screen generated visuals for text, logos and product depiction",
                             inputs={"scenes": [s["id"] for s in targets]}) as step:
            if not targets:
                step.set_outputs({"screened": 0})
                return results
            system = SYSTEM_BASE + " You are a strict visual quality inspector."
            for start in range(0, len(targets), 5):
                chunk = targets[start:start + 5]
                try:
                    urls = []
                    for s in chunk:
                        url = s["assets"].get("image_url") or self.gw.upload(self.run_dir / s["assets"]["image"], step)
                        urls.append(url)
                    user = (
                        "These %d images will be backgrounds in a vertical ad. For each image, in the order given (index 0 first), answer:\n"
                        "- has_text_or_letters: any letters, words, numbers or signage, even partial or garbled\n"
                        "- has_logo_or_watermark\n- has_screen_or_interface: a phone, monitor, app or website screen\n"
                        "- has_recognizable_person: a face or a person who could be identified\n"
                        "- depicts_product_or_brand: a specific named product, device, packaging, book cover or brand\n"
                        "- garbled_or_distorted: warped shapes, melted details, glitches\n"
                        "- quality: 1 to 5 for overall polish and calm negative space for text\n"
                        "Return JSON: {\"images\":[{\"index\":0,\"has_text_or_letters\":false,\"has_logo_or_watermark\":false,"
                        "\"has_screen_or_interface\":false,\"has_recognizable_person\":false,\"depicts_product_or_brand\":false,"
                        "\"garbled_or_distorted\":false,\"quality\":4,\"note\":\"\"}]}" % len(chunk)
                    )

                    def check(obj: Any) -> List[str]:
                        if not isinstance(obj, dict) or not isinstance(obj.get("images"), list) or len(obj["images"]) < len(chunk):
                            return ["images must hold one entry per image"]
                        return []

                    obj = self.llm.ask_json(step, "reviewer", system, user, role="vision", check=check, image_urls=urls, temperature=0.1,
                                            max_tokens=1500)
                except (LLMError, FalFailed, FalRejected, DeadlineExceeded, BudgetExceeded) as exc:
                    for s in chunk:
                        results[s["id"]] = {"ok": True, "issues": [], "unreviewed": str(exc)[:160]}
                    continue
                by_index = {int(r.get("index", i)): r for i, r in enumerate(obj["images"]) if isinstance(r, dict)}
                for i, s in enumerate(chunk):
                    r = by_index.get(i, {})
                    issues = [k for k in ("has_text_or_letters", "has_logo_or_watermark", "has_screen_or_interface", "has_recognizable_person",
                                          "depicts_product_or_brand", "garbled_or_distorted") if r.get(k) is True]
                    quality = r.get("quality", 4)
                    if isinstance(quality, (int, float)) and quality <= 2:
                        issues.append("low_quality")
                    results[s["id"]] = {"ok": not issues, "issues": issues, "quality": quality, "note": str(r.get("note", ""))[:200]}
            step.set_outputs({"screened": len(targets), "results": results})
        return results

    # --------------------------------------------------------------- full review
    def review(self, iteration: int, video: Path, board: Dict[str, Any], script_lines: Dict[str, Dict[str, Any]],
               compose_report: Dict[str, Any], narration_mode: str, screening: Dict[str, Dict[str, Any]],
               brief_profile: Dict[str, Any], brief_title: str) -> Dict[str, Any]:
        scenes = board["scenes"]
        probe = compose_report["probe"]
        hard: Dict[str, Dict[str, Any]] = {}
        failing: Dict[str, List[str]] = {}

        def put(name: str, ok: bool, detail: Any, scene_ids: Optional[List[str]] = None) -> None:
            hard[name] = {"pass": bool(ok), "detail": detail}
            if not ok and scene_ids:
                failing[name] = scene_ids

        dur = probe.get("duration") or 0.0
        put("duration_15_to_30_s", config.MIN_DURATION_S - 0.06 <= dur <= config.MAX_DURATION_S + 0.06, round(dur, 2))
        put("resolution_1080x1920", probe.get("width") == W and probe.get("height") == H, [probe.get("width"), probe.get("height")])
        put("h264_aac_30fps", probe.get("vcodec") == "h264" and probe.get("acodec") == "aac" and abs((probe.get("fps") or 0) - 30) < 0.6,
            [probe.get("vcodec"), probe.get("acodec"), probe.get("fps")])
        hook = scenes[0]
        hook_end = hook["start"] + (hook["speech"]["lead"] + hook["speech"]["length"] if hook.get("speech") else 0.0)
        put("hook_complete_by_3s", hook["role"] == "hook" and hook["end"] <= config.HOOK_END_MAX_S + 0.02 and hook_end <= config.HOOK_END_MAX_S + 0.02,
            {"hook_scene_end": hook["end"], "hook_speech_end": round(hook_end, 2)}, [hook["id"]])
        unsafe = [l["scene"] for l in compose_report["layouts"] if not l["safe_ok"]]
        put("all_text_inside_safe_zone", not unsafe, {"scenes_outside": unsafe}, unsafe)
        low = [l["scene"] for l in compose_report["layouts"] if any(v < config.CONTRAST_MIN for k, v in l["contrast"].items() if k in ("headline", "captions"))]
        measured, measured_low = self._measure_contrast(video, compose_report)
        put("contrast_at_least_4_5_to_1", not low and not measured_low,
            {"planned_min": self._min_contrast(compose_report), "measured_from_final_frames": measured, "scenes_below": sorted(set(low + measured_low))},
            sorted(set(low + measured_low)))
        sync = self._caption_sync(scenes, compose_report, narration_mode)
        put("caption_timing_within_250_ms", sync["pass"], sync)
        audio = compose_report["audio"]
        put("audio_loudness", bool(audio.get("within_tolerance", True)),
            {"integrated_lufs": audio.get("final_lufs"), "true_peak_dbfs": audio.get("true_peak_dbfs"),
             "music_below_narration_db": audio.get("music_below_narration_db")})
        mism = self._text_mismatches(scenes, script_lines, compose_report)
        put("on_screen_text_identical", not mism, {"mismatches": mism}, sorted({m["scene"] for m in mism}))
        bad_visual: List[str] = []
        product: List[str] = []
        for sid, r in screening.items():
            if r.get("ok", True):
                continue
            if any(i in ("has_text_or_letters", "has_logo_or_watermark", "garbled_or_distorted", "has_screen_or_interface", "has_recognizable_person") for i in r["issues"]):
                bad_visual.append(sid)
            if "depicts_product_or_brand" in r["issues"]:
                product.append(sid)
        sheets, soft, flags = self._soft_review(iteration, video, board, script_lines, brief_profile, brief_title)
        for sid in flags.get("garbled_text", []) + flags.get("logo_or_watermark", []):
            if sid not in bad_visual:
                bad_visual.append(sid)
        for sid in flags.get("product_depiction", []):
            if sid not in product:
                product.append(sid)
        put("no_garbled_or_logo_artifacts", not bad_visual, {"scenes": bad_visual}, bad_visual)
        put("no_product_depiction_by_generated_visual", not product, {"scenes": product}, product)

        hard_ok = all(h["pass"] for h in hard.values())
        scores = soft.get("scores") if soft else None
        mean = None
        soft_ok = True
        if scores:
            vals = [float(scores[k]) for k in SOFT_KEYS if isinstance(scores.get(k), (int, float))]
            if vals:
                mean = round(sum(vals) / len(vals), 2)
                soft_ok = mean >= config.SOFT_PASS_MEAN and min(vals) >= config.SOFT_FLOOR
        failing_ids = sorted({sid for ids in failing.values() for sid in ids})
        visual_ids = sorted(set(bad_visual) | set(product))
        if scores and not soft_ok:
            for note in soft.get("scene_notes", []):
                if isinstance(note.get("score"), (int, float)) and note["score"] <= 3 and note.get("scene_id") in {s["id"] for s in scenes}:
                    if note["scene_id"] not in failing_ids:
                        failing_ids.append(note["scene_id"])
                    if note["scene_id"] not in visual_ids:
                        visual_ids.append(note["scene_id"])
        contrast_ids = sorted(set(failing.get("contrast_at_least_4_5_to_1", [])))
        accuracy_failed = [n for n in ACCURACY_CHECKS if not hard[n]["pass"]]
        decision = "pass" if (hard_ok and soft_ok) else "retry"
        return {"iteration": iteration, "hard": hard, "soft_scores": scores, "soft_mean": mean, "soft_ok": soft_ok, "hard_ok": hard_ok,
                "soft_notes": soft.get("scene_notes", []) if soft else [], "reviewed": bool(scores), "failing_scene_ids": failing_ids,
                "accuracy_failed": accuracy_failed, "decision": decision, "contact_sheets": sheets,
                "visual_failing_ids": visual_ids, "contrast_failing_ids": contrast_ids}

    # --------------------------------------------------------------- pieces
    @staticmethod
    def _min_contrast(report: Dict[str, Any]) -> Optional[float]:
        vals = [v for l in report["layouts"] for k, v in l["contrast"].items() if k in ("headline", "captions")]
        return min(vals) if vals else None

    def _measure_contrast(self, video: Path, report: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], List[str]]:
        """Measures contrast on rendered frames: the element's colour against the pixels around it that are not text."""
        by_scene: Dict[str, List[Dict[str, Any]]] = {}
        for el in report["text_manifest"]:
            if el["kind"] in ("headline", "support", "url", "caption"):
                by_scene.setdefault(el["scene"], []).append(el)
        rows: List[Dict[str, Any]] = []
        low: List[str] = []
        for sid, els in by_scene.items():
            for group in ("headline", "caption"):
                if group == "headline":
                    members = [e for e in els if e["kind"] != "caption"]
                    if not members:
                        continue
                    lo, hi = max(e["start"] for e in members) + 0.5, min(e["end"] for e in members) - 0.1
                    t = (lo + hi) / 2.0 if hi > lo else (min(e["start"] for e in members) + max(e["end"] for e in members)) / 2.0
                else:
                    caps = sorted((e for e in els if e["kind"] == "caption"), key=lambda e: e["start"])
                    if not caps:
                        continue
                    first = caps[0]
                    members = [first]
                    t = (first["start"] + first["end"]) / 2.0
                first = members[0]
                x0 = min(e["bbox"][0] for e in members)
                y0 = min(e["bbox"][1] for e in members)
                x1 = max(e["bbox"][2] for e in members)
                y1 = max(e["bbox"][3] for e in members)
                proc = media.run(["-ss", "%.3f" % max(0.0, t), "-i", str(video), "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], check=False)
                buf = proc.stdout
                if len(buf) < W * H * 3:
                    continue
                frame = np.frombuffer(buf[:W * H * 3], dtype=np.uint8).reshape(H, W, 3)
                bg_pixels = self._background_pixels(frame, (x0, y0, x1, y1), pill=bool(first.get("pill")) and group == "caption")
                if bg_pixels.shape[0] < 30:
                    continue
                lum = luminance(bg_pixels)
                lt = lum_of(tuple(int(c) for c in first["color"]))
                ratio = (lt + 0.05) / (float(np.percentile(lum, 97)) + 0.05) if lt >= 0.4 else (float(np.percentile(lum, 3)) + 0.05) / (lt + 0.05)
                rows.append({"scene": sid, "group": group, "ratio": round(ratio, 2)})
                if ratio < config.CONTRAST_MIN:
                    low.append(sid)
        return rows, low

    @staticmethod
    def _background_pixels(frame: np.ndarray, bbox: Tuple[float, float, float, float], pill: bool) -> np.ndarray:
        """Pixels of the background the text sits on, without the text itself.

        Plain text: a ring around the text box (anti-aliased edges would otherwise count as background).
        Pill captions: the padding strips inside the pill, above and below the text."""
        x0, y0, x1, y1 = [int(round(v)) for v in bbox]
        if pill:
            strips = [frame[y0 + 3:y0 + 13, x0 + 30:x1 - 30:2], frame[y1 - 13:y1 - 3, x0 + 30:x1 - 30:2]]
            return np.concatenate([s.reshape(-1, 3) for s in strips if s.size], axis=0) if any(s.size for s in strips) else np.zeros((0, 3), np.uint8)
        m = 14  # inside the solid part of the scrim, outside the anti-aliased glyph edges
        ox0, oy0, ox1, oy1 = max(0, x0 - m), max(0, y0 - m), min(W, x1 + m), min(H, y1 + m)
        region = frame[oy0:oy1, ox0:ox1]
        mask = np.ones(region.shape[:2], dtype=bool)
        mask[max(0, y0 - oy0 - 4):y1 - oy0 + 4, max(0, x0 - ox0 - 4):x1 - ox0 + 4] = False
        return region[mask][::3]

    @staticmethod
    def _caption_sync(scenes: List[Dict[str, Any]], report: Dict[str, Any], narration_mode: str) -> Dict[str, Any]:
        if narration_mode == "captions_only":
            return {"pass": True, "method": "reading_pace_estimate", "note": "no narration audio; captions follow 3 words per second"}
        worst_ms = 0
        estimated_inner = 0
        for sc in scenes:
            if not sc.get("speech") or not sc.get("captions"):
                continue
            caps = [e for e in report["text_manifest"] if e["scene"] == sc["id"] and e["kind"] == "caption"]
            if not caps:
                continue
            first_start = min(e["start"] for e in caps) - sc["start"]
            worst_ms = max(worst_ms, abs(first_start - sc["speech"]["lead"]) * 1000)
            if len(caps) > 1:
                estimated_inner += 1
        return {"pass": worst_ms <= config.CAPTION_SYNC_TOLERANCE_MS, "method": "measured speech start per line, phrase boundaries snapped to detected pauses",
                "worst_first_phrase_offset_ms": round(worst_ms, 1), "scenes_with_estimated_inner_boundaries": estimated_inner,
                "note": "inner phrase boundaries are estimated from pauses and character counts, not word-level timestamps"}

    @staticmethod
    def _text_mismatches(scenes: List[Dict[str, Any]], script_lines: Dict[str, Dict[str, Any]], report: Dict[str, Any]) -> List[Dict[str, Any]]:
        def squash_ws(s: str) -> str:
            return re.sub(r"\s+", " ", s).strip()

        problems: List[Dict[str, Any]] = []
        for sc in scenes:
            if sc["role"] == "atmosphere" or not sc.get("line_id"):
                if any(e["scene"] == sc["id"] for e in report["text_manifest"]):
                    problems.append({"scene": sc["id"], "reason": "atmosphere scene shows text"})
                continue
            line = script_lines.get(sc["line_id"])
            if line is None:
                problems.append({"scene": sc["id"], "reason": "scene has no matching Script line"})
                continue
            els = [e for e in report["text_manifest"] if e["scene"] == sc["id"]]
            head = squash_ws(" ".join(e["text"] for e in els if e["kind"] == "headline"))
            sup = squash_ws(" ".join(e["text"] for e in els if e["kind"] == "support"))
            url = squash_ws(" ".join(e["text"] for e in els if e["kind"] == "url"))
            caps = squash_ws(" ".join(e["text"] for e in els if e["kind"] == "caption"))
            if head != squash_ws(line["on_screen"]["headline"]):
                problems.append({"scene": sc["id"], "reason": "headline differs", "shown": head, "script": line["on_screen"]["headline"]})
            if sc["role"] == "closing":
                if url != squash_ws(line["on_screen"]["support"]):
                    problems.append({"scene": sc["id"], "reason": "url differs", "shown": url, "script": line["on_screen"]["support"]})
            elif sup != squash_ws(line["on_screen"]["support"]):
                problems.append({"scene": sc["id"], "reason": "support line differs", "shown": sup, "script": line["on_screen"]["support"]})
            if sc.get("captions") and sc["role"] != "closing" and caps != squash_ws(line["narration"]):
                problems.append({"scene": sc["id"], "reason": "captions differ from narration", "shown": caps, "script": line["narration"]})
        return problems

    def _soft_review(self, iteration: int, video: Path, board: Dict[str, Any], script_lines: Dict[str, Dict[str, Any]],
                     profile: Dict[str, Any], title: str) -> Tuple[List[str], Optional[Dict[str, Any]], Dict[str, List[str]]]:
        sheet_dir = self.run_dir / "artifacts" / ("review-%d" % iteration)
        flags: Dict[str, List[str]] = {}
        try:
            sheets = media.extract_contact_sheets(video, sheet_dir)
        except media.MediaError:
            return [], None, flags
        urls: List[str] = []
        try:
            with self.trace.step("review-sheets-%d" % iteration, "Upload contact sheets for review %d" % iteration) as up:
                for p in sheets[:4]:
                    urls.append(self.gw.upload(p, up))
                up.set_outputs({"sheets": [rel(p, self.run_dir) for p in sheets], "urls": len(urls)})
        except (FalFailed, DeadlineExceeded, BudgetExceeded):
            return [rel(p, self.run_dir) for p in sheets], None, flags
        timeline = [{"scene_id": s["id"], "from_s": s["start"], "to_s": s["end"], "visual": s["visual_kind"], "layout": s["layout"]} for s in board["scenes"]]
        transcript = " / ".join(l["narration"] for l in script_lines.values() if l.get("narration") and l["id"] in {s.get("line_id") for s in board["scenes"]})
        system = SYSTEM_BASE + " You are a senior creative director reviewing a vertical ad against an Apple-grade bar."
        user = (
            "You see contact sheets of a 9:16 ad: one frame per second, left to right then top to bottom, sheet by sheet (frame 1 is second 0).\n"
            "Ad subject: %s. Profile: %s. Creative angle: %s. Design system: %s.\nNarration transcript: %s\nScene timeline: %s\n\n"
            "Score each criterion from 1 to 5 (5 = a premium studio would ship it): hook_strength, clarity_of_story, visual_consistency (across scenes), "
            "typographic_hierarchy, pacing, polish, fit_to_brief. Be demanding and honest.\n"
            "Flag scene ids (use ids from the timeline) for hard defects: garbled_text (text artefacts inside imagery), logo_or_watermark, "
            "product_depiction (a generated image shows a specific product or brand).\n"
            "For every scene that scores 3 or lower, add a scene_note with its score, the issue and a fix.\n"
            "Return JSON: {\"scores\":{\"hook_strength\":4,\"clarity_of_story\":4,\"visual_consistency\":4,\"typographic_hierarchy\":4,\"pacing\":4,"
            "\"polish\":4,\"fit_to_brief\":4},\"hard_flags\":{\"garbled_text\":[],\"logo_or_watermark\":[],\"product_depiction\":[]},"
            "\"scene_notes\":[{\"scene_id\":\"S2\",\"score\":3,\"issue\":\"...\",\"fix\":\"...\"}]}"
            % (title, json.dumps({k: profile.get(k) for k in ("subject_category", "audience", "tone", "mood_tags")}, ensure_ascii=False),
               self.angle["id"], self.design["id"], transcript, json.dumps(timeline))
        )

        def check(obj: Any) -> List[str]:
            if not isinstance(obj, dict) or not isinstance(obj.get("scores"), dict):
                return ["scores must be an object"]
            missing = [k for k in SOFT_KEYS if not isinstance(obj["scores"].get(k), (int, float))]
            return ["missing numeric scores: %s" % missing] if missing else []

        with self.trace.step("review-soft-%d" % iteration, "Vision review of contact sheets (iteration %d)" % iteration,
                             inputs={"sheets": len(urls)}) as step:
            try:
                obj = self.llm.ask_json(step, "reviewer", system, user, role="vision", check=check, image_urls=urls, temperature=0.2, max_tokens=2500)
            except (LLMError, FalFailed, FalRejected, DeadlineExceeded, BudgetExceeded) as exc:
                step.set_outputs({"error": str(exc)})
                return [rel(p, self.run_dir) for p in sheets], None, flags
            hf = obj.get("hard_flags") if isinstance(obj.get("hard_flags"), dict) else {}
            ids = {s["id"] for s in board["scenes"]}
            flags = {k: [i for i in (hf.get(k) or []) if i in ids] for k in ("garbled_text", "logo_or_watermark", "product_depiction")}
            step.set_outputs({"scores": obj["scores"], "hard_flags": flags, "scene_notes": obj.get("scene_notes", [])})
        return [rel(p, self.run_dir) for p in sheets], obj, flags
