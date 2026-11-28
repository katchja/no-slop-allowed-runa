"""Storyboard_Planner (Requirements 9, 11 and 14.2).

plan()   builds Scenes from the verified Script, the Creative_Angle and the Design_System.
retime() sets Scene durations from the measured narration audio and fits the Run into 15 to 30 seconds.
"""
from __future__ import annotations

import copy
import random
from typing import Any, Dict, List, Optional

from . import config
from .ingest import Corpus
from .textstats import split_phrases
from .util import word_count

NEGATIVE_VISUAL_RULES = (
    "Absolutely no text, letters, numbers, logos, watermarks, signs, screens, user interfaces or real people's faces. "
    "Abstract, symbolic and atmospheric imagery only. Do not depict any specific product, brand or device."
)

CAMERAS = ["push_in", "pull_out", "drift_left", "drift_right", "drift_up"]


def pick_hook(script: Dict[str, Any], angle: Dict[str, Any]) -> Dict[str, Any]:
    options = script["hook_options"]
    wanted = [angle["hook_style"]] + list(angle.get("hook_fallbacks", []))
    for style in wanted:
        matches = [h for h in options if h["style"] == style and word_count(h["narration"]) <= config.HOOK_TARGET_MAX_WORDS]
        if matches:
            return matches[0]
    for style in wanted:
        matches = [h for h in options if h["style"] == style]
        if matches:
            return matches[0]
    return sorted(options, key=lambda h: word_count(h["narration"]))[0]


def image_prompt(visual_idea: str, design: Dict[str, Any], extra: str = "") -> str:
    idea = visual_idea.strip().rstrip(".")
    return ("%s. Style: %s. Composition: vertical 9:16 frame, calm negative space in the upper-middle third so text can sit there, "
            "main subject low in the frame. %s %s" % (idea, design["image_style"], NEGATIVE_VISUAL_RULES, extra)).strip()


def abstract_prompt(design: Dict[str, Any]) -> str:
    """A safer, more abstract prompt used after a content-safety rejection or a failed visual check."""
    return ("Soft abstract gradient light and gentle texture, no objects, no figures. Style: %s. Vertical 9:16 frame with calm negative "
            "space. %s" % (design["image_style"], NEGATIVE_VISUAL_RULES))


def video_prompt(visual_idea: str, camera: str) -> str:
    move = {"push_in": "a slow push-in", "pull_out": "a slow pull-back", "drift_left": "a slow drift to the left",
            "drift_right": "a slow drift to the right", "drift_up": "a slow upward drift"}.get(camera, "a slow camera drift")
    return ("%s, with %s and gentle natural motion in the scene. Smooth, elegant, subtle. No text, no people, no cuts."
            % (visual_idea.strip().rstrip("."), move))


def plan(script: Dict[str, Any], angle: Dict[str, Any], design: Dict[str, Any], corpus: Corpus, seed: int,
         image_generation: bool = True) -> Dict[str, Any]:
    rng = random.Random(seed + 7)
    hook = pick_hook(script, angle)
    lines = [hook] + list(script["body"]) + [script["closing"]]
    source_ids = [img.id for img in corpus.images]
    product_cursor = 0
    scenes: List[Dict[str, Any]] = []
    layouts = list(design["layouts"])
    last_layout = None
    consecutive_typo = 0
    has_product_beat = any(b.get("shows_product") for b in script["body"])
    promoted = False
    zoom_total = max(1, len(lines) - 1)

    for idx, line in enumerate(lines):
        role = line["role"]
        kind = "generated_symbolic"
        source_id: Optional[str] = None
        if role == "hook":
            kind = "typographic" if angle["id"] == "source_quote_open" else "generated_symbolic"
        elif role == "closing":
            kind = "source" if source_ids else "typographic"
            if source_ids:
                source_id = source_ids[min(len(source_ids) - 1, product_cursor)]
        else:
            wants_product = bool(line.get("shows_product"))
            if source_ids and not has_product_beat and not promoted and line["tag"] == "claim":
                wants_product = True
                promoted = True
            if wants_product and source_ids:
                kind = "source"
                source_id = source_ids[product_cursor % len(source_ids)]
                product_cursor += 1
            elif rng.random() < angle["typographic_bias"] and consecutive_typo < 2:
                kind = "typographic"
            else:
                kind = "generated_symbolic"
        if kind == "generated_symbolic" and not image_generation:
            kind = "typographic"
        consecutive_typo = consecutive_typo + 1 if kind == "typographic" else 0

        if role == "closing":
            layout = "end_card"
        elif kind == "typographic":
            layout = "typographic_full" if not line["on_screen"]["support"] else "statement_center"
        else:
            options = [l for l in layouts if l != last_layout] or layouts
            layout = options[idx % len(options)] if role != "hook" else "statement_center"
        last_layout = layout if layout not in ("end_card", "typographic_full") else last_layout

        camera = CAMERAS[idx % len(CAMERAS)]
        zoom = 0.0
        if angle["camera"] == "push_in":
            camera = "push_in" if idx % 3 != 2 else "drift_left"
        elif angle["camera"] == "pull_out":
            camera = "pull_out" if idx % 2 == 0 else "drift_up"
        elif angle["camera"] == "drift":
            camera = ["drift_left", "drift_right", "drift_up", "push_in"][idx % 4]
        elif angle["camera"] == "zoom_progression":
            camera = "push_in"
            zoom = idx / float(zoom_total)
        if kind == "source":
            camera = "push_in" if camera in ("pull_out", "drift_up") else camera

        transition = angle.get("transition") or design["motion"]["transition"]
        if role == "closing":
            transition = "crossfade" if transition == "cut" else transition

        scene = {
            "id": "S%d" % (idx + 1),
            "line_id": line["id"],
            "role": role,
            "narration": line["narration"],
            "overlay": dict(line["on_screen"]),
            "visual_kind": kind,
            "visual_idea": line["visual_idea"],
            "image_prompt": image_prompt(line["visual_idea"], design) if kind == "generated_symbolic" else None,
            "video_prompt": None,
            "video": False,
            "source_image_id": source_id,
            "layout": layout,
            "transition": transition,
            "camera": camera,
            "zoom_progress": round(zoom, 3),
            "captions": bool(line["narration"]) and not (kind == "typographic" and line["narration"].strip().lower() == line["on_screen"]["headline"].strip().lower()),
            "start": 0.0, "end": 0.0, "duration": 0.0,
            "speech": None,
            "assets": {"image": None, "video": None},
            "fallbacks": [],
            "est_seconds": round(word_count(line["narration"]) / 2.6 + angle["lead"] + angle["tail"], 2) if line["narration"] else 2.6,
        }
        scenes.append(scene)

    # Promote the first generated scenes to image-to-video (never source scenes).
    video_budget = config.MAX_VIDEO_SCENES
    for sc in scenes:
        if video_budget <= 0:
            break
        if sc["visual_kind"] == "generated_symbolic":
            sc["video"] = True
            sc["video_prompt"] = video_prompt(sc["visual_idea"], sc["camera"])
            video_budget -= 1
    _assign_estimates(scenes)
    return {"hook_id": hook["id"], "hook_style": hook["style"], "scenes": scenes, "retimed": False}


def _assign_estimates(scenes: List[Dict[str, Any]]) -> None:
    t = 0.0
    for sc in scenes:
        d = min(config.SCENE_MAX_S, max(config.SCENE_MIN_S, sc["est_seconds"]))
        sc["start"], sc["duration"] = round(t, 3), round(d, 3)
        t += d
        sc["end"] = round(t, 3)


def total_duration(scenes: List[Dict[str, Any]]) -> float:
    return round(sum(s["duration"] for s in scenes), 3)


# --------------------------------------------------------------------------- retime
def retime(board: Dict[str, Any], audio: Dict[str, Dict[str, Any]], angle: Dict[str, Any], design: Dict[str, Any],
           captions_only: bool = False) -> Dict[str, Any]:
    """Sets Scene durations from measured narration. `audio` maps line_id to
    {"path","duration","speech_start","speech_end","tempo"}. Returns the board with a `timing_report`."""
    scenes = board["scenes"]
    lead_default, tail_default = angle["lead"], angle["tail"]
    report: Dict[str, Any] = {"hook_over_3s": False, "padded": 0.0, "atmosphere_scenes": 0}
    for sc in scenes:
        lead = 0.10 if sc["role"] == "hook" else lead_default
        tail = tail_default
        info = audio.get(sc["line_id"])
        if sc["role"] == "closing":
            speech_len = 0.0
            if info:
                tempo = float(info.get("tempo", 1.0))
                speech_len = (info["speech_end"] - info["speech_start"]) / tempo
            dur = max(config.CLOSING_MIN_S + 0.7, lead + speech_len + 1.0)
            sc["speech"] = {"lead": round(lead, 3), "length": round(speech_len, 3), "tempo": float(info.get("tempo", 1.0)) if info else 1.0} if info else None
        elif sc["narration"] and info and not captions_only:
            tempo = float(info.get("tempo", 1.0))
            speech_len = (info["speech_end"] - info["speech_start"]) / tempo
            if sc["role"] == "hook":
                room = config.HOOK_END_MAX_S - lead - 0.12
                if speech_len > room:
                    tempo = min(1.25, tempo * speech_len / room)
                    info["tempo"] = tempo
                    speech_len = (info["speech_end"] - info["speech_start"]) / tempo
                tail = max(0.08, min(tail, config.HOOK_END_MAX_S - lead - speech_len))
                if lead + speech_len > config.HOOK_END_MAX_S:
                    report["hook_over_3s"] = True
            dur = lead + speech_len + tail
            sc["speech"] = {"lead": round(lead, 3), "length": round(speech_len, 3), "tempo": tempo}
        elif sc["narration"]:
            dur = word_count(sc["narration"]) / config.FALLBACK_WORDS_PER_SECOND + 0.5
            sc["speech"] = None
        else:
            dur = sc.get("est_seconds", 2.6)
            sc["speech"] = None
        floor = config.SCENE_MIN_S
        sc["duration"] = round(min(config.SCENE_MAX_S, max(floor, dur)), 3)
        if sc["role"] == "hook":
            sc["duration"] = round(min(config.HOOK_END_MAX_S, sc["duration"]), 3)

    total = total_duration(scenes)
    # Fit into 15 to 30 seconds. Short: lengthen pauses first, then add calm atmosphere scenes with no claims.
    if total < config.MIN_DURATION_S:
        room = [(s, config.SCENE_MAX_S - s["duration"]) for s in scenes if s["role"] != "hook"]
        need = config.MIN_DURATION_S - total + 0.05
        capacity = sum(max(0.0, r) for _, r in room)
        grow = min(need, capacity, 1.2 * max(1, len(room)))
        if capacity > 0 and grow > 0:
            for s, r in room:
                s["duration"] = round(s["duration"] + grow * max(0.0, r) / capacity, 3)
            report["padded"] = round(grow, 2)
        total = total_duration(scenes)
        guard = 0
        while total < config.MIN_DURATION_S and len(scenes) < 8 and guard < 3:
            guard += 1
            gap = config.MIN_DURATION_S - total + 0.05
            dur = round(min(config.SCENE_MAX_S, max(config.SCENE_MIN_S + 1.0, gap)), 3)
            closing_index = next((i for i, s in enumerate(scenes) if s["role"] == "closing"), len(scenes))
            template = scenes[max(0, closing_index - 1)]
            atmo = copy.deepcopy(template)
            atmo.update({
                "id": "A%d" % (report["atmosphere_scenes"] + 1), "line_id": None, "role": "atmosphere", "narration": "",
                "overlay": {"headline": "", "support": ""}, "captions": False, "speech": None, "video": False, "video_prompt": None,
                "source_image_id": None, "visual_kind": "generated_symbolic" if template["visual_kind"] != "typographic" else "typographic",
                "visual_idea": "slow abstract light and texture, calm and open", "layout": "statement_center",
                "assets": {"image": None, "video": None}, "fallbacks": [], "duration": dur,
            })
            atmo["image_prompt"] = image_prompt(atmo["visual_idea"], design) if atmo["visual_kind"] == "generated_symbolic" else None
            scenes.insert(closing_index, atmo)
            report["atmosphere_scenes"] += 1
            total = total_duration(scenes)
    if total > config.MAX_DURATION_S:
        # tighten tails and pauses, never the narration itself
        excess = total - config.MAX_DURATION_S + 0.05
        trims = [(s, max(0.0, s["duration"] - config.SCENE_MIN_S)) for s in scenes if s["role"] != "hook"]
        capacity = sum(t for _, t in trims)
        if capacity > 0:
            cut = min(excess, capacity)
            for s, t in trims:
                s["duration"] = round(s["duration"] - cut * t / capacity, 3)
        total = total_duration(scenes)
    t = 0.0
    for sc in scenes:
        sc["start"] = round(t, 3)
        t += sc["duration"]
        sc["end"] = round(t, 3)
    board["retimed"] = True
    board["duration"] = round(t, 3)
    report["total"] = board["duration"]
    board["timing_report"] = report
    return board


# ------------------------------------------------------------------------- captions
def caption_plan(scene: Dict[str, Any], audio_info: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Caption phrases with times relative to the Scene start. Boundaries snap to detected pauses."""
    if not scene.get("captions") or not scene.get("narration"):
        return []
    phrases = split_phrases(scene["narration"], max_words=5)
    if not phrases:
        return []
    speech = scene.get("speech")
    if speech and audio_info:
        tempo = float(speech.get("tempo", 1.0))
        t0 = speech["lead"]
        length = speech["length"]
        pauses = [((p[0] - audio_info["speech_start"]) / tempo + t0, (p[1] - audio_info["speech_start"]) / tempo + t0)
                  for p in audio_info.get("pauses", [])]
        method = "speech_bounds_with_pause_snapping"
    else:
        t0 = 0.25
        length = max(0.8, scene["duration"] - 0.5)
        pauses = []
        method = "reading_pace_estimate"
    weights = [max(1, len(p)) for p in phrases]
    total_w = float(sum(weights))
    plan: List[Dict[str, Any]] = []
    cursor = t0
    acc = 0.0
    for i, (phrase, w) in enumerate(zip(phrases, weights)):
        acc += w
        end = t0 + length * (acc / total_w)
        if i < len(phrases) - 1 and pauses:
            near = min(pauses, key=lambda p: abs((p[0] + p[1]) / 2.0 - end))
            mid = (near[0] + near[1]) / 2.0
            if abs(mid - end) <= 0.35 and mid > cursor + 0.2:
                end = mid
        if i == len(phrases) - 1:
            end = t0 + length
        plan.append({"text": phrase, "start": round(cursor, 3), "end": round(max(cursor + 0.2, end), 3), "method": method})
        cursor = end
    # hold the last phrase through the pause that follows speech
    plan[-1]["end"] = round(min(scene["duration"] - 0.05, plan[-1]["end"] + 0.25), 3)
    return plan
