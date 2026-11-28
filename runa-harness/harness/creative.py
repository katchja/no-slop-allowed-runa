"""Creative_Director (Requirement 10): Creative_Angle and Design_System catalogs and the seeded selection."""
from __future__ import annotations

import copy
import random
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from . import config

# --------------------------------------------------------------------------- angles
# An angle changes structure, pacing and visual treatment. It never changes which verified Claims are used.
ANGLES: List[Dict[str, Any]] = [
    {"id": "question_led", "label": "Question-led",
     "hook_style": "question", "hook_fallbacks": ["statement"], "pacing": "measured", "lead": 0.18, "tail": 0.45,
     "typographic_bias": 0.2, "transition": None, "camera": "push_in", "mood_tags": ["friendly", "human", "playful", "warm"],
     "summary": "Opens on a question, then answers it beat by beat with an unhurried rhythm."},
    {"id": "analogy_first", "label": "Analogy-first",
     "hook_style": "analogy", "hook_fallbacks": [], "pacing": "measured", "lead": 0.2, "tail": 0.45,
     "typographic_bias": 0.1, "transition": "crossfade", "camera": "drift", "mood_tags": ["playful", "warm", "human", "calm"],
     "requires_hook_style": "analogy",
     "summary": "Opens on the familiar comparison, then reveals what the subject really is."},
    {"id": "quiet_statement", "label": "Quiet statement",
     "hook_style": "statement", "hook_fallbacks": ["question"], "pacing": "slow", "lead": 0.25, "tail": 0.7,
     "typographic_bias": 0.45, "transition": "crossfade", "camera": "pull_out", "mood_tags": ["calm", "premium", "minimal", "literary", "spiritual", "luxurious"],
     "summary": "Long pauses, large type and slow light. One calm idea at a time."},
    {"id": "big_to_small", "label": "Big idea to detail",
     "hook_style": "statement", "hook_fallbacks": ["question"], "pacing": "measured", "lead": 0.18, "tail": 0.4,
     "typographic_bias": 0.2, "transition": "push", "camera": "zoom_progression", "mood_tags": ["scientific", "technical", "serious", "futuristic"],
     "summary": "The camera moves steadily inward as the story narrows from the big idea to its detail."},
    {"id": "source_quote_open", "label": "Opens on a quote",
     "hook_style": "quote", "hook_fallbacks": [], "pacing": "slow", "lead": 0.25, "tail": 0.6,
     "typographic_bias": 0.5, "transition": "crossfade", "camera": "drift", "mood_tags": ["literary", "romantic", "serious", "spiritual"],
     "requires_hook_style": "quote",
     "summary": "Opens on a short line quoted from the source, set as type, then explains it."},
    {"id": "rapid_fire", "label": "Rapid fire",
     "hook_style": "statement", "hook_fallbacks": ["question"], "pacing": "fast", "lead": 0.1, "tail": 0.18,
     "typographic_bias": 0.25, "transition": "push", "camera": "push_in", "mood_tags": ["energetic", "bold", "rebellious", "urban", "playful"],
     "summary": "Short scenes, tight cuts and quick pushes that keep the pulse up."},
    {"id": "step_by_step", "label": "Step by step",
     "hook_style": "question", "hook_fallbacks": ["statement"], "pacing": "measured", "lead": 0.15, "tail": 0.35,
     "typographic_bias": 0.3, "transition": "push", "camera": "drift", "mood_tags": ["technical", "minimal", "friendly", "scientific"],
     "progress_bar": True,
     "summary": "A progress line fills as each beat lands, so the viewer always knows where they are."},
]

# --------------------------------------------------------------------------- design systems
_LAYOUTS = ["statement_center", "lower_third", "top_anchor"]

DESIGN_SYSTEMS: List[Dict[str, Any]] = [
    {"id": "editorial_noir", "label": "Editorial Noir", "theme": "dark", "on_media": "text",
     "palette": {"bg": "#0B0B0D", "bg2": "#1B1A22", "text": "#F4EFE6", "accent": "#E7B04A", "scrim": "#050506"},
     "fonts": {"headline": "DMSerifDisplay-Regular.ttf", "body": "Poppins-Medium.ttf"},
     "caption": {"style": "pill", "size": 54, "uppercase": False},
     "layouts": _LAYOUTS,
     "motion": {"easing": "easeOutCubic", "transition": "crossfade", "transition_s": 0.45, "text_in_s": 0.55, "ken_burns": 0.07},
     "image_style": "cinematic low-key photography, deep charcoal shadows with one warm amber highlight, soft film grain, shallow depth of field, quiet and elegant, vertical 9:16 composition",
     "music_style": "slow cinematic ambient piano with soft strings, warm and intimate, instrumental",
     "voice": {"speech": "George", "alternate": "Elegant_Man"},
     "mood_tags": ["premium", "literary", "serious", "luxurious", "calm"]},
    {"id": "paper_light", "label": "Paper Light", "theme": "light", "on_media": "bg",
     "palette": {"bg": "#F4EDE2", "bg2": "#E7DAC6", "text": "#1D1A16", "accent": "#C2492F", "scrim": "#1D1A16"},
     "fonts": {"headline": "InstrumentSerif-Regular.ttf", "body": "Barlow-SemiBold.ttf"},
     "caption": {"style": "pill", "size": 56, "uppercase": False},
     "layouts": _LAYOUTS,
     "motion": {"easing": "easeInOutCubic", "transition": "crossfade", "transition_s": 0.5, "text_in_s": 0.6, "ken_burns": 0.06},
     "image_style": "soft natural window light on textured paper and linen, muted earthy palette of cream and terracotta, quiet editorial still-life, generous negative space, vertical 9:16 composition",
     "music_style": "gentle acoustic guitar with soft piano, warm and hopeful, no percussion, instrumental",
     "voice": {"speech": "Sarah", "alternate": "Calm_Woman"},
     "mood_tags": ["warm", "human", "literary", "earthy", "friendly", "romantic"]},
    {"id": "electric_grid", "label": "Electric Grid", "theme": "dark", "on_media": "text",
     "palette": {"bg": "#070B22", "bg2": "#17106B", "text": "#F1F4FF", "accent": "#37F2DF", "scrim": "#03051A"},
     "fonts": {"headline": "ArchivoBlack-Regular.ttf", "body": "SpaceMono-Bold.ttf"},
     "caption": {"style": "plain", "size": 50, "uppercase": False},
     "layouts": _LAYOUTS,
     "motion": {"easing": "easeOutQuart", "transition": "push", "transition_s": 0.35, "text_in_s": 0.45, "ken_burns": 0.09},
     "image_style": "glossy abstract 3D forms floating in deep indigo space, neon cyan and magenta edge light, crisp, high contrast, futuristic, vertical 9:16 composition",
     "music_style": "minimal electronic pulse with warm analog synth pads, modern and restrained, instrumental",
     "voice": {"speech": "Liam", "alternate": "Casual_Guy"},
     "mood_tags": ["futuristic", "technical", "energetic", "bold", "urban"]},
    {"id": "sunrise_pop", "label": "Sunrise Pop", "theme": "light", "on_media": "bg",
     "palette": {"bg": "#FFF3E2", "bg2": "#FFD6A5", "text": "#2A1744", "accent": "#FF5A36", "scrim": "#2A1744"},
     "fonts": {"headline": "Poppins-ExtraBold.ttf", "body": "Poppins-Medium.ttf"},
     "caption": {"style": "pill", "size": 54, "uppercase": False},
     "layouts": _LAYOUTS,
     "motion": {"easing": "easeOutBack", "transition": "push", "transition_s": 0.35, "text_in_s": 0.5, "ken_burns": 0.08},
     "image_style": "bold flat vector illustration, saturated sunrise gradients of coral, peach and violet, simple geometric shapes, playful, clean edges, vertical 9:16 composition",
     "music_style": "upbeat feel-good indie pop instrumental with bright ukulele and light claps, sunny",
     "voice": {"speech": "Jessica", "alternate": "Lively_Girl"},
     "mood_tags": ["playful", "energetic", "friendly", "bold"]},
    {"id": "mono_brutal", "label": "Mono Brutal", "theme": "dark", "on_media": "text",
     "palette": {"bg": "#0A0A0A", "bg2": "#242424", "text": "#FFFFFF", "accent": "#FF2D2D", "scrim": "#000000"},
     "fonts": {"headline": "BebasNeue-Regular.ttf", "body": "IBMPlexMono-Medium.ttf"},
     "caption": {"style": "plain", "size": 48, "uppercase": False},
     "layouts": _LAYOUTS,
     "motion": {"easing": "easeOutQuart", "transition": "cut", "transition_s": 0.2, "text_in_s": 0.35, "ken_burns": 0.1},
     "image_style": "high-contrast black-and-white photography, hard directional light, gritty texture, one single red element, brutalist composition, vertical 9:16 composition",
     "music_style": "dark minimal beat with a deep bass pulse, tense and modern, instrumental",
     "voice": {"speech": "Roger", "alternate": "Determined_Man"},
     "mood_tags": ["rebellious", "bold", "urban", "serious", "energetic"]},
    {"id": "forest_calm", "label": "Forest Calm", "theme": "dark", "on_media": "text",
     "palette": {"bg": "#0E2A20", "bg2": "#1E4A38", "text": "#F2ECDD", "accent": "#D8B56D", "scrim": "#04100B"},
     "fonts": {"headline": "YoungSerif-Regular.ttf", "body": "Barlow-Medium.ttf"},
     "caption": {"style": "pill", "size": 56, "uppercase": False},
     "layouts": _LAYOUTS,
     "motion": {"easing": "easeInOutCubic", "transition": "crossfade", "transition_s": 0.6, "text_in_s": 0.65, "ken_burns": 0.06},
     "image_style": "macro nature photography of moss, leaves and water drops, deep emerald with golden light, organic textures, soft-focus background, calm, vertical 9:16 composition",
     "music_style": "calm ambient pads with soft harp and quiet nature textures, meditative, instrumental",
     "voice": {"speech": "Charlotte", "alternate": "Wise_Woman"},
     "mood_tags": ["calm", "earthy", "spiritual", "warm", "human"]},
    {"id": "ocean_glass", "label": "Ocean Glass", "theme": "dark", "on_media": "text",
     "palette": {"bg": "#061A2C", "bg2": "#0E3C66", "text": "#EAF6FF", "accent": "#62E3E8", "scrim": "#020A12"},
     "fonts": {"headline": "BarlowCondensed-Bold.ttf", "body": "Poppins-Medium.ttf"},
     "caption": {"style": "plain", "size": 52, "uppercase": False},
     "layouts": _LAYOUTS,
     "motion": {"easing": "easeInOutCubic", "transition": "crossfade", "transition_s": 0.4, "text_in_s": 0.5, "ken_burns": 0.07},
     "image_style": "translucent glass and water refractions, deep ocean blues with aqua highlights, clean modern studio lighting, serene and precise, vertical 9:16 composition",
     "music_style": "clean modern ambient with soft pulses and airy synths, optimistic, instrumental",
     "voice": {"speech": "Daniel", "alternate": "Elegant_Man"},
     "mood_tags": ["scientific", "technical", "calm", "premium", "minimal"]},
]

for _ds in DESIGN_SYSTEMS:
    _ds["safe_zone"] = {"left": config.SAFE_LEFT, "right": config.SAFE_RIGHT, "top": config.SAFE_TOP, "bottom": config.SAFE_BOTTOM}


def angle_by_id(angle_id: str) -> Dict[str, Any]:
    return next(a for a in ANGLES if a["id"] == angle_id)


def design_by_id(design_id: str) -> Dict[str, Any]:
    return next(d for d in DESIGN_SYSTEMS if d["id"] == design_id)


def palette_rgb(design: Dict[str, Any], key: str) -> Tuple[int, int, int]:
    h = design["palette"][key].lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


# --------------------------------------------------------------------------- selection
def _overlap(a: Sequence[str], b: Sequence[str]) -> int:
    return len(set(a) & set(b))


def choose(mood_tags: Sequence[str], hook_styles: Sequence[str], recent: Sequence[Dict[str, Optional[str]]],
           other_pairs: Set[Tuple[str, str]], seed: int) -> Dict[str, Any]:
    """Seeded and deterministic for the same inputs (Requirement 10.8).

    recent: the 3 most recent archived runs of the same Brief_Name, newest first, each {"angle", "design"}.
    other_pairs: (angle, design) pairs used by the latest run of every other brief in outputs/.
    """
    rng = random.Random(seed)
    available = set(hook_styles)
    eligible = [a for a in ANGLES if a.get("requires_hook_style") is None or a["requires_hook_style"] in available]
    recent_angles = {r.get("angle") for r in recent if r.get("angle")}
    recent_designs = {r.get("design") for r in recent if r.get("design")}

    def pairs(strict_recent: bool, strict_others: bool) -> List[Tuple[Dict[str, Any], Dict[str, Any]]]:
        out = []
        for a in eligible:
            if strict_recent and a["id"] in recent_angles:
                continue
            for d in DESIGN_SYSTEMS:
                if strict_recent and d["id"] in recent_designs:
                    continue
                if strict_others and (a["id"], d["id"]) in other_pairs:
                    continue
                out.append((a, d))
        return out

    relaxed: List[str] = []
    options = pairs(True, True)
    if not options:
        options = pairs(True, False)
        relaxed.append("other-brief pairs")
    if not options:
        options = pairs(False, True)
        relaxed.append("recent-run exclusion")
    if not options:
        options = pairs(False, False)
    weights = []
    for a, d in options:
        weights.append(1.0 + 2.0 * _overlap(mood_tags, a["mood_tags"]) + 2.0 * _overlap(mood_tags, d["mood_tags"]))
    angle, design = rng.choices(options, weights=weights, k=1)[0]
    shared_a = sorted(set(mood_tags) & set(angle["mood_tags"]))
    shared_d = sorted(set(mood_tags) & set(design["mood_tags"]))
    rationale = (
        "Brief mood tags %s. Angle '%s' shares %s; design system '%s' shares %s. "
        "Excluded recent angles %s and recent design systems %s from the 3 most recent archived runs of this brief. "
        "Avoided %d (angle, design) pairs used by the latest runs of other briefs. %s"
        % (list(mood_tags) or "none (profile gave no mood tags)", angle["id"], shared_a or "nothing in common (chosen for variety)",
           design["id"], shared_d or "nothing in common (chosen for variety)", sorted(recent_angles), sorted(recent_designs),
           len(other_pairs), ("Relaxed: %s." % ", ".join(relaxed)) if relaxed else "")
    ).strip()
    return {"angle": copy.deepcopy(angle), "design": copy.deepcopy(design), "rationale": rationale,
            "eligible_angles": [a["id"] for a in eligible], "candidates": len(options), "relaxed": relaxed}
