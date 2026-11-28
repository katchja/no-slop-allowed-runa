"""Constants taken from requirements.md. Keep every tunable number here.

No fal endpoint identifiers live in this file (Requirement 12.3). Those are in
config/model_registry.json only.
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FONT_DIR = ROOT / "fonts"
REGISTRY_PATH = ROOT / "config" / "model_registry.json"
OUTPUTS_DIR = ROOT / "outputs"

# Output video (Requirement 13.3)
FRAME_W = 1080
FRAME_H = 1920
FPS = 30
MIN_DURATION_S = 15.0
MAX_DURATION_S = 30.0

# Safe_Zone: outer 64 px left/right, top 192 px, bottom 384 px (Glossary)
SAFE_LEFT = 64
SAFE_RIGHT = 64
SAFE_TOP = 192
SAFE_BOTTOM = 384
SAFE_RECT = (SAFE_LEFT, SAFE_TOP, FRAME_W - SAFE_RIGHT, FRAME_H - SAFE_BOTTOM)  # x0, y0, x1, y1

# Source ingestion (Requirement 2)
FETCH_TIMEOUT_S = 20
FETCH_MAX_REDIRECTS = 5
RENDER_TIMEOUT_S = 30
THIN_SOURCE_CHARS = 500
MAX_SOURCE_IMAGES = 8
MIN_SOURCE_IMAGE_SIDE = 320
MAX_PROMPT_CORPUS_CHARS = 16000

# Feynman limits (Requirements 4 to 7)
PLAIN_MIN_SENTENCES = 3
PLAIN_MAX_SENTENCES = 8
PLAIN_MAX_WORDS_PER_SENTENCE = 20
PLAIN_MAX_GRADE = 8.0
GAP_MAX_CYCLES = 2
SIMPLIFIED_MAX_WORDS = 60
HOOK_MAX_WORDS = 10          # requirement ceiling
HOOK_TARGET_MAX_WORDS = 6    # writer target so the Hook ends inside 3.0 s
BODY_MIN, BODY_MAX = 2, 4
MAX_WORDS_PER_SECOND = 2.8
MAX_LINE_WORDS = 12
OVERLAY_MAX_WORDS = 12

# Verification (Requirement 8)
VERIFY_MAX_REWRITES = 3
# After the rewrites, lines that still fail are blocked and the rest is re-verified. A re-check can flag another line, so
# blocking repeats for up to this many passes before the Harness gives up and publishes the Minimal_Safe_Script.
VERIFY_MAX_PRUNE_PASSES = 3

# Storyboard (Requirement 11)
SCENE_MIN_S = 1.5
SCENE_MAX_S = 6.0
HOOK_END_MAX_S = 3.0
CLOSING_MIN_S = 2.0

# fal generation (Requirement 12 and 16)
MAX_INFLIGHT = 4
MAX_IMAGE_REQUESTS = 12
MAX_VIDEO_REQUESTS = 6
TIMEOUTS_S = {"image": 90, "video": 300, "speech": 60, "music": 120, "language": 120, "vision": 90}
LLM_ATTEMPTS = 2  # language and vision calls: one retry, then the next registered model
RETRY_ATTEMPTS = 3
RETRY_BASE_S = 2.0
MAX_VIDEO_SCENES = 3

# Audio (Requirement 14)
NARRATION_MAX_TOTAL_S = 28.0
MUSIC_BELOW_NARRATION_DB = 14.0
MUSIC_FADE_OUT_S = 1.0
TARGET_LUFS = -16.0
LUFS_TOLERANCE = 2.0
TRUE_PEAK_LIMIT_DBFS = -1.0
FALLBACK_WORDS_PER_SECOND = 3.0

# Quality review (Requirement 15)
CONTRAST_MIN = 4.5
CAPTION_SYNC_TOLERANCE_MS = 250
SOFT_PASS_MEAN = 4.0
SOFT_FLOOR = 3
MAX_REVIEW_RETRIES = 2

# Run limits (Requirement 16)
RUN_DEADLINE_S = 12 * 60
RUN_LIMIT_S = 15 * 60

# Trace (Requirement 17)
TRACE_INLINE_LIMIT_BYTES = 20 * 1024
TOOL_RESULT_CHAR_LIMIT = 4000

# Creative (Requirement 10)
RECENT_HISTORY_WINDOW = 3
