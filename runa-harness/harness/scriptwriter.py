"""Script_Writer (Requirement 7) plus the Minimal_Safe_Script (Glossary)."""
from __future__ import annotations

import copy
import json
import re
import unicodedata
from typing import Any, Dict, List, Optional

from . import config
from .feynman import FeynmanError, _facts_json
from .ingest import Corpus
from .llm import LLM, LLMError, SYSTEM_BASE
from .feynman import COMPARISON_MARKERS
from .textstats import SourceIndex, unsupported_tokens
from .trace import Trace
from .util import word_count

TAGS = ("claim", "analogy", "non_claim")
HOOK_STYLES = ("statement", "question", "analogy", "quote")

_ALLOWED = re.compile(r"[^A-Za-z0-9\u00c0-\u024f \.,;:!?'\"\u2018\u2019\u201c\u201d\u2013\u2014\u2026\-\(\)/&%+#@$\u00b7]")
_MAP = {"\u00a0": " ", "\u2212": "-", "\u2010": "-", "\u2011": "-", "`": "'", "\u00b4": "'", "\u2022": "\u00b7"}


def sanitize_text(text: Any) -> str:
    s = unicodedata.normalize("NFKC", str(text or ""))
    for a, b in _MAP.items():
        s = s.replace(a, b)
    s = _ALLOWED.sub("", s)
    return re.sub(r"\s+", " ", s).strip()


# ------------------------------------------------------------------ structure
def _line(raw: Dict[str, Any], line_id: str, role: str) -> Dict[str, Any]:
    on_screen = raw.get("on_screen") if isinstance(raw.get("on_screen"), dict) else {}
    headline = sanitize_text(raw.get("headline", on_screen.get("headline", "")))
    support = sanitize_text(raw.get("support", on_screen.get("support", "")))
    return {
        "id": line_id,
        "role": role,
        "style": str(raw.get("style", "statement")) if role == "hook" else None,
        "narration": sanitize_text(raw.get("narration", "")),
        "on_screen": {"headline": headline, "support": support},
        "tag": raw.get("tag") if raw.get("tag") in TAGS else "claim",
        "passage_ids": [p for p in (raw.get("passage_ids") or []) if isinstance(p, str)],
        "visual_idea": sanitize_text(raw.get("visual_idea", "")),
        "shows_product": bool(raw.get("shows_product", False)),
    }


def normalise_script(obj: Dict[str, Any], brief_title: str, brief_url: Optional[str],
                     analogy: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    hooks = [_line(h, "H%d" % (i + 1), "hook") for i, h in enumerate(obj.get("hook_options") or []) if isinstance(h, dict)]
    body = [_line(b, "L%d" % (i + 1), "body") for i, b in enumerate(obj.get("body") or []) if isinstance(b, dict)]
    closing_raw = obj.get("closing") if isinstance(obj.get("closing"), dict) else {}
    closing = _line(closing_raw, "C1", "closing")
    closing["on_screen"] = {"headline": brief_title, "support": brief_url or ""}  # exactly as in the Brief
    if not closing["narration"]:
        closing["tag"] = "non_claim"
    try:
        target = int(round(float(obj.get("target_duration", 22))))
    except (TypeError, ValueError):
        target = 22
    return {
        "target_duration": min(30, max(15, target)),
        "hook_options": hooks,
        "body": body,
        "closing": closing,
        "analogy": analogy,
        "origin": "model",
    }


def all_lines(script: Dict[str, Any]) -> List[Dict[str, Any]]:
    return list(script["hook_options"]) + list(script["body"]) + [script["closing"]]


def line_texts(line: Dict[str, Any]) -> List[str]:
    return [t for t in (line["narration"], line["on_screen"]["headline"], line["on_screen"]["support"]) if t]


def overlay_words(line: Dict[str, Any]) -> int:
    return word_count(line["on_screen"]["headline"]) + word_count(line["on_screen"]["support"])


def structural_problems(script: Dict[str, Any], allow_long_hook: bool = False, min_hooks: int = 2,
                        min_body: int = config.BODY_MIN) -> List[str]:
    """min_hooks and min_body are lowered only for a script the Verification_Gate has pruned, where blocked lines are gone."""
    problems: List[str] = []
    hooks, body, closing = script["hook_options"], script["body"], script["closing"]
    if not (min_hooks <= len(hooks) <= 4):
        problems.append("hook_options must hold %d to 4 alternatives (statement and question at least), found %d" % (min_hooks, len(hooks)))
    for h in hooks:
        n = word_count(h["narration"])
        if n == 0:
            problems.append("hook %s has no narration" % h["id"])
        if n > config.HOOK_MAX_WORDS:
            problems.append("hook %s has %d words (max %d)" % (h["id"], n, config.HOOK_MAX_WORDS))
        if h["style"] not in HOOK_STYLES:
            problems.append("hook %s style must be one of %s" % (h["id"], list(HOOK_STYLES)))
    if hooks and not any(word_count(h["narration"]) <= config.HOOK_TARGET_MAX_WORDS for h in hooks):
        problems.append("at least one hook must have %d words or fewer so it ends inside 3 seconds" % config.HOOK_TARGET_MAX_WORDS)
    if not (min_body <= len(body) <= config.BODY_MAX):
        problems.append("body must have %d to %d beats, found %d" % (min_body, config.BODY_MAX, len(body)))
    for b in body:
        n = word_count(b["narration"])
        if n == 0:
            problems.append("beat %s has no narration" % b["id"])
        if n > config.MAX_LINE_WORDS:
            problems.append("beat %s has %d narration words (max %d)" % (b["id"], n, config.MAX_LINE_WORDS))
    for line in hooks + body:
        if overlay_words(line) > config.OVERLAY_MAX_WORDS:
            problems.append("line %s has %d on-screen words (max %d)" % (line["id"], overlay_words(line), config.OVERLAY_MAX_WORDS))
        if not line["on_screen"]["headline"]:
            problems.append("line %s needs an on-screen headline" % line["id"])
        if not line["visual_idea"]:
            problems.append("line %s needs a visual_idea" % line["id"])
    for line in hooks + body:
        if line["tag"] == "analogy" and not COMPARISON_MARKERS.search(line["narration"] + " " + line["on_screen"]["headline"]):
            problems.append("analogy line %s must be phrased as a comparison (like, imagine, think of, similar to)" % line["id"])
    if word_count(closing["narration"]) > 8:
        problems.append("closing narration has more than 8 words")
    if hooks and body:
        shortest = min(word_count(h["narration"]) for h in hooks)
        total = shortest + sum(word_count(b["narration"]) for b in body) + word_count(closing["narration"])
        limit = config.MAX_WORDS_PER_SECOND * script["target_duration"]
        if total > limit:
            problems.append("narration has %d words but %d seconds allows %.0f (2.8 words per second)" % (total, script["target_duration"], limit))
    return problems


def preflight_problems(script: Dict[str, Any], index: SourceIndex) -> List[str]:
    """Cheap deterministic pass so the writer fixes obvious unsupported tokens before the Verification_Gate runs."""
    problems: List[str] = []
    for line in all_lines(script):
        if line["role"] == "closing":
            texts = [line["narration"]]
        else:
            texts = line_texts(line)
        for text in texts:
            for p in unsupported_tokens(text, index):
                problems.append("line %s uses the %s \"%s\" which the sources do not contain; remove or replace it" % (line["id"], p["kind"], p["token"]))
    return problems


# -------------------------------------------------------------------- prompts
SCHEMA_TEXT = (
    "{\"target_duration\":22,\n"
    " \"hook_options\":[{\"style\":\"statement\",\"narration\":\"...\",\"headline\":\"...\",\"support\":\"\",\"tag\":\"claim\",\"passage_ids\":[\"P1\"],\"visual_idea\":\"...\"}],\n"
    " \"body\":[{\"narration\":\"...\",\"headline\":\"...\",\"support\":\"\",\"tag\":\"claim\",\"passage_ids\":[\"P2\"],\"visual_idea\":\"...\",\"shows_product\":false}],\n"
    " \"closing\":{\"narration\":\"\",\"tag\":\"non_claim\",\"passage_ids\":[],\"visual_idea\":\"...\"}}"
)

WRITER_SYSTEM = (
    SYSTEM_BASE + " You are a senior writer of short vertical ads in the manner of Apple product films: calm, concrete, "
    "human, one idea per line, nothing decorative."
)


def _writer_user(brief_title: str, brief_url: Optional[str], profile: Dict[str, Any], simplified: Dict[str, Any],
                 facts: List[Dict[str, Any]], thin: bool) -> str:
    analogy = simplified.get("analogy")
    thin_note = ("The sources are thin. Write fewer words and keep every line to what the facts say; short is correct.\n" if thin else "")
    structure = (
        "Write the script for a vertical ad of 15 to 30 seconds (choose target_duration).\n\n"
        "Structure\n"
        "- hook_options: 2 to 4 alternative openers, each at most %d words and spoken in under 3 seconds. Styles: "
        "\"statement\", \"question\", \"analogy\" (only if an analogy is given below), \"quote\" (only if a source passage holds a "
        "verbatim quote of 6 words or fewer that works as an opener). Give at least a statement and a question.\n"
        "- body: %d to %d beats. Each beat is one idea, narration at most %d words, plain spoken English.\n"
        "- closing: narration at most 8 words, may be empty, must contain no claim. The end card shows the title and URL; do not write them.\n"
        "- Every hook and body line has headline (at most 6 words) and optional support (at most 6 words), 12 words in total at most. "
        "They name the idea; they do not repeat the narration word for word.\n"
        "- visual_idea: one sentence describing an abstract, symbolic or atmospheric image for the line. No text, letters, logos, "
        "screens or interfaces, real people, or depiction of the product itself. Set shows_product true only for a beat that is "
        "literally about what the product is (the pipeline then shows the product's own image).\n\n"
        "Accuracy rules (a separate fact-checker will test every line)\n"
        "- Every factual statement must come from the facts below. Tag each line: \"claim\" (states a fact; list its passage_ids), "
        "\"analogy\" (a figurative comparison, phrased as a comparison), or \"non_claim\" (a question or rhetorical line that asserts nothing).\n"
        "- Use no number, name, date, quotation, price or award unless it appears in the sources. Use best, first, only, fastest and "
        "similar words only when the sources say so.\n"
        "- No statements about the author, other products, or the future beyond the sources. No promotions, discounts, prices or availability.\n"
        "- Plain words and short sentences, written to be heard. Use only letters, digits and basic punctuation.\n"
        % (config.HOOK_MAX_WORDS, config.BODY_MIN, config.BODY_MAX, config.MAX_LINE_WORDS)
    )
    material = (
        "Subject title: %s\nSubject URL: %s\nBrief profile (inferred items guide tone only): %s\n"
        "Simplified explanation: %s\nAnalogy: %s\nFacts:\n%s\n\n"
        "Return JSON in this shape:\n%s"
        % (brief_title, brief_url or "(none)", json.dumps(profile, ensure_ascii=False), simplified.get("simplified", ""),
           json.dumps(analogy, ensure_ascii=False) if analogy else "none", _facts_json(facts), SCHEMA_TEXT)
    )
    return structure + thin_note + "\n" + material


def write_script(llm: LLM, trace: Trace, corpus: Corpus, profile: Dict[str, Any], simplified: Dict[str, Any],
                 facts: List[Dict[str, Any]]) -> Dict[str, Any]:
    brief = corpus.brief
    index = SourceIndex(corpus.full_text() + " " + (brief.url or ""))
    valid_ids = set(corpus.prompt_ids())
    analogy = simplified.get("analogy")
    user = _writer_user(brief.title or "", brief.url, profile, simplified, facts, corpus.thin)

    def build(obj: Any) -> Optional[Dict[str, Any]]:
        if not isinstance(obj, dict):
            return None
        return normalise_script(obj, brief.title or "", brief.url, analogy)

    def check_structural(obj: Any) -> List[str]:
        script = build(obj)
        if script is None:
            return ["reply must be a JSON object"]
        probs = structural_problems(script)
        for line in all_lines(script):
            if line["tag"] == "claim" and line["role"] != "closing":
                bad = [p for p in line["passage_ids"] if p not in valid_ids]
                if not line["passage_ids"] or bad:
                    probs.append("claim line %s must cite valid passage ids" % line["id"])
        return probs

    def check_full(obj: Any) -> List[str]:
        probs = check_structural(obj)
        if probs:
            return probs
        return preflight_problems(build(obj), index)

    with trace.step("feynman-5-script", "Feynman stage 5: hook and narration script",
                    inputs={"simplified_words": word_count(simplified.get("simplified", "")), "analogy": bool(analogy),
                            "thin_source": corpus.thin}) as step:
        system = WRITER_SYSTEM
        try:
            try:
                obj = llm.ask_json(step, "writer", system, user, check=check_full, temperature=0.7, max_tokens=3500)
            except LLMError:
                obj = llm.ask_json(step, "writer", system, user, check=check_structural, temperature=0.5, max_tokens=3500)
        except LLMError as exc:
            step.set_outputs({"error": str(exc)})
            raise FeynmanError(str(exc))
        script = build(obj)
        assert script is not None
        step.set_outputs({"script": script})
    return script


def revise_script(llm: LLM, trace: Trace, corpus: Corpus, script: Dict[str, Any], issues: List[Dict[str, Any]],
                  step_id: str, name: str, reason: str) -> Dict[str, Any]:
    """Rewrites or deletes the lines named in `issues`. Used for failed claims and for shortening."""
    brief = corpus.brief
    valid_ids = set(corpus.prompt_ids())
    analogy = script.get("analogy")
    current = {
        "target_duration": script["target_duration"],
        "hook_options": [_export(h) for h in script["hook_options"]],
        "body": [_export(b) for b in script["body"]],
        "closing": _export(script["closing"]),
    }
    user = (
        "Revise this ad script. Reason: %s\n\nIssues to fix (line ids refer to the script):\n%s\n\n"
        "Rules: rewrite each flagged line so every statement is supported by a source passage, or turn it into a "
        "non_claim (a question or a line that asserts nothing). You may drop a hook option only if at least 2 remain. "
        "Keep the structure, word limits (hook at most %d words, body narration at most %d words, on-screen total at most %d words) "
        "and the tag rules. Keep lines that are not flagged exactly as they are.\n\n"
        "Current script:\n%s\n\n%s\n\nReturn the full corrected script in this shape:\n%s"
        % (reason, json.dumps(issues, ensure_ascii=False, indent=1), config.HOOK_MAX_WORDS, config.MAX_LINE_WORDS,
           config.OVERLAY_MAX_WORDS, json.dumps(current, ensure_ascii=False, indent=1), corpus.prompt_block(), SCHEMA_TEXT)
    )

    def build(obj: Any) -> Optional[Dict[str, Any]]:
        return normalise_script(obj, brief.title or "", brief.url, analogy) if isinstance(obj, dict) else None

    def check(obj: Any) -> List[str]:
        s = build(obj)
        if s is None:
            return ["reply must be a JSON object"]
        probs = structural_problems(s)
        for line in all_lines(s):
            if line["tag"] == "claim" and line["role"] != "closing":
                bad = [p for p in line["passage_ids"] if p not in valid_ids]
                if not line["passage_ids"] or bad:
                    probs.append("claim line %s must cite valid passage ids" % line["id"])
        return probs

    with trace.step(step_id, name, inputs={"issues": issues, "reason": reason}) as step:
        try:
            obj = llm.ask_json(step, "writer", WRITER_SYSTEM, user, check=check, temperature=0.4, max_tokens=3500)
        except LLMError as exc:
            step.set_outputs({"error": str(exc)})
            raise
        revised = build(obj)
        assert revised is not None
        step.set_outputs({"script": revised})
    return revised


def _export(line: Dict[str, Any]) -> Dict[str, Any]:
    out = {
        "narration": line["narration"], "headline": line["on_screen"]["headline"], "support": line["on_screen"]["support"],
        "tag": line["tag"], "passage_ids": line["passage_ids"], "visual_idea": line["visual_idea"],
    }
    if line["role"] == "hook":
        out["style"] = line["style"]
    if line["role"] == "body":
        out["shows_product"] = line["shows_product"]
    return out


# ------------------------------------------------------------ Minimal_Safe_Script
_BREAK_WORDS = {"and", "but", "or", "then", "that", "which", "without", "with", "as", "so", "because", "to", "for", "from",
                "into", "in", "on", "by", "while", "when", "where", "who"}


def _balance(ws: List[str], limit: int) -> List[str]:
    """Splits a run of words into near-equal chunks, preferring to start a chunk on a conjunction or preposition."""
    n = len(ws)
    if n <= limit:
        return [" ".join(ws)]
    parts = -(-n // limit)
    size = n / float(parts)
    cuts: List[int] = []
    prev = 0
    for k in range(1, parts):
        target = int(round(size * k))
        best = target
        found = False
        for d in range(0, 4):
            for cand in (target - d, target + d):
                if prev + 2 <= cand <= n - 2 and cand - prev <= limit and ws[cand].lower().strip(",;:") in _BREAK_WORDS:
                    best, found = cand, True
                    break
            if found:
                break
        cuts.append(best)
        prev = best
    bounds = [0] + cuts + [n]
    chunks = [ws[bounds[i]:bounds[i + 1]] for i in range(len(bounds) - 1)]
    if any(len(c) > limit or len(c) == 0 for c in chunks):  # a preferred break overflowed: use even cuts
        bounds = [0] + [int(round(size * k)) for k in range(1, parts)] + [n]
        chunks = [ws[bounds[i]:bounds[i + 1]] for i in range(len(bounds) - 1)]
    return [" ".join(c) for c in chunks if c]


def _chunks(sentence: str, limit: int = 12) -> List[str]:
    """Splits a sentence at natural breaks. The chunks joined together equal the sentence."""
    sentence = sentence.strip()
    if len(sentence.split()) <= limit:
        return [sentence]
    out: List[str] = []
    for piece in re.split(r"(?<=[,;:])\s+", sentence):
        out.extend(_balance(piece.split(), limit))
    merged: List[str] = []
    for chunk in out:
        if merged and len((merged[-1] + " " + chunk).split()) <= limit:
            merged[-1] = merged[-1] + " " + chunk
        else:
            merged.append(chunk)
    return merged


def minimal_safe_script(corpus: Corpus) -> Dict[str, Any]:
    brief = corpus.brief
    title = sanitize_text(brief.title or brief.name)
    sources = [p for p in corpus.passages if p.id.startswith("B") and p.text.strip() != (brief.title or "").strip()]
    if not sources:
        sources = [p for p in corpus.passages if p.id.startswith(("M", "T"))][:1]
    chunks: List[Dict[str, Any]] = []
    for p in sources:
        for sentence in re.split(r"(?<=[.!?])\s+", p.text.strip()):
            for chunk in _chunks(sanitize_text(sentence)):
                if chunk:
                    chunks.append({"text": chunk, "pid": p.id})
    chunks = chunks[:config.BODY_MAX]
    if not chunks:
        chunks = [{"text": title, "pid": (corpus.passages[0].id if corpus.passages else "B1")}]
    title_pid = next((p.id for p in corpus.passages if sanitize_text(p.text) == title), chunks[0]["pid"])
    hook_words = title.split()
    hook_text = " ".join(hook_words[:config.HOOK_MAX_WORDS])
    script = {
        "target_duration": 20,
        "hook_options": [{
            "id": "H1", "role": "hook", "style": "statement", "narration": hook_text,
            "on_screen": {"headline": hook_text, "support": ""}, "tag": "claim", "passage_ids": [title_pid],
            "visual_idea": "soft abstract light and texture that suggests calm curiosity", "shows_product": False,
        }],
        "body": [{
            "id": "L%d" % (i + 1), "role": "body", "style": None, "narration": c["text"],
            "on_screen": {"headline": c["text"], "support": ""}, "tag": "claim", "passage_ids": [c["pid"]],
            "visual_idea": "quiet abstract shapes and gentle gradients", "shows_product": False,
        } for i, c in enumerate(chunks)],
        "closing": {
            "id": "C1", "role": "closing", "style": None, "narration": "", "on_screen": {"headline": brief.title or title, "support": brief.url or ""},
            "tag": "non_claim", "passage_ids": [], "visual_idea": "a calm closing frame", "shows_product": False,
        },
        "analogy": None,
        "origin": "minimal_safe",
    }
    return script


def script_for_trace(script: Dict[str, Any]) -> Dict[str, Any]:
    return copy.deepcopy(script)
