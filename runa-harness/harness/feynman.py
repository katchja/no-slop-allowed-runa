"""Feynman_Engine: the five-stage research-to-plain-language conversion (Requirements 3 to 6).

Stage 1  research          -> Fact_Sheet and Brief_Profile
Stage 2  explain           -> Plain_Explanation for a curious beginner
Stage 3  find the gaps     -> audit, search the sources, repair or cut (at most 2 cycles)
Stage 4  simplify          -> Simplified_Explanation and Analogy
Stage 5  script            -> see scriptwriter.py

Every step is recorded in the trace under the ids named in the requirements.
"""
from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Tuple

from . import config
from .ingest import Corpus
from .llm import LLM, LLMError, SYSTEM_BASE
from .textstats import flesch_kincaid_grade
from .trace import Trace
from .util import squash, word_count

MOOD_VOCAB = ["calm", "warm", "playful", "bold", "technical", "premium", "human", "literary", "energetic",
              "minimal", "futuristic", "earthy", "romantic", "serious", "friendly", "rebellious", "luxurious",
              "scientific", "spiritual", "urban"]

COMPARISON_MARKERS = re.compile(r"\b(like|as if|imagine|think of|picture|similar to|just as|reminds|a bit like|is to)\b", re.I)


class FeynmanError(Exception):
    pass


# ---------------------------------------------------------------------------- helpers
def _facts_json(facts: List[Dict[str, Any]], with_passages: bool = True) -> str:
    rows = []
    for f in facts:
        row = {"id": f["id"], "text": f["text"]}
        if with_passages:
            row["passage_ids"] = f.get("passage_ids", [])
        rows.append(row)
    return json.dumps(rows, ensure_ascii=False, indent=1)


def evidence_ok(corpus: Corpus, passage_ids: List[str], quote: str) -> bool:
    """The evidence quote must appear (ignoring case, spacing, punctuation) in a cited passage."""
    q = squash(quote)
    if len(q) < 8:
        return False
    for pid in passage_ids:
        p = corpus.by_id(pid)
        if p is not None and q in squash(p.text):
            return True
    return False


def _validate_fact(raw: Any, corpus: Corpus, valid_ids: set) -> Tuple[Optional[Dict[str, Any]], str]:
    if not isinstance(raw, dict):
        return None, "not an object"
    text = str(raw.get("text", "")).strip()
    cites = [c for c in (raw.get("passage_ids") or []) if isinstance(c, str)]
    quote = str(raw.get("evidence_quote", "")).strip()
    if not text:
        return None, "empty text"
    if not cites or any(c not in valid_ids for c in cites):
        return None, "cites an unknown passage"
    if not evidence_ok(corpus, cites, quote):
        return None, "evidence quote not found in the cited passage"
    return {"id": raw.get("id"), "text": text, "passage_ids": cites, "evidence_quote": quote}, ""


# ---------------------------------------------------------------------------- stage 1
def stage_research(llm: LLM, trace: Trace, corpus: Corpus) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    brief = corpus.brief
    valid_ids = set(corpus.prompt_ids())
    system = SYSTEM_BASE + " You are a careful research analyst. You record only what the sources state."
    thin_note = ("The sources are thin. Record only what they state; fewer facts is correct. Never pad.\n"
                 if corpus.thin else "")
    user = (
        "Build a Fact_Sheet for a short ad about the subject below.\n\n"
        "Rules:\n"
        "- A fact is one atomic statement of at most 25 words, rewritten in clear English.\n"
        "- Each fact cites 1 to 3 passage ids from the list and carries evidence_quote: an exact contiguous quote "
        "(copied character for character, at most 25 words) from a cited passage that states the fact.\n"
        "- Include only what a passage states or directly entails. No outside knowledge, no guesses, no hype the source does not use.\n"
        "- Prefer facts that say what the subject is, what it does, who it is for, and what is distinctive. "
        "Skip navigation, cookie, cart, login and legal text. Skip promotions, discounts, prices, shipping and stock "
        "information: they expire and would mislead a viewer later.\n"
        "- Write 6 to 14 facts. If the sources hold fewer, write fewer.\n"
        + thin_note +
        "- Also profile the brief: subject_category, audience, tone. Each has \"value\" and \"cite\" (a passage id, or "
        "\"inferred\" when you judge from style). Add mood_tags: 2 to 4 words chosen only from %s.\n\n"
        "Subject title: %s\nSubject URL: %s\n\n%s\n\n"
        "Return JSON: {\"facts\":[{\"id\":\"F1\",\"text\":\"...\",\"passage_ids\":[\"P1\"],\"evidence_quote\":\"...\"}],"
        "\"brief_profile\":{\"subject_category\":{\"value\":\"...\",\"cite\":\"P1\"},\"audience\":{\"value\":\"...\",\"cite\":\"inferred\"},"
        "\"tone\":{\"value\":\"...\",\"cite\":\"inferred\"},\"mood_tags\":[\"calm\"]}}"
        % (json.dumps(MOOD_VOCAB), brief.title, brief.url or "(none)", corpus.prompt_block())
    )

    def check(obj: Any) -> List[str]:
        if not isinstance(obj, dict) or not isinstance(obj.get("facts"), list) or not obj["facts"]:
            return ["facts must be a non-empty list"]
        if not isinstance(obj.get("brief_profile"), dict):
            return ["brief_profile is missing"]
        good = 0
        for raw in obj["facts"]:
            fact, _ = _validate_fact(raw, corpus, valid_ids)
            if fact:
                good += 1
        if good == 0:
            return ["no fact has a valid passage id and an exact evidence_quote from that passage"]
        return []

    with trace.step("feynman-1-research", "Feynman stage 1: research the sources",
                    inputs={"source_status": corpus.source_status, "thin_source": corpus.thin,
                            "passages": len(corpus.passages), "prompt_truncated": corpus.prompt_truncated}) as step:
        try:
            obj = llm.ask_json(step, "research", system, user, check=check, temperature=0.2, max_tokens=4500)
        except LLMError as exc:
            step.set_outputs({"error": str(exc)})
            raise FeynmanError(str(exc))
        facts: List[Dict[str, Any]] = []
        dropped: List[Dict[str, Any]] = []
        for raw in obj["facts"]:
            fact, why = _validate_fact(raw, corpus, valid_ids)
            if fact is None:
                dropped.append({"fact": raw, "reason": why})
                continue
            fact["id"] = "F%d" % (len(facts) + 1)
            facts.append(fact)
        profile = _clean_profile(obj.get("brief_profile", {}), valid_ids)
        step.set_outputs({"fact_sheet": facts, "brief_profile": profile, "dropped_facts": dropped})
    return facts, profile


def _clean_profile(raw: Dict[str, Any], valid_ids: set) -> Dict[str, Any]:
    profile: Dict[str, Any] = {}
    for key in ("subject_category", "audience", "tone"):
        item = raw.get(key) or {}
        value = str(item.get("value", "")).strip() if isinstance(item, dict) else str(item).strip()
        cite = str(item.get("cite", "inferred")) if isinstance(item, dict) else "inferred"
        profile[key] = {"value": value or "unknown", "cite": cite if cite in valid_ids else "inferred"}
    tags = [t for t in (raw.get("mood_tags") or []) if isinstance(t, str) and t.lower() in MOOD_VOCAB]
    profile["mood_tags"] = [t.lower() for t in tags][:4]
    profile["note"] = "mood_tags and any attribute cited as 'inferred' guide creative choices only. They are never used as Claims."
    return profile


# ---------------------------------------------------------------------------- stage 2
def _check_explanation(obj: Any, fact_ids: set, max_grade: float = config.PLAIN_MAX_GRADE) -> List[str]:
    if not isinstance(obj, dict) or not isinstance(obj.get("sentences"), list):
        return ["sentences must be a list"]
    sents = obj["sentences"]
    problems: List[str] = []
    if not (config.PLAIN_MIN_SENTENCES <= len(sents) <= config.PLAIN_MAX_SENTENCES):
        problems.append("write %d to %d sentences, not %d" % (config.PLAIN_MIN_SENTENCES, config.PLAIN_MAX_SENTENCES, len(sents)))
    texts: List[str] = []
    for s in sents:
        if not isinstance(s, dict) or not str(s.get("text", "")).strip():
            problems.append("every sentence needs text")
            continue
        n = word_count(s["text"])
        texts.append(s["text"])
        if n > config.PLAIN_MAX_WORDS_PER_SENTENCE:
            problems.append("sentence %s has %d words (max %d)" % (s.get("id"), n, config.PLAIN_MAX_WORDS_PER_SENTENCE))
        ids = s.get("fact_ids")
        if not isinstance(ids, list) or not ids or any(i not in fact_ids for i in ids):
            problems.append("sentence %s must list valid fact_ids" % s.get("id"))
    if texts:
        grade = flesch_kincaid_grade(" ".join(texts))
        if grade > max_grade:
            problems.append("reading grade is %.1f; it must be %.0f or lower, so use shorter words and sentences" % (grade, max_grade))
    return problems


def stage_explain(llm: LLM, trace: Trace, corpus: Corpus, facts: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    fact_ids = {f["id"] for f in facts}
    system = SYSTEM_BASE + " You explain things the way Richard Feynman did: plainly, with concrete words."
    user = (
        "Feynman technique, step two. Using ONLY the facts below, explain the subject to a curious 12-year-old who has never "
        "heard of it.\n"
        "- Everyday words. Short sentences. Define any term you must keep. No jargon, no hype, no superlatives.\n"
        "- %d to %d sentences, each at most %d words, reading grade %d or lower.\n"
        "- Each sentence lists the fact_ids it expresses. Add nothing that the facts do not say.\n"
        "- Fewer sentences is fine when there are few facts.\n\n"
        "Subject: %s\nFacts:\n%s\n\n"
        "Return JSON: {\"sentences\":[{\"id\":\"S1\",\"text\":\"...\",\"fact_ids\":[\"F1\"]}]}"
        % (config.PLAIN_MIN_SENTENCES, config.PLAIN_MAX_SENTENCES, config.PLAIN_MAX_WORDS_PER_SENTENCE,
           int(config.PLAIN_MAX_GRADE), corpus.brief.title, _facts_json(facts, with_passages=False))
    )
    def make_check(max_grade: float):
        def check(obj: Any) -> List[str]:
            probs = _check_explanation(obj, fact_ids, max_grade)
            if len(facts) < config.PLAIN_MIN_SENTENCES:  # few facts: fewer sentences is correct
                probs = [p for p in probs if not p.startswith("write ")]
            return probs
        return check

    with trace.step("feynman-2-explain", "Feynman stage 2: explain it to a curious beginner",
                    inputs={"fact_count": len(facts)}) as step:
        relaxed = False
        try:
            try:
                obj = llm.ask_json(step, "writer", system, user, check=make_check(config.PLAIN_MAX_GRADE), temperature=0.4, max_tokens=2500)
            except LLMError:
                relaxed = True  # keep the short-sentence rule, accept grade 10 and say so in the trace
                obj = llm.ask_json(step, "writer", system, user, check=make_check(10.0), temperature=0.4, max_tokens=2500)
        except LLMError as exc:
            step.set_outputs({"error": str(exc)})
            raise FeynmanError(str(exc))
        sentences = [{"id": "S%d" % (i + 1), "text": s["text"].strip(), "fact_ids": s["fact_ids"]}
                     for i, s in enumerate(obj["sentences"])]
        text = " ".join(s["text"] for s in sentences)
        step.set_outputs({"plain_explanation": sentences, "reading_grade": round(flesch_kincaid_grade(text), 1),
                          "readability_target_met": not relaxed,
                          "max_sentence_words": max(word_count(s["text"]) for s in sentences)})
    return sentences


# ---------------------------------------------------------------------------- stage 3
def stage_gaps(llm: LLM, trace: Trace, corpus: Corpus, facts: List[Dict[str, Any]],
               sentences: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Returns (facts, sentences, unresolved_gaps)."""
    valid_ids = set(corpus.prompt_ids())
    unresolved_all: List[Dict[str, Any]] = []
    for cycle in range(1, config.GAP_MAX_CYCLES + 1):
        with trace.step("feynman-3-gaps-c%d" % cycle, "Feynman stage 3: find the gaps (cycle %d)" % cycle,
                        inputs={"cycle": cycle, "sentences": len(sentences)}) as step:
            audit_system = SYSTEM_BASE + " You are the confused beginner in the Feynman technique."
            audit_user = (
                "Read this explanation of the subject and find where a beginner would get lost.\n"
                "Gap types: \"jargon\" (a word or phrase a 12-year-old would not understand and the explanation does not define), "
                "\"missing_step\" (a leap where the beginner asks why or how), \"unsupported_statement\" (a sentence the listed facts do not back).\n"
                "List at most 6 gaps. Return an empty list when the explanation has none.\n\n"
                "Subject: %s\nFacts:\n%s\nExplanation:\n%s\n\n"
                "Return JSON: {\"gaps\":[{\"id\":\"G1\",\"type\":\"jargon\",\"sentence_id\":\"S2\",\"detail\":\"...\",\"beginner_question\":\"...\"}]}"
                % (corpus.brief.title, _facts_json(facts, with_passages=False), json.dumps(sentences, ensure_ascii=False, indent=1))
            )

            def check_audit(obj: Any) -> List[str]:
                if not isinstance(obj, dict) or not isinstance(obj.get("gaps"), list):
                    return ["gaps must be a list"]
                sids = {s["id"] for s in sentences}
                bad = [g for g in obj["gaps"] if not isinstance(g, dict) or g.get("type") not in ("jargon", "missing_step", "unsupported_statement")
                       or g.get("sentence_id") not in sids]
                return ["each gap needs a valid type and an existing sentence_id"] if bad else []

            try:
                audit = llm.ask_json(step, "auditor", audit_system, audit_user, check=check_audit, temperature=0.2, max_tokens=2000)
            except LLMError as exc:
                step.set_outputs({"error": str(exc), "cycle": cycle})
                break  # a failed audit ends the loop; the explanation so far stays in use
            gaps = audit["gaps"][:6]
            for i, g in enumerate(gaps):
                g["id"] = "G%d" % (i + 1)
            if not gaps:
                step.set_outputs({"cycle": cycle, "gaps": [], "resolutions": [], "plain_explanation": sentences,
                                  "result": "no gaps remain"})
                break

            resolve_system = SYSTEM_BASE + " You repair explanations using only the sources."
            resolve_user = (
                "For each gap, search the sources for a passage that answers the beginner's question.\n"
                "- If a passage answers it: set resolved true, give new_fact {text, passage_ids, evidence_quote (exact quote, max 25 words)} "
                "and revised_sentence (plain words, at most %d words, only facts from the sheet or the new fact).\n"
                "- If existing facts already answer it: set resolved true, new_fact null, fact_ids, and revised_sentence.\n"
                "- If no passage answers it: set resolved false. Do not invent.\n\n"
                "Facts:\n%s\nExplanation:\n%s\nGaps:\n%s\n\n%s\n\n"
                "Return JSON: {\"resolutions\":[{\"gap_id\":\"G1\",\"resolved\":true,\"new_fact\":null,\"fact_ids\":[\"F1\"],\"revised_sentence\":\"...\"}]}"
                % (config.PLAIN_MAX_WORDS_PER_SENTENCE, _facts_json(facts), json.dumps(sentences, ensure_ascii=False, indent=1),
                   json.dumps(gaps, ensure_ascii=False, indent=1), corpus.prompt_block())
            )

            def check_resolve(obj: Any) -> List[str]:
                if not isinstance(obj, dict) or not isinstance(obj.get("resolutions"), list):
                    return ["resolutions must be a list"]
                return []

            try:
                resolved = llm.ask_json(step, "writer", resolve_system, resolve_user, check=check_resolve, temperature=0.2, max_tokens=3000)
            except LLMError as exc:
                resolved = {"resolutions": []}
                step.fail("resolution call failed: %s" % exc)

            by_gap = {r.get("gap_id"): r for r in resolved["resolutions"] if isinstance(r, dict)}
            log: List[Dict[str, Any]] = []
            removed: List[str] = []
            for gap in gaps:
                res = by_gap.get(gap["id"]) or {}
                sid = gap["sentence_id"]
                target = next((s for s in sentences if s["id"] == sid), None)
                if target is None:
                    continue
                ok = bool(res.get("resolved")) and str(res.get("revised_sentence", "")).strip()
                new_fact_id: Optional[str] = None
                if ok and res.get("new_fact"):
                    fact, why = _validate_fact(res["new_fact"], corpus, valid_ids)
                    if fact is None:
                        ok = False
                        log.append({"gap": gap, "outcome": "rejected new fact: %s" % why})
                    else:
                        existing = next((f for f in facts if squash(f["text"]) == squash(fact["text"])), None)
                        if existing:
                            new_fact_id = existing["id"]
                        else:
                            fact["id"] = "F%d" % (len(facts) + 1)
                            facts.append(fact)
                            new_fact_id = fact["id"]
                if ok:
                    revised = str(res["revised_sentence"]).strip()
                    fact_ids = [f for f in (res.get("fact_ids") or []) if f in {x["id"] for x in facts}]
                    if new_fact_id and new_fact_id not in fact_ids:
                        fact_ids.append(new_fact_id)
                    if not fact_ids:
                        fact_ids = target["fact_ids"]
                    if word_count(revised) > config.PLAIN_MAX_WORDS_PER_SENTENCE:
                        ok = False
                        log.append({"gap": gap, "outcome": "revised sentence too long"})
                    else:
                        target["text"] = revised
                        target["fact_ids"] = fact_ids
                        log.append({"gap": gap, "outcome": "resolved", "new_fact": new_fact_id, "revised_sentence": revised})
                if not ok:
                    sentences = [s for s in sentences if s["id"] != sid]
                    removed.append(sid)
                    unresolved = {"gap": gap, "removed_sentence": sid, "cycle": cycle}
                    unresolved_all.append(unresolved)
                    log.append({"gap": gap, "outcome": "unresolved: sentence removed", "removed_sentence": sid})
            for i, s in enumerate(sentences):
                s["id"] = "S%d" % (i + 1)
            step.set_outputs({"cycle": cycle, "gaps": gaps, "resolutions": log, "removed_sentences": removed,
                              "plain_explanation": sentences})
        if not sentences:
            raise FeynmanError("every sentence was removed as an unresolved gap")
    return facts, sentences, unresolved_all


# ---------------------------------------------------------------------------- stage 4
def stage_simplify(llm: LLM, trace: Trace, corpus: Corpus, facts: List[Dict[str, Any]],
                   sentences: List[Dict[str, Any]]) -> Dict[str, Any]:
    fact_ids = {f["id"] for f in facts}
    used = []
    for s in sentences:
        for fid in s["fact_ids"]:
            if fid in fact_ids and fid not in used:
                used.append(fid)
    retained = [f for f in facts if f["id"] in used] or facts
    system = SYSTEM_BASE + " You compress ideas without bending them."
    user = (
        "Feynman technique, step four. Compress the explanation into at most %d words, keeping only the facts below. "
        "Then write one analogy.\n"
        "- The analogy compares the subject to an everyday object or experience and maps to exactly one fact (maps_to_fact). "
        "It may use only attributes that fact states.\n"
        "- Phrase it as a comparison (like, imagine, think of, similar to). Never as a claim about the subject.\n"
        "- If no honest analogy exists, set analogy to null and give analogy_omitted_reason.\n\n"
        "Subject: %s\nFacts:\n%s\nExplanation:\n%s\n\n"
        "Return JSON: {\"simplified\":\"...\",\"fact_ids\":[\"F1\"],\"analogy\":{\"text\":\"...\",\"maps_to_fact\":\"F2\",\"shared_attribute\":\"...\"},"
        "\"analogy_omitted_reason\":\"\"}"
        % (config.SIMPLIFIED_MAX_WORDS, corpus.brief.title, _facts_json(retained, with_passages=False),
           json.dumps(sentences, ensure_ascii=False, indent=1))
    )

    def check(obj: Any) -> List[str]:
        if not isinstance(obj, dict) or not str(obj.get("simplified", "")).strip():
            return ["simplified is required"]
        problems: List[str] = []
        if word_count(obj["simplified"]) > config.SIMPLIFIED_MAX_WORDS:
            problems.append("simplified has %d words (max %d)" % (word_count(obj["simplified"]), config.SIMPLIFIED_MAX_WORDS))
        an = obj.get("analogy")
        if an:
            if not isinstance(an, dict) or not str(an.get("text", "")).strip():
                problems.append("analogy needs text")
            elif an.get("maps_to_fact") not in fact_ids:
                problems.append("analogy.maps_to_fact must be a fact id")
            elif not COMPARISON_MARKERS.search(an["text"]):
                problems.append("analogy must be phrased as a comparison (like, imagine, think of, similar to)")
        return problems

    with trace.step("feynman-4-simplify", "Feynman stage 4: simplify and add an analogy",
                    inputs={"retained_fact_ids": [f["id"] for f in retained]}) as step:
        try:
            obj = llm.ask_json(step, "writer", system, user, check=check, temperature=0.5, max_tokens=1500)
        except LLMError as exc:
            step.set_outputs({"error": str(exc)})
            raise FeynmanError(str(exc))
        analogy = obj.get("analogy") if obj.get("analogy") else None
        result = {"simplified": obj["simplified"].strip(), "fact_ids": obj.get("fact_ids", used),
                  "analogy": analogy, "analogy_omitted": None}
        if analogy is None:
            reason = str(obj.get("analogy_omitted_reason") or "no analogy maps to a retained fact")
            result["analogy_omitted"] = reason  # recorded as "analogy_omitted" with its reason (Requirement 6.4)
        step.set_outputs(result)
    return result
