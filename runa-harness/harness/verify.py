"""Verification_Gate (Requirement 8).

The gate runs in its own model call, on a different model than the writer, and sees only the Source_Corpus and the
Script. A deterministic pass adds a second, independent check for numerals, names, dates, quotations, prices, awards and
superlatives (Requirements 7.7 and 8.4). Nothing leaves the gate unless every Claim is "supported".
"""
from __future__ import annotations

import copy
import json
import re
from typing import Any, Dict, List, Optional, Tuple

from . import config
from .ingest import Corpus
from .llm import LLM, LLMError, SYSTEM_BASE
from .scriptwriter import (all_lines, minimal_safe_script, revise_script, structural_problems)
from .textstats import SourceIndex, unsupported_tokens
from .trace import Trace
from .util import normalize

VERDICTS = ("supported", "unsupported", "contradicted")


END_CARD_FIELDS = ("headline", "support", "end_card")


def _payload(script: Dict[str, Any]) -> List[Dict[str, Any]]:
    """The model sees every line. The end card's title and URL are left out: they are the Brief's own words and are checked
    exactly, in code, against the Brief (see verify_once). Asking a model to find them in the passages only produces false
    rejections, because a URL is an address and not a statement the passages make."""
    rows = []
    for line in all_lines(script):
        row = {"line_id": line["id"], "kind": line["role"], "narration": line["narration"]}
        if line["role"] != "closing":
            row["headline"] = line["on_screen"]["headline"]
            row["support"] = line["on_screen"]["support"]
        rows.append(row)
    return rows


def _cited_passage(raw: Any, valid_ids: set) -> Optional[str]:
    """Accepts "P3", "[P3]", "P3, P4" and "passage P3". Returns the first id that exists, or None."""
    if raw in valid_ids:
        return raw
    for token in re.findall(r"[A-Za-z]+\d+", str(raw or "")):
        if token in valid_ids:
            return token
        if token.upper() in valid_ids:
            return token.upper()
    return None


def verify_once(llm: LLM, trace: Trace, corpus: Corpus, script: Dict[str, Any], cycle: int) -> Dict[str, Any]:
    brief = corpus.brief
    index = SourceIndex(corpus.full_text() + " " + (brief.url or ""))
    valid_ids = set(corpus.prompt_ids())
    line_ids = {l["id"] for l in all_lines(script)}
    system = SYSTEM_BASE + " You are a strict fact-checker for advertising copy. You judge claims only against the passages."
    user = (
        "Passages are the only allowed evidence.\n\n%s\n\n"
        "Script lines (narration is also shown as captions; headline and support are on-screen text):\n%s\n\n"
        "Task: extract every Claim. A Claim is a factual statement about the subject, its attributes, its maker, or its content, "
        "in narration, headline, or support. Pure questions, slogans, mood lines and figurative comparisons that assert nothing "
        "checkable about the subject are not Claims, but literal attributes stated inside them are. The end card (title and URL) is "
        "checked elsewhere and is not part of this task.\n"
        "Give each Claim a verdict. Judge meaning, not wording. \"supported\": a reader of the passages would accept the claim as true "
        "because a passage states it, restates it in plainer words, or entails it, or because several passages together give it. "
        "\"contradicted\": a passage says otherwise. \"unsupported\": the claim adds something the passages do not give, such as a new "
        "fact, number, name, cause, capability, audience or promise, or a stronger degree than the passage (always, only, best, "
        "guaranteed). Name the passage_id you relied on (required for supported).\n"
        "Be strict about numbers, names, superlatives, causes, what the product does, who made it, and what it contains. "
        "Do not mark a claim unsupported only because it uses different words from the passage.\n\n"
        "Return JSON: {\"claims\":[{\"line_id\":\"L1\",\"location\":\"narration\",\"claim\":\"...\",\"verdict\":\"supported\","
        "\"passage_id\":\"P3\",\"reason\":\"...\"}]}"
        % (corpus.prompt_block(), json.dumps(_payload(script), ensure_ascii=False, indent=1))
    )

    def check(obj: Any) -> List[str]:
        if not isinstance(obj, dict) or not isinstance(obj.get("claims"), list):
            return ["claims must be a list"]
        bad = [c for c in obj["claims"] if not isinstance(c, dict) or c.get("verdict") not in VERDICTS or c.get("line_id") not in line_ids]
        return ["every claim needs a verdict from %s and an existing line_id" % list(VERDICTS)] if bad else []

    step_id = "verify-c%d" % cycle
    with trace.step(step_id, "Verification_Gate cycle %d" % cycle, inputs={"cycle": cycle, "lines": len(line_ids)}) as step:
        obj = llm.ask_json(step, "verifier", system, user, check=check, temperature=0.0, max_tokens=4500)
        claims: List[Dict[str, Any]] = []
        closing_id = script["closing"]["id"]
        for c in obj["claims"]:
            rec = {
                "line_id": c["line_id"], "location": str(c.get("location", "narration")), "claim": str(c.get("claim", "")).strip(),
                "verdict": c["verdict"], "passage_id": c.get("passage_id"), "reason": str(c.get("reason", ""))[:300], "source": "model",
            }
            if rec["line_id"] == closing_id and rec["location"] in END_CARD_FIELDS:
                continue  # the end card is verified below, exactly, against the Brief
            if rec["verdict"] == "supported":
                cited = _cited_passage(rec["passage_id"], valid_ids)
                if cited is None:
                    rec["verdict"] = "unsupported"
                    rec["reason"] = "supported verdict cites no valid passage (%s)" % rec["passage_id"]
                else:
                    rec["passage_id"] = cited
            claims.append(rec)
        # deterministic second opinion
        for line in all_lines(script):
            fields = {"narration": line["narration"], "headline": line["on_screen"]["headline"], "support": line["on_screen"]["support"]}
            if line["role"] == "closing":
                fields = {"narration": line["narration"]}
            for loc, text in fields.items():
                if not text:
                    continue
                for p in unsupported_tokens(text, index):
                    claims.append({"line_id": line["id"], "location": loc, "claim": text, "verdict": "unsupported",
                                   "passage_id": None, "reason": "%s \"%s\" is not in the Source_Corpus" % (p["kind"], p["token"]),
                                   "source": "deterministic"})
        # end card: title and URL must be the Brief's own
        closing = script["closing"]
        title_ok = bool(brief.title) and (normalize(brief.title) in index.norm or brief.title_source in ("brief", "brief_field", "hostname"))
        url_ok = (closing["on_screen"]["support"] == (brief.url or ""))
        claims.append({"line_id": closing["id"], "location": "end_card", "claim": "%s %s" % (closing["on_screen"]["headline"], closing["on_screen"]["support"]),
                       "verdict": "supported" if (title_ok and url_ok) else "unsupported",
                       "passage_id": next((p.id for p in corpus.passages if normalize(brief.title or "") in normalize(p.text)), None),
                       "reason": "title and URL are shown exactly as the Brief gives them" if (title_ok and url_ok) else "end card does not match the Brief",
                       "source": "deterministic"})
        failed = [c for c in claims if c["verdict"] != "supported"]
        result = {"cycle": cycle, "claims": claims, "failed": failed,
                  "failed_lines": sorted({c["line_id"] for c in failed}), "all_supported": not failed}
        step.set_outputs({"claims": claims, "failed_claims": len(failed), "failed_lines": result["failed_lines"],
                          "all_supported": result["all_supported"], "verifier_inputs": "Source_Corpus and Script only"})
    return result


def _issues(result: Dict[str, Any]) -> List[Dict[str, Any]]:
    return [{"line_id": c["line_id"], "location": c["location"], "claim": c["claim"], "verdict": c["verdict"], "reason": c["reason"]}
            for c in result["failed"]]


def _prune(script: Dict[str, Any], failed_lines: List[str]) -> Dict[str, Any]:
    s = copy.deepcopy(script)
    s["hook_options"] = [h for h in s["hook_options"] if h["id"] not in failed_lines]
    s["body"] = [b for b in s["body"] if b["id"] not in failed_lines]
    if s["closing"]["id"] in failed_lines:
        s["closing"]["narration"] = ""
        s["closing"]["tag"] = "non_claim"
    for i, b in enumerate(s["body"]):
        b["id"] = "L%d" % (i + 1)
    return s


def run_gate(llm: LLM, trace: Trace, corpus: Corpus, script: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Returns (verified_script, report). Raises LLMError when verification itself is impossible."""
    blocked: List[Dict[str, Any]] = []
    cycle = 0
    rewrites = 0
    current = script
    report: Dict[str, Any] = {"cycles": 0, "rewrites": 0, "blocked": blocked, "minimal_safe": False}
    while True:
        cycle += 1
        result = verify_once(llm, trace, corpus, current, cycle)
        report["cycles"] = cycle
        if result["all_supported"]:
            report["rewrites"] = rewrites
            return current, report
        if rewrites >= config.VERIFY_MAX_REWRITES:
            break
        rewrites += 1
        try:
            current = revise_script(llm, trace, corpus, current, _issues(result), "script-rewrite-c%d" % rewrites,
                                    "Script_Writer rewrite %d after verification" % rewrites,
                                    "the Verification_Gate marked these claims unsupported or contradicted")
        except LLMError:
            break  # a failed rewrite goes straight to blocking
    # Block every line that still carries an unsupported or contradicted claim, then verify what is left. A re-check can flag a
    # different line, so blocking repeats for a bounded number of passes before the Minimal_Safe_Script is used.
    report["rewrites"] = rewrites
    for _ in range(config.VERIFY_MAX_PRUNE_PASSES):
        for c in result["failed"]:
            blocked.append({"line_id": c["line_id"], "claim": c["claim"], "verdict": c["verdict"], "reason": c["reason"],
                            "location": c["location"]})
        trace.set(blocked_claims=blocked)
        current = _prune(current, result["failed_lines"])
        if not current["hook_options"] or not current["body"]:
            report["minimal_safe"] = True
            trace.add_fallback("minimal_safe_script", "blocking claims left no hook or no body beat")
            return minimal_safe_script(corpus), report
        cycle += 1
        result = verify_once(llm, trace, corpus, current, cycle)
        report["cycles"] = cycle
        if result["all_supported"]:
            break
    if result["all_supported"]:
        problems = structural_problems(current, min_hooks=1, min_body=1)
        if not problems:
            return current, report
        reason = "pruned script is not usable: %s" % "; ".join(problems)[:200]
    else:
        reason = "pruned script still failed the gate after %d blocking passes" % config.VERIFY_MAX_PRUNE_PASSES
    report["minimal_safe"] = True
    trace.add_fallback("minimal_safe_script", reason)
    return minimal_safe_script(corpus), report
