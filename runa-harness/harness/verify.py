"""Verification_Gate (Requirement 8).

The gate runs in its own model call, on a different model than the writer, and sees only the Source_Corpus and the
Script. A deterministic pass adds a second, independent check for numerals, names, dates, quotations, prices, awards and
superlatives (Requirements 7.7 and 8.4). Nothing leaves the gate unless every Claim is "supported".
"""
from __future__ import annotations

import copy
import json
from typing import Any, Dict, List, Tuple

from . import config
from .ingest import Corpus
from .llm import LLM, LLMError, SYSTEM_BASE
from .scriptwriter import (all_lines, minimal_safe_script, revise_script, structural_problems)
from .textstats import SourceIndex, unsupported_tokens
from .trace import Trace
from .util import normalize

VERDICTS = ("supported", "unsupported", "contradicted")


def _payload(script: Dict[str, Any]) -> List[Dict[str, Any]]:
    rows = []
    for line in all_lines(script):
        rows.append({
            "line_id": line["id"],
            "kind": line["role"] if line["role"] != "closing" else "end card (title and URL are shown as written in the brief)",
            "narration": line["narration"],
            "headline": line["on_screen"]["headline"],
            "support": line["on_screen"]["support"],
        })
    return rows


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
        "in narration, headline, or support. Pure questions and figurative comparisons that assert nothing about the subject are not "
        "Claims, but literal attributes stated inside them are.\n"
        "Give each Claim a verdict: \"supported\" only when a passage states it or directly entails it; \"contradicted\" when a passage "
        "says otherwise; \"unsupported\" in every other case. Name the passage_id you relied on (required for supported).\n"
        "Be strict about numbers, names, superlatives, causes, what the product does, who made it, and what it contains. "
        "Wording that is stronger than the passage is unsupported.\n\n"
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
        for c in obj["claims"]:
            rec = {
                "line_id": c["line_id"], "location": str(c.get("location", "narration")), "claim": str(c.get("claim", "")).strip(),
                "verdict": c["verdict"], "passage_id": c.get("passage_id"), "reason": str(c.get("reason", ""))[:300], "source": "model",
            }
            if rec["verdict"] == "supported" and rec["passage_id"] not in valid_ids:
                rec["verdict"] = "unsupported"
                rec["reason"] = "supported verdict cites no valid passage (%s)" % rec["passage_id"]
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
    # Block every line that still carries an unsupported or contradicted claim.
    for c in result["failed"]:
        blocked.append({"line_id": c["line_id"], "claim": c["claim"], "verdict": c["verdict"], "reason": c["reason"],
                        "location": c["location"]})
    trace.set(blocked_claims=blocked)
    pruned = _prune(current, result["failed_lines"])
    if not pruned["hook_options"] or not pruned["body"]:
        report["minimal_safe"] = True
        report["rewrites"] = rewrites
        trace.add_fallback("minimal_safe_script", "blocking claims left no hook or no body beat")
        return minimal_safe_script(corpus), report
    cycle += 1
    final = verify_once(llm, trace, corpus, pruned, cycle)
    report["cycles"] = cycle
    report["rewrites"] = rewrites
    if final["all_supported"] and not structural_problems(pruned):
        return pruned, report
    report["minimal_safe"] = True
    trace.add_fallback("minimal_safe_script", "pruned script still failed the gate")
    return minimal_safe_script(corpus), report
