"""Pipeline: one Run from Brief to Final_Video and Trace_File.

Stages: ingest -> Feynman 1-4 -> script (Feynman 5) -> Verification_Gate -> creative direction -> storyboard ->
fal asset generation -> screening -> retime -> deterministic composition -> review loop -> publish.
Every failure has a deterministic fallback so that a readable Brief and a FAL_KEY always end in a video (Requirement 16).
"""
from __future__ import annotations

import os
import secrets
import shutil
import signal
import time
import traceback
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from . import config, creative, history, media, storyboard as sb
from .assets import AssetGenerator
from .brief import Brief, BriefError, parse_brief
from .compose import ComposeError, Compositor
from .fal_io import (BudgetExceeded, DeadlineExceeded, FalFailed, FalGateway, FalRejected, SafetyRejected, run_parallel)
from .feynman import (FeynmanError, stage_explain, stage_gaps, stage_research, stage_simplify)
from .ingest import Corpus, ingest
from .llm import LLM, LLMError
from .registry import Registry, RegistryError
from .review import QualityReviewer
from .scriptwriter import all_lines, minimal_safe_script, revise_script, write_script
from .trace import Trace, validate_trace_document
from .util import Redactor, clip_text, iso_utc, read_json
from .verify import run_gate

PIPELINE_ERRORS = (FeynmanError, LLMError, FalFailed, FalRejected, SafetyRejected, DeadlineExceeded, BudgetExceeded)


class Terminated(BaseException):
    """Raised by the signal handler so the Trace_Writer can record the stop (Requirement 16.14)."""


class RunFailed(Exception):
    pass


def _repo_relative(path: str) -> str:
    try:
        return str(Path(path).resolve().relative_to(config.ROOT.resolve()))
    except ValueError:
        return str(path)


class Pipeline:
    def __init__(self, brief_path: str, seed: Optional[int] = None, outputs_dir: Optional[Path] = None,
                 registry_path: Optional[Path] = None):
        self.brief_path = brief_path
        self.operator_seed = seed
        self.outputs_dir = Path(outputs_dir) if outputs_dir else config.OUTPUTS_DIR
        self.registry_path = registry_path
        self.t0 = time.monotonic()

    # ------------------------------------------------------------------ entry
    def run(self) -> int:
        run_id = uuid.uuid4().hex[:8]
        seed = self.operator_seed if self.operator_seed is not None else secrets.randbits(31)
        name = Path(self.brief_path).stem or "brief"
        paths = history.RunPaths(name, run_id, self.outputs_dir)
        paths.prepare()
        redactor = Redactor([os.environ.get("FAL_KEY", "")])
        trace = Trace(paths.stage_dir, _repo_relative(self.brief_path), run_id, seed, redactor)
        self.paths, self.trace, self.seed, self.run_id = paths, trace, seed, run_id

        def on_signal(signum: int, frame: Any) -> None:
            raise Terminated("received signal %d" % signum)

        for sig in (signal.SIGTERM, signal.SIGINT):
            try:
                signal.signal(sig, on_signal)
            except (ValueError, OSError):
                pass
        status = "failed"
        try:
            status = self._execute()
        except Terminated as exc:
            trace.failure = {"reason": "terminated", "detail": str(exc)}
        except RunFailed as exc:
            trace.failure = {"reason": "preflight", "detail": str(exc)}
        except BaseException as exc:  # noqa: BLE001 - every error must reach the trace
            trace.failure = {"reason": "unhandled_error", "detail": "%s: %s" % (type(exc).__name__, exc),
                             "traceback": clip_text(traceback.format_exc(), 3000)}
        return self._finish(status)

    # ------------------------------------------------------------------ finish
    def _finish(self, status: str) -> int:
        trace, paths = self.trace, self.paths
        trace.finished_at = iso_utc()
        if status in ("complete", "degraded") and paths.final_stage.exists():
            trace.output_video = paths.final_rel
            trace.set(run_status=status)
            doc = trace.document(status)
            problems = validate_trace_document(doc)
            if problems:
                doc["trace_validation_problems"] = problems
            try:
                history.publish(paths, doc)
                published = read_json(paths.brand_dir / "traces.json")
                again = validate_trace_document(published)
                if again:
                    print("warning: published trace has problems: %s" % again)
            except Exception as exc:  # noqa: BLE001
                trace.failure = {"reason": "publish_error", "detail": str(exc)}
                return self._finish_failed()
            print("%s: %s -> %s (%d steps, %.0f s)" % (status, paths.brief_name, paths.brand_dir / "final.mp4", len(trace.steps),
                                                      time.monotonic() - self.t0))
            return 0
        return self._finish_failed()

    def _finish_failed(self) -> int:
        trace, paths = self.trace, self.paths
        trace.finished_at = iso_utc()
        trace.output_video = None
        trace.set(run_status="failed")
        doc = trace.document("failed")
        dest = history.archive_failed(paths, doc)
        print("failed: %s (%s). Trace: %s" % (paths.brief_name, (trace.failure or {}).get("detail", "see trace"), dest / "traces.json"))
        return 1

    # ------------------------------------------------------------------ main flow
    def _execute(self) -> str:
        trace = self.trace
        # --- preflight (Requirements 1.5 and 1.7)
        try:
            brief = parse_brief(self.brief_path)
        except BriefError as exc:
            raise RunFailed(str(exc))
        if not os.environ.get("FAL_KEY", "").strip():
            raise RunFailed("FAL_KEY is not set. Export FAL_KEY before running the Harness.")
        try:
            registry = Registry.load(self.registry_path)
            media.ffmpeg_exe()
        except (RegistryError, media.MediaError) as exc:
            raise RunFailed(str(exc))
        trace.set(model_registry=registry.snapshot())
        self.deadline_at = self.t0 + config.RUN_DEADLINE_S
        self.gw = self._make_gateway(registry)
        self.llm = LLM(self.gw)
        self.registry = registry

        corpus = self._ingest(brief)
        facts, profile, simplified, use_minimal = self._feynman(corpus)
        script, gate_report = self._script_and_gate(corpus, profile, simplified, facts, use_minimal)
        director = self._creative(script, profile)
        angle, design = director["angle"], director["design"]
        result = self._produce(corpus, script, angle, design, profile)
        return result

    def _make_gateway(self, registry: Registry) -> FalGateway:
        return FalGateway(registry, self.deadline_at)

    # ------------------------------------------------------------------ stages
    def _ingest(self, brief: Brief) -> Corpus:
        with self.trace.step("ingest", "Source ingestion", inputs={"brief": brief.path, "url": brief.url}) as step:
            corpus = ingest(brief, self.paths.stage_dir, step)
            step.set_outputs({**corpus.summary(), "title": brief.title, "title_source": brief.title_source,
                              "description": brief.description})
        self.trace.set(source_status=corpus.source_status)
        # A thin source is a state of the inputs, not a Fallback: the script simply says less (Requirements 3.4, 7.8).
        self.trace.set(thin_source=corpus.thin)
        return corpus

    def _feynman(self, corpus: Corpus) -> Tuple[List[Dict[str, Any]], Dict[str, Any], Dict[str, Any], bool]:
        empty_profile = {"subject_category": {"value": "unknown", "cite": "inferred"}, "audience": {"value": "unknown", "cite": "inferred"},
                         "tone": {"value": "unknown", "cite": "inferred"}, "mood_tags": []}
        try:
            facts, profile = stage_research(self.llm, self.trace, corpus)
            sentences = stage_explain(self.llm, self.trace, corpus, facts)
            facts, sentences, _unresolved = stage_gaps(self.llm, self.trace, corpus, facts, sentences)
            simplified = stage_simplify(self.llm, self.trace, corpus, facts, sentences)
            return facts, profile, simplified, False
        except PIPELINE_ERRORS as exc:
            self.trace.add_fallback("minimal_safe_script", "Feynman stages failed: %s" % str(exc)[:240])
            return [], empty_profile, {}, True

    def _script_and_gate(self, corpus: Corpus, profile: Dict[str, Any], simplified: Dict[str, Any], facts: List[Dict[str, Any]],
                         use_minimal: bool) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        if not use_minimal:
            try:
                script = write_script(self.llm, self.trace, corpus, profile, simplified, facts)
                script = self._shorten_if_needed(corpus, script)
                verified, report = run_gate(self.llm, self.trace, corpus, script)
                return verified, report
            except PIPELINE_ERRORS as exc:
                self.trace.add_fallback("minimal_safe_script", "script or verification failed: %s" % str(exc)[:240])
        script = minimal_safe_script(corpus)
        with self.trace.step("verify-minimal", "Minimal_Safe_Script (built only from the Brief text)",
                             inputs={"origin": "minimal_safe"}) as step:
            step.set_outputs({"script": script, "note": "Every line is a verbatim or split sentence of the Brief description, so every Claim is supported by construction."})
        return script, {"minimal_safe": True}

    def _shorten_if_needed(self, corpus: Corpus, script: Dict[str, Any]) -> Dict[str, Any]:
        for attempt in range(1, 3):
            words = min(len(h["narration"].split()) for h in script["hook_options"]) + sum(len(b["narration"].split()) for b in script["body"]) \
                + len(script["closing"]["narration"].split())
            estimate = words / 2.6
            if estimate <= config.NARRATION_MAX_TOTAL_S - 3.0:
                return script
            limit = int((config.NARRATION_MAX_TOTAL_S - 4.0) * 2.6)
            script = revise_script(self.llm, self.trace, corpus, script, [{"issue": "narration is about %.0f seconds long; cut the narration to at most %d words in total" % (estimate, limit)}],
                                   "script-shorten-%d" % attempt, "Script_Writer shortens the narration (iteration %d)" % attempt,
                                   "the narration would run longer than 28 seconds")
        return script

    def _creative(self, script: Dict[str, Any], profile: Dict[str, Any]) -> Dict[str, Any]:
        recent = history.recent_runs(self.paths)
        others = history.other_pairs(self.paths)
        styles = sorted({h["style"] for h in script["hook_options"] if h.get("style")})
        with self.trace.step("creative-direction", "Creative_Director selects a Creative_Angle and a Design_System",
                             inputs={"run_seed": self.seed, "mood_tags": profile.get("mood_tags", []), "hook_styles": styles,
                                     "recent_runs": recent, "other_brief_pairs": sorted(others)}) as step:
            director = creative.choose(profile.get("mood_tags", []), styles, recent, others, self.seed)
            step.set_outputs({"angle": {k: director["angle"][k] for k in ("id", "label", "summary", "pacing", "hook_style")},
                              "design_system": director["design"], "rationale": director["rationale"], "candidates": director["candidates"],
                              "relaxed": director["relaxed"]})
        self.trace.set(creative_angle={k: director["angle"][k] for k in ("id", "label", "summary", "pacing")},
                       design_system=director["design"])
        return director

    # ------------------------------------------------------------------ production
    def _produce(self, corpus: Corpus, script: Dict[str, Any], angle: Dict[str, Any], design: Dict[str, Any],
                 profile: Dict[str, Any]) -> str:
        trace, paths = self.trace, self.paths
        run_dir = paths.stage_dir
        gen = AssetGenerator(self.gw, trace, run_dir, design, angle, self.seed)
        reviewer = QualityReviewer(self.llm, self.gw, trace, run_dir, design, angle)
        sources = {img.id: {"path": img.path, "width": img.width, "height": img.height} for img in corpus.images}
        compositor = Compositor(run_dir, design, angle, self.seed, sources)

        board = self._plan_board(script, angle, design, corpus)
        lines = {l["id"]: l for l in all_lines(script)}
        audio_infos, mode, music = self._phase_a(gen, board, lines, angle, design)
        self._retime(board, audio_infos, mode, angle, design)
        # atmosphere scenes created by retiming need pictures too
        gen.generate_images([s for s in board["scenes"] if s["visual_kind"] == "generated_symbolic" and not s["assets"].get("image")])
        screening = self._screen_and_repair(gen, reviewer, board, "screen-images")
        gen.generate_videos(board["scenes"])
        with trace.step("storyboard-retime", "Storyboard retimed to the measured narration",
                        inputs={"narration_mode": mode}) as step:
            step.set_outputs({"storyboard": self._board_summary(board)})

        out_dir = run_dir / "renders"
        best: Optional[Dict[str, Any]] = None
        review_result: Optional[Dict[str, Any]] = None
        for iteration in range(1, config.MAX_REVIEW_RETRIES + 2):
            video = out_dir / ("render-%d.mp4" % iteration)
            with trace.step("compose-%d" % iteration, "Compositor render %d" % iteration,
                            inputs={"scenes": [s["id"] for s in board["scenes"]], "design_system": design["id"]}) as step:
                try:
                    report = compositor.compose(board, audio_infos, music, mode, video,
                                                only=(review_result["failing_scene_ids"] if review_result else None))
                except (ComposeError, media.MediaError) as exc:
                    step.set_outputs({"error": str(exc)})
                    raise RunFailed("composition failed: %s" % exc)
                step.set_outputs({"video": report["video"], "probe": report["probe"], "rendered_scenes": report["rendered_scenes"],
                                  "audio": report["audio"], "layouts": report["layouts"]})
            with trace.step("review-%d" % iteration, "Quality review %d" % iteration, inputs={"video": report["video"]}) as step:
                review_result = reviewer.review(iteration, video, board, lines, report, mode, screening, profile, corpus.brief.title or "")
                step.set_outputs({k: review_result[k] for k in ("hard", "soft_scores", "soft_mean", "hard_ok", "soft_ok", "failing_scene_ids",
                                                                 "decision", "accuracy_failed", "soft_notes")})
            candidate = {"video": video, "review": review_result, "report": report, "iteration": iteration,
                         "rank": self._rank(review_result)}
            if best is None or candidate["rank"] > best["rank"]:
                best = candidate
            if review_result["decision"] == "pass":
                break
            if iteration > config.MAX_REVIEW_RETRIES or self.gw.deadline_reached() or time.monotonic() - self.t0 > config.RUN_LIMIT_S - 150:
                break
            changed = self._repair(gen, board, review_result, design)
            if not changed:
                break  # nothing can be regenerated for the failing Scenes
            visual = set(review_result.get("visual_failing_ids", []))
            if visual:
                screening = {**screening, **self._screen_and_repair(gen, reviewer, board, "screen-images-r%d" % iteration, scene_ids=visual)}
                gen.generate_videos([s for s in board["scenes"] if s["id"] in visual])

        assert best is not None
        final = best
        if final["review"]["accuracy_failed"]:
            fallback = self._minimal_safe_render(corpus, angle, design, gen, reviewer, compositor, music, profile)
            if fallback is not None:
                final = fallback
        shutil.copy2(str(final["video"]), str(paths.final_stage))
        return self._quality_status(final)

    # -- helpers ----------------------------------------------------------------
    def _plan_board(self, script: Dict[str, Any], angle: Dict[str, Any], design: Dict[str, Any], corpus: Corpus,
                    image_generation: bool = True) -> Dict[str, Any]:
        with self.trace.step("storyboard", "Storyboard_Planner", inputs={"angle": angle["id"], "design_system": design["id"],
                                                                         "source_images": [i.id for i in corpus.images]}) as step:
            board = sb.plan(script, angle, design, corpus, self.seed, image_generation=image_generation)
            step.set_outputs({"storyboard": self._board_summary(board), "visual_kinds": {s["id"]: s["visual_kind"] for s in board["scenes"]}})
        return board

    @staticmethod
    def _board_summary(board: Dict[str, Any]) -> Dict[str, Any]:
        keys = ("id", "line_id", "role", "start", "end", "duration", "visual_kind", "layout", "transition", "camera", "narration", "overlay",
                "source_image_id", "video", "captions", "speech", "fallbacks", "assets")
        return {"hook": board.get("hook_id"), "duration": board.get("duration"), "timing_report": board.get("timing_report"),
                "scenes": [{k: s.get(k) for k in keys} for s in board["scenes"]]}

    def _phase_a(self, gen: AssetGenerator, board: Dict[str, Any], lines: Dict[str, Dict[str, Any]], angle: Dict[str, Any],
                 design: Dict[str, Any]) -> Tuple[Dict[str, Dict[str, Any]], str, Optional[Path]]:
        speech_lines = [{"id": s["line_id"], "text": s["narration"]} for s in board["scenes"] if s["narration"].strip()]
        music_prompt = "%s. Pacing: %s. Instrumental only, no vocals, no spoken words." % (design["music_style"], angle["pacing"])
        jobs = {
            "images": lambda: gen.generate_images(board["scenes"]),
            "speech": lambda: gen.generate_speech(speech_lines),
            "music": lambda: gen.generate_music(music_prompt),
        }
        results = run_parallel(jobs, 3, wait_until=self.gw.deadline_at + 20)
        audio_infos: Dict[str, Dict[str, Any]] = {}
        mode = "captions_only"
        music: Optional[Path] = None
        status, value = results["speech"]
        if status == "ok":
            audio_infos, mode = value
        else:
            self.trace.add_fallback("captions_only", "speech stage did not finish: %s" % (value if status == "error" else "deadline"))
        status, value = results["music"]
        if status == "ok":
            music = value
        status, value = results["images"]
        if status != "ok":
            for s in board["scenes"]:
                if s["visual_kind"] == "generated_symbolic" and not s["assets"].get("image"):
                    gen._image_failed(s, value if status == "error" else "deadline reached")
        return audio_infos, mode, music

    def _retime(self, board: Dict[str, Any], audio_infos: Dict[str, Dict[str, Any]], mode: str, angle: Dict[str, Any], design: Dict[str, Any]) -> None:
        narr_total = sum((i["speech_end"] - i["speech_start"]) / i.get("tempo", 1.0) for i in audio_infos.values())
        if narr_total > config.NARRATION_MAX_TOTAL_S:
            factor = min(1.2, narr_total / (config.NARRATION_MAX_TOTAL_S - 1.0))
            for info in audio_infos.values():
                info["tempo"] = round(factor, 3)
            self.trace.add_fallback("narration_tempo_%.2f" % factor, "narration measured %.1f s, over %.0f s, after the shorten iterations" % (narr_total, config.NARRATION_MAX_TOTAL_S))
        sb.retime(board, audio_infos, angle, design, captions_only=(mode == "captions_only"))
        for sc in board["scenes"]:
            if sc["role"] == "atmosphere" and sc["visual_kind"] == "generated_symbolic" and not sc["assets"].get("image"):
                sc["image_prompt"] = sc["image_prompt"] or sb.image_prompt(sc["visual_idea"], self.trace.extra["design_system"])
        if board.get("timing_report", {}).get("hook_over_3s"):
            self.trace.add_fallback("hook_over_3s", "the Hook narration is longer than 3.0 seconds even at the fastest allowed tempo")

    def _screen_and_repair(self, gen: AssetGenerator, reviewer: QualityReviewer, board: Dict[str, Any], step_id: str,
                           scene_ids: Optional[set] = None) -> Dict[str, Dict[str, Any]]:
        scenes = [s for s in board["scenes"] if scene_ids is None or s["id"] in scene_ids]
        screening = reviewer.screen_images(scenes, step_id)
        for sc in scenes:
            r = screening.get(sc["id"])
            if r and not r.get("ok", True):
                ok = gen.regenerate_image(sc, abstract=True, tag="-r%d" % (len([f for f in sc["fallbacks"] if f.startswith("regen")]) + 1))
                sc["fallbacks"].append("regen_after_screening")
                if ok:
                    again = reviewer.screen_images([sc], step_id + "-" + sc["id"])
                    screening[sc["id"]] = again.get(sc["id"], {"ok": True, "issues": []})
                    if not screening[sc["id"]].get("ok", True):
                        gen._image_failed(sc, "visual still failed screening: %s" % screening[sc["id"]]["issues"])
                        screening[sc["id"]] = {"ok": True, "issues": [], "replaced_by_typographic": True}
                else:
                    screening[sc["id"]] = {"ok": True, "issues": [], "replaced_by_typographic": True}
        return screening

    def _repair(self, gen: AssetGenerator, board: Dict[str, Any], review: Dict[str, Any], design: Dict[str, Any]) -> bool:
        """Regenerate the pictures of Scenes with visual defects; strengthen scrims on Scenes with weak contrast."""
        changed = False
        by_id = {s["id"]: s for s in board["scenes"]}
        for sid in review.get("visual_failing_ids", []):
            sc = by_id.get(sid)
            if sc is None or sc["visual_kind"] != "generated_symbolic" or self.gw.deadline_reached():
                continue
            if gen.gw.budget_left("image") <= 0:
                continue
            if gen.regenerate_image(sc, abstract=(review["iteration"] > 1), tag="-fix%d" % review["iteration"]):
                changed = True
        for sid in review.get("contrast_failing_ids", []):
            sc = by_id.get(sid)
            if sc is not None and sc.get("contrast_boost", 0) < 3:
                sc["contrast_boost"] = sc.get("contrast_boost", 0) + 1
                changed = True
        return changed

    @staticmethod
    def _rank(review: Dict[str, Any]) -> Tuple[int, int, float]:
        passed = sum(1 for h in review["hard"].values() if h["pass"])
        return (1 if review["hard_ok"] else 0, passed, review["soft_mean"] or 0.0)

    def _quality_status(self, final: Dict[str, Any]) -> str:
        review = final["review"]
        trace = self.trace
        if final.get("minimal_safe"):
            trace.set(quality_status="fallback_minimal_safe")
        elif not review["hard_ok"]:
            failed = [k for k, v in review["hard"].items() if not v["pass"]]
            trace.set(quality_status="hard_checks_failed: %s" % ", ".join(failed))
            trace.add_fallback("hard_checks_failed", ", ".join(failed))
        elif not review["reviewed"]:
            trace.set(quality_status="unreviewed")
            trace.add_fallback("vision_review_unavailable", "soft scores were not available")
        elif not review["soft_ok"]:
            trace.set(quality_status="below_threshold")
        else:
            trace.set(quality_status="pass")
        degraded = bool(trace.extra["fallbacks_used"]) or trace.extra["quality_status"] != "pass"
        return "degraded" if degraded else "complete"

    # ------------------------------------------------------------------ accuracy fallback
    def _minimal_safe_render(self, corpus: Corpus, angle: Dict[str, Any], design: Dict[str, Any], gen: AssetGenerator,
                             reviewer: QualityReviewer, compositor: Compositor, music: Optional[Path], profile: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Requirement 15.7: an accuracy-related check still fails, so publish the Minimal_Safe_Script on typographic Scenes."""
        self.trace.add_fallback("minimal_safe_script", "an accuracy-related hard check failed after the retry iterations")
        script = minimal_safe_script(corpus)
        lines = {l["id"]: l for l in all_lines(script)}
        board = self._plan_board(script, angle, design, corpus, image_generation=False)
        for sc in board["scenes"]:
            sc["visual_kind"], sc["video"], sc["source_image_id"] = "typographic", False, None
            sc["layout"] = "end_card" if sc["role"] == "closing" else "typographic_full"
        speech_lines = [{"id": s["line_id"], "text": s["narration"]} for s in board["scenes"] if s["narration"].strip()]
        audio_infos, mode = gen.generate_speech(speech_lines)
        self._retime(board, audio_infos, mode, angle, design)
        video = self.paths.stage_dir / "renders" / "render-minimal-safe.mp4"
        try:
            report = compositor.compose(board, audio_infos, music, mode, video)
        except (ComposeError, media.MediaError):
            return None
        with self.trace.step("review-minimal-safe", "Quality review of the Minimal_Safe_Script render") as step:
            review = reviewer.review(99, video, board, lines, report, mode, {}, profile, corpus.brief.title or "")
            step.set_outputs({k: review[k] for k in ("hard", "soft_scores", "soft_mean", "hard_ok", "decision")})
        return {"video": video, "review": review, "report": report, "iteration": 99, "minimal_safe": True, "rank": self._rank(review)}
