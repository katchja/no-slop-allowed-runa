# Submission

## Team

- **Team name**: 
- **Members**: 
- **Hidden brief(s) run**: 

## How it works

The Feynman Creative Harness takes one brief (title, URL, a few sentences) and produces a 15 to 30 second vertical ad plus a `traces.json` that shows every step. It runs unattended.

The research-to-explanation conversion follows the Feynman method as five traced stages. A separate fact-checker then tests every claim before anything is produced, and a deterministic compositor draws all text so nothing on screen is garbled.

| Feynman stage | What happens | Trace step ids |
|---|---|---|
| 1. Research | Fetch the brief URL (rendered with a headless browser or reader when the page needs JavaScript), split it into cited passages, extract atomic facts that each carry an exact evidence quote | `ingest`, `feynman-1-research` |
| 2. Explain simply | Explain the subject to a curious 12-year-old: sentences of 20 words or fewer, reading grade 8 or lower | `feynman-2-explain` |
| 3. Find the gaps | A "confused beginner" audit lists jargon, missing steps and unsupported sentences. Each gap is searched in the sources, repaired with a new cited fact, or the sentence is cut. Up to 2 cycles | `feynman-3-gaps-c1`, `feynman-3-gaps-c2` |
| 4. Simplify and analogize | Compress to 60 words or fewer and add one analogy that maps to a single fact | `feynman-4-simplify` |
| 5. Hook and narration | Hook options, 2 to 4 body beats, a closing end card, every line tagged claim, analogy or non_claim | `feynman-5-script` |

Everything after the script:

- **Accuracy gate** (`verify-c1` and later, `script-rewrite-c*`): a second model, given only the sources and the script, extracts every claim and returns supported, unsupported or contradicted with the passage it relied on. A deterministic pass independently checks numerals, names, dates, quotations, prices, awards and superlatives against the source text. Unsupported lines are rewritten up to 3 times, then blocked (`blocked_claims` in the trace). If blocking leaves no hook or body, a Minimal_Safe_Script built only from the brief text is used.
- **Creative direction** (`creative-direction`): a seeded choice of one of 7 creative angles and one of 7 design systems (palette, two bundled fonts, caption style, motion, voice, image style, music style). It avoids the last 3 runs of the same brief and the pairs used by other briefs in `outputs/`.
- **Storyboard** (`storyboard`, `storyboard-retime`): one scene per script line, durations set from the measured narration audio. The product is only ever shown with its own images from the page. Generated visuals are abstract and symbolic.
- **fal generation** (`generate-image-*`, `generate-video-*`, `generate-speech-*`, `generate-music`): endpoints come from `config/model_registry.json` only. Requests go through the fal queue with at most 4 in flight, per-call timeouts, retry with backoff, and a budget of 12 images and 6 videos.
- **Screening and review** (`screen-images`, `review-1` to `review-3`): generated images are checked for text, logos, screens, faces and product depiction. The rendered video is checked against 11 hard rules and scored on 7 soft criteria from contact sheets. Failing scenes are regenerated or re-composed, at most twice.
- **Composition** (`compose-*`): Pillow and numpy draw backgrounds, Ken Burns motion, scrims, text from bundled OFL fonts, captions and transitions. ffmpeg encodes H.264 and AAC at 1080x1920, 30 fps, mixed to -16 LUFS.

## How to run

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export FAL_KEY=...            # name only here; never commit the value
python run.py briefs/runa.md
```

Output: `outputs/<brief>/final.mp4` and `outputs/<brief>/traces.json`. Earlier runs of the same brief move to `outputs/<brief>/history/`.

Optional: `--seed 42` repeats the creative choice for the same brief and history.

Required environment variables (names only, no keys):
- `FAL_KEY`

## Outputs

Fill in after the hidden briefs have been run:

| Brief | Final video | Trace |
|---|---|---|
| Hidden brief 1 | | |
| Hidden brief 2 | | |

Starter brief outputs, if committed, follow the same layout: `outputs/<brief>/final.mp4` and `outputs/<brief>/traces.json`.

## Notes for judges

- Accuracy source of truth is the brief text plus the live page at the brief URL. When the page is thin the video says less and adds claim-free atmosphere scenes.
- If any fal call fails the run still ends in a video (typographic scenes, captions at reading pace, no music). The trace lists each fallback in `fallbacks_used` and sets `run_status` to `degraded`.
- Caption timing is measured per narration line and snapped to detected pauses inside a line. Boundaries inside a line are estimates, not word-level timestamps.
- Pages that need JavaScript are rendered with Playwright when installed, otherwise through the r.jina.ai reader service, which receives only the brief URL.
- Model ids were confirmed against the live fal schemas on 2026-11-28 (see `config/model_registry.json`).
