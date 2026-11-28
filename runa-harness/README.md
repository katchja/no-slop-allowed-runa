# Feynman Creative Harness

Brief in, short-form ad video and a full trace out. Built for the No Slop Allowed hackathon (36 Labs x fal).

The Harness turns what a brief says about a product into a 15 to 30 second vertical ad. It explains the subject the way Feynman would (plain words, gaps found and repaired against the sources), checks every claim against the real source text, and renders the result with deterministic layout so the video is accurate, easy to follow and consistent.

## Run it

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export FAL_KEY=your-key
python run.py briefs/runa.md
```

- `outputs/<brief>/final.mp4`: 1080x1920, 30 fps, H.264 and AAC, -16 LUFS
- `outputs/<brief>/traces.json`: every step, prompt, tool call and decision (shape follows `traces.example.json`, plus extra fields)
- `outputs/<brief>/artifacts/`: source text, images, audio, review contact sheets
- `outputs/<brief>/history/<started_at>/`: earlier runs of the same brief

Exit code 0 means a video exists (`run_status` is `complete` or `degraded`). Exit code 1 means no video; the reason is in the trace.

Options: `--seed N` fixes the creative choice, `--outputs DIR` changes the output directory.

## Requirements

Python 3.9 or newer. `imageio-ffmpeg` supplies ffmpeg, so nothing else needs installing. For pages that need JavaScript the Harness uses Playwright if you install it (`pip install playwright && playwright install chromium`), otherwise the r.jina.ai reader.

## Pipeline

```
brief.md
  -> ingest            fetch URL, render if needed, cited passages, source images
  -> Feynman 1 to 4    facts with evidence quotes, plain explanation, gap repair, simplify + analogy
  -> script            hook options, body beats, end card; every line tagged claim / analogy / non_claim
  -> accuracy gate     separate model + deterministic token checks; rewrite, block, or fall back
  -> creative          seeded angle + design system, avoids recent runs and other briefs
  -> storyboard        scenes, layouts, visual kinds (source / generated_symbolic / typographic)
  -> fal generation    images, image-to-video, narration, music
  -> screening         vision check of generated images
  -> compose           Pillow + numpy frames, ffmpeg audio mix and encode
  -> review            11 hard checks, 7 soft scores, bounded retries
  -> publish           final.mp4 + traces.json, previous run archived
```

## Layout

```
run.py                       one command
config/model_registry.json   every fal endpoint, defaults and input schema (the only place endpoint ids live)
fonts/                       bundled SIL OFL fonts with licenses
harness/
  pipeline.py                orchestration and fallbacks
  ingest.py brief.py         sources
  feynman.py scriptwriter.py verify.py     the Feynman stages and the accuracy gate
  creative.py storyboard.py  angles, design systems, scenes, captions
  assets.py fal_io.py llm.py fal calls, retries, budgets, timeouts
  compose.py render_core.py audio.py media.py   deterministic rendering
  review.py trace.py history.py                 quality review, trace, outputs
briefs/                      starter briefs
```

## Why it is built this way

- **No hallucinated facts.** Facts carry an exact quote from a cited passage. A different model checks every claim in the script, and a deterministic pass checks numbers, names and superlatives against the source text. Blocked claims are recorded.
- **Text is never generated.** Image and video models only make abstract, text-free imagery. All text is drawn by the compositor from the verified script, so spelling is exact.
- **The product is shown only with its own images.** Generated visuals never depict it.
- **A video always comes out.** Each failure has a deterministic fallback, and the trace lists them.

Limits and defaults live in `harness/config.py`. fal model choices live in `config/model_registry.json`; re-check the model page at `https://fal.ai/models/<endpoint-id>/llms.txt` before changing one.
