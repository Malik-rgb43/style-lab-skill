# Changelog

All notable changes to this skill. The format follows [Keep a Changelog](https://keepachangelog.com/).

## [Unreleased]

Found while retraining a style on 9 videos.

### Added
- **Gemini read of every reference:** `gemini_read.py` (setup, prep, ingest, status, api): Gemini names every
  element, its text and entrance, the cuts, the design system and the transcript, into
  `analysis/<id>/gemini_read.json`. Two routes chosen in the setup: the Gemini website in the Playwright browser
  (the owner's account, no key; browser scripts made by `prep`, asks again when the upload was not ready, ingest
  proves the read is of this video and repairs stray quotes) or the API (`GEMINI_API_KEY`, priced, `--yes`).
  A standing yes can be recorded in the setup. `reconcile.py --all` reads gemini_read.json by default.
  `doctor.py` prints a `[gemini_read]` line; settings.json `gemini_read`.
- **One-command A2:** `analyze.py <pack> --id <id> | --all`: every measuring step in dependency order, parallel
  `--jobs`, cached outputs, the video kind's analysis profile skips what does not apply, a failed step blocks only
  the steps built on it, `analysis/<id>/analyze.run.json` and a status table; `analyze.py steps` lists them.
  A step is stale (re-run) when an input it needs was rewritten after it.
- **`reconcile.py`:** a model's read (named elements, text, entrance kind) joined with the measured layers: names
  from the read, times / durations / motion-speeds curves measured, unnamed layers listed as noise, read-only cuts to
  check by eye, the read's palette checked against measured colours (dE); `summary` = every entrance kind across
  videos with its duration spread and curves (the board's entrances panel).
- `styles.py require` warns when a connection name looks like a known one (same connection, two names).

### Changed
- Word laws in any language: `fingerprint.py` emits `word:phrase` (phrase starts from pauses and punctuation, no
  language profile needed), and references in mixed languages now run, each video with its own profile.
- `analyze.py` skips words / stems / beats / listen when the video has no audio stream (they used to "fail").
- `reconcile.py --all` skips a video without measured elements instead of stopping.

### Fixed
- `look.py` failed on longer videos ("Cannot allocate memory"): the ffmpeg frame select was a flat chain of
  ~100 terms; now runs become `between()` and the sum is a balanced tree.
- `measure_video.py --out <dir>/measure.json` created a folder named measure.json; a `.json` path now means its folder.
- Cross-video tools (fingerprint, decompose, patterns, creator, prove) ignore analysis folders starting with `_` or `.`
  (a run moved aside no longer breaks the fingerprint).

## [2.3.0-rc.1] - 2026-11-30

Recover the timeline, mine reusable patterns, apply them; and measure how exact every tool is.

### Added
- **Benchmark:** `bench.py` + `bench_gen.py`: deterministic test videos (motion, cuts, text, layers, one per video
  kind) where every layer, keyframe, curve, transition, text reveal, beat and SFX is known; per-tool scores
  (precision, recall, frame errors, curve RMSE, kind accuracy), a degraded set (smaller, low bitrate) and
  `compare` for baseline vs now. One table per tool, never one score.
- **Any kind of video:** `video_kind.py` (13 kinds, per shot, measured signals + SigLIP 2 zero-shot) and
  `assets/analysis-profiles.json` (which tools and factors matter per kind); tools write `not_applicable` with
  a reason instead of empty numbers.
- **Hearing:** `listen.py`: speech spans (Silero VAD), who speaks when (pyannote + CAM++ via sherpa-onnx), pitch
  line and stressed words (pYIN), sentence pace and endings, DNSMOS voice quality, compression and room, the sound
  class every 0.5 s (CED), music genre / mood / instruments (CLAP music), energy, builds, drops, key.
- **The recovered timeline:** `layers.py` (layer stack: type from editing signals, z order, opacity, soft edge,
  shadow, radius, colours, per-frame series), `keyframes.py` (fewest keys on motion-speeds curves, holds, stepped
  rate, rebuild error, anchors), `text_timeline.py` (word shown vs said), `vocab.py` (trained classifiers for
  transition, text reveal and entrance kinds, shipped in assets/vocab/ with held-out accuracy), `sync.py` (which
  events lock together and by how many frames; triggers; fingerprint `sync` block), `timeline.py` (timeline/1 +
  TIMELINE.md); `track_elements.py --layers`; decompose.py reads kind, hearing and timeline.
- **Reuse:** `patterns.py` (mine / show / check / apply: structure and skin apart, client brand mapping),
  `pattern_proof.py` (a kit component rendered with the reference's content, measured and compared; `proven`),
  `score.py` (the edit score: patterns as functions, the edit as calls, triggers and anchors, meaning beside
  mechanics, uncertainty marked, skin apart; from-timeline, check --style, to/from JSON, diff, new, compile).
  plan.py candidates list fitting patterns; compare_draft.py measures the draft's timeline and checks placed
  patterns.
- **Models** pinned with source and licence: silero_vad, ced_mini, diarization, dnsmos, clap_music, siglip2
  (+ siglip2_text); doctor's deep stage lists them.

## [2.2.0-rc.1] - 2026-11-30

Deep analysis: a reference is read at a higher level (real speeds, real looking), and the content breakdown of
the former /analyze skill is merged in as one layer.

### Fixed
- stage-a-train A2 told `measure_video.py --out` a file path; it is the analysis folder.

### Added
- **Content read:** `content_read.py` (from /analyze): sections hook/setup/body/payoff/cta, power words, the text,
  visual and verbal hooks, an inventory, beats, frame reads with boxes, the type on screen with a font guess and
  the moves a viewer notices, in `analysis/<id>/content.json`. Gemini reads the video natively (fps 2-5 with the
  audio) only with `--yes` after the price (`estimate`); `local` writes sheets for Claude to fill. It never scores.
- **GPU:** `gpu.py`, a DirectML venv for ONNX models (any DirectX 12 GPU), re-exec of the model scripts into it;
  `doctor.py` prints a `[gpu]` line and a `deep` and a paid `content_cloud` stage.
- **Models:** `fetch_model.py` takes multi-file models and records each in `<store>/models/MODELS.md` (source,
  licence, sha256): transnetv2, beat_this, mel_roformer, clap; cotracker3 pinned (CC-BY-NC 4.0, not wired).
- **Shots:** `shots.py` (TransNetV2): frame-exact hard cuts and gradual transitions, measure.json `cuts_model`.
- **Element motion:** `track_elements.py`: each element from its box, tracked by its own points (camera taken
  out), x/y/scale/rotation/opacity per frame, each move fitted to a bezier and to the nearest curve of the
  `motion-speeds` skill (a move no library curve fits within 0.03 keeps its measured keys as `custom_curve`);
  per element also motion blur at peak speed, arcs, parallax and follow-through, and across elements depth
  layers and linked offsets (stagger and overlap); motion.json `elements_v2`, fingerprint motion `speed_curves`
  and `craft`.
- **Sound:** `stems.py` (Mel-RoFormer voice / rest), `beats.py` (Beat This! beats, downbeats, meter),
  `sfx_detect.py` (CLAP names for each SFX: whoosh, hit, riser, click ...).
- **Type and look:** `font_id.py` (closest open font per on-screen text, beside the content read's guess),
  `lut_fit.py` (a .cube LUT that moves our footage's tone curve and per-band colour onto the references').
- **Masks and depth:** `masks.py` (SAM 2.1 tiny: each tracked element's real shape, shape change, true opacity,
  occlusion, and whether it is a real object), `depth.py` (Depth Anything V2 Small: depth layers, depth of field,
  z-order against the speaker); fingerprint broll `depth_layers`, `dof_ratio`, `depth_range`, motion craft
  `shape_change`, `mask_fill`.
- **Factors:** `decompose.py`: every video broken into factors per shot and element, each from the outside (what
  the viewer gets and why) and the inside (how it is made), with rhythm (cuts on a beat, on a word start) and a
  coverage table with the command for each missing factor.
- **Draft against the style:** `compare_draft.py measure|compare`: a draft measured with the reference tools and
  compared with the fingerprint number by number (B5).
- **SFX by ear:** `sfx_match.py index|match|query`: the files of the owner's sound libraries that sound closest
  to a reference's SFX (CLAP embeddings, cached index) (B7).
- **Wiring:** fingerprint uses the model cuts, CLAP names and content events (hook, sections, power words),
  structure gets `hook_end_s`, `power_words_per_min`, `sections_per_min`, `cuts_per_min_model`, sound `bpm_model`;
  laws get the content layer; `creator.py candidates` adds sections, power words, beats and hooks.
- **Stage B:** `speeds.py audit` (motion-speeds skill) on the motion plan before the build, `slop_check.py`
  (no-ai-slop skill) on every draft.

## [2.1.0-rc.1] - 2026-11-28

Methods taken (in our own words, nothing copied) from four videos by Joseph on editing with Claude.

### Added
- **Reframe:** `reframe.py` turns a wide clip into 9:16 that follows the face (dead zone, smoothing, cuts
  with the shots), in B1 after the cut.
- **Sound cue sheet and music shortlist:** `cues.py draft|check|sheet|previews`: every visible event with
  the SFX kind the style's references use for it, the style's density and level, the sound rules, and
  10 s music previews under the real voice for the owner to pick from (B7).
- **Scene mix:** the fingerprint's structure layer measures `a_roll_share` and `change_interval_s`;
  `plan.py check` and `finalize` print `note:` advisories when the plan's A-roll share is far from the
  style's, and when the first beat has no three-part `hook` (speaker, phrase, visual).
- **Owner references per beat:** a "ref:" / "רפרנס:" in a plan note is stored as the beat's `owner_refs`
  (`pickpage.py import`) and is the design target in B3 and B5.
- **Palette from the footage:** `palette.py --from-video <clip>` proposes accent colours already in the shot.
- **Board:** the constants first (layout, backgrounds, shapes with radius and stroke, type, colour), each
  category's share of screen time, and a fifth question: when is this scene type used.
- **Docs:** plan rhythm rules (craft-rules §1b: hook in three parts, announce on the face and show on the
  description, transitions back to A-roll, callbacks, a recurring section card, a name card for a new
  speaker), the asset list before the build (B5 step 0), `LOOKBOOK.md` in every style pack.

### Fixed
- `fingerprint.py` read only `start` (seconds) from words files, so word laws never ran on files written
  by `transcribe_words.py` / `transcribe_cloud_ivrit.py` (`start_ms`); it now reads `start_ms / 1000`.

## [2.0.0-rc.1] - 2026-11-27

### Added
- **Store, clients, palette, connections check:** one global store outside the skill (`store.py`);
  styles v2 (`styles.py`), clients with a brand profile (`clients.py`), a full palette from one colour
  (`palette.py`), the connections check per stage with install hints (`doctor.py`).
- **Learning loop:** every note interpreted, layered and turned into a rule only on the owner's yes
  (`lessons.py`); taste from every pick (`taste.py`).
- **Precise cut:** forced alignment and cuts only in the quiet between words (`cutlang.py`, `align.py`,
  `cut.py`, `tighten.py`, `check_cut.py`).
- **Deep training:** per-video measurement (`measure_video.py`, `track_motion.py` with value and speed
  curves, `sound_events.py` with voice timbre and music sections, `look.py`), project tokens
  (`code_tokens.py`), fingerprint and laws (`fingerprint.py`, `laws.py`), languages and adaptation
  (`lang.py`, `font_match.py`), assets, licences and reproduction recipes (`assets_log.py`), the creator's
  way of thinking (`creator.py`), proof with hold-out and recreation (`prove.py`), cover frames
  (`cover.py`), the YuNet face model (`fetch_model.py`).
- **Frames and motion:** the plan with laws, ideas and a wild card (`plan.py`), the paid-spend gate
  (`spend.py`), recipes into the generation queue (`genprep.py`), the look check (`imgmetrics.py`,
  `lookcheck.py`), three real stills per beat (`frames.py`, `hf.py`), motion-only variants
  (`motion.py`), picks and pick pages (`picks.py`, `pickpage.py`), build gates and one draft per round
  (`buildcheck.py`), the ideas bank seeded from styles and approved finals (`ideas.py`), projects
  (`project.py`).
- **Profile input:** read a profile, rank, pick, consent-gated download into `refs/`
  (`profile_fetch.py list|page|pick|download`).
- **Studio:** styles, clients, ideas, learning and the project pick room, as a claude.ai artifact whose
  clicks Claude applies (`studio_artifact.py`) or as a local app (`studio.py`); one dark look with
  Karantina headings and bundled Heebo text.
- **Install:** install, update, seed and roll back with a dated backup (`install.py`).
- **Publishing guard:** private files, machine paths and the owner's names file (`publish_guard.py`).
- **Behaviour evals:** 8 scenarios run by fresh agents in isolated sandboxes, with a leak guard
  (`evals/run_evals.py`, `evals/README.md`); all 8 pass.

### Changed
- A1 takes a folder, a profile link, this conversation or a project folder.
- B1 is the precise cut pipeline; `cut_silences.py` and `verify_cut.py` are a fallback only.
- B2-B7: plan, cost gate, frames, motion, build gates, review rounds, ideas from finals.
- The review loop logs lessons and taste; the store moved out of the skill folder.

## [1.0.0] - 2026-11-09
- The first public version: train a style from references with a style board, edit with a human plan
  and review rounds.
