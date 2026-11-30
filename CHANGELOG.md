# Changelog

All notable changes to this skill. The format follows [Keep a Changelog](https://keepachangelog.com/).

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
