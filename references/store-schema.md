# The global store: layout and schemas

Everything the user makes with this skill lives in one folder outside the skill, so updating or
reinstalling the skill never wipes a style, a client or a setting:
```
~/.claude/style-lab/            (or the folder in STYLE_LAB_HOME)
  styles.json                   style registry v2
  styles.json.bak-YYYYMMDD      backup written once before a v1 registry is upgraded
  styles/<slug>/                default home for NEW style packs (older packs stay where they are)
  clients.json                  client registry
  clients/<slug>/
    client.json                 the brand profile
    logo/  fonts/               files the user gave (copies, never links)
    lessons.md                  generated: the client's approved rules
  lessons/lessons.json          every interpreted note (the learning loop)
  craft-rules.learned.md        generated: approved craft rules
  settings.json                 learning-loop settings (auto_promote)
  taste/<client slug>.jsonl     every pick and rejection (`_none.jsonl` for no client)
  skill-feedback.md             problems in the skill's own process, as a checklist
  capabilities.json             the connections check (Stage 0)
  lexicon/<lang>.json           how a Latin word is spoken, written in the language's letters, for
                                alignment {"latin word": "spoken form"}; only single Latin words
                                are looked up; managed by `cutlang.py lexicon add|list`
  brand.md                      optional: the user's own default brand
  lang/<code>.json              a language profile that overrides the built-in one (`lang.py add`)
  models/                       model files fetched with a yes (`fetch_model.py`): YuNet, transnetv2.onnx,
                                mel-roformer.fp16.onnx, beat_this/, clap/; MODELS.md = source, licence, sha256
  sound-index/<library>.npz/.json  CLAP embeddings of every file of a sound library (sfx_match.py index)
  venvs/gpu/                    the DirectML venv (`gpu.py create`): onnxruntime-directml, numpy, opencv
```
  projects.json                 every edit project {id, title, path, style, client, stage, status, clip, last_draft}
  prices.json                   {"version": 1, "prices": {"tool|model|unit": {cost, currency, unit, source, date}}}
  ideas/index.json              the ideas bank {"version": 1, "next_id", "ideas": [Idea]}; ideas/<id>/ meta.json,
                                still, clip.mp4 (<= 4 s, 720p), snippet.html; ideas/_removed/<id>/ (archived)
  vendor/gsap.min.js            optional local GSAP for frame scaffolds
Nothing in the skill folder holds user data. Footage, builds and renders stay in the user's own project folders.

**Style pack and project folders** (where phase A and phase B write):
```
<pack>/  refs/ sources.md  analysis/  board/ (board.json board.html thumbs/)  animations.json
         library/<V01-A06 title>/  STYLE.md (numbered rules, tokens, motion, sound)  LOOKBOOK.md  kit/
<project>/edits/<clip>/  raw/ words.json edit_ready.mp4 edit_ready.words.json plan.json
         plan.html build/ assets/ renders/ revisions.md SOURCES.md
         <stem>.9x16.mp4 + .reframe.json (reframe.py)  cues.json cues.md music-previews/ (cues.py)
~/.claude/skills/style-<slug>/SKILL.md   the generated style skill
```
`refs/` videos are local study copies, never published.

**Analysis folder** `<pack>/analysis/<id>/` (stage A2): `words.json`, `measure.json` (+ `cuts_model` from
shots.py), `motion.json` (+ `elements_v2`), `sound.json` (+ `stems`, `beats_model`, `sfx_clap`), `look.json`,
`events.manual.json`, `creator.json`, and from the deep layer: `shots.json` (shots/1), `stems/voice.wav`,
`stems/rest.wav`, `stems/stems.json` (stems/1), `beats.json` (beats/1), `content.json` (content/1: source
gemini|claude, status to_fill|done, format, captions, sections, power_words, spoken_hook, hooks, inventory, beats,
frames, type, motion_notes, cost; never a score), `gemini_read.json` (Gemini's read as it answered: video,
cuts, shots, elements, text_timeline, sound, sync, structure, design_system, rebuild_notes, plus `_meta` {schema
gemini_read/1, source gemini-playwright|gemini-api, real and Gemini duration, read_at}; the pack's
`analysis/_gemini_queue.json` holds the website loop's state), `content/` (frames and sheets of a local read),
`elements.json` (elements/1), `fonts.json` (fonts/1), `masks.json` (masks/1) + `masks/*.png`, `depth.json`
(depth/1) + `depth/*.png`, `factors.json` (factors/1: outside / inside per shot) and `FACTORS.md`. The pack gets
`factors-coverage.md`. Plan 9 adds per video: `kind.json` (kind/1: kind, scores, signals, shots, profile),
`listen.json` (listen/1: speech, speakers, pitch, words with emphasis, sentences, quality, processing, timeline of
sound classes, music), `layers.json` (layers/1: layers with type, z, boxes and series per frame, seed),
`elements_layers.json` (track_elements seeded from the layers), `keyframes.json` (keyframes/1: keys, moves,
anchor), `text.json` (text/1: words shown, build, said offsets), `vocab.json` (vocab/1: transition, text and
entrance labels with p), `sync.json` (sync/1: pairs and triggers), `timeline.json` (timeline/1) + `TIMELINE.md`,
and `edit.score` + `edit.score.json` (score/1). The pack gets `patterns.json` (patterns/1) and `kit/<pattern>/`
(`component.js`, `params.json` from patterns.py apply, `proof.json` from pattern_proof.py); the fingerprint gets a
`sync` block. The benchmark lives in `<store>/bench/` (cases with `.truth.json` bench_truth/1, `runs/<case>/`,
reports bench_report/1). A draft measured by `compare_draft.py measure` has the same files in its own folder. The pack may hold `grade.cube` and `grade.json` (grade/1)
from lut_fit.py.

**Edit project files** (stage B, `references/stage-b-edit.md`; all created on first use):

| File | Written by | Holds |
|---|---|---|
| `plan.json` | Claude + `plan.py` | beats and options (`references/board-and-plan-spec.md`) |
| `shown.json` | `project.py` | `{items: [{beat, step, set, id, sig, idea_id?, date}], sets: {"plan:3": n}, owner_ok_more: [...]}` |
| `picks.json`, `picks.logged.json` | `picks.py`, the Studio, `pickpage.py` | the owner's picks (shape below); which are already in taste |
| `frames.json` | `frames.py` | `{beats: {"3": {sets: [{set, variants: [{id, title, composition, treatment, wild, concept_key, sig, at_s, still, dir, ai_items, idea_id}]}]}}}` |
| `motion-variants.json` | `motion.py` | `{mode, overrides, beats: {"3": {window: [t0, t1], sets: [{set, variants: [{id, entrance, ease, timing, camera, wild, sig, curve_source, design_hash, clip, dir}]}]}}}` |
| `gen/queue.json` | `genprep.py`, `spend.py add` | `{items: [{id, beat, stage, variant, recipe, how, tool, model, kind, units, unit, prompt, negative, seed, params, camera_curve, attempt, retry_of, status, batch, file, cost, what}]}`; status queued, approved, in_flight, generated, failed, look_pass, look_fail, placed, needs_batch |
| `gen/log.jsonl` | `spend.py record`, `lookcheck.py` | one line per paid call (`type: gen`: prompt, model, seed, cost, file, sha256) and per look check (`type: look`) |
| `gen/refcache/` | `lookcheck.py` | reference frames for the look check (local only) |
| `spend.json` | `spend.py` | `{batches: [{id, items, base_total, retry_allowance, retry_total, total, currency, prices_used, snapshot, status: draft|superseded|approved|over|closed, owner_words, approved_at, spent, retries_used}]}` |
| `build/state.json` | `buildcheck.py` | `{round, captions, beats: {"3": {started, built, compared, snippet, params, title, kind, beat_types}}, override, checklist: {pre, post}, drafts}` |
| `review-checklist.md` | `buildcheck.py checklist` | the checklist as text |
| `closing.json` | `ideas.py from-final` / `commit-final` | the beats offered to the bank, what was added or refused |

### Project room files (read by the Studio)
The Studio reads `plan.json`, `frames.json`, `motion-variants.json`, `shown.json`, `build/state.json` and
`spend.json`, and reads and writes `picks.json` in exactly this shape (the pages and the chat write it too):
```json
{"version": 1, "project": "<id>", "updated": "ISO", "source": "studio|page|chat",
 "plan":   {"3": {"picked": "B03-p2", "own": "", "more": false, "decided_by": "owner", "sig": "plan:..."}},
 "frames": {"3": {"picked": "B03-f1-b", "more": false, "decided_by": "owner"}},
 "motion": {"mode": "three", "overrides": {"5": "one"},
            "beats": {"3": {"picked": "B03-m1-a", "more": false, "decided_by": "owner"}}},
 "notes":  {"3": "free text"}}
```
Writes go through `store.update_json` (locked, atomic), so the Studio and the chat never lose a pick.

**Training files** (stage A, `references/stage-a-train.md`). Per reference `<pack>/analysis/<id>/`:

| File | Written by | Holds |
|---|---|---|
| `words.json` | `transcribe_words.py` | `{language, words: [{word, start, end}]}` |
| `measure.json` (`measure/1`) | `measure_video.py` | video info and sha256, cuts, cadence, shots (palette, face share), faces (`method`: yunet, haar or mediapipe), text boxes, loudness, pace, `not_run` |
| `motion.json` | `track_motion.py` | `elements[{id, moves[{prop, t0, t1, dur_f, curve, speed, ease fit, peak_at}]}]`, `camera_moves`, holds |
| `sound.json` (`sound/1`) | `sound_events.py` | `sfx[{t, class_guess, level_vs_voice_db}]`, `music{present, bpm, beats_n, energy_per_s, ducking_db, sections[{t0, t1, energy}]}`, `voice{lufs, words_per_s, pause_median_s, spectral_tilt_db_per_oct, crest_db, rt60_est_s, de_ess_db}`, `coupling` |
| `look.json` (`look/1`) | `look.py` | `per_shot`, `summary{metric: stat}` (grain, vignette, sharpness, tone, split toning, halation, chroma, letterbox, flicker), `text_finish` |
| `events.manual.json` | Claude, from the sheets | `[{t, type, label, attrs}]` |
| `creator.json` (`creator/2`) | Claude (`references/creator-mind.md`) | story, visual ideas, decisions, retention, toolchain |
| `refs/proposal.json` (`profile-proposal/1`) | `profile_fetch.py list/pick/download` | `{url, platform, handle, fetched, mode: views|engagement|pick, total_posts, entries: [{id, url, title, upload_date, duration_s, views, likes, comments, reposts, thumbnail, rank, score, proposed}], warnings, tabs_failed, selected, selected_at, selected_how, consent: {private_study, at}|null}` (in the pack's `refs/`) |
| `refs/sources.json`, `refs/sources.md` | `profile_fetch.py download` | `{sources: [{file, id, url, posted, views, likes, downloaded, sha256}]}`; the .md block between `<!-- profile_fetch:start/end -->` (hand text around it is kept) |
| `events.json` | optional | the actual events for the hold-out; measured from the folder when absent |

Per pack:

| File | Written by | Holds |
|---|---|---|
| `fingerprint.json` (`fingerprint/1`) | `fingerprint.py` | `trained_on`, `held_out`, `dupes`, `layers{layer: {source, metrics}}` (type, motion, colour, broll, structure, sound, look), `traits`, `not_run`; a number is `{median, p10, p90, n, seen_in}` |
| `laws.json` | `laws.py` | `laws[{when, then, anchor, confidence, support_videos, lag, chance, lift, status}]`, `co_occurrences[{a, b, occurrences, videos}]` |
| `layers.json` | `code_tokens.py layer` | per layer `{source: refs|code|brand|owner, ref, path_hint}` |
| `tokens.json` | `code_tokens.py` | type levels, colour roles, motion eases, sound files read from a project |
| `creator-mind.json` | `creator.py synth` | the playbook, principles, never-list |
| `adapt-<code>.json` | `lang.py adapt` | scaled timing, RTL mirror plan, font mapping |
| `proof.json` | `prove.py` | `holdout{ids, scores, passed}`, `recreation{moments, passed}` |
| `ASSETS.md`, `assets.json`, `recipes.json` | `assets_log.py` | assets with licences; one recipe per element kind (`how`, `look`, `motion`, `prompt_template`, tools, `test`) |
| `cover-candidates.json`, `cover-candidates/`, `cover.jpg` | `cover.py`, `styles.py set-cover` | frames typical of the style; the owner's pick |

Rules for every script that writes here (`store.py` does this for all of them):
- one writer at a time: a `<file>.lock` next to the file, taken with retry; a lock older than
  60 s is treated as stale. A writer that waits 10 s exits with code 2 and one line naming the
  lock: another session is writing, so retry; delete the lock only if no session is running;
- atomic writes: a temp file in the same folder, then replace, so a crash never leaves half a
  file; JSON is UTF-8, Hebrew kept as is;
- `STYLE_LAB_HOME=<folder>` moves the whole store (tests, a portable setup); a relative folder
  is made absolute from the current folder. For styles only,
  `--registry <file>` or `STYLE_LAB_REGISTRY` points at another registry file.
- Never edit these files by hand while a script may run; use the commands.

## styles.json (registry v2)
```json
{"version": 2, "styles": [ { ...one entry per style... } ]}
```
| Field | Values | Meaning |
|---|---|---|
| slug | latin, digits, dashes | the id; made from the name when not given (Hebrew is transliterated) |
| name | any text, Hebrew fine | the name the user chose |
| description | text | one line |
| creator | text | whose references trained it (optional) |
| pack | absolute path | the style pack folder |
| skill | absolute path | the generated `style-<slug>/SKILL.md` |
| fonts / colors | `brand` \| `reference` | brand tokens or the reference's own |
| theme | `dark` \| `light` \| `both` | |
| status | `training` \| `ready` \| `archived` | only `ready` styles are offered for editing |
| kind | `trained` \| `described` \| `derived` | from videos, from a description, from another style |
| aspect | `9:16` \| `16:9` \| `1:1` \| `4:5` | |
| name_source | `user` \| `claude` | who chose the name |
| version | whole number | bump it when the rules change; `lessons.py` adds 1 whenever it rewrites the style's learned rules |
| rules_count | whole number | approved style-layer rules (set by `lessons.py`) |
| requires | list, default `[]` | connections the style depends on: `{name, why, level: required\|recommended, fallback}`; `name` is a key of the capability map (a local tool or a session MCP/skill). Managed by `styles.py require <slug> --name --why --level [--fallback]` / `unrequire <slug> --name`; `doctor.py --style <slug>` checks them (exit 4 when a `required` one is missing) |
| aliases | list | other names that find it; never another style's slug, name or alias |
| board_url, notes | text | |
| cover | path relative to the pack, absent until chosen | the frame that represents the style (the Studio library shows it as the card's main visual). `cover.py candidates <pack>` proposes typical frames into `<pack>/cover-candidates/`; only the owner's pick sets it, through `styles.py set-cover <slug> <image>`, which writes `<pack>/cover.jpg` (1080 px long side, JPEG quality 88). `list` (last column) and `show` (`cover_path`) print the full path |
| created / updated | ISO dates | set by the script |

**Linked clients are not stored here.** Links live on the client side (`client.json` →
`styles`), one source of truth; `styles.py list` and `styles.py show` compute them on read.

Lookup (`show`, `set`, `remove`, `clients.py link`) matches the slug first across all styles,
then the name, then the aliases, case-insensitive, so a slug always wins. A name must not be
empty, and an alias that is another style's slug, name or alias is refused.

`python scripts/styles.py migrate` upgrades a v1 registry in place: it sets `version: 2`, adds
the missing fields with defaults (`kind trained`, `aspect 9:16`, `name_source user`,
`version 1`, `rules_count 0`, `requires []`) and writes `styles.json.bak-YYYYMMDD` first. Reading a v1 file
upgrades it in memory only; any write through `styles.py` leaves a v2 file with the backup.
`styles.py check` lists a missing pack or skill (a problem for `ready` styles, expected while
`training`); offer to relink (`set <slug> pack=...`) or archive it. `check` (on stdout) and
`list` (on stderr, after the rows) also print one line per client link to a style that is not in
the registry: `dangling: client <name> -> style <slug> (missing style)`. A dangling link never
changes the exit code; only a missing path on a `ready` style fails `check`. `styles.py remove`
says `N client(s) still link to it`; offer `clients.py unlink <client> <slug>` or a relink.

## clients.json and client.json
`clients.json` only lists who exists:
```json
{"version": 1, "clients": [{"slug": "example-shop", "name": "...", "dir": "clients/example-shop"}]}
```
`clients/<slug>/client.json` is the profile:
| Field | Type | Meaning |
|---|---|---|
| slug, name | text | id and display name |
| aliases | list | other names that find the client; never another client's slug, name or alias |
| industry, audience, tone | text | tone = a few words ("חם, ישיר, בלי סלנג") |
| languages | list | e.g. `he, en` |
| logo | list | logo files inside `clients/<slug>/logo/` |
| fonts | `{heading, body, mono}` | Google Fonts names or files in `clients/<slug>/fonts/`; default Karantina 700 / Heebo / Consolas |
| brand_colors | list of `#RRGGBB` | what the client gave; the first one feeds the palette |
| palette | object or null | the picked proposal from `palette.py` (`references/palette.md`) plus `source_hex` and `picked` |
| theme | `dark` \| `light` \| `both` | |
| styles | list of `{slug, default}` | linked styles; at most one `default: true` |
| dos / donts | lists | brand rules ("no red", "never show money falling") |
| assets | list | product shots, UI captures (paths) |
| notes | text | |
| created / updated | ISO dates | set by the script |

Lookup matches the slug first, then the name, then the aliases (as for styles). A name must
not be empty.

`clients.py remove` takes the client out of `clients.json` only; the folder stays, and
`clients.py restore <slug>` brings it back. `add` never overwrites a kept folder. `restore`
registers the folder's name as the slug: when `client.json` inside says another slug (a copied
or renamed folder), it is rewritten to the folder name; a slug that is already registered is
refused. A restored client with the same name as another is registered with a note to rename one.
`clients.py set <client> brand_colors=...` that changes the first colour of a client with a saved
palette prints a note to rerun `clients.py palette <client> --pick <kind>`.

## capabilities.json (Stage 0)
Written by `doctor.py`; the `session` block is written by `doctor.py session` and kept across
re-runs of the local check.
```json
{
  "checked": "2026-01-01T09:00:00",
  "local": {
    "ffmpeg": {"ok": true, "version": "ffmpeg version ...", "path": "...", "note": "", "hint": ""},
    "torch":  {"ok": true, "version": "", "hint": "", "cuda": "not probed"},
    "RUNPOD_API_KEY": {"ok": false, "version": "", "hint": "set the RUNPOD_API_KEY environment variable (paid cloud ASR)"}
  },
  "session": {"higgsfield": {"ok": true, "note": "MCP, paid credits"}},
  "stages": {"cut": {"uses": ["ffmpeg", "torch", "torchaudio", "transformers", "faster_whisper", "model_wav2vec2_he", "model_whisper_he"], "missing": [], "paid": []}}
}
```
- `local`: binaries (ffmpeg, ffprobe, node, blender, yt-dlp, gh), HyperFrames, Python modules
  (numpy, cv2, torch, torchaudio, transformers, faster_whisper, PIL), the cut models (the Hugging
  Face / torch cache folder is looked for, cache presence only, a model is never loaded) and env keys. Env keys are checked for
  presence only; a value is never read into the output or the file. `cuda` is `not probed`
  unless `doctor.py --deep` ran.
- `session`: MCP servers and skills Claude saw in its own tool list, recorded by Claude.
- `stages`: per stage, what it uses, what is missing and what costs money. The stage map is
  `STAGES` at the top of `scripts/doctor.py`: `train`, `train_profile`, `cut`, `cut_other_languages`, `frames`,
  `build`, `3d`, `cloud_asr` (paid), `publish`.

## lessons/lessons.json (the learning loop)
Written only by `scripts/lessons.py`; how it is used: `references/learning-loop.md`.
```json
{"version": 1, "next_id": 3, "lessons": [ { ...one entry per lesson... } ]}
```
| Field | Values | Meaning |
|---|---|---|
| id | `L0001`, `L0002` … | never reused |
| text | text | the owner's note in his words (for an exception: generated from the reason) |
| measurable | text | Claude's measurable reading; this is the rule text once approved |
| layer | `craft` \| `style` \| `client` \| `video` | section 2 of the learning loop |
| target | slug or null | the style (style layer) or client (client layer); null for craft and video |
| kind | `quality` \| `taste` \| null | craft lessons only |
| scope | text | where it applies ("all entrances"); empty = everywhere |
| evidence | list | `{project, video, t, round, note, before, after, added}`; one (project, video, t, round) counts once |
| status | `candidate` \| `proposed` \| `rule` \| `rejected` \| `merged` \| `one-off` | video lessons are `one-off` |
| rule_no | whole number or null | its number within its layer and target, set on approval |
| exception_of | lesson id or null | the taste craft rule a style exception overrides |
| reason | text | why a lesson was rejected, or why an exception differs |
| merged_into | lesson id or null | set when merged |
| created / updated / promoted | ISO dates | `promoted` = the day it became a rule |

Generated rule files: `craft-rules.learned.md`, `clients/<slug>/lessons.md` (whole files) and,
for a style, its own block between `<!-- style-lab:learned-rules:start <slug> -->` and
`<!-- style-lab:learned-rules:end <slug> -->` in its STYLE.md and style skill (one block per
style, so styles sharing a pack keep separate blocks). Each written file gets a
`<file>.bak-YYYYMMDD` backup once a day.

## settings.json
`{"auto_promote": false, "sound_libraries": [], "cloud_asr_preapproved": false, "gemini_read": {"route": "off",
"preapproved": false, "upload_dir": null}}`. `gemini_read` is written by `gemini_read.py setup`: the route
(playwright = the Gemini website in the Playwright browser, api, off), the owner's standing yes for reference
videos to go to Gemini, and the folder the browser uploads from. `cloud_asr_preapproved`
is set to true only on the owner's own machine at his request: cloud ASR then runs without a spend
estimate; everywhere else it goes through `spend.py`. `sound_libraries` is the owner's SFX and music
folders, `[{name, path, kinds}]`, managed by `assets_log.py sound-lib add|list|remove`. `lessons.py settings auto_promote=true` (only on the owner's request)
turns proposed lessons into rules at once, without the conflict check; `lessons.py settings`
prints the values.

## taste/<client slug>.jsonl
One JSON object per line, appended by `taste.py log`; `_none.jsonl` holds picks made for no
client:
```json
{"date": "2026-01-01", "client": "example-shop", "style": "paper-3d", "step": "plan", "project": "launch-reel",
 "picked": "b03-opt2", "rejected": ["b03-opt1", "b03-opt3"],
 "tags": {"picked": ["warm", "paper"], "rejected": ["neon"]}, "note": ""}
```
`step` is `plan` | `frames` | `motion` | `palette` | `idea`. Lines written by `picks.py sync` also carry
`"sigs": {"picked": "<sig>", "rejected": ["<sig>", ...]}`, which the no-repeat rule reads. `taste.py summary` reads the last 50
entries (`--last`), optionally of one style (`--style`), and returns `prefers`, `avoids` and
`rejected_twice`.

## skill-feedback.md
A Markdown checklist written by `lessons.py feedback add|done`: `- [ ] <date> (step: B4,
project: P) <text>` for an open item, `- [x] …` once done. `feedback list` numbers the open
items; `feedback done <n>` uses that number.
