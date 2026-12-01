# Tools: the defaults and what to do without them

## The connections check (Stage 0): `scripts/doctor.py`
Never guess what is installed. At the start of every session that uses the skill:
```
python scripts/doctor.py                 # local checks in parallel, prints the table per stage
python scripts/doctor.py --deep          # also probes torch CUDA (slow); use before the cut stage
python scripts/doctor.py --json          # the same map as JSON
python scripts/doctor.py session --set higgsfield=ok --note "MCP, paid credits"
python scripts/doctor.py session --set pexels=ok --set pixabay=ok --note "MCP, free stock"
python scripts/doctor.py session --set figma=missing
python scripts/doctor.py session --clear # forget the session block
```
The local part checks binaries (ffmpeg, ffprobe, node, blender, yt-dlp, gh; Blender also from
`BLENDER_PATH` and the usual install folders), HyperFrames (bounded, non-interactive,
`npx --no`: it never downloads; a package that is not cached yet reads "not installed", and the
first `npx hyperframes` downloads it, so ask the user first), Python
modules (numpy, cv2, torch, torchaudio, transformers, faster_whisper, PIL, librosa, fontTools), an
OCR engine (rapidocr-onnxruntime or tesseract), the YuNet face model in `<store>/models/`, the cut models (presence of the cache folder only, never loaded) and env keys (RunPod; presence
only, a value is never printed or stored). Each missing item carries an install hint.

The session part is yours: look at your own tool list and skills and record each MCP server or
skill a step could use (Higgsfield, Pexels, Pixabay, Pinterest, Figma, Blender MCP, After
Effects / Premiere, Metricool for real view data, Playwright or a browser, image models,
video-analysis skills). `--set` can repeat in one call, but one `--note` covers the whole call,
so group by note. The map is saved in `~/.claude/style-lab/capabilities.json` (schema in
`references/store-schema.md`); a later local run keeps the session block.

Stages in the map (`STAGES` in `doctor.py`) and their Hebrew names for the table:
`train` אימון, `train_profile` פרופיל, `deep` ניתוח עמוק, `content_cloud` קריאת תוכן בענן (paid), `motion` תנועה, `ideas` בנק רעיונות, `cut` חיתוך (Hebrew), `cut_other_languages` חיתוך בשפות אחרות, `frames` פריימים, `build` בנייה, `3d`
תלת-ממד, `cloud_asr` תמלול בענן (paid), `publish` פרסום. Show the user one short Hebrew table:
per stage what will be used, what is missing (and the hint to add it), and what costs money
(cloud ASR, Higgsfield or other generation credits, paid image models, stock). Every later step
picks its tool only from this map. If a step's tool is missing, say which step is blocked and
what to install. Never install or download without the user's yes, and never skip a step
silently.

A stage can also list **recommended** and **optional** entries (the `train` stage does). They are
printed with `[מומלץ]` / `[רשות]` and never count as missing; without one, the measurement it
serves is skipped and listed under `not_run`.

## Training (stage A)
| Entry | Level | Without it |
|---|---|---|
| ffmpeg, ffprobe, numpy | required | nothing is measured |
| cv2 | recommended | no faces or text boxes; look.py blurs slower |
| YuNet face model (`fetch_model.py yunet --yes`, 232,589 bytes, OpenCV model zoo, MIT) | optional | faces use the Haar cascade (if the cv2 build has it) or mediapipe, else `not_run` |
| OCR (rapidocr-onnxruntime or tesseract) | optional | text boxes are found, their words are not read |
| librosa | optional | the tempo uses the numpy onset envelope only |
| fontTools + Pillow | optional | `font_match.py` and the glyph checks of `lang.py adapt` do not run |
| faster-whisper | optional | no local transcript: word laws and the pace are `not_run` (or use the cloud route) |
| demucs (`sound_events.py --allow-download`, with a yes) | optional | SFX and tempo are read on the mix |

## Deep analysis (stage A2 steps 6-11) and the GPU
The `deep` stage of `doctor.py` lists these; each one is optional, and without it the step is skipped and said.

**The GPU (`gpu.py`).** ONNX models run on the GPU through DirectML (Windows, any DirectX 12 GPU: AMD, Intel,
NVIDIA) inside a separate venv, `<store>/venvs/gpu` (onnxruntime-directml, numpy, opencv-python-headless). It is
separate because the system Python's onnxruntime (CPU) is used by other tools and the two packages cannot share
an environment; never install onnxruntime-directml into the system Python. ROCm is not used: its Windows build
lists only some Radeons. `gpu.py check` says what there is; `gpu.py create --yes` (about 120 MB, after a yes)
builds it. The model scripts re-run themselves inside the venv when it gives a GPU (`STYLE_LAB_NO_GPU=1` keeps
them on the CPU). `doctor.py` prints a `[gpu]` line first.

| Step | Script | Model (`fetch_model.py <name> --yes`) | Size, licence | Without it |
|---|---|---|---|---|
| shot boundaries | `shots.py` | `transnetv2`: TransNetV2 (soCzech), ONNX by elya5 | 31 MB, MIT | the measured cuts of `measure_video.py` |
| voice / rest stems | `stems.py` | `mel_roformer`: Mel-Band RoFormer vocals (KimberleyJSN), ONNX by audiojs | 464 MB, MIT | `sound_events.py --allow-download` (demucs) or the mix |
| beats, downbeats | `beats.py` | `beat_this`: Beat This! final0 (CPJKU), ONNX by musetric | 191 MB, MIT | sound_events.py's tempo |
| SFX names | `sfx_detect.py` | `clap`: LAION CLAP htsat-unfused, ONNX by Xenova (+ `pip install tokenizers`) | 163 MB, Apache-2.0 | sound_events.py's rule-based class_guess |
| element masks | `masks.py` | `sam2`: SAM 2.1 hiera-tiny (Meta), ONNX by onnx-community | 155 MB, Apache-2.0 | boxes only |
| depth, depth of field, z-order | `depth.py` | `depth_anything`: Depth Anything V2 Small, ONNX by onnx-community | 99 MB, Apache-2.0 (Small only; Base/Large are non-commercial) | parallax factors of track_elements only |
| factors outside + inside | `decompose.py` | none (reads every analysis file) | - | the files one by one |
| draft against the style | `compare_draft.py` | the same tools as the references | - | `prove.py qa` (motion only) |
| SFX / music by ear in the owner's libraries | `sfx_match.py` | `clap` (above) | - | choose by file name |
| element motion | `track_elements.py` | none (OpenCV); the speed fit reads the `motion-speeds` skill | - | `track_motion.py` elements only |
| Gemini read (inventory) | `gemini_read.py` | the Gemini website in the Playwright browser (the owner's account, free tier: a few videos a day) or the Gemini API (`GEMINI_API_KEY`, paid) | website: none; API: about $0.02-0.08 per short reel | `content_read.py local` and Claude on the sheets |
| content read | `content_read.py` | Gemini (paid, per-run yes, `GEMINI_API_KEY`) or Claude on the sheets (free) | about $0.03-0.10 per short reel | - |
| fonts | `font_id.py` | none (font_match.py over the fonts on the machine) | - | `font_match.py` by hand |
| grade LUT | `lut_fit.py` | none | - | the look.json numbers by hand |
| video kind + analysis profile | `video_kind.py` | `siglip2`: SigLIP 2 base (Google), ONNX by onnx-community (label embeddings shipped; `siglip2_text` only to re-make them) | 95 MB, Apache-2.0 | the measured-signal rules alone |
| hearing: speech spans | `listen.py` | `silero_vad`: Silero VAD v5, ONNX by istupakov (+ `pip install sherpa-onnx`) | 2 MB, MIT | `not_applicable` |
| hearing: who speaks when | `listen.py` | `diarization`: pyannote segmentation 3.0 (MIT) + 3D-Speaker CAM++ (Apache-2.0), sherpa-onnx exports | 36 MB | `not_applicable` |
| hearing: sound class every 0.5 s | `listen.py` | `ced_mini`: CED mini AudioSet tagging, sherpa-onnx export | 10 MB, Apache-2.0 | sound_events.py's music / SFX only |
| hearing: voice quality | `listen.py` | `dnsmos`: DNSMOS P.835 (Microsoft) | 1 MB, MIT | `not_applicable` |
| hearing: music genre, mood, instruments | `listen.py` | `clap_music`: LAION larger_clap_music_and_speech, ONNX by Xenova | 207 MB, Apache-2.0 | energy, builds, drops and key only |
| hearing: pitch and stressed words | `listen.py` | none (librosa pYIN) | - | - |
| layer stack | `layers.py` | none (OpenCV; rapidocr for text when installed) | - | track_elements.py boxes |
| keyframes, anchors | `keyframes.py` | none; curves from the `motion-speeds` skill | - | bezier fits only |
| editing vocabulary | `vocab.py` | its own small classifiers in assets/vocab/ (trained here on synthetic data) | under 1 MB | hard / gradual only |
| text in time | `text_timeline.py` | rapidocr (exit 3 without it) | - | - |
| sync graph, triggers | `sync.py` | none | - | - |
| timeline, edit score | `timeline.py`, `score.py` | none | - | the files one by one |
| patterns, proof | `patterns.py`, `pattern_proof.py` | none (proof renders through HyperFrames) | - | free-form recipes |
| the benchmark | `bench.py` (renderer `bench_gen.py`) | none (numpy, Pillow, OpenCV, ffmpeg) | - | - |

Candidates looked at in Plan 9 and **not wired** (each one needs a reason, and the benchmark decides): BiRefNet
(MIT, matting) and SAM 2.1 small (Apache-2.0): not needed while layers.py's own masks score as they do on the
benchmark; Grounding DINO (Apache-2.0) and Florence-2 (MIT): encoder-decoder pipelines that need a generation loop
in ONNX, and Claude already reads the frames; PP-OCRv5 (Apache-2.0): no Hebrew in its recogniser, rapidocr stays;
Video Depth Anything (Apache-2.0 Small) and TAPIR / SEA-RAFT (no trusted ONNX export); emotion2vec (licence
"other", PyTorch only): not wired.

Every model is pinned in `fetch_model.py` by size and sha256 and recorded in `<store>/models/MODELS.md` with its
source and licence; a changed upstream file fails the check and leaves nothing behind. Tell the owner the size and
licence and ask before each download.

Notes:
- `stems.py` runs on the CPU by default: DirectML hung an 8 GB Radeon on its 464 MB graph (the driver resets, the
  screen can flicker). `STYLE_LAB_STEMS_GPU=1` tries the GPU and falls back to the CPU on a failure.
- **CoTracker3** (dense point tracking, Meta) is pinned (`fetch_model.py cotracker3`, 102 MB) but not wired, and
  its licence is **CC-BY-NC 4.0: non-commercial use only**. Do not use it for paid client work; the default
  tracker is OpenCV.
- **Gemini read setup:** `gemini_read.py setup --route playwright --upload-dir <a folder the Playwright browser
  may upload from> [--preapproved yes]`, then the owner signs in at gemini.google.com in that browser and
  `doctor.py session --set gemini-playwright=ok`; or `--route api` with `GEMINI_API_KEY`.
  The website route always runs in the one Playwright MCP server that keeps the owner's sign-ins (Higgsfield,
  ChatGPT, Gemini) in a persistent profile (`--browser <server name>`, default `playwright`): never start it with
  `--isolated` or open a new browser for it, never sign out, and when `open.js` reports `signed_in: false` the
  owner signs in there himself (Claude never types a password). Pin that profile in the MCP server's config
  (`playwright-mcp --user-data-dir <profile folder>`): without it the server keys the profile by the session's
  folder, so a session started in another folder gets an empty browser with no sign-ins. A pinned profile can be
  open in one session at a time: `browser_close` when the reads are done so the next session can use it. `--preapproved yes` is
  the owner's standing yes for reference videos to go to Gemini; record it only when he says so.
- **Gemini content read:** the reference video is uploaded to Google for one call and deleted after it. It runs
  only with `--yes`, and `--yes` is given only after the owner saw `content_read.py estimate` for that run and
  said yes. The price comes from Google's pricing page (date in the script); say it is an estimate.

## Required
- **ffmpeg / ffprobe** on PATH: frames, cuts, proxies, audio. Nothing works without it.
- **Python 3.10+**: the scripts in `scripts/` (standard library, plus faster-whisper and Pillow
  where noted).

## Transcription
| Option | When | How |
|---|---|---|
| Local faster-whisper (default) | always first; free | `pip install faster-whisper`; `scripts/transcribe_words.py --model small` (English) or `large-v3` |
| Local Hebrew model (default for Hebrew) | Hebrew speech | an ivrit-ai CT2 model such as `ivrit-ai/whisper-large-v3-turbo-ct2`, downloaded once with the user's OK, passed with `--model <folder>` |
| Cloud (optional, paid) | long batches, no GPU, and only with the user's OK | `scripts/transcribe_cloud_ivrit.py`: the ivrit.ai RunPod endpoint; reads `RUNPOD_API_KEY` and `RUNPOD_ENDPOINT_ID` from the environment only. Say it costs GPU time before running |
Never trust one pass for names, brands and numbers: show the low-confidence words to the user.

## Precise cut stack (stage B1)
Used by `align.py`, `cut.py`, `tighten.py`, `check_cut.py` (see `stage-b-edit.md`). Models are
looked for in the Hugging Face cache (`HF_HOME`) and the torch hub cache (`TORCH_HOME`); a missing
one is never fetched without the user's yes (`--allow-download`, exit 3 otherwise).
| Item | Install / download | Size |
|---|---|---|
| torch, torchaudio | `pip install torch torchaudio` | about 200 MB CPU build, more with CUDA |
| transformers | `pip install transformers` | about 10 MB |
| faster-whisper | `pip install faster-whisper` | small |
| Hebrew aligner `imvladikon/wav2vec2-large-xlsr-53-hebrew` | `align.py ... --allow-download` | about 1.3 GB |
| Hebrew check ASR `ivrit-ai/whisper-large-v3-turbo-ct2` | `check_cut.py ... --allow-download` | about 1.6 GB |
| Other-language aligner (torchaudio MMS_FA) | `align.py --lang en ... --allow-download` | about 1.2 GB |
| Other-language check ASR `mobiuslabsgmbh/faster-whisper-large-v3-turbo` | `check_cut.py ... --allow-download` | about 1.6 GB |
Without this stack the only option is the fallback `cut_silences.py` + `verify_cut.py`, which warns
that the precise pipeline was skipped; use it only after the user accepts the loss of precision.

## Build engine
**Default: HyperFrames** (HTML/CSS/JS rendered to video, by HeyGen, Apache-2.0,
https://github.com/heygen-com/hyperframes). Load its skill first if installed; validate with
its `check`, look with `snapshot`, render drafts with `--quality draft`.

Without HyperFrames, keep phases A and B exactly the same (board, plan, rules, review loop);
only step B4 changes:
- **Remotion** (React to video): one composition per beat, the same timings in frames.
- **After Effects / Premiere** (by hand, or through an MCP/scripting bridge if the user has one):
  the plan becomes a shot list with in/out times; captions as a text track.
- **A plain editor (CapCut, DaVinci Resolve):** hand the user the plan as a numbered shot list
  (time, what is on screen, motion with durations and easing, SFX) and the assets folder; review
  the user's render with the same loop.
- **ffmpeg only:** for cut + captions + simple overlays.
The craft rules are engine-agnostic: entrances from off-frame, durations, easing names,
z-order, caption timing.

## Motion helpers
Any tween library works (GSAP is common in HTML). Whatever you use: one curve per move,
duration from distance and weight, lead + uneven reactions, and tweens that touch only the
properties they animate (pitfalls §1).

## 3D (optional)
Blender in background mode (`blender -b -P <your-script>.py -- ...`) renders hero objects as
transparent PNG sequences: small renders (512-768 px, 12-24 frames, low samples + denoiser),
real materials, studio HDRI, contact shadow. If several jobs share one machine, run one at a
time (a lock folder created with `mkdir` works on every OS). Use 3D only when the object is
the point (craft-rules §2).

## Generated images (optional)
Any image model the user already has (and pays for) can make an illustration, texture or
sticker that HTML or 3D cannot make well:
- write the prompt to a file in a new empty folder; describe subject, the style's look and
  colours, background (plain `#00ff00` if it will be cut out), size;
- no readable text inside the image; text stays live in the composition;
- cut-outs: key the green, e.g. `ffmpeg -i in.png -vf colorkey=0x00ff00:0.25:0.08 out.png`;
- a short loop: 4-8 frames generated with the previous frame as reference, played as a PNG
  sequence (prefer it over GIF inside a composition);
- log each image in `SOURCES.md` with the model and the prompt.
Ask before any paid generation and say the cost if it is known.

## AI generation inside the build (stage B)
Generation tools are chosen by capability, from the style's recipes (`recipes.json` `tools`:
capability, level, fallback) and the capability map: `image_generator` (Higgsfield, Nano Banana, GPT
Image, Flux, Seedream, Imagen, Firefly ...), `video_generator` (Higgsfield, Seedance, Kling, Veo, Sora,
Runway, Hailuo ...), `stock_footage` (Pexels, Pixabay). `genprep.py` picks the first connected tool; a
missing required one stops with the recipe's fallback (stock, a code-built scene).
Prices: the tool's own cost-estimate call when it has one, else the owner; recorded with
`spend.py price set ... --source tool-estimate|owner|site` (a price older than 30 days is flagged).
The scripts never call a paid tool or the network; Claude calls the tool only for an item
`spend.py next` released, with that exact prompt, model and seed, then `spend.py record`.

## Reframe a wide clip (stage B1, optional)
`reframe.py` follows the face to turn a 16:9 clip into 9:16. It needs ffmpeg and a face detector:
cv2 (Haar), the YuNet model (`fetch_model.py yunet --yes`) or mediapipe. Without one it exits 3;
then crop by hand, or pass a face track with `--track`.

## Speaker cut-out (optional)
A person matte (any background-removal model) gives a sharp cut-out over a clean plate (the
empty room, the median of several frames). If the matte is bad, keep the plain inset; a bad
edge is worse than no breakout.

## Music and SFX
Only what the user is licensed to use: their own library, royalty-free packs, or SFX they
synthesise. Never claim a track is cleared if you do not know. `cues.py` (cue sheet, rules check,
10 s music previews) needs only ffmpeg; it reads the style's sound.json files for the SFX kinds.

## HyperFrames will not start its browser
`hf.py` points HyperFrames at an installed Chrome or Edge (machine-wide, then the per-user Chrome) so it
never downloads one. If a snapshot or render still times out on the browser: set
`HYPERFRAMES_BROWSER_PATH` to a Chrome, Edge or puppeteer `chrome-headless-shell` executable, and on a
permission error in a temp folder point `TEMP`/`TMP` at a folder you own. GSAP is read from
`STYLE_LAB_GSAP`, `<store>/vendor/gsap.min.js` or the npx cache (copied into the store the first time).
