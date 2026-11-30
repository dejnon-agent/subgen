# subgen

Paste a link (or upload a file) and get subtitles with a live pipeline map, priming terms, a review player and
SRT / TXT / video downloads. Runs entirely on your Mac: speech models run locally with MLX.

Languages: **French** (benchmarked), **English** and **Spanish** (same pipeline, not benchmarked yet).

> **Platform:** Apple Silicon Macs only for now (MLX). Intel Macs, Linux and Windows are not supported yet.

![subgen: pipeline map, priming terms, review player and downloads](docs/screenshot.png)

*A finished job: the pipeline map, the Draft and Final milestones on the review bar, priming terms, and the downloads. (Synthetic demo clip.)*

## Quickstart

```sh
./setup.sh     # creates .venv and installs the Python packages (needs Python 3.10+)
./run.sh       # starts the UI on http://localhost:4331  (HOST, PORT, SUBGEN_DATA are configurable)
```

Open the page, check the **Models** panel, press **Download** for anything missing (about 6 GB in total, once),
then paste a link or choose a file and press **Transcribe**.

Finished jobs (media, transcript, re-run) are kept for 2 hours under `data/` and survive a restart of the server; after that they are deleted. Downloads are yours to keep.

### Let a coding agent do it

Paste this into Claude Code (or any coding agent) from an empty folder:

```text
Install and run subgen on this Mac (Apple Silicon only).
1. Clone the repo into ./subgen and cd into it.
2. Check `python3 --version`. If it is older than 3.10, look for a newer one (python.org installer or an existing
   brew/pyenv python) and use it via `PYTHON=/path/to/python3 ./setup.sh`. Ask me before installing anything system-wide.
3. Run ./setup.sh (creates .venv, installs requirements.txt), then ./run.sh.
4. Open http://localhost:4331, check the Models panel and tell me which models are missing and how big they are
   (about 6 GB total). Ask me before pressing Download.
5. Report the URL and anything that failed.
```

## Requirements

| What | Needed? |
|---|---|
| Apple Silicon Mac | required |
| Python 3.10+ (python.org installer is fine, no Xcode needed) | required |
| ~6 GB free disk for the models | required |
| `ffmpeg` | optional: needed for mkv/webm files, playback transcoding and the "video with subtitles" download. Without it, mp4/m4a/mov/mp3/wav still work through macOS `afconvert` |
| `yt-dlp` | installed by `setup.sh`; only used for links. Some sites need a JavaScript runtime: `deno`, or `node` (subgen passes `--js-runtimes node` when only node is found). Sites change often, so keep it current: `.venv/bin/python -m pip install -U yt-dlp` |
| `claude` CLI (Claude Code) | optional: powers "suggest terms". The buttons are disabled with a hint when it is absent |

Everything else is the Python standard library and the packages in `requirements.txt`.

## Models

Models download **on demand from the UI**, with a progress bar per model, into the standard Hugging Face cache
(`HF_HOME`, default `~/.cache/huggingface`). The **Transcribe** button stays disabled until the required models are ready.

| Model | Role | Size | Licence |
|---|---|---:|---|
| whisper-large-v3-turbo | first pass, vote | 1.6 GB | MIT |
| parakeet-ultra | second opinion, word timing | 1.3 GB | CC-BY-4.0 (attribution required, see NOTICE) |
| whisper-large-v3 | tiebreak on disputed spans | 3.1 GB | MIT |
| silero-vad | speech detection | bundled with the pip package | MIT |

CLI: `.venv/bin/python pipeline/models.py status` and `... download`.

## How it works

```mermaid
flowchart LR
  A[link / upload] --> B[yt-dlp]
  B --> C[16 kHz audio]
  A --> C
  C --> D["P1 · Whisper turbo<br/>(usable subtitles fast)"]
  D --> E["P2 · parakeet-ultra<br/>(find disputed spans)"]
  E --> F["P3 · tiebreak large-v3 + turbo<br/>on disputed spans only"]
  F --> G["word vote + your terms<br/>+ clean, wrap, timing snap"]
  G --> H[SRT / TXT / video]
```

Each pass writes better subtitles than the last; the page shows them as they arrive. Priming terms (names, rare words)
steer the Whisper prompt and snap look-alike spellings. Changing them re-runs only the last pass, from cache.

Spellcheck uses the macOS system spellchecker when available and falls back to an engine-agreement vocabulary
otherwise (Hunspell is a possible future backend).

## Benchmarks

French animated-dub material, 10 to 22 min episodes (details and method in [docs/benchmarks.md](docs/benchmarks.md)):

| Configuration | Meaning error ↓ | WER ↓ |
|---|---:|---:|
| **subgen default (vote + tiebreak)** | **16.1 %** | **22.3 %** |
| parakeet alone | 19.6 % | 26.4 % |
| Whisper turbo alone | 21.0 % | 27.6 % |

Speed: about 5x faster than real time on Apple Silicon (20 episodes, 258 min of audio, 52.5 min wall).

## Development

```sh
.venv/bin/python -B -m unittest discover -s pipeline/tests    # pipeline tests
.venv/bin/python -B -m unittest discover -s app/tests -t app  # server tests
sh scripts/audit.sh                                            # forbidden-strings audit
```

## Disclaimer

subgen is a tool. **You are responsible for complying with the terms of service of any site you fetch media from
and with the copyright of any material you transcribe.** Do not use it on content you have no right to process. The
subtitles are machine-generated and can be wrong. See [NOTICE](NOTICE) for third-party models and tools and their licences.
Licensed under the [Apache License 2.0](LICENSE).
