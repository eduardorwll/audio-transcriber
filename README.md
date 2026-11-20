# audio-transcriber

Local GPU **audio & video transcription** using [`whisper.cpp`](https://github.com/ggml-org/whisper.cpp) (Vulkan / ROCm / CUDA) with optional **meeting notes & transcript cleanup** via the **OpenCode Go** API.

- **Interfaces:** Local **drag-and-drop Web UI** (`web_ui.py`) + **CLI** (`transcribe.py`).
- **Dependencies:** Python 3 standard library only (no `pip install` or `venv` required) + system `whisper-cli` and `ffmpeg`.

---

## Quick Start — Drag-and-Drop Web UI

```bash
cd ~/Projects/Sandbox/src/audio-transcriber
python3 web_ui.py --open
```

This opens **`http://127.0.0.1:8765`** in your browser where you can:
- Drag & drop **audio** (`.mp3`, `.m4a`, `.wav`, `.ogg`, `.opus`, `.flac`) or **video** (`.mp4`, `.mkv`, `.mov`, `.webm`, `.avi`) — large multi-GB `.mp4` files stream straight to disk with a live upload bar.
- Pick Whisper model, language, multi-track video options (`--audio-track` / `Mix all tracks`), and optional `.srt` / `.wav` outputs.
- Toggle **OpenCode Go summarization** (with a one-click **Fetch** button to list models available on your plan).
- Watch real-time transcription progress + logs, then copy or download `.txt`, `.summary.md`, `.srt`, or `.wav`.

*(Custom port: `python3 web_ui.py --port 9000`)*

---

## Where Files Are Stored

| Item | Location | Persistence |
| --- | --- | --- |
| Whisper GGML model (`ggml-large-v3-turbo.bin`, ~1.6 GB) | `~/.cache/whisper-cpp/` | Cached permanently so it only downloads once (change with `--cache-dir`) |
| Uploaded media & extracted 16 kHz WAV | System temp dir (`/tmp/audio_ui_*/` or `/tmp/whispercpp_*/`) | **Automatically deleted** when finished (use `--keep-audio` / *Keep extracted .wav* to save `<output>.wav`) |
| Web UI outputs | `./outputs/<filename>_<timestamp>/` | Saved to disk (gitignored) |
| CLI Transcript & Summary | `<input_stem>.txt` & `<input_stem>.summary.md` | Saved to disk |

> Your original `.mp4` / audio file is **never modified** or copied into `~/.cache/`.

---

## 1. Prerequisites & Installation (Arch / CachyOS)

Install `whisper.cpp` with the **Vulkan** backend (runs directly on AMD GPUs like the RX 7600 without ROCm) and `ffmpeg`:

```bash
sudo pacman -S whisper-cpp ggml-vulkan ffmpeg
```

Verify both tools are available:
```bash
which whisper-cli ffmpeg ffprobe
```

---

## 2. Configure OpenCode Go (Optional — Only Needed for `--summarize`)

1. Copy the template if you don't already have `.env`:
   ```bash
   cp .env.example .env
   ```
2. Open `.env` (already ignored by `.gitignore`) and set your API key:
   ```dotenv
   OPENCODE_GO_API_KEY=your_real_api_key_here
   # Go subscription endpoint (for pay-as-you-go credits, use https://opencode.ai/inference/openai/v1)
   OPENCODE_GO_BASE_URL=https://opencode.ai/inference/go/openai/v1
   OPENCODE_GO_MODEL=kimi-k3

   WHISPER_MODEL=large-v3-turbo
   WHISPER_LANGUAGE=auto
   WHISPER_THREADS=6
   ```
3. Verify your key and list the exact model IDs available on your plan:
   ```bash
   python3 transcribe.py --list-llm-models
   ```
   Update `OPENCODE_GO_MODEL` in `.env` with any model ID returned by that command.

---

## 3. Running Instructions

### Basic: Transcribe an `.mp4` video or audio file (local GPU only)
```bash
cd ~/Projects/Sandbox/src/audio-transcriber

# Video (.mp4, .mkv, .mov, .webm) — extracts audio automatically, ignores video frames
python3 transcribe.py /path/to/meeting.mp4 -l pt

# Audio (.mp3, .m4a, .wav, .ogg, .opus)
python3 transcribe.py /path/to/meeting.m4a -l pt
```
*Output:* `/path/to/meeting.txt`

### Transcribe `.mp4` + Generate Structured Meeting Notes (OpenCode Go)
```bash
python3 transcribe.py /path/to/meeting.mp4 -l pt --summarize
```
*Outputs:*
- `/path/to/meeting.txt` — raw transcript
- `/path/to/meeting.summary.md` — structured Markdown notes (Executive Summary, Decisions, Action Items, Open Questions, Detailed Topics)

### Multi-Track `.mp4` / `.mkv` Recordings (e.g., OBS Studio)
If your recording has separate tracks (e.g., track 0 = mic, track 1 = desktop/call audio):
```bash
# Mix all audio tracks into one before transcribing
python3 transcribe.py /path/to/obs_recording.mp4 -l pt --mix-tracks --summarize

# Or pick a specific track (0-based)
python3 transcribe.py /path/to/obs_recording.mp4 -l pt --audio-track 1
```

### Save Outputs to a Custom Folder + Keep Extracted Audio & Subtitles
```bash
python3 transcribe.py /path/to/meeting.mp4 \
  -l pt \
  -o outputs/reuniao_atlas \
  --keep-audio \
  --timestamps \
  --srt \
  --summarize
```
*Outputs inside `outputs/` (gitignored):* `reuniao_atlas.wav`, `reuniao_atlas.txt`, `reuniao_atlas.timestamps.txt`, `reuniao_atlas.srt`, `reuniao_atlas.summary.md`.

### Re-Summarize or Clean Up an Existing `.txt` Transcript (Skip Whisper)
```bash
# Structured meeting notes (default)
python3 transcribe.py --from-transcript outputs/reuniao_atlas.txt

# Clean up punctuation & typos while preserving full content
python3 transcribe.py --from-transcript outputs/reuniao_atlas.txt --summary-style clean

# Concise bullet points
python3 transcribe.py --from-transcript outputs/reuniao_atlas.txt --summary-style bullets

# Custom instructions
python3 transcribe.py --from-transcript outputs/reuniao_atlas.txt \
  --prompt "Extract every technical requirement and open question for the Atlas Medicina web platform in Portuguese."
```

---

## 4. Full CLI Options Reference

| Flag | Default | Description |
| --- | --- | --- |
| `media` | — | Input audio or video file (`.mp4`, `.mkv`, `.mov`, `.mp3`, `.m4a`, `.wav`, `.ogg`, etc.) |
| `-o`, `--output` | `<media_stem>` | Output path prefix (extensions are appended automatically) |
| `-m`, `--model` | `large-v3-turbo` | GGML model preset (`tiny`, `base`, `small`, `medium`, `large-v3`, `large-v3-turbo`, `large-v3-turbo-q8_0`, `large-v3-turbo-q5_0`) or path to a local `.bin` file |
| `-l`, `--language` | `auto` | Spoken language code (`pt`, `en`, `es`, etc.) or `auto` |
| `-t`, `--threads` | `6` | CPU threads used alongside GPU offloading |
| `--audio-track` | `0` | 0-based audio track index for multi-track videos |
| `--mix-tracks` | `false` | Mix all audio tracks together via `ffmpeg` `amix` |
| `--keep-audio` | `false` | Keep extracted 16 kHz mono WAV at `<output>.wav` |
| `--srt` | `false` | Also generate `.srt` subtitles |
| `--timestamps` | `false` | Also save timestamped console lines to `<output>.timestamps.txt` |
| `--no-gpu` | `false` | Force CPU-only execution (`whisper-cli -ng`) |
| `--cache-dir` | `~/.cache/whisper-cpp` | Directory where downloaded GGML models are cached |
| `--summarize` | `false` | Post-process transcript with OpenCode Go into `<output>.summary.md` |
| `--from-transcript` | — | Skip Whisper and summarize an existing `.txt` transcript |
| `--summary-style` | `meeting` | Prompt preset: `meeting`, `clean`, or `bullets` |
| `--prompt` / `--prompt-file` | — | Custom system prompt string or file path |
| `--llm-model` | `$OPENCODE_GO_MODEL` | Override OpenCode Go model ID |
| `--list-llm-models` | `false` | List available OpenCode Go models and exit |
| `--llm-timeout` | `300` | HTTP timeout in seconds for OpenCode Go API calls |

---

## 5. Troubleshooting

- **Check if GPU is being used:** Watch the first lines printed by `whisper-cli` — you should see Vulkan / your AMD RX 7600 listed as the backend device. If it falls back to CPU, verify `ggml-vulkan` and `vulkan-radeon` are installed.
- **"No audio stream found":** The input `.mp4` has no audio track (video-only).
- **OpenCode Go returns 404 / invalid model:** Run `python3 transcribe.py --list-llm-models` and update `OPENCODE_GO_MODEL` in `.env` to one of the returned IDs.

---

## License

MIT — see [LICENSE](LICENSE).
