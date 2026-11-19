# audio-transcriber

Local GPU audio transcription powered by [`whisper.cpp`](https://github.com/ggml-org/whisper.cpp) (Vulkan / ROCm / CUDA) with optional post-processing & meeting summarization via the **OpenCode Go** API.

Zero third-party Python dependencies — uses Python standard library + system `whisper-cli` and `ffmpeg`.

## Setup (Arch / CachyOS with AMD GPU)

1. Install `whisper.cpp` with Vulkan GPU support (no ROCm required):
   ```bash
   sudo pacman -S whisper-cpp ggml-vulkan ffmpeg
   ```

2. Configure your `.env` file (ignored by git):
   ```bash
   cp .env.example .env
   ```
   Edit `.env` and add your `OPENCODE_GO_API_KEY`.

3. Check the exact model IDs available on your OpenCode Go plan:
   ```bash
   python3 transcribe.py --list-llm-models
   ```
   Update `OPENCODE_GO_MODEL` in `.env` if needed.

## Usage

### Transcribe an audio or video (`.mp4`) file locally on GPU
The first run automatically downloads `ggml-large-v3-turbo.bin` into `~/.cache/whisper-cpp/`.
Video containers (`.mp4`, `.mkv`, `.mov`, `.webm`, etc.) automatically skip video decoding (`-vn`) and extract the audio track via `ffmpeg`.

```bash
# Audio file
python3 transcribe.py /path/to/meeting.m4a -l pt

# Video file (.mp4) — extracts audio automatically
python3 transcribe.py /path/to/meeting.mp4 -l pt --summarize

# Multi-track video (e.g. OBS recording with mic on track 0 + desktop audio on track 1)
python3 transcribe.py /path/to/recording.mp4 -l pt --mix-tracks --summarize
python3 transcribe.py /path/to/recording.mp4 -l pt --audio-track 1

# Keep the extracted 16 kHz mono WAV alongside the transcript
python3 transcribe.py /path/to/meeting.mp4 -l pt --keep-audio
```

### Transcribe + generate structured meeting notes with OpenCode Go
```bash
python3 transcribe.py /path/to/meeting.m4a -l pt --summarize
```
Outputs:
- `meeting.txt` (raw transcript)
- `meeting.summary.md` (structured meeting notes in Markdown)

### Summarize or clean up an existing transcript
```bash
# Structured meeting notes (default)
python3 transcribe.py --from-transcript meeting.txt

# Clean up punctuation & typos without summarizing away details
python3 transcribe.py --from-transcript meeting.txt --summary-style clean

# Concise bullet points
python3 transcribe.py --from-transcript meeting.txt --summary-style bullets
```

### Additional options
```bash
# Custom output path + keep timestamped log + generate .srt subtitles
python3 transcribe.py /path/to/meeting.mp3 -l pt -o outputs/reuniao --timestamps --srt --summarize

# Force CPU-only mode
python3 transcribe.py /path/to/meeting.mp3 -l pt --no-gpu
```
