# VibeVoice Realtime TTS Web Demo

This is a small Flask-based web wrapper around **VibeVoice-Realtime-0.5B** that:

- Lets you type text in a browser
- Pick a **voice style** from available voice presets
- Generates audio via VibeVoice-Realtime
- Returns an **MP3** you can play in-browser and download
- Optional session tracking for voice context (when enabled)

## Requirements

- Docker
- NVIDIA GPU + NVIDIA Container Toolkit (for GPU mode – optional but recommended)
- Internet access on first run (to download the model from Hugging Face)
- NOTE:  This will not work on newer Blackwell architecture GPUs (RTX 50 series) until pytorch
  stable builds catch up.  This DOES work on Ada Lovelace and older cards however.
  
## Build and run

```bash
docker compose up --build
```

Then open:

```text
http://[YOUR_SERVER_IP]:8081
```

## GPU vs CPU

- By default, the container sets `MODEL_DEVICE=cuda` and will try to use your GPU.
- If CUDA is not available, it automatically falls back to CPU.
- To force CPU mode, you can either:
  - Edit `docker-compose.yaml` and set `MODEL_DEVICE=cpu`, and
  - Remove the `deploy.resources.reservations.devices` section (and any `runtime: nvidia` line if you enable it).

## Voice styles

At build time, the container:

- Clones the official `microsoft/VibeVoice` repo
- Copies `demo/voices/streaming_model` into `/app/voices/streaming_model`

The server scans that folder for `.pt` voice prompt files and exposes them via the `/voices` endpoint.
The web UI fetches that list and populates the **Voice style** dropdown.

Available voices include:
- Carter_man
- Davis_man
- Emma_woman
- Frank_man
- Grace_woman
- Mike_man
- Samuel_man

Plus various alias names (e.g., `en-Carter`, `en-Carter_man`, etc.)

## Session tracking (optional)

The backend can optionally track sessions via a randomly generated `session_id` stored in `localStorage`:

- When enabled via the web UI, each text submission is tracked in that session's history (last 20 turns)
- **The model only speaks the current text** - it does not repeat previous submissions
- Session history is kept in RAM for tracking purposes only
- History does **not** persist across container restarts

**Note:** By default, session tracking is disabled. You can enable it using the checkbox in the web interface if you want to maintain session history for context tracking.

## Notes

- This is a demo / research wrapper only. VibeVoice itself is intended for research use and may have restrictions and risks; review the original repo before any real-world or production use.
- Temporary WAV/MP3 files are written under `/tmp` inside the container; if you want long-running production use, consider adding a housekeeping cron or sidecar to clean old files.
