# Autonomous AI Video Production Blueprint

Modular, GPU-accelerated video production pipeline (`Qwen2.5-7B` + `Qwen2.5-VL-7B` + `Chatterbox TTS` + `SDXL-Turbo` + `Faster-Whisper` + `CLAP` + `FFmpeg NVENC`) orchestrated via **Telegram + Cloudflare Workers** and executed weekly on **Kaggle GPU T4 x2**.

## Architecture Highlights
- **Privacy-First Split:** All channel-specific prompts, voice samples, and source compilations live inside a private Kaggle Dataset (`private-studio-pack`). This repository contains only generic orchestration engines.
- **Unified Compilation Scene Indexing (`pipeline/scene_indexer.py`):** Automatically detects shot boundaries inside a single multi-clip source file, trims transition edges, and uses `Qwen2.5-VL-7B` to catalog each sub-clip's framing, action, mood, and recommended zoom.
- **VLM Editorial Sequencing & Self-Critique (`pipeline/vlm_editor.py`):** Maps script beats to indexed clips, trims exact durations, applies smooth Ken Burns / punch-in zooms, and inspects rendered frames before delivery.
- **Measured CC0 Audio & Captions (`pipeline/sfx_engine.py`, `pipeline/music_engine.py`, `pipeline/caption_engine.py`):** Fetches CC0 sound effects and instrumental music via Freesound/Jamendo, verifies acoustic fit with `laion/clap-htsat-unfused`, normalizes to `-14 LUFS`, and burns active-word `.ass` captions onto 9:16 Shorts.
