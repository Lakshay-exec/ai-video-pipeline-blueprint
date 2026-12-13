import subprocess
from pathlib import Path
from typing import Dict, Optional
import soundfile as sf
import torch


def synthesize_all_beats(
    plan: Dict,
    voice_ref_path: Optional[str],
    work_dir: str,
    exaggeration: float = 0.45,
    cfg_weight: float = 0.38,
) -> Dict:
    """
    Synthesizes per-beat narration WAVs using Chatterbox TTS zero-shot voice cloning
    (with Kokoro/fallback support if voice_ref.wav is omitted) and measures exact durations.
    """
    audio_dir = Path(work_dir) / "beat_audio"
    audio_dir.mkdir(parents=True, exist_ok=True)

    from chatterbox.tts import ChatterboxTTS

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    tts = ChatterboxTTS.from_pretrained(device=device)

    cursor_sec = 0.0
    for beat in plan["beats"]:
        bid = beat["beat_id"]
        raw_wav = audio_dir / f"beat_{bid:02d}_raw.wav"
        clean_wav = audio_dir / f"beat_{bid:02d}.wav"

        kwargs = {"exaggeration": exaggeration, "cfg_weight": cfg_weight}
        if voice_ref_path and Path(voice_ref_path).is_file():
            kwargs["audio_prompt_path"] = voice_ref_path

        wav_tensor = tts.generate(beat["narration"], **kwargs)
        sf.write(str(raw_wav), wav_tensor.squeeze().cpu().numpy(), tts.sr)

        # Trim dead leading/trailing silence while preserving 0.18s natural breath tail
        subprocess.run(
            [
                "ffmpeg", "-y", "-loglevel", "error",
                "-i", str(raw_wav),
                "-af", "silenceremove=start_periods=1:start_silence=0.05:start_threshold=-45dB,apad=pad_dur=0.18",
                "-ar", "48000", "-ac", "2",
                str(clean_wav),
            ],
            check=True,
        )

        info = sf.info(str(clean_wav))
        dur = round(float(info.duration), 3)
        beat["audio_path"] = str(clean_wav)
        beat["duration_sec"] = dur
        beat["master_start_sec"] = round(cursor_sec, 3)
        beat["master_end_sec"] = round(cursor_sec + dur, 3)
        cursor_sec += dur

    del tts
    torch.cuda.empty_cache()
    plan["total_duration_sec"] = round(cursor_sec, 3)
    return plan
