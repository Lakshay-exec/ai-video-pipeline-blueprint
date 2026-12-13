import math
import subprocess
from pathlib import Path
from typing import Dict, List
import numpy as np
from faster_whisper import WhisperModel


def _ass_time(sec: float) -> str:
    sec = max(0.0, sec)
    h = int(sec // 3600)
    m = int((sec % 3600) // 60)
    s = int(sec % 60)
    cs = int(round((sec - math.floor(sec)) * 100))
    if cs >= 100:
        s += 1
        cs = 0
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def generate_word_pop_ass(
    media_path: str,
    ass_out_path: str,
    is_vertical: bool = True,
    words_per_group: int = 3,
    accent_bgr: str = "&H0076E600",
    base_bgr: str = "&H00FFFFFF",
    outline_bgr: str = "&H00000000",
    font_name: str = "DejaVu Sans",
    device: str = "cpu",
) -> str:
    model = WhisperModel("base", device="cpu", compute_type="int8")
    pcm = subprocess.check_output([
        "ffmpeg", "-y", "-loglevel", "error",
        "-i", media_path, "-vn", "-ac", "1", "-ar", "16000", "-f", "f32le", "pipe:1",
    ])
    audio_np = np.frombuffer(pcm, dtype=np.float32).copy()
    segments, _ = model.transcribe(audio_np, word_timestamps=True, beam_size=5)

    words: List[Dict] = []
    for seg in segments:
        if not seg.words:
            continue
        for w in seg.words:
            clean = w.word.strip()
            if clean:
                words.append({"text": clean, "start": float(w.start), "end": float(w.end)})

    play_res_x, play_res_y = (1080, 1920) if is_vertical else (1920, 1080)
    font_size = 68 if is_vertical else 52
    margin_v = 380 if is_vertical else 75
    margin_lr = 110 if is_vertical else 120

    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {play_res_x}
PlayResY: {play_res_y}
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,{font_name},{font_size},{base_bgr},{accent_bgr},{outline_bgr},&H80000000,-1,0,0,0,100,100,0,0,1,5,2,2,{margin_lr},{margin_lr},{margin_v},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""

    events: List[str] = []
    for i in range(0, len(words), words_per_group):
        chunk = words[i : i + words_per_group]
        for active_idx, active_word in enumerate(chunk):
            w_start = active_word["start"]
            w_end = active_word["end"]
            if active_idx + 1 < len(chunk):
                w_end = max(w_end, chunk[active_idx + 1]["start"])
            if w_end <= w_start:
                w_end = w_start + 0.12

            styled_tokens = []
            for j, token in enumerate(chunk):
                txt = token["text"].upper().replace("{", "").replace("}", "")
                if j == active_idx:
                    styled_tokens.append(
                        f"{{\\c{accent_bgr}\\fscx110\\fscy110}}{txt}{{\\c{base_bgr}\\fscx100\\fscy100}}"
                    )
                else:
                    styled_tokens.append(txt)

            line_text = " ".join(styled_tokens)
            events.append(f"Dialogue: 0,{_ass_time(w_start)},{_ass_time(w_end)},Default,,0,0,0,,{line_text}")

    Path(ass_out_path).write_text(header + "\n".join(events) + "\n", encoding="utf-8")
    return ass_out_path


def burn_ass_captions(input_mp4: str, ass_path: str, output_mp4: str, use_nvenc: bool = True):
    escaped_ass = ass_path.replace("\\", "/").replace(":", "\\:")
    vcodec = ["-c:v", "h264_nvenc", "-preset", "p4", "-cq", "19"] if use_nvenc else ["-c:v", "libx264", "-crf", "19"]
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-i", input_mp4,
        "-vf", f"ass='{escaped_ass}'",
        *vcodec,
        "-pix_fmt", "yuv420p",
        "-c:a", "copy",
        output_mp4,
    ]
    res = subprocess.run(cmd)
    if res.returncode != 0 and use_nvenc:
        burn_ass_captions(input_mp4, ass_path, output_mp4, use_nvenc=False)
    elif res.returncode != 0:
        res.check_returncode()
