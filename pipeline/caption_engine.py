import math
import subprocess
from pathlib import Path
from typing import Dict, List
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
    accent_bgr: str = "&H0000FFFF",   # Yellow/Cyan in ASS &HBBGGRR format
    base_bgr: str = "&H00FFFFFF",     # Pure white
    outline_bgr: str = "&H00000000",  # Black outline
    font_name: str = "DejaVu Sans",
    device: str = "cuda",
) -> str:
    """
    Transcribes audio with word-level timestamps and writes an .ass subtitle file
    where each spoken word highlights dynamically in accent_bgr with a subtle scale pop,
    strictly respecting Shorts/16:9 safe margins from master_video_editor.md.
    """
    compute_type = "float16" if device == "cuda" else "int8"
    model = WhisperModel("base", device=device, compute_type=compute_type)
    segments, _ = model.transcribe(media_path, word_timestamps=True, beam_size=5)

    words: List[Dict] = []
    for seg in segments:
        if not seg.words:
            continue
        for w in seg.words:
            clean = w.word.strip()
            if clean:
                words.append({"text": clean, "start": float(w.start), "end": float(w.end)})

    play_res_x, play_res_y = (1080, 1920) if is_vertical else (1920, 1080)
    font_size = 64 if is_vertical else 52
    # Shorts bottom safe margin >= 320px to clear YouTube title/description UI
    margin_v = 360 if is_vertical else 75
    margin_lr = 140 if is_vertical else 120

    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {play_res_x}
PlayResY: {play_res_y}
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,{font_name},{font_size},{base_bgr},{accent_bgr},{outline_bgr},&H66000000,-1,0,0,0,100,100,0,0,1,4,1,2,{margin_lr},{margin_lr},{margin_v},1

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
                        f"{{\c{accent_bgr}\fscx108\fscy108}}{txt}{{\c{base_bgr}\fscx100\fscy100}}"
                    )
                else:
                    styled_tokens.append(txt)

            line_text = " ".join(styled_tokens)
            events.append(f"Dialogue: 0,{_ass_time(w_start)},{_ass_time(w_end)},Default,,0,0,0,,{line_text}")

    Path(ass_out_path).write_text(header + "\n".join(events) + "\n", encoding="utf-8")
    return ass_out_path


def burn_ass_captions(input_mp4: str, ass_path: str, output_mp4: str, use_nvenc: bool = True):
    vcodec = ["-c:v", "h264_nvenc", "-preset", "p4", "-cq", "20"] if use_nvenc else ["-c:v", "libx264", "-crf", "20"]
    escaped_ass = ass_path.replace("\\", "/").replace(":", "\\:")
    cmd = [
        "ffmpeg", "-y",
        "-i", input_mp4,
        "-vf", f"ass='{escaped_ass}'",
        *vcodec,
        "-pix_fmt", "yuv420p",
        "-c:a", "copy",
        output_mp4,
    ]
    subprocess.run(cmd, check=True)
