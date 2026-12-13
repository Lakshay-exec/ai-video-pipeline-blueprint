import subprocess
from pathlib import Path
from typing import Dict, List, Optional
from PIL import Image, ImageDraw, ImageEnhance, ImageFont


def generate_pro_thumbnail(
    plan: Dict,
    scene_catalog: List[Dict],
    raw_footage_path: Optional[str],
    work_dir: str,
    style: Dict,
) -> str:
    thumb_path = str(Path(work_dir) / "thumbnail.jpg")
    raw_frame = Path(work_dir) / "thumb_source_1080p.png"
    accent_hex = style.get("palette", {}).get("accent_green_hex", "#00E676")

    best_scene = None
    if scene_catalog:
        closeups = [s for s in scene_catalog if s.get("is_closeup")]
        pool = closeups if closeups else scene_catalog
        best_scene = max(pool, key=lambda s: float(s.get("quality_score", 0.0)))

    if raw_footage_path and Path(raw_footage_path).is_file() and best_scene:
        mid = (float(best_scene["start_sec"]) + float(best_scene["end_sec"])) / 2.0
        subprocess.run(
            [
                "ffmpeg", "-y", "-loglevel", "error",
                "-ss", f"{mid:.3f}", "-i", raw_footage_path,
                "-frames:v", "1", "-vf", "scale=1280:720:force_original_aspect_ratio=increase,crop=1280:720",
                str(raw_frame),
            ],
            check=True,
        )
        canvas = Image.open(raw_frame).convert("RGB")
    else:
        canvas = Image.new("RGB", (1280, 720), "#080A0F")

    canvas = ImageEnhance.Contrast(canvas).enhance(1.18)
    canvas = ImageEnhance.Color(canvas).enhance(0.88)
    canvas = ImageEnhance.Sharpness(canvas).enhance(1.25)

    overlay = Image.new("RGBA", (1280, 720), (0, 0, 0, 0))
    draw_ov = ImageDraw.Draw(overlay)
    for x in range(900):
        alpha = int(245 * max(0.0, 1.0 - (x / 900.0) ** 1.35))
        draw_ov.line([(x, 0), (x, 720)], fill=(4, 6, 10, alpha))
    canvas = Image.alpha_composite(canvas.convert("RGBA"), overlay).convert("RGB")

    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    for fp in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ):
        if Path(fp).is_file():
            font = ImageFont.truetype(fp, 104)
            break

    headline = plan.get("thumbnail_headline", "SILENT LEVERAGE")
    words = headline.upper().split()[:4]
    y = 145
    draw.rectangle([74, y - 34, 175, y - 26], fill=accent_hex)

    for idx, word in enumerate(words):
        fill = accent_hex if idx == len(words) - 1 else "#FFFFFF"
        draw.text((78, y + 6), word, font=font, fill="#000000")
        draw.text((74, y), word, font=font, fill=fill)
        y += 118

    canvas.save(thumb_path, quality=96)
    return thumb_path
