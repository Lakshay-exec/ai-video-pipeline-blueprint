from pathlib import Path
from typing import Dict, List, Optional
import torch
from diffusers import AutoPipelineForText2Image
from PIL import Image, ImageDraw, ImageFont, ImageOps


def generate_ai_visuals_and_thumbnail(
    plan: Dict,
    work_dir: str,
    style: Dict,
    regen_beat_ids: Optional[List[int]] = None,
) -> str:
    """
    Generates 16:9 dark editorial B-roll images for beats marked `ai_image` and renders
    a 1280x720 EliteMindset thumbnail (black/dark canvas, white + emerald green #00E676 text).
    """
    img_dir = Path(work_dir) / "ai_images"
    img_dir.mkdir(parents=True, exist_ok=True)
    thumb_path = str(Path(work_dir) / "thumbnail.jpg")

    pipe = AutoPipelineForText2Image.from_pretrained(
        "stabilityai/sdxl-turbo", torch_dtype=torch.float16, variant="fp16"
    ).to("cuda:0")

    palette = style.get("palette", {})
    accent_hex = palette.get("accent_green_hex", "#00E676")

    # 1. Generate AI B-roll images
    for beat in plan["beats"]:
        bid = beat["beat_id"]
        if regen_beat_ids is not None and bid not in regen_beat_ids:
            continue
        if beat.get("visual_source") != "ai_image":
            continue

        out_img = img_dir / f"beat_{bid:02d}.png"
        prompt = (
            f"{beat['visual_directive']}, minimalist dark aesthetic, matte obsidian and charcoal shadows, "
            f"subtle emerald green {accent_hex} rim light, architectural composition, clean negative space, "
            "no text, no letters, no watermark, 8k editorial render"
        )
        image = pipe(prompt=prompt, num_inference_steps=4, guidance_scale=0.0, width=1024, height=576).images[0]
        image.save(out_img)
        beat["ai_image_path"] = str(out_img)

    # 2. Generate Thumbnail base + bold typography (only on initial pass)
    if regen_beat_ids is None:
        raw_thumb = img_dir / "thumb_raw.png"
        t_prompt = (
            f"{plan.get('thumbnail_prompt', 'Minimalist shadowy chess king standing alone on obsidian board')}, "
            "pure black background #000000 on left side for text, dramatic rim lighting, high contrast, "
            "no text, no words, 8k clarity"
        )
        t_img = pipe(prompt=t_prompt, num_inference_steps=4, guidance_scale=0.0, width=1024, height=576).images[0]
        t_img.save(raw_thumb)
        _compose_thumbnail(
            base_image_path=str(raw_thumb),
            headline=plan.get("thumbnail_headline", "THE SILENT ADVANTAGE"),
            out_path=thumb_path,
            accent_hex=accent_hex,
        )

    del pipe
    torch.cuda.empty_cache()
    return thumb_path


def _compose_thumbnail(base_image_path: str, headline: str, out_path: str, accent_hex: str = "#00E676"):
    canvas = Image.open(base_image_path).convert("RGB").resize((1280, 720), Image.Resampling.LANCZOS)
    # Darken left 55% gradient so white & emerald green headline pops with maximum contrast
    overlay = Image.new("RGBA", (1280, 720), (0, 0, 0, 0))
    draw_ov = ImageDraw.Draw(overlay)
    for x in range(850):
        alpha = int(235 * max(0.0, 1.0 - (x / 850.0) ** 1.4))
        draw_ov.line([(x, 0), (x, 720)], fill=(0, 0, 0, alpha))
    canvas = Image.alpha_composite(canvas.convert("RGBA"), overlay).convert("RGB")

    draw = ImageDraw.Draw(canvas)
    font_candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ]
    font = ImageFont.load_default()
    for fp in font_candidates:
        if Path(fp).is_file():
            font = ImageFont.truetype(fp, 94)
            break

    words = headline.upper().split()[:4]
    y = 175
    for idx, word in enumerate(words):
        # Highlight the final power word in Emerald Green (#00E676)
        fill = accent_hex if idx == len(words) - 1 else "#FFFFFF"
        draw.text((74, y + 5), word, font=font, fill="#000000")
        draw.text((70, y), word, font=font, fill=fill)
        y += 112

    canvas.save(out_path, quality=95)
