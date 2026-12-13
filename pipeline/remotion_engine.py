import json
import shutil
import subprocess
from pathlib import Path
from typing import Dict, Optional
from PIL import Image, ImageDraw, ImageFont


class RemotionMotionEngine:
    def __init__(self, studio_dir: str = "remotion_studio", work_dir: str = "/kaggle/working/studio_run"):
        self.studio_dir = Path(studio_dir).resolve()
        self.out_dir = Path(work_dir) / "motion_graphics"
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.has_remotion = self._check_remotion()
        print(f"[Remotion] Engine active: {self.has_remotion}")

    def _check_remotion(self) -> bool:
        return (
            shutil.which("npx") is not None
            and (self.studio_dir / "node_modules" / "remotion").is_dir()
        )

    def render_principle_card(
        self,
        beat_id: int,
        title: str,
        body: str,
        duration_sec: float,
        accent_hex: str = "#00E676",
    ) -> str:
        out_mp4 = self.out_dir / f"principle_{beat_id:02d}.mp4"
        frames = max(45, int(round(duration_sec * 30)))

        if self.has_remotion:
            props = json.dumps({
                "label": "PSYCHOLOGICAL PRINCIPLE",
                "title": title or "STRATEGIC CLARITY",
                "body": body or "",
                "accent": accent_hex,
            })
            cmd = [
                "npx", "remotion", "render", "src/index.js", "PrincipleCard", str(out_mp4),
                "--props", props,
                "--frames", f"0-{frames - 1}",
                "--codec", "h264",
                "--log", "error",
            ]
            res = subprocess.run(cmd, cwd=str(self.studio_dir))
            if res.returncode == 0 and out_mp4.is_file():
                return str(out_mp4)

        png_path = self.out_dir / f"principle_{beat_id:02d}.png"
        self._draw_fallback_card(str(png_path), title or "STRATEGIC CLARITY", body or "", accent_hex)
        subprocess.run(
            [
                "ffmpeg", "-y", "-loglevel", "error",
                "-loop", "1", "-framerate", "30", "-t", f"{duration_sec:.3f}",
                "-i", str(png_path),
                "-c:v", "h264_nvenc", "-preset", "p4", "-cq", "20", "-pix_fmt", "yuv420p",
                str(out_mp4),
            ],
            check=True,
        )
        return str(out_mp4)

    def render_kinetic_overlay(
        self,
        beat_id: int,
        headline: str,
        accent_word: str,
        duration_sec: float,
        accent_hex: str = "#00E676",
    ) -> Optional[str]:
        out_webm = self.out_dir / f"overlay_{beat_id:02d}.webm"
        frames = min(90, max(45, int(round(duration_sec * 30))))

        if self.has_remotion:
            props = json.dumps({
                "headline": headline,
                "accentWord": accent_word,
                "accent": accent_hex,
            })
            cmd = [
                "npx", "remotion", "render", "src/index.js", "KineticOverlay", str(out_webm),
                "--props", props,
                "--frames", f"0-{frames - 1}",
                "--codec", "vp8",
                "--image-format", "png",
                "--pixel-format", "yuva420p",
                "--log", "error",
            ]
            res = subprocess.run(cmd, cwd=str(self.studio_dir))
            if res.returncode == 0 and out_webm.is_file():
                return str(out_webm)

        out_png = self.out_dir / f"overlay_{beat_id:02d}.png"
        self._draw_fallback_overlay(str(out_png), headline, accent_word, accent_hex)
        return str(out_png)

    def _load_font(self, size: int):
        for fp in (
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        ):
            if Path(fp).is_file():
                return ImageFont.truetype(fp, size)
        return ImageFont.load_default()

    def _draw_fallback_card(self, out_png: str, title: str, body: str, accent_hex: str):
        img = Image.new("RGB", (1920, 1080), "#07090D")
        draw = ImageDraw.Draw(img)
        draw.rounded_rectangle([260, 220, 1660, 860], radius=24, fill="#0D1117", outline="#222831", width=2)
        draw.text((340, 290), "PSYCHOLOGICAL PRINCIPLE", font=self._load_font(28), fill=accent_hex)
        draw.text((340, 355), title.upper()[:34], font=self._load_font(64), fill="#FFFFFF")
        draw.rectangle([340, 455, 580, 461], fill=accent_hex)
        words = body.split()
        lines, cur = [], []
        for w in words:
            cur.append(w)
            if len(" ".join(cur)) > 48:
                lines.append(" ".join(cur))
                cur = []
        if cur:
            lines.append(" ".join(cur))
        y = 510
        f_body = self._load_font(38)
        for ln in lines[:4]:
            draw.text((340, y), ln, font=f_body, fill="#C9D1D9")
            y += 56
        img.save(out_png)

    def _draw_fallback_overlay(self, out_png: str, headline: str, accent_word: str, accent_hex: str):
        img = Image.new("RGBA", (1920, 1080), (0, 0, 0, 0))
        draw = ImageDraw.Draw(img)
        font = self._load_font(54)
        text = headline.upper()
        bbox = draw.textbbox((0, 0), text, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        bx1 = (1920 - tw) // 2 - 44
        bx2 = (1920 + tw) // 2 + 44
        by1, by2 = 885, 885 + th + 48
        draw.rounded_rectangle([bx1, by1, bx2, by2], radius=10, fill=(8, 10, 14, 220))
        draw.rectangle([bx1, by1, bx1 + 8, by2], fill=accent_hex)
        x = bx1 + 44
        target = (accent_word or "").upper()
        for w in text.split():
            fill = accent_hex if target and target in w else "#FFFFFF"
            draw.text((x, by1 + 20), w, font=font, fill=fill)
            wb = draw.textbbox((0, 0), w + " ", font=font)
            x += wb[2] - wb[0]
        img.save(out_png)
