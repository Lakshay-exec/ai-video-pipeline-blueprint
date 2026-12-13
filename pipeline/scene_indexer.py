import json
import re
import subprocess
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
from qwen_vl_utils import process_vision_info


SHOWINFO_RE = re.compile(r"pts_time:([0-9.]+)")


def get_video_duration(video_path: str) -> float:
    cmd = [
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        video_path,
    ]
    out = subprocess.check_output(cmd, text=True).strip()
    return float(out)


def detect_atomic_scenes(
    video_path: str,
    scene_threshold: float = 0.28,
    edge_trim_sec: float = 0.12,
    min_usable_sec: float = 1.4,
) -> List[Tuple[float, float]]:
    """
    Splits a single unified Twixtor compilation into individual clean sub-clips by detecting
    shot cuts and trimming 0.12s inward from each boundary to eliminate flash/dip transitions.
    """
    total_dur = get_video_duration(video_path)
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "info",
        "-i", video_path,
        "-vf", f"select='gt(scene,{scene_threshold})',showinfo",
        "-f", "null", "-",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    cuts = [0.0]
    for m in SHOWINFO_RE.finditer(res.stderr):
        t = float(m.group(1))
        if t - cuts[-1] >= 0.8:
            cuts.append(t)
    if total_dur - cuts[-1] >= 0.8:
        cuts.append(total_dur)

    clean_scenes: List[Tuple[float, float]] = []
    for i in range(len(cuts) - 1):
        s = cuts[i] + (edge_trim_sec if i > 0 else 0.05)
        e = cuts[i + 1] - edge_trim_sec
        if (e - s) >= min_usable_sec:
            clean_scenes.append((round(s, 3), round(e, 3)))

    # Fallback: if compilation has very subtle dissolves, slice into 4.0s windows
    if len(clean_scenes) < 4 and total_dur > 6.0:
        clean_scenes = []
        cursor = 0.0
        while cursor + 2.5 <= total_dur:
            clean_scenes.append((round(cursor, 3), round(min(total_dur, cursor + 4.0), 3)))
            cursor += 4.0

    return clean_scenes


def index_unified_footage(
    video_path: str,
    work_dir: str,
    max_scenes: int = 80,
    device_map: str = "auto",
) -> List[Dict]:
    """
    Extracts midpoint keyframes from every atomic clip inside `raw_footage.mp4` and uses
    Qwen2.5-VL-7B-Instruct to tag each scene's subject action, expression, mood, and best zoom.
    """
    work = Path(work_dir)
    frames_dir = work / "indexed_scenes"
    frames_dir.mkdir(parents=True, exist_ok=True)
    catalog_path = work / "scene_catalog.json"

    scenes = detect_atomic_scenes(video_path)[:max_scenes]
    if not scenes:
        return []

    frame_items = []
    for idx, (s, e) in enumerate(scenes):
        mid = (s + e) / 2.0
        img_path = frames_dir / f"scene_{idx:03d}.jpg"
        subprocess.run(
            [
                "ffmpeg", "-y", "-loglevel", "error",
                "-ss", f"{mid:.3f}", "-i", video_path,
                "-frames:v", "1", "-vf", "scale=512:-2", "-q:v", "4",
                str(img_path),
            ],
            check=True,
        )
        frame_items.append({
            "scene_id": idx,
            "start_sec": s,
            "end_sec": e,
            "usable_duration": round(e - s, 2),
            "thumb_path": str(img_path),
        })

    model_id = "Qwen/Qwen2.5-VL-7B-Instruct"
    processor = AutoProcessor.from_pretrained(model_id)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_id, torch_dtype=torch.float16, device_map=device_map
    ).eval()

    # Process in batches of 10 frames so VRAM stays well below 16 GB
    catalog: List[Dict] = []
    batch_size = 10
    for b_start in range(0, len(frame_items), batch_size):
        batch = frame_items[b_start : b_start + batch_size]
        content = []
        for item in batch:
            content.append({"type": "text", "text": f"Scene ID {item['scene_id']} ({item['usable_duration']}s):"})
            content.append({"type": "image", "image": item["thumb_path"]})

        content.append({
            "type": "text",
            "text": (
                "Analyze each anime scene frame above. Return ONLY a JSON array of objects, one per Scene ID, with keys:\n"
                '- "scene_id": integer\n'
                '- "action_and_framing": short 8-14 word description of what the character is doing, expression, and shot type\n'
                '- "mood": one of ["calm_analytical", "intense_focus", "dark_tension", "isolated_observation", "strategic_action"]\n'
                '- "recommended_zoom": one of ["slow_zoom_in", "punch_zoom", "pan_left", "static"]\n'
                "Output valid JSON array only."
            ),
        })

        messages = [{"role": "user", "content": content}]
        text_prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = processor(
            text=[text_prompt], images=image_inputs, videos=video_inputs, padding=True, return_tensors="pt"
        ).to(model.device)

        with torch.no_grad():
            gen_ids = model.generate(**inputs, max_new_tokens=900, do_sample=False)
        trimmed = [out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, gen_ids)]
        raw_out = processor.batch_decode(trimmed, skip_special_tokens=True)[0].strip()

        parsed_map = {}
        try:
            json_str = raw_out[raw_out.find("[") : raw_out.rfind("]") + 1]
            for entry in json.loads(json_str):
                parsed_map[int(entry["scene_id"])] = entry
        except Exception:
            pass

        for item in batch:
            meta = parsed_map.get(item["scene_id"], {})
            catalog.append({
                "scene_id": item["scene_id"],
                "start_sec": item["start_sec"],
                "end_sec": item["end_sec"],
                "usable_duration": item["usable_duration"],
                "action_and_framing": meta.get("action_and_framing", "Ayanokoji calm analytical medium shot"),
                "mood": meta.get("mood", "calm_analytical"),
                "recommended_zoom": meta.get("recommended_zoom", "slow_zoom_in"),
                "thumb_path": item["thumb_path"],
            })

    del model, processor
    torch.cuda.empty_cache()

    catalog_path.write_text(json.dumps(catalog, indent=2), encoding="utf-8")
    return catalog
