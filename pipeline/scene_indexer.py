import gc
import json
import re
import subprocess
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import torch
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
    return float(subprocess.check_output(cmd, text=True).strip())


def detect_atomic_scenes(
    video_path: str,
    scene_threshold: float = 0.28,
    edge_trim_sec: float = 0.14,
    min_usable_sec: float = 1.6,
) -> List[Tuple[float, float]]:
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
        if t - cuts[-1] >= 0.9:
            cuts.append(t)
    if total_dur - cuts[-1] >= 0.9:
        cuts.append(total_dur)

    clean_scenes: List[Tuple[float, float]] = []
    for i in range(len(cuts) - 1):
        s = cuts[i] + (edge_trim_sec if i > 0 else 0.05)
        e = cuts[i + 1] - edge_trim_sec
        if (e - s) >= min_usable_sec:
            clean_scenes.append((round(s, 3), round(e, 3)))

    if len(clean_scenes) < 6 and total_dur > 8.0:
        clean_scenes = []
        cursor = 0.0
        while cursor + 2.5 <= total_dur:
            clean_scenes.append((round(cursor, 3), round(min(total_dur, cursor + 3.8), 3)))
            cursor += 3.8

    return clean_scenes


def _score_frame_quality(img_path: str) -> float:
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return 0.0
    lap_var = float(cv2.Laplacian(img, cv2.CV_64F).var())
    contrast = float(img.std())
    return round(lap_var * 0.4 + contrast * 2.0, 2)


def index_unified_footage(
    video_path: str,
    work_dir: str,
    max_scenes: int = 90,
    device_map: str = "auto",
) -> List[Dict]:
    work = Path(work_dir)
    frames_dir = work / "indexed_scenes"
    frames_dir.mkdir(parents=True, exist_ok=True)
    catalog_path = work / "scene_catalog.json"

    if catalog_path.is_file():
        print("[Stage 1] Reusing cached scene_catalog.json from this session.")
        return json.loads(catalog_path.read_text(encoding="utf-8"))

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
                "-frames:v", "1", "-vf", "scale=640:-2", "-q:v", "3",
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
            "quality_score": _score_frame_quality(str(img_path)),
        })

    model_id = "Qwen/Qwen2.5-VL-7B-Instruct"
    processor = AutoProcessor.from_pretrained(model_id)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_id, dtype=torch.float16, device_map=device_map, max_memory={0: "12GiB", 1: "12GiB"}
    ).eval()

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
                '- "action_and_framing": short 8-14 word description of character action, expression, and shot type\n'
                '- "mood": one of ["calm_analytical", "intense_focus", "dark_tension", "isolated_observation", "strategic_action"]\n'
                '- "is_closeup": boolean (true if sharp close-up of character face/eyes, good for thumbnail)\n'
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
                "is_closeup": bool(meta.get("is_closeup", False)),
                "quality_score": item["quality_score"],
                "thumb_path": item["thumb_path"],
            })

    del model, processor
    gc.collect()
    torch.cuda.empty_cache()

    catalog_path.write_text(json.dumps(catalog, indent=2), encoding="utf-8")
    return catalog
