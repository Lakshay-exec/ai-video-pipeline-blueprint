import json
from pathlib import Path
from typing import Dict, List
import torch
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
from qwen_vl_utils import process_vision_info

from pipeline.config_loader import StudioConfig


def plan_scene_edl(
    plan: Dict,
    scene_catalog: List[Dict],
    config: StudioConfig,
) -> Dict:
    """
    Uses Qwen2.5-VL-7B-Instruct to match each script beat to the best unused scene in
    `scene_catalog.json` (from the unified Twixtor compilation), decide exact sub-clip
    trim windows, cut excess footage, and assign zooms (`slow_zoom_in`, `punch_zoom`, `pan_left`).
    """
    editor_rules = config.build_system_prompt("master-video-editor")

    catalog_summary = json.dumps(
        [
            {
                "scene_id": s["scene_id"],
                "start_sec": s["start_sec"],
                "end_sec": s["end_sec"],
                "usable_duration": s["usable_duration"],
                "action_and_framing": s["action_and_framing"],
                "mood": s["mood"],
                "recommended_zoom": s["recommended_zoom"],
            }
            for s in scene_catalog
        ],
        indent=2,
    )

    beats_summary = json.dumps(
        [
            {
                "beat_id": b["beat_id"],
                "duration_sec": b["duration_sec"],
                "narration": b["narration"],
                "visual_source": b["visual_source"],
                "visual_directive": b["visual_directive"],
                "preferred_motion": b.get("camera_motion", "slow_zoom_in"),
            }
            for b in plan["beats"]
        ],
        indent=2,
    )

    prompt = f"""
You are the Master Video Editor. Match each beat below to the best scene from the indexed Twixtor anime compilation (`scene_catalog`), arrange the sequence logically, cut extra footage so the clip fits the beat's exact duration, and pick dynamic zoom/pan movements.

Rules:
1. For beats with `visual_source == "raw_footage"`, assign a distinct `scene_id` from `scene_catalog` whose action/mood matches the narration. Avoid repeating the same `scene_id` back-to-back.
2. Compute `clip_start_sec` and `clip_end_sec` inside that scene's `[start_sec, end_sec]` window so `(clip_end_sec - clip_start_sec)` matches `duration_sec` (if the scene is shorter than `duration_sec`, use its full `[start_sec, end_sec]` and `renderer.py` will smoothly speed-adjust or pair a second angle).
3. Alternate `camera_motion` across consecutive cuts (`"slow_zoom_in"`, `"punch_zoom"`, `"pan_left"`) so jump cuts feel intentional.

Available Indexed Scenes:
{catalog_summary}

Script Beats:
{beats_summary}

Return ONLY a valid JSON array of objects, one per beat:
[
  {{
    "beat_id": 1,
    "scene_id": 0,
    "clip_start_sec": 1.2,
    "clip_end_sec": 5.4,
    "camera_motion": "slow_zoom_in"
  }}
]
"""

    model_id = "Qwen/Qwen2.5-VL-7B-Instruct"
    processor = AutoProcessor.from_pretrained(model_id)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_id, torch_dtype=torch.float16, device_map="auto"
    ).eval()

    messages = [
        {"role": "system", "content": editor_rules},
        {"role": "user", "content": [{"type": "text", "text": prompt}]},
    ]
    text_in = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text_in], return_tensors="pt").to(model.device)

    with torch.no_grad():
        out_ids = model.generate(**inputs, max_new_tokens=2000, do_sample=False)
    reply = processor.decode(out_ids[0][inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()

    del model, processor
    torch.cuda.empty_cache()

    edl_list = json.loads(reply[reply.find("[") : reply.rfind("]") + 1])
    edl_map = {int(item["beat_id"]): item for item in edl_list}
    scene_map = {int(s["scene_id"]): s for s in scene_catalog}

    for idx, beat in enumerate(plan["beats"]):
        bid = beat["beat_id"]
        decision = edl_map.get(bid, {})
        if beat.get("visual_source") == "raw_footage" and scene_map:
            sid = int(decision.get("scene_id", idx % len(scene_catalog)))
            sc = scene_map.get(sid, scene_catalog[idx % len(scene_catalog)])
            s_start = max(sc["start_sec"], float(decision.get("clip_start_sec", sc["start_sec"])))
            s_end = min(sc["end_sec"], float(decision.get("clip_end_sec", sc["end_sec"])))
            if s_end - s_start < 1.0:
                s_start, s_end = sc["start_sec"], sc["end_sec"]
            beat["assigned_scene_id"] = sc["scene_id"]
            beat["clip_start_sec"] = round(s_start, 3)
            beat["clip_end_sec"] = round(s_end, 3)
        beat["camera_motion"] = decision.get("camera_motion", beat.get("camera_motion", "slow_zoom_in"))

    return plan


def critic_review_frames(
    plan: Dict,
    frame_paths: List[str],
    thumbnail_path: str,
    config: StudioConfig,
) -> List[int]:
    """
    Pass 2 VLM Quality Control Critic: inspects rendered mid-frames + thumbnail for defects
    and returns a list of `bad_beat_ids` to re-render.
    """
    if not frame_paths:
        return []

    model_id = "Qwen/Qwen2.5-VL-7B-Instruct"
    processor = AutoProcessor.from_pretrained(model_id)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_id, torch_dtype=torch.float16, device_map="auto"
    ).eval()

    content = [{"type": "text", "text": "Inspect the thumbnail and rendered beat frames for visual glitches, garbled text, black frames, or off-brand visuals."}]
    if Path(thumbnail_path).is_file():
        content.append({"type": "text", "text": "Thumbnail:"})
        content.append({"type": "image", "image": thumbnail_path})

    for beat, fp in zip(plan["beats"], frame_paths):
        if Path(fp).is_file():
            content.append({"type": "text", "text": f"Beat {beat['beat_id']} ({beat['narration'][:60]}):"})
            content.append({"type": "image", "image": fp})

    content.append({
        "type": "text",
        "text": 'Return ONLY valid JSON: {"bad_beat_ids": [list of integer beat_ids with severe visual flaws, or empty list []]}',
    })

    messages = [{"role": "user", "content": content}]
    text_in = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(
        text=[text_in], images=image_inputs, videos=video_inputs, padding=True, return_tensors="pt"
    ).to(model.device)

    with torch.no_grad():
        out_ids = model.generate(**inputs, max_new_tokens=300, do_sample=False)
    reply = processor.decode(out_ids[0][inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()

    del model, processor
    torch.cuda.empty_cache()

    try:
        data = json.loads(reply[reply.find("{") : reply.rfind("}") + 1])
        return [int(x) for x in data.get("bad_beat_ids", [])]
    except Exception:
        return []
