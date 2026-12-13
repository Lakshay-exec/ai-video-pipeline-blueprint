from typing import Dict, List
from pipeline.config_loader import StudioConfig


def plan_multicut_edl(
    plan: Dict,
    scene_catalog: List[Dict],
    config: StudioConfig,
) -> Dict:
    if not scene_catalog:
        return plan

    used_recent: List[int] = []
    max_recent = min(10, max(2, len(scene_catalog) - 2))

    for beat in plan["beats"]:
        dur = float(beat["duration_sec"])
        target_mood = beat.get("mood", "calm_analytical")
        num_cuts = max(1, int(round(dur / 2.6)))
        cut_dur = dur / num_cuts

        assigned_cuts = []
        for _ in range(num_cuts):
            candidates = [
                s for s in scene_catalog
                if s["scene_id"] not in used_recent and s.get("mood") == target_mood
            ]
            if not candidates:
                candidates = [s for s in scene_catalog if s["scene_id"] not in used_recent]
            if not candidates:
                used_recent.clear()
                candidates = list(scene_catalog)

            long_enough = [s for s in candidates if float(s["usable_duration"]) >= cut_dur]
            chosen = long_enough[0] if long_enough else max(candidates, key=lambda s: float(s["usable_duration"]))

            used_recent.append(chosen["scene_id"])
            if len(used_recent) > max_recent:
                used_recent.pop(0)

            s_start = float(chosen["start_sec"])
            s_end = float(chosen["end_sec"])
            avail = max(0.5, s_end - s_start)
            use_len = min(avail, cut_dur)

            assigned_cuts.append({
                "scene_id": chosen["scene_id"],
                "clip_start_sec": round(s_start, 3),
                "clip_end_sec": round(s_start + use_len, 3),
                "target_dur_sec": round(cut_dur, 3),
            })

        beat["cuts"] = assigned_cuts

    return plan
