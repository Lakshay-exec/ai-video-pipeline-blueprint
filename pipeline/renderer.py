import subprocess
from pathlib import Path
from typing import Dict, List, Optional

from pipeline.caption_engine import generate_word_pop_ass, burn_ass_captions
from pipeline.remotion_engine import RemotionMotionEngine


def render_long_video(
    plan: Dict,
    raw_footage_path: Optional[str],
    work_dir: str,
    style: Dict,
) -> str:
    work = Path(work_dir)
    clips_dir = work / "beat_clips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    concat_list = work / "concat_list.txt"
    raw_master = str(work / "raw_master.mp4")

    accent_hex = style.get("palette", {}).get("accent_green_hex", "#00E676")
    remotion = RemotionMotionEngine(work_dir=work_dir)

    vf_grade = "eq=contrast=1.10:brightness=-0.03:saturation=0.90,vignette=PI/4.5"
    concat_entries = []

    for beat in plan["beats"]:
        bid = beat["beat_id"]
        dur = float(beat["duration_sec"])
        out_clip = clips_dir / f"beat_{bid:02d}.mp4"
        concat_entries.append(f"file '{out_clip.resolve()}'")

        if beat.get("visual_mode") == "principle_card":
            card_mp4 = remotion.render_principle_card(
                beat_id=bid,
                title=beat.get("card_title") or beat.get("section", "KEY PRINCIPLE"),
                body=beat.get("card_body") or beat["narration"][:140],
                duration_sec=dur,
                accent_hex=accent_hex,
            )
            subprocess.run(
                [
                    "ffmpeg", "-y", "-loglevel", "error",
                    "-i", card_mp4,
                    "-i", beat["audio_path"],
                    "-map", "0:v", "-map", "1:a",
                    "-c:v", "copy",
                    "-c:a", "aac", "-ar", "48000", "-b:a", "192k",
                    "-shortest",
                    str(out_clip),
                ],
                check=True,
            )
            continue

        cuts = beat.get("cuts", [])
        sub_paths = []
        if raw_footage_path and Path(raw_footage_path).is_file() and cuts:
            for c_idx, c in enumerate(cuts):
                sub_mp4 = clips_dir / f"beat_{bid:02d}_sub_{c_idx:02d}.mp4"
                c_start = float(c["clip_start_sec"])
                c_len = max(0.5, float(c["clip_end_sec"]) - c_start)
                target_d = float(c["target_dur_sec"])
                pts = min(1.18, max(0.85, target_d / c_len))
                vf = (
                    f"setpts={pts:.4f}*PTS,fps=30,"
                    f"scale=1920:1080:force_original_aspect_ratio=increase,crop=1920:1080,"
                    f"{vf_grade}"
                )
                subprocess.run(
                    [
                        "ffmpeg", "-y", "-loglevel", "error",
                        "-ss", f"{c_start:.3f}", "-t", f"{c_len:.3f}",
                        "-i", raw_footage_path,
                        "-vf", vf,
                        "-an",
                        "-c:v", "h264_nvenc", "-preset", "p4", "-cq", "19",
                        "-pix_fmt", "yuv420p", "-colorspace", "bt709",
                        "-t", f"{target_d:.3f}",
                        str(sub_mp4),
                    ],
                    check=True,
                )
                sub_paths.append(sub_mp4)

        beat_video_only = clips_dir / f"beat_{bid:02d}_vid.mp4"
        if sub_paths:
            sub_list = clips_dir / f"beat_{bid:02d}_list.txt"
            sub_list.write_text("\n".join(f"file '{p.resolve()}'" for p in sub_paths) + "\n", encoding="utf-8")
            subprocess.run(
                [
                    "ffmpeg", "-y", "-loglevel", "error",
                    "-f", "concat", "-safe", "0", "-i", str(sub_list),
                    "-c", "copy", str(beat_video_only),
                ],
                check=True,
            )
        else:
            subprocess.run(
                [
                    "ffmpeg", "-y", "-loglevel", "error",
                    "-f", "lavfi", "-i", f"color=c=0x07090D:s=1920x1080:d={dur:.3f}:r=30",
                    "-c:v", "h264_nvenc", "-preset", "p4", "-cq", "19", "-pix_fmt", "yuv420p",
                    str(beat_video_only),
                ],
                check=True,
            )

        ov = beat.get("overlay")
        ov_asset = None
        if isinstance(ov, dict) and ov.get("headline"):
            ov_asset = remotion.render_kinetic_overlay(
                beat_id=bid,
                headline=ov.get("headline", ""),
                accent_word=ov.get("accent_word", ""),
                duration_sec=dur,
                accent_hex=accent_hex,
            )

        if ov_asset and Path(ov_asset).is_file():
            is_png = ov_asset.endswith(".png")
            ov_inputs = ["-loop", "1", "-t", f"{min(dur, 3.0):.3f}", "-i", ov_asset] if is_png else ["-c:v", "libvpx", "-i", ov_asset]
            subprocess.run(
                [
                    "ffmpeg", "-y", "-loglevel", "error",
                    "-i", str(beat_video_only),
                    *ov_inputs,
                    "-i", beat["audio_path"],
                    "-filter_complex", "[0:v][1:v]overlay=0:0:eof_action=pass[vout]",
                    "-map", "[vout]", "-map", "2:a",
                    "-c:v", "h264_nvenc", "-preset", "p4", "-cq", "19",
                    "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-ar", "48000", "-b:a", "192k",
                    "-t", f"{dur:.3f}",
                    str(out_clip),
                ],
                check=True,
            )
        else:
            subprocess.run(
                [
                    "ffmpeg", "-y", "-loglevel", "error",
                    "-i", str(beat_video_only),
                    "-i", beat["audio_path"],
                    "-map", "0:v", "-map", "1:a",
                    "-c:v", "copy",
                    "-c:a", "aac", "-ar", "48000", "-b:a", "192k",
                    "-t", f"{dur:.3f}",
                    str(out_clip),
                ],
                check=True,
            )

    concat_list.write_text("\n".join(concat_entries) + "\n", encoding="utf-8")
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "concat", "-safe", "0", "-i", str(concat_list),
            "-c", "copy", raw_master,
        ],
        check=True,
    )
    return raw_master


def render_vertical_shorts(
    plan: Dict,
    final_long_mp4: str,
    work_dir: str,
    style: Dict,
) -> List[Dict]:
    shorts_dir = Path(work_dir) / "shorts"
    shorts_dir.mkdir(parents=True, exist_ok=True)

    groups: Dict[int, List[Dict]] = {}
    for b in plan["beats"]:
        sg = b.get("short_group")
        if sg is not None:
            groups.setdefault(int(sg), []).append(b)

    cap_cfg = style.get("caption_style", {})
    accent_bgr = cap_cfg.get("primary_hex", "&H0076E600")
    words_per_group = int(cap_cfg.get("words_per_group", 3))

    rendered_shorts: List[Dict] = []
    for sg_id in sorted(groups.keys()):
        beats = groups[sg_id]
        s_start = float(beats[0]["master_start_sec"])
        s_end = float(beats[-1]["master_end_sec"])
        s_dur = max(2.0, s_end - s_start)

        raw_short = str(shorts_dir / f"short_{sg_id:02d}_raw.mp4")
        final_short = str(shorts_dir / f"short_{sg_id:02d}.mp4")
        ass_path = str(shorts_dir / f"short_{sg_id:02d}.ass")

        vf_reframe = "scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920"
        subprocess.run(
            [
                "ffmpeg", "-y", "-loglevel", "error",
                "-ss", f"{s_start:.3f}", "-t", f"{s_dur:.3f}",
                "-i", final_long_mp4,
                "-vf", vf_reframe,
                "-c:v", "h264_nvenc", "-preset", "p4", "-cq", "19",
                "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-ar", "48000", "-b:a", "192k",
                raw_short,
            ],
            check=True,
        )

        generate_word_pop_ass(
            media_path=raw_short,
            ass_out_path=ass_path,
            is_vertical=True,
            words_per_group=words_per_group,
            accent_bgr=accent_bgr,
        )
        burn_ass_captions(raw_short, ass_path, final_short, use_nvenc=True)

        hook_line = beats[0]["narration"].split(".")[0][:65].strip()
        rendered_shorts.append({
            "short_id": sg_id,
            "path": final_short,
            "title": f"{hook_line} #Shorts",
            "duration_sec": round(s_dur, 2),
        })

    return rendered_shorts
