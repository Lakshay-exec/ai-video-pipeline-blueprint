import subprocess
from pathlib import Path
from typing import Dict, List, Optional

from pipeline.caption_engine import generate_word_pop_ass, burn_ass_captions


def _zoom_filter(motion: str, frames: int, width: int = 1920, height: int = 1080) -> str:
    frames = max(15, frames)
    if motion == "punch_zoom":
        # Snap punch-in from 1.0x to 1.15x and hold
        return (
            f"zoompan=z='min(1.15,1.0+0.15*min(1,on/8))':"
            f"x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d=1:s={width}x{height}:fps=30"
        )
    if motion == "pan_left":
        return (
            f"zoompan=z='1.10':"
            f"x='(iw-iw/zoom)*(1-on/{frames})':y='ih/2-(ih/zoom/2)':d=1:s={width}x{height}:fps=30"
        )
    # Default: smooth slow_zoom_in (1.00x -> 1.09x)
    return (
        f"zoompan=z='min(1.09,1.0+0.09*(on/{frames}))':"
        f"x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d=1:s={width}x{height}:fps=30"
    )


def render_long_video(
    plan: Dict,
    raw_footage_path: Optional[str],
    work_dir: str,
    regen_beat_ids: Optional[List[int]] = None,
) -> str:
    """
    Renders each beat clip with FFmpeg NVENC, strips anime source audio (-an), applies
    smooth zoom/pan motion + dark editorial vignette, muxes beat TTS audio, and concatenates.
    """
    work = Path(work_dir)
    clips_dir = work / "beat_clips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    concat_list = work / "concat_list.txt"
    raw_master = str(work / "raw_master.mp4")

    concat_entries = []
    for beat in plan["beats"]:
        bid = beat["beat_id"]
        dur = float(beat["duration_sec"])
        frames = int(round(dur * 30))
        motion = beat.get("camera_motion", "slow_zoom_in")
        out_clip = clips_dir / f"clip_{bid:02d}.mp4"
        concat_entries.append(f"file '{out_clip.resolve()}'")

        if regen_beat_ids is not None and bid not in regen_beat_ids and out_clip.is_file():
            continue

        vf_zoom = _zoom_filter(motion, frames, 1920, 1080)
        # Subtle dark contrast grade + vignette so white/emerald captions & mood pop
        vf_grade = "eq=contrast=1.06:brightness=-0.02:saturation=1.08,vignette=PI/5"

        if beat.get("visual_source") == "raw_footage" and raw_footage_path and Path(raw_footage_path).is_file():
            c_start = float(beat.get("clip_start_sec", 0.0))
            c_end = float(beat.get("clip_end_sec", c_start + dur))
            src_span = max(0.5, c_end - c_start)
            pts_factor = dur / src_span

            vf = (
                f"setpts={pts_factor:.5f}*PTS,fps=30,"
                f"scale=1920:1080:force_original_aspect_ratio=increase,crop=1920:1080,"
                f"{vf_zoom},{vf_grade}"
            )
            cmd = [
                "ffmpeg", "-y", "-loglevel", "error",
                "-ss", f"{c_start:.3f}", "-t", f"{src_span:.3f}",
                "-i", raw_footage_path,
                "-i", beat["audio_path"],
                "-an",
                "-vf", vf,
                "-map", "0:v", "-map", "1:a",
                "-c:v", "h264_nvenc", "-preset", "p4", "-cq", "20",
                "-pix_fmt", "yuv420p", "-colorspace", "bt709",
                "-c:a", "aac", "-b:a", "192k",
                "-t", f"{dur:.3f}",
                str(out_clip),
            ]
        else:
            img_path = beat.get("ai_image_path")
            if not img_path or not Path(img_path).is_file():
                # Emergency dark canvas fallback
                img_path = str(clips_dir / f"fallback_{bid:02d}.png")
                subprocess.run(
                    ["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "color=c=0x0B0B0D:s=1920x1080:d=1", "-frames:v", "1", img_path],
                    check=True,
                )
            vf = (
                f"scale=1920:1080:force_original_aspect_ratio=increase,crop=1920:1080,"
                f"{vf_zoom},{vf_grade}"
            )
            cmd = [
                "ffmpeg", "-y", "-loglevel", "error",
                "-loop", "1", "-framerate", "30", "-t", f"{dur:.3f}",
                "-i", img_path,
                "-i", beat["audio_path"],
                "-vf", vf,
                "-map", "0:v", "-map", "1:a",
                "-c:v", "h264_nvenc", "-preset", "p4", "-cq", "20",
                "-pix_fmt", "yuv420p", "-colorspace", "bt709",
                "-c:a", "aac", "-b:a", "192k",
                "-shortest",
                str(out_clip),
            ]
        subprocess.run(cmd, check=True)

    concat_list.write_text("\n".join(concat_entries) + "\n", encoding="utf-8")
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "concat", "-safe", "0",
            "-i", str(concat_list),
            "-c", "copy",
            raw_master,
        ],
        check=True,
    )
    return raw_master


def extract_review_frames(plan: Dict, master_mp4: str, work_dir: str) -> List[str]:
    rev_dir = Path(work_dir) / "review_frames"
    rev_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for beat in plan["beats"]:
        mid = (float(beat["master_start_sec"]) + float(beat["master_end_sec"])) / 2.0
        out_jpg = rev_dir / f"rev_{beat['beat_id']:02d}.jpg"
        subprocess.run(
            [
                "ffmpeg", "-y", "-loglevel", "error",
                "-ss", f"{mid:.3f}", "-i", master_mp4,
                "-frames:v", "1", "-vf", "scale=512:-2",
                str(out_jpg),
            ],
            check=True,
        )
        paths.append(str(out_jpg))
    return paths


def render_vertical_shorts(
    plan: Dict,
    final_long_mp4: str,
    work_dir: str,
    style: Dict,
) -> List[Dict]:
    """
    Extracts every `short_group` (1..7) from the mixed 16:9 master, reframes into 1080x1920
    (blurred 9:16 backdrop + crisp centered 16:9 subject), and burns 3-word emerald-green
    highlighted .ass captions inside safe margins.
    """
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

        # Blurred vertical background + crisp centered 16:9 subject (zero edge text cropping)
        vf_reframe = (
            "[0:v]scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,boxblur=24:6[bg];"
            "[0:v]scale=1080:-2[fg];"
            "[bg][fg]overlay=(W-w)/2:(H-h)/2"
        )
        subprocess.run(
            [
                "ffmpeg", "-y", "-loglevel", "error",
                "-ss", f"{s_start:.3f}", "-t", f"{s_dur:.3f}",
                "-i", final_long_mp4,
                "-filter_complex", vf_reframe,
                "-c:v", "h264_nvenc", "-preset", "p4", "-cq", "20",
                "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", "192k",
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
