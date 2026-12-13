import argparse
import json
import os
from pathlib import Path
import numpy as np
import requests

from pipeline.config_loader import StudioConfig
from pipeline.scene_indexer import index_unified_footage
from pipeline.research import gather_topic_research
from pipeline.script_planner import generate_production_plan
from pipeline.voice_cloner import synthesize_all_beats
from pipeline.visual_studio import generate_ai_visuals_and_thumbnail
from pipeline.vlm_editor import plan_scene_edl, critic_review_frames
from pipeline.renderer import render_long_video, extract_review_frames, render_vertical_shorts
from pipeline.sfx_engine import VibeSFXEngine, detect_kick_beats, mix_sfx_and_music
from pipeline.music_engine import VibeMusicEngine
from pipeline.publisher import (
    build_youtube_client,
    upload_video_to_youtube,
    deliver_batch_to_telegram,
    schedule_daily_shorts,
)


def get_env(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


def fetch_queued_topic(worker_url: str, pipeline_secret: str) -> str:
    res = requests.get(
        f"{worker_url.rstrip('/')}/next-topic",
        headers={"Authorization": f"Bearer {pipeline_secret}"},
        timeout=20,
    )
    res.raise_for_status()
    return res.json().get("topic") or ""


def mark_topic_done(worker_url: str, pipeline_secret: str):
    requests.post(
        f"{worker_url.rstrip('/')}/mark-done",
        headers={"Authorization": f"Bearer {pipeline_secret}"},
        timeout=20,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="Run a fast 3-beat test without uploading to YouTube")
    ap.add_argument("--topic", type=str, default="", help="Override queued Telegram topic")
    args = ap.parse_args()

    work_dir = Path("/kaggle/working/studio_run")
    work_dir.mkdir(parents=True, exist_ok=True)
    config = StudioConfig()

    worker_url = get_env("WORKER_URL")
    pipe_secret = get_env("PIPELINE_SECRET")

    topic = args.topic or (fetch_queued_topic(worker_url, pipe_secret) if worker_url else "")
    if not topic:
        topic = "Why emotional self-control is the highest form of personal leverage"
        print(f"[Pipeline] No queued topic in KV; using fallback topic: {topic}")
    else:
        print(f"[Pipeline] Loaded topic: {topic}")

    # 1. Index all sub-clips inside unified raw_footage.mp4 using Qwen2.5-VL
    raw_footage = config.find_asset("raw_footage.mp4")
    scene_catalog = []
    if raw_footage:
        print(f"[Stage 1] Indexing scenes inside unified compilation: {raw_footage}")
        scene_catalog = index_unified_footage(raw_footage, str(work_dir), max_scenes=30 if args.dry_run else 90)
        print(f"[Stage 1] Indexed {len(scene_catalog)} clean sub-clips.")

    # 2. Research & Beat-by-Beat Script Generation
    print("[Stage 2] Gathering research & generating structured beat script...")
    dossier = gather_topic_research(topic)
    plan = generate_production_plan(topic, dossier, config, dry_run=args.dry_run)

    # 3. Voice Cloning (Chatterbox TTS)
    print("[Stage 3] Synthesizing voiceover beats...")
    voice_ref = config.find_asset("voice_ref.wav")
    tts_cfg = config.style.get("tts_params", {})
    plan = synthesize_all_beats(
        plan,
        voice_ref_path=voice_ref,
        work_dir=str(work_dir),
        exaggeration=float(tts_cfg.get("exaggeration", 0.45)),
        cfg_weight=float(tts_cfg.get("cfg_weight", 0.38)),
    )

    # 4. AI B-Roll & Thumbnail Generation
    print("[Stage 4] Generating AI visuals & thumbnail...")
    thumb_path = generate_ai_visuals_and_thumbnail(plan, str(work_dir), config.style)

    # 5. VLM Editorial Sequencing & Zoom Assignment
    print("[Stage 5] Mapping beats to indexed scenes & zooms...")
    plan = plan_scene_edl(plan, scene_catalog, config)

    # 6. Render Rough Master (FFmpeg NVENC)
    print("[Stage 6] Rendering rough master video...")
    raw_master = render_long_video(plan, raw_footage, str(work_dir))

    # 7. Vibe-Matched Background Music & CC0 SFX Mix (-14 LUFS)
    print("[Stage 7] Fetching & mixing vibe-matched BGM + CC0 SFX...")
    fs_key = get_env("FREESOUND_API_KEY")
    jamendo_id = get_env("JAMENDO_CLIENT_ID")

    music_eng = VibeMusicEngine(
        freesound_api_key=fs_key or None,
        jamendo_client_id=jamendo_id or None,
        private_music_dir=str(config.private_root) if config.private_root else "",
        cache_dir=str(work_dir / "music_cache"),
    )
    bg_music = music_eng.resolve_background_music(plan.get("music_vibe", "dark_tech_investigative"))
    music_eng.close()

    sfx_eng = VibeSFXEngine(
        freesound_api_key=fs_key or None,
        private_sfx_dir=str(config.private_root / "sfx") if config.private_root else "",
        cache_dir=str(work_dir / "sfx_cache"),
    )
    kick_times = detect_kick_beats(bg_music)
    sfx_events = []
    for b in plan["beats"]:
        resolved = sfx_eng.resolve_beat_sfx(b)
        if not resolved:
            continue
        onset = float(b["master_start_sec"])
        if resolved["placement"] == "transition_out":
            onset = max(0.0, float(b["master_end_sec"]) - 0.65 * resolved["duration"])
        elif len(kick_times) > 0:
            nearest = kick_times[np.argmin(np.abs(kick_times - onset))]
            if abs(nearest - onset) <= 0.12:
                onset = float(nearest)
        sfx_events.append({
            "path": resolved["path"],
            "timestamp_sec": onset,
            "duration": resolved["duration"],
            "gain_db": resolved["gain_db"],
        })
    sfx_eng.save_credits(str(work_dir / "CREDITS.txt"))
    music_eng.append_credits(str(work_dir / "CREDITS.txt"))
    sfx_eng.close()

    final_long = str(work_dir / "final_long_video.mp4")
    mix_sfx_and_music(raw_master, bg_music, sfx_events, final_long, music_volume=float(config.style.get("music_volume", 0.14)))

    # 8. Pass 2 VLM Self-Critique Loop
    print("[Stage 8] Running VLM visual quality inspection...")
    rev_frames = extract_review_frames(plan, final_long, str(work_dir))
    bad_beats = critic_review_frames(plan, rev_frames, thumb_path, config)
    if bad_beats:
        print(f"[Stage 8] Regenerating flagged beats: {bad_beats}")
        generate_ai_visuals_and_thumbnail(plan, str(work_dir), config.style, regen_beat_ids=bad_beats)
        raw_master = render_long_video(plan, raw_footage, str(work_dir), regen_beat_ids=bad_beats)
        mix_sfx_and_music(raw_master, bg_music, sfx_events, final_long, music_volume=float(config.style.get("music_volume", 0.14)))

    # 9. Slice & Caption Vertical Shorts
    print("[Stage 9] Rendering vertical Shorts with word-pop captions...")
    shorts = render_vertical_shorts(plan, final_long, str(work_dir), config.style)

    (work_dir / "production_plan.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")

    # 10. Upload to YouTube & Deliver to Telegram
    tg_token = get_env("TG_TOKEN")
    chat_id = get_env("ALLOWED_CHAT_ID")
    yt_id = get_env("YT_CLIENT_ID")
    yt_secret = get_env("YT_CLIENT_SECRET")
    yt_refresh = get_env("YT_REFRESH_TOKEN")

    if not args.dry_run and yt_id and yt_secret and yt_refresh:
        print("[Stage 10] Uploading Long Video (Unlisted) & scheduling Shorts on YouTube...")
        yt = build_youtube_client(yt_id, yt_secret, yt_refresh)
        long_vid_id = upload_video_to_youtube(
            youtube=yt,
            video_path=final_long,
            title=plan["title"],
            description=plan["description"],
            privacy_status="unlisted",
            thumbnail_path=thumb_path,
        )
        schedule_daily_shorts(yt, shorts, plan["description"])
        if tg_token and chat_id:
            deliver_batch_to_telegram(tg_token, chat_id, plan, long_vid_id, thumb_path, shorts)
        if worker_url and pipe_secret:
            mark_topic_done(worker_url, pipe_secret)
        print(f"[Done] Batch complete! Long Video ID: {long_vid_id}")
    else:
        print("[Dry Run] Skipping YouTube upload. Delivering test outputs to Telegram if configured...")
        if tg_token and chat_id:
            deliver_batch_to_telegram(tg_token, chat_id, plan, "DRY_RUN_PREVIEW", thumb_path, shorts)
        print(f"[Done] Dry run outputs saved in {work_dir}")


if __name__ == "__main__":
    main()
