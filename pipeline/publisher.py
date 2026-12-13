import datetime
import json
from pathlib import Path
from typing import Dict, List
import requests
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload


def build_youtube_client(client_id: str, client_secret: str, refresh_token: str):
    creds = Credentials(
        token=None,
        refresh_token=refresh_token,
        token_uri="https://oauth2.googleapis.com/token",
        client_id=client_id,
        client_secret=client_secret,
        scopes=[
            "https://www.googleapis.com/auth/youtube.upload",
            "https://www.googleapis.com/auth/youtube.force-ssl",
        ],
    )
    return build("youtube", "v3", credentials=creds)


def upload_video_to_youtube(
    youtube,
    video_path: str,
    title: str,
    description: str,
    privacy_status: str = "unlisted",
    publish_at_iso: str = None,
    thumbnail_path: str = None,
    category_id: str = "27",
) -> str:
    status_body = {"privacyStatus": privacy_status, "selfDeclaredMadeForKids": False}
    if publish_at_iso:
        status_body["privacyStatus"] = "private"
        status_body["publishAt"] = publish_at_iso

    body = {
        "snippet": {
            "title": title[:95],
            "description": description[:4900],
            "categoryId": category_id,
            "defaultLanguage": "en",
        },
        "status": status_body,
    }

    media = MediaFileUpload(video_path, mimetype="video/mp4", resumable=True, chunksize=8 * 1024 * 1024)
    req = youtube.videos().insert(part="snippet,status", body=body, media_body=media)
    response = None
    while response is None:
        _, response = req.next_chunk()

    video_id = response["id"]
    if thumbnail_path and Path(thumbnail_path).is_file():
        youtube.thumbnails().set(
            videoId=video_id,
            media_body=MediaFileUpload(thumbnail_path, mimetype="image/jpeg"),
        ).execute()

    return video_id


def deliver_batch_to_telegram(
    tg_token: str,
    chat_id: str,
    plan: Dict,
    long_video_id: str,
    thumbnail_path: str,
    shorts: List[Dict],
):
    base_api = f"https://api.telegram.org/bot{tg_token}"

    # 1. Send Thumbnail + Long Video private/unlisted preview link
    caption = (
        f"Weekly Studio Batch Ready\n\n"
        f"Title: {plan['title']}\n"
        f"Thumbnail Hook: {plan.get('thumbnail_headline', '')}\n"
        f"Long Video (Unlisted Preview): https://youtu.be/{long_video_id}\n"
        f"Shorts Generated: {len(shorts)}"
    )
    if Path(thumbnail_path).is_file():
        with open(thumbnail_path, "rb") as f:
            requests.post(
                f"{base_api}/sendPhoto",
                data={
                    "chat_id": chat_id,
                    "caption": caption[:1020],
                    "reply_markup": json.dumps({
                        "inline_keyboard": [
                            [
                                {"text": "Confirm Batch", "callback_data": f"ack:{long_video_id}"},
                                {"text": "Re-queue Topic", "callback_data": f"requeue:{long_video_id}"},
                            ]
                        ]
                    }),
                },
                files={"photo": f},
                timeout=60,
            )

    # 2. Send each vertical Short directly as a playable video in Telegram
    for s in shorts:
        p = Path(s["path"])
        if not p.is_file():
            continue
        with open(p, "rb") as vf:
            requests.post(
                f"{base_api}/sendVideo",
                data={
                    "chat_id": chat_id,
                    "caption": f"Short #{s['short_id']}: {s['title']} ({s['duration_sec']}s)",
                    "supports_streaming": True,
                },
                files={"video": vf},
                timeout=120,
            )


def schedule_daily_shorts(youtube, shorts: List[Dict], base_description: str) -> List[str]:
    """Schedules 1 Short per day starting tomorrow at 16:00 local/UTC offset."""
    now = datetime.datetime.now(datetime.timezone.utc)
    ids = []
    for idx, s in enumerate(shorts):
        pub_dt = (now + datetime.timedelta(days=idx + 1)).replace(hour=10, minute=30, second=0, microsecond=0)
        vid = upload_video_to_youtube(
            youtube=youtube,
            video_path=s["path"],
            title=s["title"],
            description=base_description,
            publish_at_iso=pub_dt.isoformat(),
        )
        ids.append(vid)
    return ids
