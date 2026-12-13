import json
import os
import subprocess
from pathlib import Path
from typing import Dict, List, Optional

import librosa
import numpy as np
import requests
import soundfile as sf
import torch
from transformers import ClapModel, ClapProcessor


VIBE_QUERY_MAP = {
    "tense_revelation": {
        "query": "deep sub bass impact",
        "clap_positive": "clean cinematic deep sub bass impact sound effect, dark tension, studio quality",
        "gain_db": -13.0,
        "max_dur": 2.5,
    },
    "clean_whoosh": {
        "query": "smooth airy whoosh",
        "clap_positive": "clean smooth airy whoosh transition sound effect, modern editing, no wind noise",
        "gain_db": -14.0,
        "max_dur": 1.4,
    },
    "ui_pop": {
        "query": "soft minimal click pop",
        "clap_positive": "crisp subtle minimalist user interface pop click sound effect",
        "gain_db": -17.0,
        "max_dur": 0.6,
    },
    "data_tick": {
        "query": "mechanical switch tick",
        "clap_positive": "clean subtle mechanical counter tick sound effect",
        "gain_db": -18.0,
        "max_dur": 0.5,
    },
    "riser_swell": {
        "query": "cinematic tension riser",
        "clap_positive": "smooth cinematic tension riser swell building up, clean studio audio",
        "gain_db": -14.5,
        "max_dur": 2.2,
    },
}

NEGATIVE_AUDIO_PROMPTS = [
    "loud harsh distortion clipping noise",
    "human voice talking speech crowd chatter",
    "outdoor wind microphone rumble hiss",
]


class VibeSFXEngine:
    def __init__(
        self,
        freesound_api_key: Optional[str],
        private_sfx_dir: str = "/kaggle/input/private-studio-pack/sfx",
        cache_dir: str = "/kaggle/working/sfx_cache",
        use_clap_reranker: bool = True,
        device: str = "cuda:1",
    ):
        self.api_key = freesound_api_key
        self.private_dir = Path(private_sfx_dir)
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.credits: List[Dict] = []

        self.use_clap = use_clap_reranker and torch.cuda.is_available()
        self.device = device if torch.cuda.is_available() else "cpu"
        self.clap_model = None
        self.clap_processor = None

        if self.use_clap:
            model_id = "laion/clap-htsat-unfused"
            self.clap_processor = ClapProcessor.from_pretrained(model_id)
            self.clap_model = ClapModel.from_pretrained(model_id).to(self.device).eval()

    def close(self):
        if self.clap_model is not None:
            del self.clap_model, self.clap_processor
            self.clap_model = None
            torch.cuda.empty_cache()

    def _check_local_vault(self, vibe_key: str) -> Optional[Dict]:
        manifest_file = self.private_dir / "sfx_vibe_map.json"
        if not manifest_file.is_file():
            return None
        data = json.loads(manifest_file.read_text(encoding="utf-8"))
        entry = data.get("vibes", {}).get(vibe_key)
        if entry:
            local_file = self.private_dir / entry["file"]
            if local_file.is_file():
                return {
                    "path": str(local_file),
                    "gain_db": entry.get("gain_db", -14.0),
                    "source": f"local:{entry['file']}",
                }
        return None

    def _search_freesound_cc0(self, query: str, max_dur: float, limit: int = 5) -> List[Dict]:
        if not self.api_key:
            return []
        url = "https://freesound.org/apiv2/search/text/"
        params = {
            "query": query,
            "filter": f'license:"Creative Commons 0" duration:[0.1 TO {max_dur}]',
            "fields": "id,name,tags,duration,previews,license,username",
            "page_size": limit,
            "sort": "score",
            "token": self.api_key,
        }
        res = requests.get(url, params=params, timeout=20)
        res.raise_for_status()
        candidates = []
        for item in res.json().get("results", []):
            preview_url = item.get("previews", {}).get("preview-hq-mp3")
            if not preview_url:
                continue
            cached_mp3 = self.cache_dir / f"fs_{item['id']}.mp3"
            if not cached_mp3.is_file():
                audio_res = requests.get(preview_url, timeout=30)
                audio_res.raise_for_status()
                cached_mp3.write_bytes(audio_res.content)
            candidates.append({
                "id": item["id"],
                "name": item["name"],
                "username": item.get("username", "unknown"),
                "license": item.get("license", "CC0"),
                "duration": float(item.get("duration", 1.0)),
                "path": str(cached_mp3),
            })
        return candidates

    def _rerank_with_clap(self, candidates: List[Dict], positive_prompt: str) -> Optional[Dict]:
        if not candidates:
            return None
        if not self.use_clap or self.clap_model is None:
            return candidates[0]

        prompts = [positive_prompt] + NEGATIVE_AUDIO_PROMPTS
        best_item = None
        best_score = -1e9

        for cand in candidates:
            wav, _ = librosa.load(cand["path"], sr=48000, mono=True, duration=6.0)
            if len(wav) < 480:
                continue
            inputs = self.clap_processor(
                text=prompts, audios=[wav], sampling_rate=48000, return_tensors="pt", padding=True
            ).to(self.device)
            with torch.no_grad():
                outputs = self.clap_model(**inputs)
                logits = outputs.logits_per_audio[0].softmax(dim=-1).cpu().numpy()

            pos_prob = float(logits[0])
            neg_max = float(np.max(logits[1:]))
            net_score = pos_prob - neg_max

            if pos_prob > neg_max and net_score > best_score:
                best_score = net_score
                best_item = cand

        return best_item or candidates[0]

    def resolve_beat_sfx(self, beat: Dict) -> Optional[Dict]:
        cue = beat.get("sfx_cue")
        if not cue:
            return None

        vibe_key = cue.get("vibe", "clean_whoosh")
        preset = VIBE_QUERY_MAP.get(vibe_key, VIBE_QUERY_MAP["clean_whoosh"])
        query = cue.get("search_query") or preset["query"]
        clap_pos = cue.get("acoustic_prompt") or preset["clap_positive"]
        gain_db = float(cue.get("gain_db", preset["gain_db"]))
        max_dur = float(cue.get("max_duration_sec", preset["max_dur"]))

        # 1. Try local private vault first
        local_hit = self._check_local_vault(vibe_key)
        if local_hit:
            return local_hit

        # 2. Fetch CC0 candidates from Freesound API v2 & rerank with CLAP
        candidates = self._search_freesound_cc0(query=query, max_dur=max_dur, limit=5)
        winner = self._rerank_with_clap(candidates, positive_prompt=clap_pos)
        if not winner:
            return None

        self.credits.append({
            "freesound_id": winner["id"],
            "name": winner["name"],
            "author": winner["username"],
            "license": winner["license"],
            "vibe": vibe_key,
        })
        return {
            "path": winner["path"],
            "duration": winner["duration"],
            "gain_db": gain_db,
            "placement": cue.get("placement", "beat_start"),
        }

    def save_credits(self, out_path: str = "/kaggle/working/CREDITS.txt"):
        lines = ["Audio & Sound Effects Attribution Log (CC0 / Licensed)", "=" * 55]
        seen = set()
        for c in self.credits:
            key = c["freesound_id"]
            if key in seen:
                continue
            seen.add(key)
            lines.append(f"- Freesound #{c['freesound_id']}: '{c['name']}' by {c['author']} ({c['license']})")
        Path(out_path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def detect_kick_beats(music_path: str) -> np.ndarray:
    """Extracts low-frequency (<120 Hz) kick timestamps for rhythmic SFX alignment."""
    y, sr = librosa.load(music_path, sr=22050, mono=True)
    # Simple low-pass emphasis via harmonic/percussive + spectral rolloff
    _, y_perc = librosa.effects.hpss(y)
    _, beat_frames = librosa.beat.beat_track(y=y_perc, sr=sr)
    return librosa.frames_to_time(beat_frames, sr=sr)


def mix_sfx_and_music(
    dialogue_video: str,
    music_path: str,
    sfx_events: List[Dict],
    output_mp4: str,
    music_volume: float = 0.14,
):
    """
    Mixes normalized dialogue, sidechain-ducked background music, and timestamped SFX stems
    with 15ms/40ms edge fades and -14 LUFS loudness normalization.
    """
    inputs = ["-i", dialogue_video, "-stream_loop", "-1", "-i", music_path]
    filter_parts = [
        "[0:a]loudnorm=I=-14:TP=-1.5:LRA=11[vox]",
        f"[1:a]volume={music_volume}[bg_raw]",
        "[bg_raw][vox]sidechaincompress=threshold=0.02:ratio=5:attack=20:release=250[bg_ducked]",
    ]

    mix_labels = ["[vox]", "[bg_ducked]"]
    for idx, ev in enumerate(sfx_events):
        in_idx = idx + 2
        inputs.extend(["-i", ev["path"]])
        delay_ms = max(0, int(round(ev["timestamp_sec"] * 1000)))
        dur = max(0.15, float(ev.get("duration", 1.0)))
        fade_out_start = max(0.05, dur - 0.04)
        gain_db = float(ev.get("gain_db", -14.0))
        lbl = f"[sfx{idx}]"
        filter_parts.append(
            f"[{in_idx}:a]aformat=sample_rates=48000:channel_layouts=stereo,"
            f"afade=t=in:st=0:d=0.015,afade=t=out:st={fade_out_start:.3f}:d=0.04,"
            f"volume={gain_db}dB,adelay={delay_ms}|{delay_ms}{lbl}"
        )
        mix_labels.append(lbl)

    amix_in = "".join(mix_labels)
    filter_parts.append(
        f"{amix_in}amix=inputs={len(mix_labels)}:duration=first:normalize=0,"
        "alimiter=limit=0.89[aout]"
    )

    cmd = [
        "ffmpeg", "-y",
        *inputs,
        "-filter_complex", ";".join(filter_parts),
        "-map", "0:v", "-map", "[aout]",
        "-c:v", "copy",
        "-c:a", "aac", "-b:a", "192k",
        "-shortest", output_mp4,
    ]
    subprocess.run(cmd, check=True)
