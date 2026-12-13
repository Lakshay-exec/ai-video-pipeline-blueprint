import subprocess
from pathlib import Path
from typing import Dict, List, Optional
import librosa
import numpy as np
import requests
import torch
from transformers import ClapModel, ClapProcessor


MUSIC_VIBE_PRESETS = {
    "dark_tech_investigative": {
        "freesound_queries": ["dark ambient", "ambient drone", "ambient"],
        "clap_positive": "clean dark ambient electronic background music instrumental, investigative documentary, no vocals",
    },
    "uplifting_builder_flow": {
        "freesound_queries": ["ambient electronic", "minimal synth", "ambient"],
        "clap_positive": "clean minimal chill electronic background music instrumental, modern tech, no singing",
    },
    "high_tension_breakdown": {
        "freesound_queries": ["cinematic drone", "tension ambient", "dark ambient"],
        "clap_positive": "clean cinematic tension instrumental underscore background music, subtle pulse, no vocals",
    },
}

VOCAL_REJECT_PROMPTS = [
    "person singing lyrics vocals pop song",
    "loud harsh distortion clipping heavy metal",
]


class VibeMusicEngine:
    def __init__(
        self,
        freesound_api_key: Optional[str] = None,
        jamendo_client_id: Optional[str] = None,
        private_music_dir: str = "/kaggle/input",
        cache_dir: str = "/kaggle/working/music_cache",
        use_clap_reranker: bool = True,
        device: str = "cuda:1",
    ):
        self.fs_key = freesound_api_key
        self.private_dir = Path(private_music_dir) if private_music_dir else None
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

    def _check_private_vault(self) -> Optional[str]:
        roots = [r for r in (self.private_dir, Path("/kaggle/input")) if r and r.exists()]
        for root in roots:
            for p in root.rglob("*.mp3"):
                if p.is_file():
                    return str(p)
        return None

    def _fetch_freesound_cc0_music(self, query: str, limit: int = 4) -> List[Dict]:
        if not self.fs_key:
            return []
        url = "https://freesound.org/apiv2/search/text/"
        params = {
            "query": query,
            "filter": 'license:"Creative Commons 0" duration:[15 TO 300]',
            "fields": "id,name,duration,previews,license,username",
            "page_size": limit,
            "sort": "rating_desc",
            "token": self.fs_key,
        }
        res = requests.get(url, params=params, timeout=20)
        res.raise_for_status()
        tracks = []
        for item in res.json().get("results", []):
            prev = item.get("previews", {}).get("preview-hq-mp3")
            if not prev:
                continue
            out = self.cache_dir / f"fs_music_{item['id']}.mp3"
            if not out.is_file():
                r = requests.get(prev, timeout=40)
                r.raise_for_status()
                out.write_bytes(r.content)
            tracks.append({
                "source": "Freesound CC0",
                "id": str(item["id"]),
                "name": item["name"],
                "author": item.get("username", "unknown"),
                "license": "CC0",
                "path": str(out),
            })
        return tracks

    def _pick_best_track(self, candidates: List[Dict], positive_prompt: str) -> Optional[Dict]:
        if not candidates:
            return None
        if not self.use_clap or self.clap_model is None:
            return candidates[0]

        prompts = [positive_prompt] + VOCAL_REJECT_PROMPTS
        best_track, best_score = None, -1e9
        for tr in candidates:
            wav, _ = librosa.load(tr["path"], sr=48000, mono=True, offset=5.0, duration=15.0)
            if len(wav) < 4800:
                wav, _ = librosa.load(tr["path"], sr=48000, mono=True, duration=15.0)
            if len(wav) < 4800:
                continue
            inputs = self.clap_processor(
                text=prompts, audio=[wav], sampling_rate=48000, return_tensors="pt", padding=True
            ).to(self.device)
            with torch.no_grad():
                logits = self.clap_model(**inputs).logits_per_audio[0].softmax(dim=-1).cpu().numpy()
            pos_prob = float(logits[0])
            neg_max = float(np.max(logits[1:]))
            if pos_prob > neg_max and (pos_prob - neg_max) > best_score:
                best_score = pos_prob - neg_max
                best_track = tr
        return best_track or candidates[0]

    def resolve_background_music(self, vibe_key: str = "dark_tech_investigative") -> str:
        local_track = self._check_private_vault()
        if local_track:
            return local_track

        preset = MUSIC_VIBE_PRESETS.get(vibe_key, MUSIC_VIBE_PRESETS["dark_tech_investigative"])
        candidates = []
        for q in preset["freesound_queries"]:
            try:
                candidates.extend(self._fetch_freesound_cc0_music(q, limit=4))
            except Exception:
                pass
            if candidates:
                break

        winner = self._pick_best_track(candidates, preset["clap_positive"])
        if winner:
            self.credits.append(winner)
            return winner["path"]

        out = self.cache_dir / "fallback_dark_ambient.wav"
        if not out.is_file():
            subprocess.run(
                [
                    "ffmpeg", "-y", "-loglevel", "error",
                    "-f", "lavfi", "-i", "anoisesrc=color=brown:duration=60:amplitude=0.05",
                    "-af", "lowpass=f=220,aecho=0.8:0.88:60:0.4",
                    "-ar", "48000", "-ac", "2", str(out),
                ],
                check=True,
            )
        return str(out)

    def append_credits(self, credits_path: str = "/kaggle/working/CREDITS.txt"):
        if not self.credits:
            return
        lines = ["\nBackground Music Attribution", "-" * 35]
        for c in self.credits:
            lines.append(f"- [{c['source']}] '{c['name']}' by {c['author']} ({c['license']})")
        with open(credits_path, "a", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
