import json
import os
from pathlib import Path
from typing import Dict, Optional


class StudioConfig:
    """
    Resolves private assets from /kaggle/input/private-studio-pack (or any nested folder)
    with clean fallback to public examples/ so the GitHub repo contains zero secrets or niche info.
    """

    def __init__(self, private_root: str = "/kaggle/input/private-studio-pack", repo_root: str = "."):
        self.repo_root = Path(repo_root).resolve()
        self.private_root = self._discover_root(Path(private_root))
        self.style = self._load_style()

    def _discover_root(self, candidate: Path) -> Optional[Path]:
        if not candidate.exists():
            return None
        # Handle case where user zipped an outer folder inside Kaggle dataset
        if (candidate / "skills").is_dir() or (candidate / "config").is_dir():
            return candidate
        for sub in candidate.iterdir():
            if sub.is_dir() and ((sub / "skills").is_dir() or (sub / "config").is_dir()):
                return sub
        return candidate

    def _load_style(self) -> Dict:
        if self.private_root:
            for rel in ("config/style.json", "style.json"):
                p = self.private_root / rel
                if p.is_file():
                    return json.loads(p.read_text(encoding="utf-8"))
        fallback = self.repo_root / "examples" / "style.example.json"
        return json.loads(fallback.read_text(encoding="utf-8"))

    def load_skill(self, skill_name: str) -> str:
        """Loads `<skill_name>/SKILL.md` or `<skill_name>.md` from private pack."""
        if self.private_root:
            candidates = [
                self.private_root / "skills" / skill_name / "SKILL.md",
                self.private_root / "skills" / f"{skill_name}.md",
            ]
            for c in candidates:
                if c.is_file():
                    return c.read_text(encoding="utf-8")
        if skill_name == "channel-bible":
            fb = self.repo_root / "examples" / "channel_bible.example.md"
            if fb.is_file():
                return fb.read_text(encoding="utf-8")
        return ""

    def build_system_prompt(self, *skill_names: str) -> str:
        """Prepends channel-bible constitution to one or more task skills."""
        parts = []
        bible = self.load_skill("channel-bible")
        if bible:
            parts.append(bible)
        for name in skill_names:
            if name == "channel-bible":
                continue
            txt = self.load_skill(name)
            if txt:
                parts.append(txt)
        return "\n\n---\n\n".join(parts)

    def find_asset(self, filename: str) -> Optional[str]:
        """Finds voice_ref.wav, raw_footage.mp4, music.mp3, etc. anywhere inside private pack."""
        if not self.private_root:
            return None
        direct = self.private_root / filename
        if direct.is_file():
            return str(direct)
        for match in self.private_root.rglob(filename):
            if match.is_file():
                return str(match)
        return None
