import json
import zipfile
from pathlib import Path
from typing import Dict, Optional


class StudioConfig:
    def __init__(self, private_root: str = "/kaggle/input/private-studio-pack", repo_root: str = "."):
        self.repo_root = Path(repo_root).resolve()
        self.private_root = self._discover_root(Path(private_root))
        self.style = self._load_style()
        print(f"[Config] Private studio root: {self.private_root}")
        print(f"[Config] Channel: {self.style.get('channel_name', 'default')}")

    def _discover_root(self, candidate: Path) -> Optional[Path]:
        if candidate.exists() and ((candidate / "skills").is_dir() or (candidate / "config").is_dir()):
            return candidate
        kaggle_in = Path("/kaggle/input")
        if kaggle_in.exists():
            for p in kaggle_in.rglob("skills"):
                if p.is_dir():
                    return p.parent
            subs = [d for d in kaggle_in.iterdir() if d.is_dir()]
            if subs:
                return kaggle_in
        return candidate if candidate.exists() else None

    def _read_skill_file(self, path: Path) -> str:
        if zipfile.is_zipfile(path):
            with zipfile.ZipFile(path, "r") as zf:
                for name in zf.namelist():
                    if name.lower().endswith("skill.md") or name.lower().endswith(".md"):
                        return zf.read(name).decode("utf-8", errors="ignore")
        return path.read_text(encoding="utf-8", errors="ignore")

    def _load_style(self) -> Dict:
        if self.private_root:
            matches = sorted(
                [p for p in self.private_root.rglob("*.json") if "style" in p.name.lower()],
                key=lambda p: ("(1)" in p.name, p.stat().st_mtime),
                reverse=True,
            )
            if matches:
                print(f"[Config] Loaded style -> {matches[0].name}")
                return json.loads(matches[0].read_text(encoding="utf-8"))
        fallback = self.repo_root / "examples" / "style.example.json"
        return json.loads(fallback.read_text(encoding="utf-8"))

    def load_skill(self, skill_name: str) -> str:
        if self.private_root:
            target = skill_name.lower()
            matches = []
            for p in self.private_root.rglob("*"):
                if not p.is_file():
                    continue
                low_name = p.name.lower()
                low_parent = p.parent.name.lower()
                if p.suffix.lower() in (".md", ".skill") and (target in low_name or target == low_parent):
                    matches.append(p)
            if matches:
                matches.sort(key=lambda p: ("(1)" in p.name, len(p.name)), reverse=True)
                print(f"[Config] Loaded skill '{skill_name}' -> {matches[0].name}")
                return self._read_skill_file(matches[0])
        if skill_name == "channel-bible":
            fb = self.repo_root / "examples" / "channel_bible.example.md"
            if fb.is_file():
                return fb.read_text(encoding="utf-8")
        return ""

    def build_system_prompt(self, *skill_names: str, max_total_chars: int = 11000) -> str:
        parts = []
        bible = self.load_skill("channel-bible")
        if bible:
            parts.append(bible[:4500])
        for name in skill_names:
            if name == "channel-bible":
                continue
            txt = self.load_skill(name)
            if txt:
                parts.append(txt[:1400])
        combined = "\n\n---\n\n".join(parts)[:max_total_chars]
        print(f"[Config] System prompt size: {len(combined)} chars")
        return combined

    def find_asset(self, filename: str) -> Optional[str]:
        search_roots = [r for r in (self.private_root, Path("/kaggle/input")) if r and r.exists()]
        target_lower = filename.lower()
        for root in search_roots:
            for match in root.rglob("*"):
                if match.is_file() and match.name.lower() == target_lower:
                    print(f"[Config] Found asset {filename} -> {match}")
                    return str(match)
        return None
