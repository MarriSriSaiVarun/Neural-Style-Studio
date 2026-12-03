import json
from pathlib import Path
from typing import List, Optional, Dict, Any
from dataclasses import dataclass

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import Config


@dataclass
class PresetStyle:
    id: str
    name: str
    artist: str
    description: str
    filename: str
    default_style_weight: float
    default_tv_weight: float
    tags: List[str]


class PresetManager:
    def __init__(self, preset_dir: Path = Config.PRESET_DIR):
        self._preset_dir = preset_dir
        self._presets: Dict[str, PresetStyle] = {}
        self._load_manifest()

    def _load_manifest(self) -> None:
        manifest_path = self._preset_dir / "manifest.json"
        if not manifest_path.exists():
            return
        with open(manifest_path, "r") as f:
            data = json.load(f)
        for p in data.get("presets", []):
            preset = PresetStyle(
                id=p["id"],
                name=p["name"],
                artist=p["artist"],
                description=p["description"],
                filename=p["filename"],
                default_style_weight=p["default_style_weight"],
                default_tv_weight=p["default_tv_weight"],
                tags=p.get("tags", []),
            )
            self._presets[preset.id] = preset

    def list_presets(self) -> List[Dict[str, Any]]:
        return [
            {
                "id": p.id,
                "name": p.name,
                "artist": p.artist,
                "description": p.description,
                "tags": p.tags,
                "thumbnail_url": f"/api/styles/presets/{p.id}/thumbnail",
            }
            for p in self._presets.values()
        ]

    def get_preset(self, preset_id: str) -> Optional[PresetStyle]:
        return self._presets.get(preset_id)

    def get_preset_path(self, preset_id: str) -> Optional[str]:
        preset = self._presets.get(preset_id)
        if preset is None:
            return None
        path = self._preset_dir / preset.filename
        if path.exists():
            return str(path)
        return None

    def get_recommended_weights(self, preset_id: str) -> Dict[str, float]:
        preset = self._presets.get(preset_id)
        if preset is None:
            return {}
        return {
            "style_weight": preset.default_style_weight,
            "tv_weight": preset.default_tv_weight,
        }
