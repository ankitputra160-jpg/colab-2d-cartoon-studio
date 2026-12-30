#!/usr/bin/env python3
"""Unified asset manifest loader, Colab Google Drive path resolver, and sprite-atlas frame cropper."""

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DRIVE_ASSET_ROOT = Path("/content/drive/MyDrive/Colab_2D_Cartoon_Studio/assets")
LOCAL_ASSET_ROOT = REPO_ROOT / "assets"

REQUIRED_CATEGORIES = [
    "male_characters",
    "female_characters",
    "motion_poses_atlases",
    "village_house_town_backgrounds",
    "nature_mountain_forest_river_backgrounds",
    "props_animals",
]


def resolve_asset_root(explicit_root: Optional[Union[str, Path]] = None) -> Path:
    """Resolve active asset directory: explicit > env var > Google Drive > local repo fallback."""
    if explicit_root is not None:
        return Path(explicit_root)
    env_root = os.environ.get("COLAB_STUDIO_ASSET_ROOT", "").strip()
    if env_root:
        p = Path(env_root)
        if p.exists():
            return p
    if DEFAULT_DRIVE_ASSET_ROOT.exists():
        return DEFAULT_DRIVE_ASSET_ROOT
    return LOCAL_ASSET_ROOT


def resolve_asset_file(rel_or_abs: str, asset_root: Optional[Path] = None) -> Path:
    """Resolve a path relative to active asset_root, repo root, or repo assets/ fallback."""
    p = Path(rel_or_abs)
    if p.is_absolute() and p.exists():
        return p

    root = asset_root or resolve_asset_root()
    clean_rel = str(rel_or_abs)
    if clean_rel.startswith("assets/"):
        clean_rel_sub = clean_rel[len("assets/"):]
    else:
        clean_rel_sub = clean_rel

    candidates = [
        root / clean_rel_sub,
        root / clean_rel,
        REPO_ROOT / clean_rel,
        LOCAL_ASSET_ROOT / clean_rel_sub,
    ]
    for cand in candidates:
        if cand.exists():
            return cand
    return candidates[0]


def load_manifest(
    manifest_path: Optional[Union[str, Path]] = None,
    asset_root: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Load asset_manifest.json from explicit path, active asset root, or local assets/."""
    root = resolve_asset_root(asset_root)
    candidates: List[Path] = []
    if manifest_path is not None:
        candidates.append(Path(manifest_path))
    candidates.extend([
        root / "asset_manifest.json",
        LOCAL_ASSET_ROOT / "asset_manifest.json",
    ])
    for cand in candidates:
        if cand.exists():
            return json.loads(cand.read_text(encoding="utf-8"))
    raise FileNotFoundError(f"asset_manifest.json not found in {[str(c) for c in candidates]}")


class AssetLibrary:
    """Auto-discovery interface over asset_manifest.json for Colab story rendering."""

    def __init__(self, manifest: Dict[str, Any], asset_root: Optional[Path] = None):
        self.manifest = manifest
        self.asset_root = asset_root or resolve_asset_root()
        self.by_id: Dict[str, Dict[str, Any]] = {}
        self.by_category: Dict[str, List[Dict[str, Any]]] = {}
        for cat, items in manifest.get("categories", {}).items():
            self.by_category[cat] = items
            for item in items:
                self.by_id[item["id"]] = item

    @classmethod
    def auto_discover(
        cls,
        manifest_path: Optional[Union[str, Path]] = None,
        asset_root: Optional[Union[str, Path]] = None,
    ) -> "AssetLibrary":
        root = resolve_asset_root(asset_root)
        manifest = load_manifest(manifest_path=manifest_path, asset_root=root)
        return cls(manifest=manifest, asset_root=root)

    def get(self, asset_id: str) -> Optional[Dict[str, Any]]:
        return self.by_id.get(asset_id)

    def pick(
        self,
        category: str,
        tags: Optional[List[str]] = None,
        index: int = 0,
        require_ready: bool = False,
    ) -> Optional[Dict[str, Any]]:
        """Automatically select an asset from a category matching optional tags."""
        items = self.by_category.get(category, [])
        if require_ready:
            items = [it for it in items if it.get("ready", True)]
        if not items:
            return None
        if tags:
            tag_set = {t.lower() for t in tags}
            scored = sorted(
                items,
                key=lambda it: len(tag_set & {t.lower() for t in it.get("tags", [])}),
                reverse=True,
            )
            if len(tag_set & {t.lower() for t in scored[0].get("tags", [])}) > 0:
                return scored[0]
        return items[index % len(items)]

    def resolve_path(self, item_or_path: Union[str, Dict[str, Any]]) -> Path:
        if isinstance(item_or_path, dict):
            raw = item_or_path.get("path") or item_or_path.get("filename", "")
        else:
            item = self.get(item_or_path)
            raw = (item.get("path") or item.get("filename", "")) if item else item_or_path
        return resolve_asset_file(raw, asset_root=self.asset_root)


def load_sprite_atlas(
    atlas_json_path: Union[str, Path],
    asset_root: Optional[Path] = None,
) -> Tuple[Image.Image, Dict[str, Any]]:
    """Load a sprite atlas PNG and its JSON metadata."""
    json_p = resolve_asset_file(str(atlas_json_path), asset_root=asset_root)
    meta = json.loads(json_p.read_text(encoding="utf-8"))
    img_ref = meta.get("image")
    if img_ref:
        img_p = resolve_asset_file(img_ref, asset_root=asset_root)
        if not img_p.exists():
            img_p = json_p.with_suffix(".png")
    else:
        img_p = json_p.with_suffix(".png")
    atlas_img = Image.open(img_p).convert("RGBA")
    return atlas_img, meta


POSE_ALIASES = {
    "idle": "stand_idle",
    "stand_idle": "idle",
    "sit": "sit_idle",
    "sit_idle": "sit",
    "blink": "eyes_closed",
    "eyes_closed": "blink",
    "surprised": "shocked",
    "shocked": "surprised",
    "walk": "walk_1",
    "closed": "stand_idle",
}


def crop_atlas_frame(
    atlas_img: Image.Image,
    atlas_meta: Dict[str, Any],
    frame_name: str,
) -> Tuple[Image.Image, Tuple[float, float]]:
    """Crop a single frame from a sprite atlas and return (RGBA frame, (pivot_x, pivot_y))."""
    frames = atlas_meta.get("frames", {})
    if frame_name not in frames:
        alias = POSE_ALIASES.get(frame_name)
        if alias and alias in frames:
            frame_name = alias
        elif "stand_idle" in frames:
            frame_name = "stand_idle"
        elif "idle" in frames:
            frame_name = "idle"
        else:
            frame_name = next(iter(frames))
    info = frames[frame_name]
    x, y, w, h = int(info["x"]), int(info["y"]), int(info["w"]), int(info["h"])
    cropped = atlas_img.crop((x, y, x + w, y + h))
    pivot = info.get("pivot") or atlas_meta.get("pivot") or {"x": 0.5, "y": 1.0}
    return cropped, (float(pivot.get("x", 0.5)), float(pivot.get("y", 1.0)))

# --- Master Asset Catalog Resolver ---
def load_master_manifest(
    manifest_path: Optional[Union[str, Path]] = None,
    asset_root: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Load assets_manifest.json from explicit path, active asset_root, assets/, or repo root."""
    root = resolve_asset_root(asset_root)
    candidates: List[Path] = []
    if manifest_path is not None:
        candidates.append(Path(manifest_path))
    candidates.extend([
        root / "assets_manifest.json",
        LOCAL_ASSET_ROOT / "assets_manifest.json",
        REPO_ROOT / "assets_manifest.json",
    ])
    for cand in candidates:
        if cand.exists():
            return json.loads(cand.read_text(encoding="utf-8"))
    raise FileNotFoundError(f"assets_manifest.json not found in {[str(c) for c in candidates]}")


_ROLE_KEYWORDS = {
    "hero": ["villager", "young_man", "casual", "hero", "man", "sam", "boy"],
    "heroine": ["woman", "girl", "saree", "heroine", "riya", "rekha", "queen", "princess"],
    "woman": ["woman", "female", "saree", "riya", "rekha", "mother", "girl"],
    "girl": ["girl", "riya", "princess", "female"],
    "man": ["man", "male", "villager", "sam", "ratan", "soldier"],
    "boy": ["boy", "teen", "ratan", "sam_shorts"],
    "villain": ["tantrik", "baba", "horror", "witch", "scary", "seth"],
    "witch": ["witch", "chudail", "horror", "scary"],
    "ghost": ["witch", "chudail", "horror", "zombie"],
    "tantrik": ["tantrik", "baba", "sage", "elder"],
    "elder": ["elder", "queen", "tantrik", "old", "mother"],
    "police": ["soldier", "guard", "police", "officer"],
    "soldier": ["soldier", "guard", "officer"],
    "farmer": ["villager", "farmer", "man", "poppy", "beekeeper"],
    "narrator": ["elder", "sage", "villager", "man"],
}

_MOOD_KEYWORDS = {
    "train": ["train", "railway", "interior", "coach"],
    "horror": ["night", "horror", "dark", "halloween", "haunted", "spooky", "ghost"],
    "night": ["night", "moon", "dark", "evening", "halloween"],
    "village": ["village", "rural", "panchayat", "morning", "house", "farm"],
    "forest": ["forest", "jungle", "tree", "woods", "nature"],
    "mountain": ["mountain", "hill", "peak", "valley"],
    "sunset": ["sunset", "dusk", "evening", "golden"],
    "market": ["market", "town", "bazaar", "street", "city"],
    "house": ["house", "interior", "room", "kitchen", "cozy", "indoor"],
    "river": ["river", "lake", "water", "seaside", "nature"],
}


def get_style_group(item: Dict[str, Any]) -> str:
    """Classify asset into strict art-style group (indian_2d_saral vs cc0_game_toon) to prevent style clash."""
    sg = str(item.get("style_group", "")).strip()
    if sg:
        return sg
    blob = " ".join([
        str(item.get("id", "")),
        str(item.get("layout", "")),
        str(item.get("source", "")),
        str(item.get("path", "")),
    ]).lower()
    if "saral" in blob or "indian" in blob:
        return "indian_2d_saral"
    if any(k in blob for k in ("kenney", "rgs", "spriteai")):
        return "cc0_game_toon"
    return "painted_2d"


def resolve_asset(
    role: str,
    scene_mood: str = "",
    category: str = "characters",
    manifest_path: Optional[Union[str, Path]] = None,
    asset_root: Optional[Union[str, Path]] = None,
    index: int = 0,
    style_group: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Smart resolver over assets_manifest.json matching role, tags, gender/age, and scene mood.

    Prioritizes Indian modular characters (Saral Toons) before CC0 fallbacks when role is Indian/cartoon.
    """
    manifest = load_master_manifest(manifest_path=manifest_path, asset_root=asset_root)
    cat_key = category.lower()
    if cat_key in ("character", "characters", "characters_modular", "male_characters", "female_characters"):
        items = manifest.get("characters", [])
    elif cat_key in ("animation", "animations", "animations_walk_run", "walk", "run"):
        items = manifest.get("animations", [])
    elif cat_key in ("background", "backgrounds", "backgrounds_2d", "bg"):
        items = manifest.get("backgrounds", [])
    else:
        items = manifest.get(cat_key, [])

    if style_group and cat_key in ("character", "characters", "characters_modular", "male_characters", "female_characters", "animation", "animations", "animations_walk_run", "walk", "run"):
        filtered = [it for it in items if get_style_group(it) == style_group]
        if filtered:
            items = filtered
    if not items:
        return None

    role_l = (role or "").lower().strip()
    mood_l = (scene_mood or "").lower().strip()
    tokens = set(t for t in (role_l + " " + mood_l).replace("_", " ").replace("-", " ").split() if t)
    for key, extra in _ROLE_KEYWORDS.items():
        if key in role_l:
            tokens.update(extra)
    for key, extra in _MOOD_KEYWORDS.items():
        if key in role_l or key in mood_l:
            tokens.update(extra)

    def _score(item: Dict[str, Any]) -> Tuple[int, int, int]:
        blob = " ".join([
            str(item.get("id", "")),
            str(item.get("name", "")),
            str(item.get("gender", "")),
            str(item.get("genre", "")),
            " ".join(item.get("role_tags", [])),
            " ".join(item.get("tags", [])),
        ]).lower().replace("_", " ").replace("-", " ")
        blob_words = set(blob.split())
        exact = len(tokens & blob_words)
        substr = sum(1 for tk in tokens if tk in blob)
        indian_bonus = 2 if ("indian" in blob or "saral" in str(item.get("layout", ""))) and "horror" not in blob_words else 0
        if "horror" in tokens or "witch" in tokens or "tantrik" in tokens:
            indian_bonus = 2 if "saral" in str(item.get("layout", "")) else 0
        # Prefer base characters before remixes when scores tie
        base_bonus = 1 if not item.get("is_remix", False) else 0
        return (exact * 3 + substr + indian_bonus, base_bonus, -int(item.get("sort_order", 0)))

    ranked = sorted(items, key=_score, reverse=True)
    if _score(ranked[0])[0] > 0:
        return ranked[0]
    return ranked[index % len(ranked)]

