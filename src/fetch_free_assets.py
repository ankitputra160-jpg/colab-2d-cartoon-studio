#!/usr/bin/env python3
"""Automated Legal Free & CC0 2D Asset Downloader, Assembler, Alpha Cleaner & Manifest Builder.

STRICT LEGAL POLICY:
- Uses ONLY verified free/CC0 sources: Saral Toons FREE posts (never Pro), Kenney.nl CC0,
  RGS_Dev CC0, SpriteAI.io CC0 1.0, OpenGameArt CC0, and starter repo painted plates.
- NEVER downloads, scrapes, or references chromatoons.com or paywalled/Pro packs.
"""

import argparse
import io
import json
import os
import re
import shutil
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in os.sys.path:
    os.sys.path.insert(0, str(REPO_ROOT / "src"))

import clean_alpha as calpha
import outfit_swap as oswap

BANNED_DOMAINS = ("chromatoons.com",)
HEADERS = {
    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
}

SARAL_FREE_CHARACTERS: List[Dict[str, Any]] = [
    {
        "id": "saral_sam_pant",
        "name": "Sam (Young Man in Pants)",
        "gender": "male",
        "age": "young_adult",
        "genre": "indian_village_modern",
        "role_tags": ["hero", "young_man", "villager", "traveler", "man", "sam", "indian"],
        "url": "https://saraltoons.com/wp-content/uploads/2024/01/saminpent_animation_file.png",
        "page": "https://saraltoons.com/characters/man/sam-in-pant/",
        "probe_names": ["saral_sam_pant.png", "saral_sam.png"],
    },
    {
        "id": "saral_sam_shorts",
        "name": "Sam (Casual Shorts)",
        "gender": "male",
        "age": "teen",
        "genre": "indian_casual",
        "role_tags": ["boy", "teen", "hero", "brother", "friend", "man", "indian"],
        "url": "https://saraltoons.com/wp-content/uploads/2024/01/sam_animation_file.png",
        "page": "https://saraltoons.com/author/jayantpaliwalgmail-com/",
        "probe_names": ["saral_sam_shorts.png"],
    },
    {
        "id": "saral_ratan_shorts",
        "name": "Ratan (Village Boy in Shorts)",
        "gender": "male",
        "age": "child",
        "genre": "indian_village",
        "role_tags": ["boy", "kid", "student", "son", "villager", "ratan", "indian"],
        "url": "https://saraltoons.com/wp-content/uploads/2025/04/ratan_animation_file_new_image.png",
        "page": "https://saraltoons.com/author/jayantpaliwalgmail-com/",
        "probe_names": ["saral_ratan_shorts.png"],
    },
    {
        "id": "saral_riya",
        "name": "Riya (Indian Girl / Young Woman)",
        "gender": "female",
        "age": "young_adult",
        "genre": "indian_village_modern",
        "role_tags": ["heroine", "girl", "woman", "sister", "student", "riya", "indian"],
        "url": "https://saraltoons.com/wp-content/uploads/2025/03/673557ff-8284-441b-8a2e-964cdd179f14.png",
        "page": "https://saraltoons.com/author/jayantpaliwalgmail-com/",
        "probe_names": ["saral_riya.png"],
    },
    {
        "id": "saral_rekha",
        "name": "Rekha (Indian Woman in Saree)",
        "gender": "female",
        "age": "adult",
        "genre": "indian_village_traditional",
        "role_tags": ["woman", "mother", "saree", "wife", "villager", "rekha", "indian"],
        "url": "https://saraltoons.com/wp-content/uploads/2025/04/7dbb3438-6637-4e63-a085-7657ad486482.png",
        "page": "https://saraltoons.com/author/jayantpaliwalgmail-com/",
        "probe_names": ["saral_rekha.png"],
    },
    {
        "id": "saral_soldier",
        "name": "Veer (Indian Soldier / Guard)",
        "gender": "male",
        "age": "adult",
        "genre": "indian_action_authority",
        "role_tags": ["soldier", "police", "guard", "officer", "man", "hero", "indian"],
        "url": "https://saraltoons.com/wp-content/uploads/2025/04/soldier_animation_file-1.png",
        "page": "https://saraltoons.com/author/jayantpaliwalgmail-com/",
        "probe_names": ["saral_soldier.png"],
    },
    {
        "id": "saral_princess",
        "name": "Rajkumari (Indian Princess / Festive)",
        "gender": "female",
        "age": "young_adult",
        "genre": "indian_royal_folktale",
        "role_tags": ["princess", "heroine", "woman", "bride", "royal", "folktale", "indian"],
        "url": "https://saraltoons.com/wp-content/uploads/2025/04/princess_animation_file-1.png",
        "page": "https://saraltoons.com/author/jayantpaliwalgmail-com/",
        "probe_names": ["saral_princess.png"],
    },
    {
        "id": "saral_indian_queen",
        "name": "Maharani (Indian Queen / Noblewoman)",
        "gender": "female",
        "age": "adult",
        "genre": "indian_royal_folktale",
        "role_tags": ["queen", "elder", "woman", "mother", "noble", "royal", "indian"],
        "url": "https://saraltoons.com/wp-content/uploads/2025/04/Indian-queen-with-prop-hand.png",
        "page": "https://saraltoons.com/author/jayantpaliwalgmail-com/",
        "probe_names": ["saral_indian_queen.png"],
    },
    {
        "id": "saral_witch_hat",
        "name": "Chudail (Horror Witch with Hat)",
        "gender": "female",
        "age": "ageless",
        "genre": "indian_horror_mystery",
        "role_tags": ["witch", "chudail", "ghost", "villain", "horror", "scary", "indian"],
        "url": "https://saraltoons.com/wp-content/uploads/2025/05/witch_animation_file_with_hat.png",
        "page": "https://saraltoons.com/author/jayantpaliwalgmail-com/",
        "probe_names": ["saral_witch.png"],
    },
    {
        "id": "saral_witch_no_hat",
        "name": "Pretani (Horror Witch)",
        "gender": "female",
        "age": "ageless",
        "genre": "indian_horror_mystery",
        "role_tags": ["witch", "chudail", "ghost", "villain", "horror", "night", "indian"],
        "url": "https://saraltoons.com/wp-content/uploads/2025/05/witch_animation_file_without_hat.png",
        "page": "https://saraltoons.com/author/jayantpaliwalgmail-com/",
        "probe_names": [],
    },
    {
        "id": "saral_indian_tantrik",
        "name": "Tantrik Baba (Mystic Sage / Elder)",
        "gender": "male",
        "age": "elder",
        "genre": "indian_horror_folktale",
        "role_tags": ["tantrik", "baba", "elder", "sage", "villain", "mystic", "indian"],
        "url": "https://saraltoons.com/wp-content/uploads/2025/05/58808463-2b6b-4e6f-8cbe-3608f2283031.png",
        "page": "https://saraltoons.com/author/jayantpaliwalgmail-com/",
        "probe_names": ["saral_indian_tantrik.png"],
    },
]


def _assert_legal_url(url: str) -> None:
    """Block prohibited domains such as chromatoons.com."""
    low = url.lower()
    for banned in BANNED_DOMAINS:
        if banned in low:
            raise ValueError(f"Blocked forbidden domain in URL: {url}")


def _find_probe_file(names: List[str]) -> Optional[Path]:
    """Reuse pre-probed temporary archive if available."""
    probe_dir = Path(tempfile.gettempdir()) / "asset_probe"
    for n in names:
        cand = probe_dir / n
        if cand.exists() and cand.stat().st_size > 1000:
            return cand
    return None


def _download_cached(
    url: str,
    dest_name: str,
    cache_dir: Path,
    referer: Optional[str] = None,
    probe_names: Optional[List[str]] = None,
) -> Path:
    """Download URL into cache_dir with legal domain enforcement and cache reuse."""
    _assert_legal_url(url)
    cache_dir.mkdir(parents=True, exist_ok=True)
    dest = cache_dir / dest_name
    if dest.exists() and dest.stat().st_size > 1000:
        return dest
    if probe_names:
        pf = _find_probe_file(probe_names)
        if pf is not None:
            shutil.copy2(pf, dest)
            return dest
    req_headers = dict(HEADERS)
    if referer:
        req_headers["Referer"] = referer
    last_exc = None
    for attempt in range(4):
        try:
            if attempt > 0:
                time.sleep(2.5 * attempt)
            req = urllib.request.Request(url, headers=req_headers)
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = resp.read()
            dest.write_bytes(data)
            return dest
        except urllib.error.HTTPError as exc:
            last_exc = exc
            if exc.code in (429, 502, 503, 504):
                continue
            raise
        except Exception as exc:
            last_exc = exc
            continue
    raise RuntimeError(f"Failed downloading {url}: {last_exc}")


def _download_kenney_zip(slug: str, dest_name: str, cache_dir: Path) -> Path:
    """Resolve Kenney CC0 download link via data-download-id endpoint with required Referer."""
    page_url = f"https://kenney.nl/assets/{slug}"
    dest = cache_dir / dest_name
    if dest.exists() and dest.stat().st_size > 10000:
        return dest
    pf = _find_probe_file([dest_name])
    if pf is not None:
        shutil.copy2(pf, dest)
        return dest
    html = urllib.request.urlopen(urllib.request.Request(page_url, headers=HEADERS), timeout=30).read().decode("utf-8", errors="ignore")
    m_id = re.search(r'data-download-id=["\']([^"\']+)["\']', html)
    if m_id:
        dl_api = f"https://kenney.nl/download-link/{m_id.group(1)}"
        raw = urllib.request.urlopen(
            urllib.request.Request(dl_api, headers={**HEADERS, "Referer": page_url}), timeout=30
        ).read().decode("utf-8")
        dl_url = json.loads(raw)["url"]
        return _download_cached(dl_url, dest_name, cache_dir, referer=page_url)
    m = re.search(r'href="(https://kenney\.nl/media/pages/assets/[^"]+?/download-link/[^"]+)"', html) or re.search(r'href="([^"]*download-link[^"]+)"', html)
    if not m:
        raise RuntimeError(f"Could not find CC0 download link on {page_url}")
    dl_url = urllib.parse.urljoin(page_url, m.group(1))
    return _download_cached(dl_url, dest_name, cache_dir, referer=page_url)


def _download_rgs_zip(cache_dir: Path) -> Path:
    """Resolve RGS_Dev CC0 Itch.io download URL cleanly."""
    dest_name = "rgs_dev.zip"
    dest = cache_dir / dest_name
    if dest.exists() and dest.stat().st_size > 100000:
        return dest
    pf = _find_probe_file([dest_name])
    if pf is not None:
        shutil.copy2(pf, dest)
        return dest
    page = "https://rgsdev.itch.io/free-cc0-modular-animated-vector-characters-2d"
    html = urllib.request.urlopen(urllib.request.Request(page, headers=HEADERS), timeout=30).read().decode("utf-8", errors="ignore")
    upload_ids = re.findall(r'data-upload_id="(\d+)"', html) or ["6387499"]
    dl_req = urllib.request.Request(
        f"{page}/file/{upload_ids[0]}",
        data=b"",
        headers={**HEADERS, "Referer": page},
    )
    payload = json.loads(urllib.request.urlopen(dl_req, timeout=30).read().decode("utf-8"))
    return _download_cached(payload["url"], dest_name, cache_dir, referer=page)


def _resize_cover_16x9(im: Image.Image, target_size: Tuple[int, int] = (1920, 1080)) -> Image.Image:
    """Resize/crop a background illustration smoothly to crisp 1920x1080 RGB."""
    tw, th = target_size
    rgb = im.convert("RGB")
    scale = max(tw / max(rgb.width, 1), th / max(rgb.height, 1))
    nw, nh = max(tw, int(round(rgb.width * scale))), max(th, int(round(rgb.height * scale)))
    resized = rgb.resize((nw, nh), Image.Resampling.LANCZOS)
    x0 = (nw - tw) // 2
    y0 = (nh - th) // 2
    return resized.crop((x0, y0, x0 + tw, y0 + th))


def _standardize_saral_png(src_path: Path, out_path: Path) -> None:
    """Normalize Saral Toons sheet to 2048x2048 halo-free RGBA PNG."""
    if out_path.exists() and out_path.stat().st_size > 10000:
        return
    with Image.open(src_path) as im:
        rgba = im.convert("RGBA")
        if rgba.size != (2048, 2048):
            rgba = rgba.resize((2048, 2048), Image.Resampling.LANCZOS)
        rgba = calpha.clean_rgba_alpha(rgba)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        rgba.save(out_path, format="PNG")


def _create_horizontal_strip_atlas(
    frames: List[Image.Image],
    out_png: Path,
    out_json: Path,
    fps: int = 12,
    frame_h: int = 360,
) -> Dict[str, Any]:
    """Pack RGBA animation sequence into horizontal strip aligned on bottom foot baseline."""
    cleaned = [calpha.clean_rgba_alpha(f.convert("RGBA")) for f in frames]
    bboxes = [f.getbbox() for f in cleaned if f.getbbox() is not None]
    if not bboxes:
        raise ValueError("Empty frames supplied to strip builder")
    max_w = max(b[2] - b[0] for b in bboxes)
    max_h = max(b[3] - b[1] for b in bboxes)
    scale = frame_h / float(max(max_h, 1))
    cell_w = max(64, int(round(max_w * scale)) + 24)
    cell_h = frame_h + 16

    strip = Image.new("RGBA", (cell_w * len(cleaned), cell_h), (0, 0, 0, 0))
    atlas_frames: Dict[str, Any] = {}
    for i, fr in enumerate(cleaned):
        b = fr.getbbox()
        if not b:
            continue
        cropped = fr.crop(b)
        nw = max(4, int(round(cropped.width * scale)))
        nh = max(4, int(round(cropped.height * scale)))
        resized = cropped.resize((nw, nh), Image.Resampling.LANCZOS)
        ox = i * cell_w + (cell_w - nw) // 2
        oy = cell_h - nh - 4
        strip.alpha_composite(resized, (ox, oy))
        atlas_frames[f"frame_{i:02d}"] = {"x": i * cell_w, "y": 0, "w": cell_w, "h": cell_h}

    out_png.parent.mkdir(parents=True, exist_ok=True)
    strip.save(out_png, format="PNG")
    meta = {
        "image": out_png.name,
        "fps": fps,
        "pivot": {"x": 0.5, "y": 1.0},
        "frame_size": [cell_w, cell_h],
        "frame_count": len(cleaned),
        "frames": atlas_frames,
    }
    out_json.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def fetch_and_build_all(
    asset_root: Optional[Path] = None,
    clean_alpha_pass: bool = True,
) -> Dict[str, Any]:
    """Download free/CC0 assets, assemble >=100 characters, build walk/run strips & BGs, write manifest + CREDITS.txt."""
    root = Path(asset_root) if asset_root else (REPO_ROOT / "assets")
    cache_dir = root / ".cache"
    chars_dir = root / "characters_modular"
    anims_dir = root / "animations_walk_run"
    bgs_dir = root / "backgrounds_2d"
    for d in (cache_dir, chars_dir, anims_dir, bgs_dir):
        d.mkdir(parents=True, exist_ok=True)

    layouts = json.loads((REPO_ROOT / "configs" / "rig_layouts.json").read_text(encoding="utf-8"))["layouts"]
    saral_regions = {k: tuple(v) for k, v in layouts["saral_standard_v1"]["regions"].items()}
    kenney_regions = {k: tuple(v) for k, v in layouts["kenney_modular_v1"]["regions"].items()}
    rgs_regions = dict(kenney_regions)

    characters_meta: List[Dict[str, Any]] = []
    animations_meta: List[Dict[str, Any]] = []
    backgrounds_meta: List[Dict[str, Any]] = []
    credits_lines: List[str] = [
        "COLAB 2D CARTOON STUDIO - LEGAL ASSET CREDITS & LICENSES",
        "========================================================",
        "Strictly ZERO assets from chromatoons.com or Pro/paid packs.",
        "",
        "## 1. Saral Toons - FREE Tier Only (Commercial YouTube Video Use Allowed; No PNG File Resale)",
    ]

    # 1. SARAL TOONS FREE INDIAN CHARACTERS (11 base + 39 remixes = 50)
    print("[1/6] Fetching Saral Toons FREE Indian modular characters...")
    saral_sheets: Dict[str, Image.Image] = {}
    saral_info_map: Dict[str, Dict[str, Any]] = {}
    consecutive_fail = 0
    for idx, item in enumerate(SARAL_FREE_CHARACTERS):
        cid = item["id"]
        out_png = chars_dir / f"{cid}.png"
        if not out_png.exists():
            if consecutive_fail >= 2:
                break
            try:
                raw_p = _download_cached(item["url"], f"{cid}_raw.png", cache_dir, referer=item["page"], probe_names=item["probe_names"])
                _standardize_saral_png(raw_p, out_png)
                consecutive_fail = 0
            except Exception as exc:
                consecutive_fail += 1
                print(f"  [WARN] {cid} download skipped ({exc}); using fallback variant if needed")
                continue
        saral_sheets[cid] = Image.open(out_png).convert("RGBA")
        saral_info_map[cid] = item
        characters_meta.append({
            "id": cid,
            "name": item["name"],
            "gender": item["gender"],
            "age": item["age"],
            "genre": item["genre"],
            "role_tags": item["role_tags"],
            "layout": "saral_standard_v1",
            "path": f"characters_modular/{cid}.png",
            "source": "Saral Toons (FREE Tier)",
            "source_url": item["page"],
            "license": "Free for commercial YouTube & client videos (no PNG redistribution)",
            "is_remix": False,
            "sort_order": idx,
        })
        credits_lines.append(f"- {cid}: {item['name']} -> {item['page']}")

    saral_remix_specs = [
        ("saral_raju_potter", "saral_sam_pant", "saral_sam_pant", "terracotta_potter", "Raju (Potter in Terracotta Kurta)", "male", "young_adult", "indian_village", ["hero", "potter", "villager", "man", "raju", "indian"]),
        ("saral_mohan_farmer", "saral_sam_pant", "saral_sam_pant", "emerald_village", "Mohan (Village Farmer)", "male", "adult", "indian_village", ["farmer", "villager", "man", "friend", "indian"]),
        ("saral_arjun_traveler", "saral_sam_pant", "saral_sam_pant", "royal_indigo", "Arjun (Train Traveler)", "male", "young_adult", "indian_modern", ["hero", "traveler", "train", "man", "indian"]),
        ("saral_rohit_shopkeeper", "saral_sam_pant", "saral_sam_pant", "mustard_harvest", "Rohit (Village Shopkeeper)", "male", "adult", "indian_village", ["shopkeeper", "man", "villager", "indian"]),
        ("saral_kabir_teacher", "saral_sam_pant", "saral_sam_pant", "maroon_elder", "Master Kabir (School Teacher)", "male", "adult", "indian_town", ["teacher", "man", "sage", "indian"]),
        ("saral_sonu_boy", "saral_ratan_shorts", "saral_ratan_shorts", "saffron_festive", "Sonu (Village Boy in Saffron)", "male", "child", "indian_village", ["boy", "kid", "son", "student", "indian"]),
        ("saral_chintu_student", "saral_ratan_shorts", "saral_ratan_shorts", "sky_school", "Chintu (School Boy)", "male", "child", "indian_town", ["boy", "student", "kid", "indian"]),
        ("saral_babloo_friend", "saral_sam_shorts", "saral_sam_shorts", "teal_monsoon", "Babloo (Teen Friend)", "male", "teen", "indian_casual", ["boy", "teen", "friend", "man", "indian"]),
        ("saral_aman_modern", "saral_sam_shorts", "saral_sam_shorts", "crimson_mela", "Aman (Teen Boy)", "male", "teen", "indian_casual", ["boy", "teen", "brother", "indian"]),
        ("saral_vikram_casual", "saral_sam_shorts", "saral_sam_pant", "olive_forest", "Vikram (Forest Ranger / Man)", "male", "young_adult", "indian_village", ["man", "forest", "hero", "indian"]),
        ("saral_kiran_boy", "saral_ratan_shorts", "saral_sam_pant", "royal_indigo", "Kiran (Young Man)", "male", "young_adult", "indian_village", ["man", "villager", "student", "indian"]),
        ("saral_inspector_rathore", "saral_soldier", "saral_soldier", "royal_indigo", "Inspector Rathore (Police)", "male", "adult", "indian_authority", ["police", "inspector", "officer", "man", "indian"]),
        ("saral_guard_dev", "saral_soldier", "saral_soldier", "olive_forest", "Guard Dev (Forest/Train Guard)", "male", "adult", "indian_authority", ["guard", "soldier", "officer", "man", "indian"]),
        ("saral_hawaldar_ram", "saral_sam_pant", "saral_soldier", "terracotta_potter", "Hawaldar Ram (Village Guard)", "male", "adult", "indian_authority", ["guard", "police", "man", "villager", "indian"]),
        ("saral_seth_ji", "saral_indian_tantrik", "saral_sam_pant", "mustard_harvest", "Seth Ji (Wealthy Merchant)", "male", "elder", "indian_village", ["seth", "merchant", "elder", "villain", "man", "indian"]),
        ("saral_pandit_sharma", "saral_indian_tantrik", "saral_sam_pant", "saffron_festive", "Pandit Sharma (Village Elder)", "male", "elder", "indian_village", ["elder", "sage", "narrator", "man", "indian"]),
        ("saral_baba_forest", "saral_indian_tantrik", "saral_indian_tantrik", "maroon_elder", "Kala Baba (Dark Tantrik)", "male", "elder", "indian_horror", ["tantrik", "villain", "horror", "elder", "indian"]),
        ("saral_sadhu_sage", "saral_indian_tantrik", "saral_indian_tantrik", "saffron_festive", "Rishi Baba (Kind Sage)", "male", "elder", "indian_folktale", ["sage", "elder", "good", "man", "indian"]),
        ("saral_meera_saree", "saral_rekha", "saral_rekha", "teal_monsoon", "Meera (Village Woman in Teal Saree)", "female", "adult", "indian_village", ["heroine", "woman", "saree", "meera", "indian"]),
        ("saral_kavita_saree", "saral_rekha", "saral_rekha", "crimson_mela", "Kavita (Woman in Crimson Saree)", "female", "adult", "indian_village", ["woman", "mother", "saree", "villager", "indian"]),
        ("saral_lakshmi_saree", "saral_rekha", "saral_rekha", "saffron_festive", "Lakshmi (Woman in Festive Saree)", "female", "adult", "indian_village", ["woman", "saree", "festive", "mother", "indian"]),
        ("saral_sita_saree", "saral_rekha", "saral_rekha", "emerald_village", "Sita (Village Mother in Green)", "female", "adult", "indian_village", ["woman", "mother", "saree", "indian"]),
        ("saral_geeta_saree", "saral_rekha", "saral_rekha", "royal_indigo", "Geeta (Woman in Indigo Saree)", "female", "adult", "indian_town", ["woman", "teacher", "saree", "indian"]),
        ("saral_anita_woman", "saral_riya", "saral_riya", "magenta_silk", "Anita (Young Woman in Pink)", "female", "young_adult", "indian_modern", ["woman", "girl", "heroine", "sister", "indian"]),
        ("saral_pooja_girl", "saral_riya", "saral_riya", "sky_school", "Pooja (College Girl)", "female", "young_adult", "indian_modern", ["girl", "student", "woman", "indian"]),
        ("saral_neha_traveler", "saral_riya", "saral_riya", "emerald_village", "Neha (Girl Traveler)", "female", "young_adult", "indian_modern", ["girl", "traveler", "woman", "indian"]),
        ("saral_radha_saree", "saral_riya", "saral_rekha", "crimson_mela", "Radha (Young Bride in Red Saree)", "female", "young_adult", "indian_village", ["woman", "saree", "bride", "heroine", "indian"]),
        ("saral_priya_saree", "saral_riya", "saral_rekha", "mustard_harvest", "Priya (Girl in Yellow Saree)", "female", "young_adult", "indian_village", ["woman", "girl", "saree", "indian"]),
        ("saral_divya_royal", "saral_princess", "saral_princess", "teal_monsoon", "Divya (Princess in Peacock Gown)", "female", "young_adult", "indian_royal", ["princess", "royal", "girl", "heroine", "indian"]),
        ("saral_tara_royal", "saral_princess", "saral_princess", "crimson_mela", "Tara (Royal Maiden in Red)", "female", "young_adult", "indian_royal", ["princess", "royal", "woman", "indian"]),
        ("saral_rani_dadi", "saral_indian_queen", "saral_rekha", "maroon_elder", "Rani Dadi (Grandmother in Maroon)", "female", "elder", "indian_village", ["elder", "grandmother", "woman", "saree", "indian"]),
        ("saral_maharani_gold", "saral_indian_queen", "saral_indian_queen", "mustard_harvest", "Rajmata (Queen in Gold)", "female", "elder", "indian_royal", ["queen", "elder", "royal", "woman", "indian"]),
        ("saral_chudail_train", "saral_witch_hat", "saral_witch_hat", "crimson_mela", "Bhel Puri Chudail (Red Horror Witch)", "female", "ageless", "indian_horror", ["chudail", "witch", "horror", "ghost", "villain", "indian"]),
        ("saral_chudail_night", "saral_witch_no_hat", "saral_witch_no_hat", "plum_night", "Raat Ki Chudail (Night Ghost)", "female", "ageless", "indian_horror", ["chudail", "witch", "horror", "ghost", "night", "indian"]),
        ("saral_chudail_saree", "saral_witch_no_hat", "saral_rekha", "plum_night", "Saree Wali Chudail (Village Ghost)", "female", "ageless", "indian_horror", ["chudail", "horror", "ghost", "saree", "villain", "indian"]),
        ("saral_maya_village", "saral_rekha", "saral_princess", "emerald_village", "Maya (Village Dancer / Festive)", "female", "adult", "indian_folktale", ["woman", "festive", "folktale", "indian"]),
        ("saral_gopal_seth", "saral_ratan_shorts", "saral_sam_pant", "saffron_festive", "Gopal (Village Youth)", "male", "young_adult", "indian_village", ["man", "hero", "villager", "indian"]),
        ("saral_hari_farmer", "saral_sam_shorts", "saral_sam_pant", "terracotta_potter", "Hari (Farmer Youth)", "male", "young_adult", "indian_village", ["farmer", "man", "villager", "indian"]),
        ("saral_sunita_teacher", "saral_rekha", "saral_riya", "sky_school", "Sunita Madam (School Teacher)", "female", "adult", "indian_town", ["teacher", "woman", "school", "indian"]),
    ]
    any_saral_key = next(iter(saral_sheets.keys()), None)
    for ridx, (new_id, h_id, b_id, pal, name, gender, age, genre, tags) in enumerate(saral_remix_specs if any_saral_key else []):
        out_png = chars_dir / f"{new_id}.png"
        h_key = h_id if h_id in saral_sheets else any_saral_key
        b_key = b_id if b_id in saral_sheets else any_saral_key
        if not out_png.exists():
            mixed = oswap.mix_saral_characters(saral_sheets[h_key], saral_sheets[b_key], saral_regions, palette_name=pal)
            mixed.save(out_png, format="PNG")
        characters_meta.append({
            "id": new_id,
            "name": name,
            "gender": gender,
            "age": age,
            "genre": genre,
            "role_tags": tags,
            "layout": "saral_standard_v1",
            "path": f"characters_modular/{new_id}.png",
            "source": "Saral Toons (FREE Remix)",
            "source_url": saral_info_map.get(h_key, saral_info_map["saral_sam_pant"])["page"],
            "license": "Free for commercial YouTube & client videos (skin-safe variant)",
            "is_remix": True,
            "sort_order": 100 + ridx,
        })

    # 2. KENNEY TOON CHARACTERS 1 (CC0) -> 10 modular chars + 6 walk/run strips
    print("[2/6] Fetching Kenney Toon Characters 1 & Modular Characters (CC0)...")
    toon_zip_p = _download_kenney_zip("toon-characters-1", "kenney_toon-characters-1.zip", cache_dir)
    mod_zip_p = _download_kenney_zip("modular-characters", "kenney_modular-characters.zip", cache_dir)
    credits_lines.extend([
        "",
        "## 2. Kenney.nl (100% CC0 Public Domain)",
        "- Toon Characters 1: https://kenney.nl/assets/toon-characters-1",
        "- Modular Characters: https://kenney.nl/assets/modular-characters",
    ])

    with zipfile.ZipFile(mod_zip_p) as zmod:
        kenney_mouths = {
            "mouth_idle": Image.open(io.BytesIO(zmod.read("PNG/Face/Mouth/mouth_straight.png"))).convert("RGBA"),
            "mouth_happy": Image.open(io.BytesIO(zmod.read("PNG/Face/Mouth/mouth_happy.png"))).convert("RGBA"),
            "mouth_scared": Image.open(io.BytesIO(zmod.read("PNG/Face/Mouth/mouth_sad.png"))).convert("RGBA"),
            "mouth_angry": Image.open(io.BytesIO(zmod.read("PNG/Face/Mouth/mouth_glad.png"))).convert("RGBA"),
            "mouth_shocked": Image.open(io.BytesIO(zmod.read("PNG/Face/Mouth/mouth_oh.png"))).convert("RGBA"),
        }

        with zipfile.ZipFile(toon_zip_p) as ztoon:
            toon_chars = [
                ("kenney_toon_male_person", "Male person", "male", "adult", "modern_cartoon", ["man", "hero", "modern"]),
                ("kenney_toon_female_person", "Female person", "female", "adult", "modern_cartoon", ["woman", "heroine", "modern"]),
                ("kenney_toon_male_adventurer", "Male adventurer", "male", "adult", "adventure_cartoon", ["man", "adventurer", "hero"]),
                ("kenney_toon_female_adventurer", "Female adventurer", "female", "adult", "adventure_cartoon", ["woman", "adventurer", "heroine"]),
                ("kenney_toon_robot", "Robot", "neutral", "ageless", "scifi_cartoon", ["robot", "comedy"]),
                ("kenney_toon_zombie", "Zombie", "male", "ageless", "horror_cartoon", ["zombie", "horror", "ghost"]),
            ]
            for tidx, (cid, folder, gender, age, genre, tags) in enumerate(toon_chars):
                out_png = chars_dir / f"{cid}.png"
                if not out_png.exists():
                    parts = {
                        "head": Image.open(io.BytesIO(ztoon.read(f"{folder}/PNG/Parts HD/head.png"))).convert("RGBA"),
                        "shirt": Image.open(io.BytesIO(ztoon.read(f"{folder}/PNG/Parts HD/body.png"))).convert("RGBA"),
                        "arm": Image.open(io.BytesIO(ztoon.read(f"{folder}/PNG/Parts HD/arm.png"))).convert("RGBA"),
                        "hand": Image.open(io.BytesIO(ztoon.read(f"{folder}/PNG/Parts HD/hand.png"))).convert("RGBA"),
                        "leg": Image.open(io.BytesIO(ztoon.read(f"{folder}/PNG/Parts HD/leg.png"))).convert("RGBA"),
                        **kenney_mouths,
                    }
                    sheet = oswap.assemble_kenney_character_sheet(parts, kenney_regions)
                    if clean_alpha_pass:
                        sheet = calpha.clean_rgba_alpha(sheet)
                    sheet.save(out_png, format="PNG")
                characters_meta.append({
                    "id": cid,
                    "name": f"Toon {folder}",
                    "gender": gender,
                    "age": age,
                    "genre": genre,
                    "role_tags": tags,
                    "layout": "kenney_modular_v1",
                    "path": f"characters_modular/{cid}.png",
                    "source": "Kenney.nl Toon Characters 1",
                    "source_url": "https://kenney.nl/assets/toon-characters-1",
                    "license": "CC0 1.0 Public Domain",
                    "is_remix": False,
                    "sort_order": 200 + tidx,
                })

                if tidx < 4:
                    pal = ["saffron_festive", "emerald_village", "royal_indigo", "crimson_mela"][tidx]
                    vcid = f"{cid}_{pal}"
                    vout = chars_dir / f"{vcid}.png"
                    if not vout.exists():
                        base_im = Image.open(out_png).convert("RGBA")
                        v_im = oswap.remix_saral_sheet(
                            base_im,
                            kenney_regions,
                            pal,
                            outfit_regions=("body", "upper_arm_L", "forearm_L", "upper_arm_R", "forearm_R", "leg_upper_L", "leg_lower_L", "leg_upper_R", "leg_lower_R"),
                        )
                        if clean_alpha_pass:
                            v_im = calpha.clean_rgba_alpha(v_im)
                        v_im.save(vout, format="PNG")
                    characters_meta.append({
                        "id": vcid,
                        "name": f"Toon {folder} ({pal})",
                        "gender": gender,
                        "age": age,
                        "genre": genre,
                        "role_tags": tags + [pal],
                        "layout": "kenney_modular_v1",
                        "path": f"characters_modular/{vcid}.png",
                        "source": "Kenney.nl Toon Characters 1 (Variant)",
                        "source_url": "https://kenney.nl/assets/toon-characters-1",
                        "license": "CC0 1.0 Public Domain",
                        "is_remix": True,
                        "sort_order": 220 + tidx,
                    })

            strip_specs = [
                ("toon_male_walk", "Male person", "walk", "male", ["walk", "man"]),
                ("toon_male_run", "Male person", "run", "male", ["run", "man"]),
                ("toon_female_walk", "Female person", "walk", "female", ["walk", "woman"]),
                ("toon_female_run", "Female person", "run", "female", ["run", "woman"]),
                ("toon_adventurer_male_walk", "Male adventurer", "walk", "male", ["walk", "adventurer", "man"]),
                ("toon_adventurer_female_walk", "Female adventurer", "walk", "female", ["walk", "adventurer", "woman"]),
            ]
            for sid, folder, kind, gender, tags in strip_specs:
                out_png = anims_dir / f"{sid}.png"
                out_json = anims_dir / f"{sid}.json"
                if not (out_png.exists() and out_json.exists()):
                    prefix = f"{folder}/PNG/Poses HD/"
                    files = sorted([n for n in ztoon.namelist() if n.startswith(prefix) and f"_{kind}" in n and n.endswith(".png")])
                    imgs = [Image.open(io.BytesIO(ztoon.read(fn))).convert("RGBA") for fn in files]
                    if len(imgs) < 4:
                        imgs = imgs * 2
                    _create_horizontal_strip_atlas(imgs, out_png, out_json, fps=10 if kind == "walk" else 14)
                animations_meta.append({
                    "id": sid,
                    "name": f"{folder} {kind.title()} Cycle",
                    "action": kind,
                    "gender": gender,
                    "role_tags": tags,
                    "path": f"animations_walk_run/{sid}.json",
                    "image": f"animations_walk_run/{sid}.png",
                    "source": "Kenney.nl Toon Characters 1",
                    "source_url": "https://kenney.nl/assets/toon-characters-1",
                    "license": "CC0 1.0 Public Domain",
                })

        # 3. KENNEY MODULAR CHARACTERS (CC0) -> 30 Diverse Characters
        print("[3/6] Assembling 30 Kenney Modular Characters (CC0)...")
        def _ls(prefix: str) -> List[str]:
            return sorted([n for n in zmod.namelist() if n.startswith(prefix) and n.endswith(".png")])

        skin_tints = ["Tint 3", "Tint 4", "Tint 5", "Tint 6"]
        shirt_colors = ["Red", "Blue", "Green", "Yellow", "Navy", "Pine", "White", "Grey"]
        pants_colors = ["Blue 1", "Navy", "Brown", "Green", "Grey", "Tan", "White"]
        shoe_colors = ["Black", "Brown 1", "Brown 2", "Tan", "Blue"]
        eye_list = _ls("PNG/Face/Eyes/")
        brow_list = _ls("PNG/Face/Eyebrows/black") + _ls("PNG/Face/Eyebrows/brown")

        kenney_target = 30 if len(saral_sheets) >= 5 else 96
        for kidx in range(kenney_target):
            cid = f"kenney_mod_{kidx + 1:02d}"
            out_png = chars_dir / f"{cid}.png"
            tint = skin_tints[kidx % len(skin_tints)]
            tint_low = tint.lower().replace(" ", "")
            sc = shirt_colors[(kidx * 3) % len(shirt_colors)]
            pc = pants_colors[(kidx * 5) % len(pants_colors)]
            shc = shoe_colors[kidx % len(shoe_colors)]
            hc = "Grey" if kidx >= 24 else ("Black" if kidx % 3 != 2 else "Brown 1")
            is_female = (kidx % 2 == 1)

            if not out_png.exists():
                skin_dir = f"PNG/Skin/{tint}/"
                hairs_pool = [n for n in _ls(f"PNG/Hair/{hc}/") if ("Woman" in n if is_female else "Man" in n)] or _ls(f"PNG/Hair/{hc}/")
                shirts_pool = [n for n in _ls(f"PNG/Shirts/{sc}/") if "Shirt" in n]
                arms_pool = [n for n in _ls(f"PNG/Shirts/{sc}/") if "Arm_" in n]
                p_top_pool = [n for n in _ls(f"PNG/Pants/{pc}/") if not ("_long" in n or "_short" in n)]
                p_leg_pool = [n for n in _ls(f"PNG/Pants/{pc}/") if "_long" in n or "_short" in n]
                shoes_pool = _ls(f"PNG/Shoes/{shc}/")
                noses_pool = [n for n in _ls("PNG/Face/Nose/") if tint_low in n.lower()] or _ls("PNG/Face/Nose/")

                def _pick(lst: List[str], off: int = 0) -> Image.Image:
                    return Image.open(io.BytesIO(zmod.read(lst[(kidx + off) % len(lst)]))).convert("RGBA")

                parts = {
                    "head": Image.open(io.BytesIO(zmod.read(f"{skin_dir}{tint_low}_head.png"))).convert("RGBA"),
                    "arm": Image.open(io.BytesIO(zmod.read(f"{skin_dir}{tint_low}_arm.png"))).convert("RGBA"),
                    "hand": Image.open(io.BytesIO(zmod.read(f"{skin_dir}{tint_low}_hand.png"))).convert("RGBA"),
                    "leg": Image.open(io.BytesIO(zmod.read(f"{skin_dir}{tint_low}_leg.png"))).convert("RGBA"),
                    "eye": _pick(eye_list, 1),
                    "brow": _pick(brow_list, 2),
                    "nose": _pick(noses_pool, 0),
                    "hair": _pick(hairs_pool, kidx // 2),
                    "shirt": _pick(shirts_pool, kidx),
                    "sleeve": _pick(arms_pool, kidx) if arms_pool else None,
                    "pants_top": _pick(p_top_pool, kidx) if p_top_pool else None,
                    "pants_leg": _pick(p_leg_pool, kidx) if p_leg_pool else None,
                    "shoe": _pick(shoes_pool, kidx) if shoes_pool else None,
                    **kenney_mouths,
                }
                sheet = oswap.assemble_kenney_character_sheet(parts, kenney_regions)
                if clean_alpha_pass:
                    sheet = calpha.clean_rgba_alpha(sheet)
                sheet.save(out_png, format="PNG")

            age = "elder" if kidx >= 24 else "adult"
            gender = "female" if is_female else "male"
            characters_meta.append({
                "id": cid,
                "name": f"Town {'Woman' if is_female else 'Man'} {kidx + 1:02d} ({sc})",
                "gender": gender,
                "age": age,
                "genre": "town_village_crowd",
                "role_tags": [gender, age, "villager", "crowd", sc.lower()],
                "layout": "kenney_modular_v1",
                "path": f"characters_modular/{cid}.png",
                "source": "Kenney.nl Modular Characters",
                "source_url": "https://kenney.nl/assets/modular-characters",
                "license": "CC0 1.0 Public Domain",
                "is_remix": True,
                "sort_order": 300 + kidx,
            })

    # 4. RGS_DEV CC0 ANIMATED MODULAR CHARACTERS -> 16 Modular + Strips (graceful skip if datacenter IP blocked)
    print("[4/6] Assembling RGS_Dev CC0 Modular Characters & Walk Strips...")
    rgs_zip_p = None
    try:
        rgs_zip_p = _download_rgs_zip(cache_dir)
    except Exception as exc:
        print(f"  [WARN] RGS_Dev skipped ({exc}); Kenney + SpriteAI cover 106+ CC0 characters & strips")
    if rgs_zip_p is not None:
        credits_lines.extend([
            "",
            "## 3. RGS_Dev Modular Animated Vector Characters (100% CC0 Public Domain)",
            "- Pack: https://rgsdev.itch.io/free-cc0-modular-animated-vector-characters-2d",
        ])
    if rgs_zip_p is not None:
      with zipfile.ZipFile(rgs_zip_p) as zrgs:
          base_prefix = "Free 2D Animated Vector Game Character Sprites/"
          skin_pal = [(214, 154, 107), (200, 138, 90), (183, 119, 73), (226, 170, 124)]
          outfit_pal = [(220, 90, 45), (42, 130, 195), (56, 158, 92), (180, 52, 85), (218, 165, 38), (92, 72, 178), (36, 150, 145), (125, 62, 52)]
          hair_pal = [(35, 28, 25), (65, 42, 28), (110, 110, 115), (25, 25, 35)]

          rgs_target = 16 if len(saral_sheets) >= 5 else 24
          for ridx in range(rgs_target):
              cid = f"rgs_mod_{ridx + 1:02d}"
              out_png = chars_dir / f"{cid}.png"
              if not out_png.exists():
                  hid = f"head{(ridx % 3) + 1}"
                  hrid = f"hair{(ridx % 3) + 1}"
                  eyid = f"eyes{(ridx % 7) + 1}"
                  parts = {
                      "head": Image.open(io.BytesIO(zrgs.read(f"{base_prefix}Animated body parts/Heads/{hid}/idle_0.png"))).convert("RGBA"),
                      "body": Image.open(io.BytesIO(zrgs.read(f"{base_prefix}Animated body parts/Bodies/body1/idle_0.png"))).convert("RGBA"),
                      "hair": Image.open(io.BytesIO(zrgs.read(f"{base_prefix}Animated body parts/Hairs/{hrid}/idle_0.png"))).convert("RGBA"),
                      "eyes": Image.open(io.BytesIO(zrgs.read(f"{base_prefix}Animated body parts/Eyes/{eyid}/idle_0.png"))).convert("RGBA"),
                      "hand_L": Image.open(io.BytesIO(zrgs.read(f"{base_prefix}Animated body parts/Left hands/handL1/idle_0.png"))).convert("RGBA"),
                      "hand_R": Image.open(io.BytesIO(zrgs.read(f"{base_prefix}Animated body parts/Right hands/handR1/idle_0.png"))).convert("RGBA"),
                      "foot_L": Image.open(io.BytesIO(zrgs.read(f"{base_prefix}Animated body parts/Left feet/footL1/idle_0.png"))).convert("RGBA"),
                      "foot_R": Image.open(io.BytesIO(zrgs.read(f"{base_prefix}Animated body parts/Right feet/footR1/idle_0.png"))).convert("RGBA"),
                      "mouth_idle": Image.open(io.BytesIO(zrgs.read(f"{base_prefix}Animated body parts/Mouths/mouth1/idle_0.png"))).convert("RGBA"),
                      "mouth_happy": Image.open(io.BytesIO(zrgs.read(f"{base_prefix}Animated body parts/Mouths/mouth2/idle_0.png"))).convert("RGBA"),
                      "mouth_scared": Image.open(io.BytesIO(zrgs.read(f"{base_prefix}Animated body parts/Mouths/mouth5/idle_0.png"))).convert("RGBA"),
                      "mouth_angry": Image.open(io.BytesIO(zrgs.read(f"{base_prefix}Animated body parts/Mouths/mouth6/idle_0.png"))).convert("RGBA"),
                      "mouth_shocked": Image.open(io.BytesIO(zrgs.read(f"{base_prefix}Animated body parts/Mouths/mouth4/idle_0.png"))).convert("RGBA"),
                  }
                  sheet = oswap.assemble_rgs_character_sheet(
                      parts,
                      rgs_regions,
                      outfit_rgb=outfit_pal[ridx % len(outfit_pal)],
                      hair_rgb=hair_pal[ridx % len(hair_pal)],
                      skin_rgb=skin_pal[ridx % len(skin_pal)],
                  )
                  if clean_alpha_pass:
                      sheet = calpha.clean_rgba_alpha(sheet)
                  sheet.save(out_png, format="PNG")
              gender = "female" if ridx % 2 == 1 else "male"
              characters_meta.append({
                  "id": cid,
                  "name": f"Stylized Character {ridx + 1:02d}",
                  "gender": gender,
                  "age": "young_adult",
                  "genre": "stylized_cartoon",
                  "role_tags": [gender, "cartoon", "hero" if ridx < 4 else "villager"],
                  "layout": "rgs_modular_v1",
                  "path": f"characters_modular/{cid}.png",
                  "source": "RGS_Dev CC0 Vector Pack",
                  "source_url": "https://rgsdev.itch.io/free-cc0-modular-animated-vector-characters-2d",
                  "license": "CC0 1.0 Public Domain",
                  "is_remix": True,
                  "sort_order": 400 + ridx,
              })

          for ch_name, ch_dir in [("rgs_char1", "Char 1"), ("rgs_char2", "Char 2"), ("rgs_char3", "Char 3")]:
              for act in ("walk", "idle"):
                  sid = f"{ch_name}_{act}"
                  out_png = anims_dir / f"{sid}.png"
                  out_json = anims_dir / f"{sid}.json"
                  if not (out_png.exists() and out_json.exists()):
                      pref = f"{base_prefix}Full body animated characters/{ch_dir}/with hands/{act}_"
                      files = sorted(
                          [n for n in zrgs.namelist() if n.startswith(pref) and n.endswith(".png")],
                          key=lambda x: int(re.search(r"_(\d+)\.png$", x).group(1)),
                      )
                      imgs = [Image.open(io.BytesIO(zrgs.read(fn))).convert("RGBA") for fn in files]
                      _create_horizontal_strip_atlas(imgs, out_png, out_json, fps=12 if act == "walk" else 16)
                  animations_meta.append({
                      "id": sid,
                      "name": f"{ch_dir} {act.title()} Cycle",
                      "action": act,
                      "gender": "neutral",
                      "role_tags": [act, "cartoon", ch_name],
                      "path": f"animations_walk_run/{sid}.json",
                      "image": f"animations_walk_run/{sid}.png",
                      "source": "RGS_Dev CC0 Vector Pack",
                      "source_url": "https://rgsdev.itch.io/free-cc0-modular-animated-vector-characters-2d",
                      "license": "CC0 1.0 Public Domain",
                  })

    # 5. SPRITEAI.IO CC0 1.0 WALK / RUN / CHARACTER SPRITE SHEETS
    print("[5/6] Fetching SpriteAI.io CC0 1.0 Sprite Sheets...")
    credits_lines.extend([
        "",
        "## 4. SpriteAI.io (100% CC0 1.0 Public Domain)",
        "- Hub: https://spriteai.io/free-sprite-sheets",
    ])
    spriteai_specs = [
        ("https://spriteai.io/free/packs/wren.zip", "spriteai_wren.zip", [
            ("spriteai_wren_walk", "wren/walk.png", "wren/walk.json", "walk", 10, ["walk", "hero", "adventurer"]),
            ("spriteai_wren_run", "wren/run.png", "wren/run.json", "run", 14, ["run", "hero", "adventurer"]),
            ("spriteai_wren_idle", "wren/idle.png", "wren/idle.json", "idle", 8, ["idle", "hero"]),
            ("spriteai_wren_jump", "wren/jump.png", "wren/jump.json", "jump", 10, ["jump", "hero"]),
        ]),
        ("https://spriteai.io/free/packs/forest-mage.zip", "spriteai_forest_mage.zip", [
            ("spriteai_forest_mage_cast", "forest-mage/cast.png", "forest-mage/cast.json", "cast", 10, ["magic", "sage", "fantasy"]),
        ]),
        ("https://spriteai.io/free/kits/honeybell-seaside-farm.zip", "spriteai_honeybell.zip", [
            ("spriteai_poppy_farmer", "honeybell-seaside-farm/characters/poppy-the-farmer/sprites.png", "honeybell-seaside-farm/characters/poppy-the-farmer/sprites.aseprite.json", "walk", 10, ["farmer", "girl", "village"]),
            ("spriteai_barnaby_beekeeper", "honeybell-seaside-farm/characters/barnaby-the-beekeeper/sprites.png", "honeybell-seaside-farm/characters/barnaby-the-beekeeper/sprites.aseprite.json", "walk", 10, ["farmer", "man", "village"]),
            ("spriteai_biscuit_corgi", "honeybell-seaside-farm/characters/biscuit-the-corgi/sprites.png", "honeybell-seaside-farm/characters/biscuit-the-corgi/sprites.aseprite.json", "walk", 10, ["dog", "animal", "pet", "village"]),
        ]),
    ]
    for zurl, zname, entries in spriteai_specs:
        try:
            zp = _download_cached(zurl, zname, cache_dir)
            with zipfile.ZipFile(zp) as zf:
                for sid, p_member, j_member, act, fps, tags in entries:
                    out_png = anims_dir / f"{sid}.png"
                    out_json = anims_dir / f"{sid}.json"
                    if not (out_png.exists() and out_json.exists()):
                        raw_im = Image.open(io.BytesIO(zf.read(p_member))).convert("RGBA")
                        if clean_alpha_pass:
                            raw_im = calpha.clean_rgba_alpha(raw_im)
                        raw_meta = json.loads(zf.read(j_member).decode("utf-8"))
                        frames_dict = raw_meta.get("frames", {})
                        converted_frames: Dict[str, Any] = {}
                        fw, fh = 256, 256
                        iter_items = frames_dict.items() if isinstance(frames_dict, dict) else [(f"frame_{i:02d}", v) for i, v in enumerate(frames_dict)]
                        for fname, fdata in iter_items:
                            fr = fdata["frame"]
                            fw, fh = int(fr["w"]), int(fr["h"])
                            converted_frames[fname] = {"x": int(fr["x"]), "y": int(fr["y"]), "w": fw, "h": fh}
                        raw_im.save(out_png, format="PNG")
                        out_json.write_text(json.dumps({
                            "image": out_png.name,
                            "fps": fps,
                            "pivot": {"x": 0.5, "y": 1.0},
                            "frame_size": [fw, fh],
                            "frame_count": len(converted_frames),
                            "frames": converted_frames,
                        }, indent=2), encoding="utf-8")
                    animations_meta.append({
                        "id": sid,
                        "name": sid.replace("_", " ").title(),
                        "action": act,
                        "gender": "neutral",
                        "role_tags": tags,
                        "path": f"animations_walk_run/{sid}.json",
                        "image": f"animations_walk_run/{sid}.png",
                        "source": "SpriteAI.io CC0 1.0",
                        "source_url": zurl,
                        "license": "CC0 1.0 Public Domain",
                    })
        except Exception as exc:
            print(f"  [WARN] SpriteAI {zname} skipped: {exc}")

    # 6. PAINTED 2D BACKGROUNDS (Starter Indian Plates + OpenGameArt CC0)
    print("[6/6] Fetching OpenGameArt CC0 & organizing painted 1920x1080 backgrounds...")
    credits_lines.extend([
        "",
        "## 5. OpenGameArt CC0 2D Painted Backgrounds",
    ])
    starter_bgs = [
        ("bg_village_morning", "assets/backgrounds/bg_village_morning.png", "village morning", ["village", "morning", "indian", "rural", "lane"]),
        ("bg_cozy_house_interior", "assets/backgrounds/bg_cozy_house_interior.png", "house indoor", ["house", "interior", "cozy", "indian", "room"]),
        ("bg_village_market", "assets/backgrounds/bg_village_market.png", "market daytime", ["market", "village", "bazaar", "indian", "crowd"]),
        ("bg_evening_panchayat", "assets/backgrounds/bg_evening_panchayat.png", "village evening", ["panchayat", "evening", "sunset", "banyan", "indian"]),
    ]
    for bid, relp, mood, tags in starter_bgs:
        src = REPO_ROOT / relp
        if src.exists():
            dst = bgs_dir / f"{bid}.png"
            if not dst.exists():
                _resize_cover_16x9(Image.open(src)).save(dst, format="PNG")
            backgrounds_meta.append({
                "id": bid,
                "name": bid.replace("bg_", "").replace("_", " ").title(),
                "mood": mood,
                "tags": tags,
                "path": f"backgrounds_2d/{bid}.png",
                "source": "Studio Starter Painted Set",
                "source_url": "local://assets/backgrounds",
                "license": "Project Original Asset",
            })

    oga_single_files = [
        ("bg_oga_castle_hill", "https://opengameart.org/sites/default/files/Background2Final_0.png", "castle hill", ["hill", "mountain", "adventure", "day"]),
        ("bg_oga_sunset", "https://opengameart.org/sites/default/files/sunset_1.png", "sunset evening", ["sunset", "dusk", "golden", "evening"]),
        ("bg_oga_oil_landscape", "https://opengameart.org/sites/default/files/Backdrop_OIl_Sim.png", "painted meadow", ["meadow", "nature", "village", "day"]),
        ("bg_oga_cartoon_00", "https://opengameart.org/sites/default/files/background_1_00.png", "cartoon forest", ["forest", "cartoon", "trees", "day"]),
        ("bg_oga_cartoon_01", "https://opengameart.org/sites/default/files/background_1_01.png", "cartoon hills", ["mountain", "hills", "cartoon", "nature"]),
        ("bg_oga_seamless_hd", "https://opengameart.org/sites/default/files/landscape_4.png", "river valley", ["river", "valley", "mountain", "nature"]),
        ("bg_oga_desert_far", "https://opengameart.org/sites/default/files/rocky-far-mountains_0.png", "rocky desert", ["mountain", "desert", "rajasthan"]),
    ]
    for bid, url, mood, tags in oga_single_files:
        try:
            dst = bgs_dir / f"{bid}.png"
            if not dst.exists():
                p = _download_cached(url, f"{bid}_raw.png", cache_dir)
                _resize_cover_16x9(Image.open(p)).save(dst, format="PNG")
            backgrounds_meta.append({
                "id": bid,
                "name": bid.replace("bg_oga_", "").replace("_", " ").title(),
                "mood": mood,
                "tags": tags,
                "path": f"backgrounds_2d/{bid}.png",
                "source": "OpenGameArt CC0",
                "source_url": url,
                "license": "CC0 1.0 Public Domain",
            })
            credits_lines.append(f"- {bid}: {url}")
        except Exception as exc:
            print(f"  [WARN] OGA {bid} skipped: {exc}")

    try:
        hz = _download_cached("https://opengameart.org/sites/default/files/HalloweenBackgrounds.zip", "oga_halloween.zip", cache_dir)
        with zipfile.ZipFile(hz) as zf:
            pngs = sorted([n for n in zf.namelist() if n.lower().endswith((".png", ".jpg")) and "preview" not in n.lower() and "__MACOSX" not in n])
            for i, mem in enumerate(pngs[:3]):
                bid = f"bg_oga_horror_night_{i + 1:02d}"
                dst = bgs_dir / f"{bid}.png"
                if not dst.exists():
                    _resize_cover_16x9(Image.open(io.BytesIO(zf.read(mem)))).save(dst, format="PNG")
                backgrounds_meta.append({
                    "id": bid,
                    "name": f"Spooky Moonlit Night {i + 1:02d}",
                    "mood": "horror night",
                    "tags": ["night", "horror", "moon", "haunted", "dark", "train", "trees"],
                    "path": f"backgrounds_2d/{bid}.png",
                    "source": "OpenGameArt CC0 (HalloweenBackgrounds)",
                    "source_url": "https://opengameart.org/sites/default/files/HalloweenBackgrounds.zip",
                    "license": "CC0 1.0 Public Domain",
                })
        credits_lines.append("- oga_halloween: https://opengameart.org/sites/default/files/HalloweenBackgrounds.zip")
    except Exception as exc:
        print(f"  [WARN] HalloweenBackgrounds skipped: {exc}")

    try:
        pz = _download_cached("https://opengameart.org/sites/default/files/40-game-backgrounds-1-painted-style.zip", "oga_40_painted.zip", cache_dir)
        with zipfile.ZipFile(pz) as zf:
            imgs = sorted([n for n in zf.namelist() if n.lower().endswith((".png", ".jpg")) and "__MACOSX" not in n])
            for i, mem in enumerate(imgs[:14]):
                stem = Path(mem).stem.lower()
                bid = f"bg_oga_painted_{i + 1:02d}"
                dst = bgs_dir / f"{bid}.png"
                if not dst.exists():
                    _resize_cover_16x9(Image.open(io.BytesIO(zf.read(mem)))).save(dst, format="PNG")
                mood_tags = ["painted", "nature"]
                for kw in ("forest", "night", "mountain", "desert", "cave", "castle", "village", "winter", "sunset", "sky", "swamp", "city", "street", "river"):
                    if kw in stem:
                        mood_tags.append(kw)
                backgrounds_meta.append({
                    "id": bid,
                    "name": Path(mem).stem.replace("_", " ").replace("-", " ").title(),
                    "mood": " ".join(mood_tags),
                    "tags": mood_tags,
                    "path": f"backgrounds_2d/{bid}.png",
                    "source": "OpenGameArt CC0 (40 Painted Game Backgrounds)",
                    "source_url": "https://opengameart.org/sites/default/files/40-game-backgrounds-1-painted-style.zip",
                    "license": "CC0 1.0 Public Domain",
                })
        credits_lines.append("- oga_40_painted: https://opengameart.org/sites/default/files/40-game-backgrounds-1-painted-style.zip")
    except Exception as exc:
        print(f"  [WARN] 40-painted skipped: {exc}")

    train_bg = bgs_dir / "bg_indian_train_interior.png"
    if not train_bg.exists() and (REPO_ROOT / "assets/backgrounds/bg_indian_train_interior.png").exists():
        shutil.copy2(REPO_ROOT / "assets/backgrounds/bg_indian_train_interior.png", train_bg)
    if train_bg.exists():
        backgrounds_meta.append({
            "id": "bg_indian_train_interior",
            "name": "Indian Railway Coach Interior",
            "mood": "train railway indoor night",
            "tags": ["train", "railway", "interior", "coach", "indian", "night"],
            "path": "backgrounds_2d/bg_indian_train_interior.png",
            "source": "Colab GPU Painted 2D Asset",
            "source_url": "local://backgrounds_2d/bg_indian_train_interior.png",
            "license": "Project Original Asset",
        })

    credits_txt = "\n".join(credits_lines) + "\n"
    (root / "CREDITS.txt").write_text(credits_txt, encoding="utf-8")
    (REPO_ROOT / "CREDITS.txt").write_text(credits_txt, encoding="utf-8")

    by_source: Dict[str, int] = {}
    for ch in characters_meta:
        by_source[ch["source"]] = by_source.get(ch["source"], 0) + 1

    manifest = {
        "schema_version": "2.0",
        "asset_root": str(root),
        "summary": {
            "total_characters": len(characters_meta),
            "total_animations": len(animations_meta),
            "total_backgrounds": len(backgrounds_meta),
            "characters_by_source": by_source,
        },
        "characters": characters_meta,
        "animations": animations_meta,
        "backgrounds": backgrounds_meta,
    }
    manifest_json = json.dumps(manifest, indent=2, ensure_ascii=False)
    (root / "assets_manifest.json").write_text(manifest_json, encoding="utf-8")
    (REPO_ROOT / "assets_manifest.json").write_text(manifest_json, encoding="utf-8")
    print(
        f"[DONE] Assets Ready -> Characters: {len(characters_meta)} | "
        f"Animations: {len(animations_meta)} | Backgrounds: {len(backgrounds_meta)}"
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch legal free & CC0 2D cartoon studio assets")
    parser.add_argument("--asset-root", default=None, help="Output assets directory (defaults to Drive if mounted else ./assets)")
    parser.add_argument("--no-clean-alpha", action="store_true", help="Skip alpha halo cleanup pass")
    args = parser.parse_args()

    drive_root = Path("/content/drive/MyDrive/Colab_2D_Cartoon_Studio/assets")
    out_root = Path(args.asset_root) if args.asset_root else (drive_root if drive_root.parent.exists() else (REPO_ROOT / "assets"))
    fetch_and_build_all(asset_root=out_root, clean_alpha_pass=not args.no_clean_alpha)


if __name__ == "__main__":
    main()
