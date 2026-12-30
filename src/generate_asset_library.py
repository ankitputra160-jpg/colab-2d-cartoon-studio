#!/usr/bin/env python3
"""Automated 2D Cartoon Asset Library Builder (Colab GPU SDXL/FLUX + BiRefNet/rembg + Modular Cutout Atlas Fallback).

Builds and validates 15-20 distinct assets across all 6 categories from configs/asset_catalog.json,
saves persistently to Google Drive (when mounted) or local assets/, and emits asset_manifest.json.
"""

import argparse
import gc
import json
import math
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

from asset_manifest import (
    DEFAULT_DRIVE_ASSET_ROOT,
    LOCAL_ASSET_ROOT,
    REPO_ROOT,
    REQUIRED_CATEGORIES,
)
from outfit_swap import swap_outfit_palette

DEFAULT_CATALOG_PATH = REPO_ROOT / "configs" / "asset_catalog.json"


def detect_gpu_backend() -> Tuple[str, float]:
    """Return (backend_name, vram_gb) for Colab GPU auto-selection."""
    try:
        import torch
        if not torch.cuda.is_available():
            return "cpu", 0.0
        props = torch.cuda.get_device_properties(0)
        vram_gb = float(props.total_memory) / (1024.0 ** 3)
        name = props.name.lower()
        if "a100" in name or vram_gb >= 22.0:
            return "flux_or_sdxl", vram_gb
        return "sdxl_turbo", vram_gb
    except Exception:
        return "cpu", 0.0


def clean_alpha_edges(im: Image.Image, threshold: int = 14) -> Image.Image:
    """Remove white/light edge halos from alpha-matted cutouts."""
    rgba = im.convert("RGBA")
    arr = np.array(rgba, dtype=np.uint8)
    alpha = arr[..., 3]
    alpha[alpha < threshold] = 0
    # Softly decontaminate semi-transparent fringe toward darker interior color
    rgb = arr[..., :3].astype(np.float32)
    fringe = (alpha > 0) & (alpha < 210)
    if np.any(fringe):
        lum = rgb.mean(axis=-1)
        bright_fringe = fringe & (lum > 225.0)
        alpha[bright_fringe] = (alpha[bright_fringe] * 0.45).astype(np.uint8)
    arr[..., 3] = alpha
    return Image.fromarray(arr, mode="RGBA")


def validate_asset_file(path: Path, item: Dict[str, Any]) -> Tuple[bool, Dict[str, Any]]:
    """Validate resolution and RGBA transparency (or RGB 1920x1080) of an asset file."""
    if not path.exists() or path.stat().st_size < 1024:
        return False, {"reason": "missing_or_tiny"}
    try:
        with Image.open(path) as im:
            w, h = im.size
            mode = im.mode
            cat = item["category"]
            if cat in ("village_house_town_backgrounds", "nature_mountain_forest_river_backgrounds"):
                ok = (w == 1920 and h == 1080)
                return ok, {"width": w, "height": h, "mode": mode, "alpha_pct": 0.0}
            if mode != "RGBA":
                return False, {"width": w, "height": h, "mode": mode, "reason": "not_rgba"}
            arr = np.array(im)
            alpha_pct = float(np.mean(arr[:, :, 3] == 0) * 100.0)
            ok = alpha_pct >= 12.0
            if cat == "motion_poses_atlases":
                atlas_rel = item.get("atlas_json")
                atlas_p = path.with_suffix(".json")
                if atlas_rel and not atlas_p.exists():
                    atlas_p = path.parent / Path(atlas_rel).name
                if not atlas_p.exists():
                    return False, {"width": w, "height": h, "mode": mode, "alpha_pct": round(alpha_pct, 1), "reason": "missing_atlas_json"}
                try:
                    meta = json.loads(atlas_p.read_text(encoding="utf-8"))
                    frames = meta.get("frames", {})
                    if "sit_idle" not in frames or "talk_one_hand" not in frames:
                        return False, {"width": w, "height": h, "mode": mode, "alpha_pct": round(alpha_pct, 1), "reason": "outdated_atlas_schema"}
                except Exception:
                    return False, {"width": w, "height": h, "mode": mode, "alpha_pct": round(alpha_pct, 1), "reason": "invalid_atlas_json"}
            return ok, {"width": w, "height": h, "mode": mode, "alpha_pct": round(alpha_pct, 1)}
    except Exception as exc:
        return False, {"reason": str(exc)}


class ColabDiffusersBackend:
    """Optional GPU AI generator (SDXL-Turbo / FLUX.1-schnell + BiRefNet/rembg) for Google Colab."""

    def __init__(self, preferred: str = "auto"):
        self.preferred = preferred
        self.pipe = None
        self.bg_remover = None
        self.kind = None

    def _ensure_loaded(self):
        if self.pipe is not None:
            return
        import torch
        from diffusers import AutoPipelineForText2Image

        backend_hint, vram_gb = detect_gpu_backend()
        use_flux = (self.preferred == "flux") or (self.preferred == "auto" and vram_gb >= 22.0 and backend_hint == "flux_or_sdxl")

        if use_flux:
            try:
                self.pipe = AutoPipelineForText2Image.from_pretrained(
                    "black-forest-labs/FLUX.1-schnell",
                    torch_dtype=torch.bfloat16,
                ).to("cuda")
                self.kind = "colab_flux"
                return
            except Exception as exc:
                print(f"[ASSETS] FLUX load failed ({exc}); falling back to SDXL-Turbo.")

        try:
            self.pipe = AutoPipelineForText2Image.from_pretrained(
                "stabilityai/sdxl-turbo",
                torch_dtype=torch.float16,
                variant="fp16",
                use_safetensors=True,
                low_cpu_mem_usage=True,
            ).to("cuda")
        except Exception:
            self.pipe = AutoPipelineForText2Image.from_pretrained(
                "stabilityai/sdxl-turbo",
                torch_dtype=torch.float16,
                low_cpu_mem_usage=True,
            ).to("cuda")
        if hasattr(self.pipe, "enable_attention_slicing"):
            self.pipe.enable_attention_slicing()
        if hasattr(self.pipe, "enable_vae_slicing"):
            self.pipe.enable_vae_slicing()
        gc.collect()
        torch.cuda.empty_cache()
        self.kind = "colab_sdxl"

    def remove_background(self, im: Image.Image) -> Image.Image:
        """Use lightweight cached u2net rembg session + fast numpy edge cleanup (low RAM for T4)."""
        try:
            from rembg import new_session, remove
            if self.bg_remover is None:
                self.bg_remover = new_session("u2net")
            out = remove(im.convert("RGBA"), session=self.bg_remover, alpha_matting=False)
            return clean_alpha_edges(out)
        except Exception:
            # White-background chroma-key fallback
            arr = np.array(im.convert("RGBA"), dtype=np.uint8)
            rgb = arr[..., :3].astype(np.int16)
            white_dist = np.max(255 - rgb, axis=-1)
            arr[white_dist < 18, 3] = 0
            return clean_alpha_edges(Image.fromarray(arr, mode="RGBA"))

    def generate(self, prompt: str, width: int, height: int, seed: int, transparent: bool) -> Image.Image:
        import torch
        self._ensure_loaded()
        gen = torch.Generator(device="cuda").manual_seed(seed)
        gen_w = 1024 if width >= height else 768
        gen_h = 576 if width > height else (1024 if height > width else 768)
        steps = 4
        guidance = 0.0 if self.kind == "colab_sdxl" else 3.5
        img = self.pipe(
            prompt=prompt,
            width=gen_w,
            height=gen_h,
            num_inference_steps=steps,
            guidance_scale=guidance,
            generator=gen,
        ).images[0]
        if transparent:
            img = self.remove_background(img)
        if img.size != (width, height):
            resample = Image.Resampling.LANCZOS
            img = img.resize((width, height), resample)
        return img.convert("RGBA" if transparent else "RGB")


# ---------------------------------------------------------------------------
# Modular Cutout & Procedural Fallbacks (Works cleanly on CPU & Colab)
# ---------------------------------------------------------------------------

def _apply_character_accessories(im: Image.Image, item: Dict[str, Any]) -> Image.Image:
    """Add distinct visual cues (glasses, tilak, satchel strap, turban band) cleanly onto cutout."""
    out = im.convert("RGBA").copy()
    draw = ImageDraw.Draw(out, "RGBA")
    w, h = out.size
    tags = set(item.get("tags", []))

    if "glasses" in tags:
        y_eye = int(h * 0.145)
        r = max(10, int(w * 0.042))
        lx, rx = int(w * 0.41), int(w * 0.59)
        draw.ellipse((lx - r, y_eye - r, lx + r, y_eye + r), outline=(65, 45, 30, 235), width=3)
        draw.ellipse((rx - r, y_eye - r, rx + r, y_eye + r), outline=(65, 45, 30, 235), width=3)
        draw.line((lx + r, y_eye, rx - r, y_eye), fill=(65, 45, 30, 235), width=3)

    if "turban" in tags and "seth" not in item["id"]:
        draw.pieslice((int(w * 0.25), int(h * 0.01), int(w * 0.75), int(h * 0.14)), 180, 360, fill=(224, 118, 34, 245), outline=(95, 45, 15, 255), width=3)
        draw.rounded_rectangle((int(w * 0.24), int(h * 0.065), int(w * 0.76), int(h * 0.105)), radius=12, fill=(240, 148, 48, 245), outline=(95, 45, 15, 255), width=3)

    if "festive" in tags or "cook" in tags:
        # Warm vermilion tilak/bindi accent
        draw.ellipse((int(w * 0.49), int(h * 0.105), int(w * 0.51), int(h * 0.13)), fill=(210, 42, 32, 235))

    if "student" in tags or "postman" in tags:
        # Diagonal satchel strap across torso
        draw.line((int(w * 0.36), int(h * 0.29), int(w * 0.64), int(h * 0.62)), fill=(108, 66, 36, 230), width=max(8, int(w * 0.022)))

    if "watchman" in tags or "guard" in tags:
        draw.rounded_rectangle((int(w * 0.33), int(h * 0.54), int(w * 0.67), int(h * 0.575)), radius=4, fill=(78, 46, 24, 245), outline=(35, 20, 10, 255), width=2)
        draw.rectangle((int(w * 0.47), int(h * 0.538), int(w * 0.53), int(h * 0.577)), fill=(218, 175, 58, 255))

    return out


def _crop_to_content(im: Image.Image) -> Image.Image:
    rgba = im.convert("RGBA")
    bbox = rgba.getbbox()
    return rgba.crop(bbox) if bbox else rgba


def generate_modular_character(item: Dict[str, Any], seed_root: Path) -> Image.Image:
    """Create a distinct transparent RGBA character from starter cutout + outfit palette + accessories."""
    seed_rel = item.get("starter_seed") or item.get("base_character_seed") or "characters/char_raju_front.png"
    seed_path = seed_root / seed_rel
    base = _crop_to_content(Image.open(seed_path))
    if item.get("outfit_shift"):
        base = swap_outfit_palette(base, item["outfit_shift"])
    base = _apply_character_accessories(base, item)
    target_size = (int(item.get("width", 720)), int(item.get("height", 1024)))
    # Fit cleanly while preserving aspect and anchoring feet near bottom
    canvas = Image.new("RGBA", target_size, (0, 0, 0, 0))
    scale = min(target_size[0] / base.width, target_size[1] / base.height)
    nw, nh = max(10, int(base.width * scale)), max(10, int(base.height * scale))
    resized = base.resize((nw, nh), Image.Resampling.LANCZOS)
    px = (target_size[0] - nw) // 2
    py = target_size[1] - nh
    canvas.alpha_composite(resized, dest=(px, py))
    return clean_alpha_edges(canvas)


def _pose_transform(base_char: Image.Image, pose_name: str, cell_w: int, cell_h: int) -> Image.Image:
    """Articulate a base character RGBA cutout into walk/sit/gesture/expression frames with foot/seat-pivot anchor."""
    cropped = _crop_to_content(base_char)
    max_h = int(cell_h * 0.88)
    scale = min((cell_w * 0.78) / cropped.width, max_h / cropped.height)
    bw, bh = max(16, int(cropped.width * scale)), max(16, int(cropped.height * scale))
    char = cropped.resize((bw, bh), Image.Resampling.LANCZOS)

    split_y = int(bh * 0.67)
    overlap = 14
    upper = char.crop((0, 0, bw, min(bh, split_y + overlap)))
    legs = char.crop((0, max(0, split_y - 2), bw, bh))

    head_alpha = np.array(char.crop((0, 0, bw, max(8, int(bh * 0.20)))))[:, :, 3]
    xs = np.where(head_alpha > 40)[1]
    head_rel_cx = float(np.mean(xs)) / max(1, bw) if len(xs) > 0 else 0.5

    frame = Image.new("RGBA", (cell_w, cell_h), (0, 0, 0, 0))
    cx = cell_w // 2
    foot_y = cell_h - 4

    dx_u, dy_u, rot_u = 0, 0, 0.0
    dx_l, dy_l, rot_l = 0, 0, 0.0
    sx, sy = 1.0, 1.0

    if pose_name in ("walk_1", "walk"):
        rot_u, dy_u, dx_l, rot_l = 2.6, -5, -8, -5.5
    elif pose_name == "walk_2":
        rot_u, dy_u, dx_l, rot_l = -2.6, -5, 8, 5.5
    elif pose_name == "talk_open":
        sy = 1.02
        sx = 1.0 / math.sqrt(sy)
        rot_u = 1.5
    elif pose_name == "talk_wide":
        sy = 1.045
        sx = 1.0 / math.sqrt(sy)
        rot_u, dy_u = -2.0, -4
    elif pose_name == "talk_one_hand":
        sy = 1.025
        sx = 1.0 / math.sqrt(sy)
        rot_u, dx_u = 2.0, -3
    elif pose_name == "talk_both_hands":
        sy = 1.04
        sx = 1.0 / math.sqrt(sy)
        dy_u = -4
    elif pose_name == "happy":
        sy = 1.05
        sx = 1.0 / math.sqrt(sy)
        dy_u, dy_l = -12, -10
    elif pose_name == "sad":
        sy = 0.95
        sx = 1.0 / math.sqrt(sy)
        rot_u, dy_u = -4.2, 8
    elif pose_name in ("shocked", "surprised"):
        sy = 1.06
        sx = 0.96
        dy_u, rot_u = -8, 2.2
    elif pose_name in ("sit_idle", "sit"):
        legs = legs.resize((bw, max(12, int(legs.height * 0.56))), Image.Resampling.LANCZOS)
        dy_u = int(bh * 0.13)
    elif pose_name == "hold_prop":
        rot_u, dx_u = -2.8, -4

    legs_r = legs.rotate(rot_l, resample=Image.Resampling.BICUBIC, expand=True) if abs(rot_l) > 0.1 else legs
    lx = cx - legs_r.width // 2 + dx_l
    ly = foot_y - legs_r.height + dy_l
    frame.alpha_composite(legs_r, dest=(max(0, lx), max(0, ly)))

    uw = max(12, int(upper.width * sx))
    uh = max(12, int(upper.height * sy))
    upper_s = upper.resize((uw, uh), Image.Resampling.LANCZOS)

    # Expressive outward hand-gesture articulation for talk_one_hand / talk_both_hands
    if pose_name in ("talk_one_hand", "talk_both_hands"):
        arm_y0, arm_y1 = int(uh * 0.44), int(uh * 0.96)
        arm_w = max(8, int(uw * 0.19))
        right_arm = upper_s.crop((uw - arm_w, arm_y0, uw, arm_y1)).rotate(28, resample=Image.Resampling.BICUBIC, expand=True)
        u_arr = np.array(upper_s)
        u_arr[int(uh * 0.52):arm_y1, uw - int(arm_w * 0.85):, 3] = 0
        if pose_name == "talk_both_hands":
            left_arm = upper_s.crop((0, arm_y0, arm_w, arm_y1)).rotate(-28, resample=Image.Resampling.BICUBIC, expand=True)
            u_arr[int(uh * 0.52):arm_y1, :int(arm_w * 0.85), 3] = 0
        upper_s = Image.fromarray(u_arr, mode="RGBA")
        ry_pos = max(4, foot_y - legs.height - uh + arm_y0 - 8)
        rx_pos = min(cell_w - right_arm.width, max(0, cx + uw // 2 - int(arm_w * 0.65)))
        frame.alpha_composite(right_arm, dest=(rx_pos, ry_pos))
        if pose_name == "talk_both_hands":
            lx_pos = max(0, cx - uw // 2 - int(right_arm.width * 0.35))
            frame.alpha_composite(left_arm, dest=(lx_pos, ry_pos))

    if abs(rot_u) > 0.1:
        upper_s = upper_s.rotate(rot_u, resample=Image.Resampling.BICUBIC, expand=True)
    ux = cx - upper_s.width // 2 + dx_u
    uy = foot_y - legs.height - upper_s.height + overlap + 4 + dy_u
    frame.alpha_composite(upper_s, dest=(max(0, ux), max(0, uy)))

    face_cx = max(16, min(cell_w - 16, ux + int(upper_s.width * head_rel_cx)))
    eye_y = max(8, uy + int(uh * 0.212))
    mouth_y = max(12, uy + int(uh * 0.278))
    draw = ImageDraw.Draw(frame, "RGBA")
    if pose_name in ("eyes_closed", "blink"):
        draw.ellipse((face_cx - 21, eye_y - 6, face_cx - 5, eye_y + 6), fill=(214, 152, 108, 235))
        draw.ellipse((face_cx + 5, eye_y - 6, face_cx + 21, eye_y + 6), fill=(214, 152, 108, 235))
        draw.arc((face_cx - 20, eye_y - 2, face_cx - 6, eye_y + 5), 0, 180, fill=(55, 32, 20, 245), width=3)
        draw.arc((face_cx + 6, eye_y - 2, face_cx + 20, eye_y + 5), 0, 180, fill=(55, 32, 20, 245), width=3)
    elif pose_name == "closed":
        draw.rectangle((face_cx - 12, mouth_y - 4, face_cx + 12, mouth_y + 5), fill=(212, 148, 104, 210))
        draw.arc((face_cx - 10, mouth_y - 2, face_cx + 10, mouth_y + 5), 10, 170, fill=(65, 30, 22, 240), width=2)
    elif pose_name in ("talk_open", "talk_one_hand"):
        draw.ellipse((face_cx - 7, mouth_y - 3, face_cx + 7, mouth_y + 5), fill=(125, 38, 34, 235), outline=(55, 22, 18, 245), width=2)
    elif pose_name in ("talk_wide", "talk_both_hands"):
        draw.ellipse((face_cx - 9, mouth_y - 5, face_cx + 9, mouth_y + 7), fill=(115, 30, 28, 240), outline=(55, 22, 18, 245), width=2)
    elif pose_name in ("shocked", "surprised"):
        draw.ellipse((face_cx - 6, mouth_y - 5, face_cx + 6, mouth_y + 7), fill=(95, 26, 26, 240), outline=(45, 18, 16, 245), width=2)
    elif pose_name == "sad":
        draw.arc((face_cx - 10, mouth_y - 1, face_cx + 10, mouth_y + 8), 195, 345, fill=(68, 32, 24, 245), width=3)

    return frame


def generate_sprite_atlas(item: Dict[str, Any], seed_root: Path, out_png: Path, out_json: Path) -> None:
    """Generate a multi-pose RGBA sprite atlas PNG + JSON metadata with foot-pivot anchor."""
    seed_rel = item.get("base_character_seed") or "characters/char_raju_front.png"
    base = Image.open(seed_root / seed_rel).convert("RGBA")
    if item.get("outfit_shift"):
        base = swap_outfit_palette(base, item["outfit_shift"])

    poses = item.get("poses") or [
        "stand_idle", "sit_idle", "closed",
        "talk_open", "talk_wide", "talk_one_hand", "talk_both_hands",
        "eyes_closed", "happy", "sad", "shocked",
        "walk_1", "walk_2", "hold_prop",
    ]
    cols = 5
    rows = max(2, math.ceil(len(poses) / cols))
    cell_w, cell_h = 320, 480
    sheet = Image.new("RGBA", (cols * cell_w, rows * cell_h), (0, 0, 0, 0))
    frames_meta: Dict[str, Any] = {}

    for idx, pose_name in enumerate(poses):
        r, c = divmod(idx, cols)
        fx, fy = c * cell_w, r * cell_h
        pose_im = _pose_transform(base, pose_name, cell_w, cell_h)
        sheet.alpha_composite(pose_im, dest=(fx, fy))
        frames_meta[pose_name] = {
            "x": fx, "y": fy, "w": cell_w, "h": cell_h,
            "pivot": {"x": 0.5, "y": 1.0},
        }

    out_png.parent.mkdir(parents=True, exist_ok=True)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_png, compress_level=4)

    atlas_meta = {
        "id": item["id"],
        "name": item["name"],
        "image": out_png.name,
        "sheet_width": sheet.width,
        "sheet_height": sheet.height,
        "frame_order": poses,
        "fps": 12,
        "pivot": {"x": 0.5, "y": 1.0},
        "frames": frames_meta,
    }
    out_json.write_text(json.dumps(atlas_meta, indent=2, ensure_ascii=False), encoding="utf-8")


def _paint_sky_gradient(w: int, h: int, top_rgb: Tuple[int, int, int], bot_rgb: Tuple[int, int, int]) -> Image.Image:
    y = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None, None]
    t = np.array(top_rgb, dtype=np.float32)[None, None, :]
    b = np.array(bot_rgb, dtype=np.float32)[None, None, :]
    arr = np.broadcast_to(t * (1.0 - y) + b * y, (h, w, 3)).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def generate_procedural_background(item: Dict[str, Any], seed_root: Path) -> Image.Image:
    """Create a 1920x1080 people-free painted watercolor background."""
    seed_rel = item.get("starter_seed")
    if seed_rel and (seed_root / seed_rel).exists():
        return Image.open(seed_root / seed_rel).convert("RGB").resize((1920, 1080), Image.Resampling.LANCZOS)

    theme = item.get("palette_theme", "warm_morning")
    W, H = 1920, 1080

    # For village/interior themes without starter seed, blend starter architectural plates + mood grading
    if item["category"] == "village_house_town_backgrounds":
        tags = set(item.get("tags", []))
        if "interior" in tags or "kitchen" in tags or "study" in tags or "haveli" in tags or "clinic" in tags:
            src_name = "backgrounds/bg_cozy_house_interior.png"
        elif "shop" in tags or "school" in tags or "tailor" in tags or "town" in tags:
            src_name = "backgrounds/bg_village_market.png"
        elif "night" in tags or "festival" in tags or "temple" in tags or "rooftop" in tags:
            src_name = "backgrounds/bg_evening_panchayat.png"
        else:
            src_name = "backgrounds/bg_village_morning.png"

        im = Image.open(seed_root / src_name).convert("RGB").resize((W, H), Image.Resampling.LANCZOS)
        if sum(ord(c) for c in item["id"]) % 2 == 1:
            im = im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        if theme in ("moonlit_night", "starry_night"):
            arr = np.array(im, dtype=np.float32)
            arr[..., 0] *= 0.42
            arr[..., 1] *= 0.52
            arr[..., 2] = np.clip(arr[..., 2] * 0.92 + 28.0, 0, 255)
            im = Image.fromarray(arr.astype(np.uint8), mode="RGB")
        elif theme == "festive_dusk":
            im = ImageEnhance.Color(im).enhance(1.25)
            im = ImageEnhance.Brightness(im).enhance(0.82)
        elif theme == "golden_evening":
            arr = np.array(im, dtype=np.float32)
            arr[..., 0] = np.clip(arr[..., 0] * 1.12, 0, 255)
            arr[..., 2] *= 0.80
            im = Image.fromarray(arr.astype(np.uint8), mode="RGB")
        return im

    # Nature / Mountain / Forest / River procedural layered watercolor parallax landscapes
    palettes = {
        "mountain_dawn": ((110, 152, 206), (250, 210, 168), (82, 108, 138), (58, 92, 68), (44, 74, 48)),
        "misty_green": ((156, 198, 202), (225, 238, 224), (92, 136, 114), (62, 112, 74), (42, 86, 52)),
        "forest_sunbeam": ((132, 186, 164), (242, 232, 186), (72, 116, 82), (48, 92, 54), (32, 66, 38)),
        "river_day": ((104, 178, 232), (218, 240, 250), (96, 136, 102), (68, 122, 64), (48, 96, 48)),
        "golden_harvest": ((112, 176, 228), (248, 228, 168), (138, 148, 84), (192, 168, 52), (164, 136, 38)),
        "sunrise_pastel": ((124, 142, 202), (255, 198, 148), (118, 112, 136), (76, 116, 72), (56, 94, 52)),
        "sunset_glow": ((78, 62, 132), (248, 146, 86), (104, 68, 96), (68, 62, 72), (44, 44, 52)),
        "starry_night": ((16, 24, 58), (48, 72, 122), (34, 48, 84), (24, 44, 54), (16, 32, 40)),
        "monsoon_slate": ((76, 92, 118), (156, 174, 186), (64, 96, 86), (48, 112, 64), (36, 88, 48)),
    }
    sky_t, sky_b, hill_far, hill_mid, fg_col = palettes.get(theme, palettes["river_day"])
    im = _paint_sky_gradient(W, H, sky_t, sky_b)
    draw = ImageDraw.Draw(im, "RGBA")
    rng = np.random.default_rng(abs(hash(item["id"])) % (2 ** 31))

    # Sun or Moon
    sun_x = int(rng.integers(320, 1600))
    sun_y = int(rng.integers(140, 340))
    sun_col = (242, 246, 255, 220) if theme == "starry_night" else (255, 238, 175, 210)
    draw.ellipse((sun_x - 75, sun_y - 75, sun_x + 75, sun_y + 75), fill=sun_col)

    if theme == "starry_night":
        for _ in range(110):
            sx, sy = int(rng.integers(20, W - 20)), int(rng.integers(20, int(H * 0.52)))
            draw.ellipse((sx - 2, sy - 2, sx + 2, sy + 2), fill=(255, 255, 240, 200))

    # Far ridge / mountain silhouettes
    pts_far = [(0, H)]
    for x in range(0, W + 80, 80):
        peak = int(H * 0.48 - abs(math.sin(x * 0.0032 + rng.random() * 0.4)) * 180)
        pts_far.append((x, peak))
    pts_far.append((W, H))
    draw.polygon(pts_far, fill=hill_far + (255,))

    # Mid rolling hills
    pts_mid = [(0, H)]
    for x in range(0, W + 80, 80):
        y_m = int(H * 0.64 + math.sin(x * 0.0045 + 1.2) * 55)
        pts_mid.append((x, y_m))
    pts_mid.append((W, H))
    draw.polygon(pts_mid, fill=hill_mid + (255,))

    # Optional river/lake ribbon
    tags = set(item.get("tags", []))
    if tags & {"river", "lake", "pond", "waterfall", "coast", "water"}:
        draw.polygon([(0, int(H * 0.72)), (W, int(H * 0.70)), (W, int(H * 0.90)), (0, int(H * 0.94))], fill=(92, 162, 202, 225))
        for _ in range(18):
            rx = int(rng.integers(100, W - 200))
            ry = int(rng.integers(int(H * 0.73), int(H * 0.88)))
            draw.line((rx, ry, rx + int(rng.integers(45, 120)), ry), fill=(225, 245, 255, 145), width=4)

    # Foreground meadow & layered trees
    draw.polygon([(0, int(H * 0.83)), (W, int(H * 0.81)), (W, H), (0, H)], fill=fg_col + (255,))
    for tx in range(90, W, int(rng.integers(210, 320))):
        th = int(rng.integers(180, 320))
        ty = int(H * 0.84)
        draw.rectangle((tx - 12, ty - th // 2, tx + 12, ty + 18), fill=(86, 56, 36, 255))
        draw.ellipse((tx - 85, ty - th, tx + 85, ty - th // 3), fill=(fg_col[0], min(255, fg_col[1] + 24), fg_col[2], 245))

    # Subtle watercolor paper texture
    tex = rng.normal(0.0, 4.5, (H, W, 1)).astype(np.float32)
    arr = np.clip(np.array(im, dtype=np.float32) + tex, 0, 255).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB").filter(ImageFilter.SMOOTH_MORE)


def generate_procedural_prop(item: Dict[str, Any], seed_root: Path) -> Image.Image:
    """Create a crisp hand-inked transparent RGBA prop or animal cutout."""
    seed_rel = item.get("starter_seed")
    if seed_rel and (seed_root / seed_rel).exists():
        return Image.open(seed_rel if Path(seed_rel).is_absolute() else (seed_root / seed_rel)).convert("RGBA")

    W, H = int(item.get("width", 768)), int(item.get("height", 768))
    im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(im, "RGBA")
    kind = item.get("shape_kind", "pot")
    ink = (54, 34, 22, 255)

    if kind in ("lantern", "diya"):
        draw.rounded_rectangle((270, 230, 498, 560), radius=38, fill=(214, 154, 52, 255), outline=ink, width=8)
        draw.ellipse((325, 310, 443, 470), fill=(255, 228, 128, 245), outline=ink, width=5)
        draw.polygon([(384, 340), (358, 415), (410, 415)], fill=(255, 148, 32, 255))
        draw.arc((310, 120, 458, 260), 180, 360, fill=ink, width=10)
        draw.rounded_rectangle((240, 550, 528, 605), radius=14, fill=(148, 92, 32, 255), outline=ink, width=7)
    elif kind in ("basket", "garland"):
        draw.chord((140, 260, 628, 610), 0, 180, fill=(212, 162, 82, 255), outline=ink, width=8)
        draw.ellipse((140, 280, 628, 380), fill=(232, 186, 106, 255), outline=ink, width=8)
        for fx, fy, col in [(250, 285, (238, 112, 34, 255)), (360, 265, (248, 188, 38, 255)), (475, 288, (226, 78, 38, 255))]:
            draw.ellipse((fx - 48, fy - 42, fx + 48, fy + 42), fill=col, outline=ink, width=5)
    elif kind in ("cart", "wheel", "charkha"):
        draw.rounded_rectangle((130, 240, 630, 430), radius=18, fill=(164, 104, 54, 255), outline=ink, width=8)
        draw.ellipse((160, 410, 340, 590), fill=(124, 74, 38, 255), outline=ink, width=10)
        draw.ellipse((428, 410, 608, 590), fill=(124, 74, 38, 255), outline=ink, width=10)
        draw.ellipse((215, 465, 285, 535), fill=(212, 178, 112, 255), outline=ink, width=6)
        draw.ellipse((483, 465, 553, 535), fill=(212, 178, 112, 255), outline=ink, width=6)
    elif kind in ("books", "trunk"):
        draw.rounded_rectangle((170, 420, 598, 540), radius=16, fill=(198, 72, 58, 255), outline=ink, width=7)
        draw.rounded_rectangle((190, 310, 578, 425), radius=16, fill=(58, 136, 178, 255), outline=ink, width=7)
        draw.rounded_rectangle((215, 210, 553, 315), radius=16, fill=(232, 172, 48, 255), outline=ink, width=7)
    elif kind in ("charpai", "bench"):
        draw.rounded_rectangle((110, 320, 658, 430), radius=18, fill=(194, 146, 84, 255), outline=ink, width=8)
        draw.rectangle((140, 430, 185, 610), fill=(124, 76, 38, 255), outline=ink, width=7)
        draw.rectangle((583, 430, 628, 610), fill=(124, 76, 38, 255), outline=ink, width=7)
    elif kind in ("cow", "dog"):
        body_col = (244, 238, 224, 255) if kind == "cow" else (196, 138, 76, 255)
        draw.rounded_rectangle((160, 290, 540, 490), radius=70, fill=body_col, outline=ink, width=8)
        draw.ellipse((460, 200, 640, 360), fill=body_col, outline=ink, width=8)
        draw.ellipse((555, 255, 578, 278), fill=ink)
        for lx in (200, 280, 420, 485):
            draw.rounded_rectangle((lx, 470, lx + 44, 640), radius=14, fill=body_col, outline=ink, width=7)
    elif kind in ("peacock", "parrot"):
        col = (34, 118, 178, 255) if kind == "peacock" else (64, 172, 72, 255)
        if kind == "peacock":
            draw.pieslice((120, 110, 648, 630), 185, 355, fill=(38, 148, 108, 235), outline=ink, width=7)
        draw.ellipse((280, 290, 490, 540), fill=col, outline=ink, width=8)
        draw.ellipse((330, 165, 440, 280), fill=col, outline=ink, width=8)
        draw.polygon([(430, 215), (490, 235), (430, 255)], fill=(238, 168, 42, 255), outline=ink, width=5)
    elif kind == "tree":
        draw.polygon([(330, 670), (355, 340), (425, 340), (455, 670)], fill=(116, 74, 42, 255), outline=ink, width=8)
        for cx, cy, rx, ry in [(384, 250, 210, 140), (260, 290, 130, 100), (508, 290, 130, 100)]:
            draw.ellipse((cx - rx, cy - ry, cx + rx, cy + ry), fill=(72, 148, 68, 245), outline=ink, width=7)
    else:  # kettle / pot
        draw.ellipse((200, 250, 568, 610), fill=(196, 114, 62, 255), outline=ink, width=8)
        draw.rounded_rectangle((285, 190, 483, 270), radius=18, fill=(214, 136, 78, 255), outline=ink, width=7)

    return clean_alpha_edges(im)


def build_asset_library(
    output_dir: Optional[Path] = None,
    catalog_path: Path = DEFAULT_CATALOG_PATH,
    mode: str = "auto",
    force: bool = False,
    seed_root: Path = LOCAL_ASSET_ROOT,
) -> Dict[str, Any]:
    """Generate/validate all 15-20 assets per category and write asset_manifest.json."""
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    if output_dir is None:
        if DEFAULT_DRIVE_ASSET_ROOT.parent.parent.exists():
            output_dir = DEFAULT_DRIVE_ASSET_ROOT
        else:
            output_dir = LOCAL_ASSET_ROOT
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    gpu_backend_hint, vram_gb = detect_gpu_backend()
    use_gpu_ai = (mode in ("auto", "sdxl", "flux") and gpu_backend_hint != "cpu")
    diffusers_gen: Optional[ColabDiffusersBackend] = None
    if use_gpu_ai:
        try:
            import diffusers  # noqa: F401
            diffusers_gen = ColabDiffusersBackend(preferred="flux" if mode == "flux" else "auto")
            print(f"[ASSETS] GPU AI mode enabled ({gpu_backend_hint}, VRAM={vram_gb:.1f} GB)")
        except Exception as exc:
            print(f"[ASSETS] Diffusers unavailable ({exc}); using modular cutout/procedural mode.")

    manifest_cats: Dict[str, List[Dict[str, Any]]] = {}
    counts: Dict[str, int] = {}

    for cat in REQUIRED_CATEGORIES:
        items = catalog["categories"].get(cat, [])
        manifest_cats[cat] = []
        for idx, item in enumerate(items):
            rel_path = item["filename"]
            target_path = output_dir / rel_path
            target_path.parent.mkdir(parents=True, exist_ok=True)

            # Copy bundled starter seed if target is inside a Drive directory and seed exists locally
            seed_rel = item.get("starter_seed")
            if seed_rel and (seed_root / seed_rel).exists() and not target_path.exists():
                shutil.copy2(seed_root / seed_rel, target_path)

            valid, info = (False, {}) if force else validate_asset_file(target_path, item)
            source_kind = "starter_pack" if (seed_rel and valid) else "existing"

            if not valid:
                if cat == "motion_poses_atlases":
                    atlas_json_rel = item.get("atlas_json") or str(Path(rel_path).with_suffix(".json"))
                    atlas_json_path = output_dir / atlas_json_rel
                    generate_sprite_atlas(item, seed_root, target_path, atlas_json_path)
                    source_kind = "modular_cutout_atlas"
                elif diffusers_gen is not None and not seed_rel:
                    transparent = item.get("mode", "RGBA") == "RGBA"
                    try:
                        img = diffusers_gen.generate(
                            prompt=item["prompt"],
                            width=int(item.get("width", 1920 if not transparent else 720)),
                            height=int(item.get("height", 1080 if not transparent else 1024)),
                            seed=1000 + idx,
                            transparent=transparent,
                        )
                        img.save(target_path, compress_level=4)
                        source_kind = diffusers_gen.kind or "colab_gpu"
                        print(f"[ASSETS] GPU generated {cat}/{item['id']}", flush=True)
                    except Exception as exc:
                        print(f"[ASSETS] GPU gen error on {item['id']} ({exc}); falling back to modular/procedural.", flush=True)
                        if cat in ("male_characters", "female_characters"):
                            img = generate_modular_character(item, seed_root)
                            source_kind = "modular_cutout"
                        elif cat in ("village_house_town_backgrounds", "nature_mountain_forest_river_backgrounds"):
                            img = generate_procedural_background(item, seed_root)
                            source_kind = "procedural_painted"
                        else:
                            img = generate_procedural_prop(item, seed_root)
                            source_kind = "procedural_cutout"
                        img.save(target_path, compress_level=4)
                elif cat in ("male_characters", "female_characters"):
                    img = generate_modular_character(item, seed_root)
                    img.save(target_path, compress_level=4)
                    source_kind = "modular_cutout"
                elif cat in ("village_house_town_backgrounds", "nature_mountain_forest_river_backgrounds"):
                    img = generate_procedural_background(item, seed_root)
                    img.save(target_path, compress_level=4)
                    source_kind = "procedural_painted"
                else:
                    img = generate_procedural_prop(item, seed_root)
                    img.save(target_path, compress_level=4)
                    source_kind = "procedural_cutout"

                valid, info = validate_asset_file(target_path, item)

            entry = {
                "id": item["id"],
                "name": item["name"],
                "category": cat,
                "path": rel_path,
                "tags": item.get("tags", []),
                "ready": bool(valid),
                "source": source_kind,
                "width": info.get("width", item.get("width")),
                "height": info.get("height", item.get("height")),
                "mode": info.get("mode", item.get("mode")),
                "alpha_pct": info.get("alpha_pct", 0.0),
            }
            if "pivot" in item:
                entry["pivot"] = item["pivot"]
            if "atlas_json" in item:
                entry["atlas_json"] = item["atlas_json"]
            manifest_cats[cat].append(entry)
        counts[cat] = len(manifest_cats[cat])
        partial_manifest = {
            "schema_version": "2.0",
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "asset_root": str(output_dir),
            "category_counts": counts,
            "categories": manifest_cats,
        }
        (output_dir / "asset_manifest.json").write_text(
            json.dumps(partial_manifest, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        gc.collect()

    manifest = {
        "schema_version": "2.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "asset_root": str(output_dir),
        "category_counts": counts,
        "categories": manifest_cats,
    }
    manifest_path = output_dir / "asset_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[ASSETS] Built manifest ({sum(counts.values())} assets across {len(counts)} categories) -> {manifest_path}")
    return manifest


def main():
    parser = argparse.ArgumentParser(description="Build 15-20 assets per category and generate asset_manifest.json")
    parser.add_argument("--output-dir", type=str, default=None, help="Target asset root (defaults to Google Drive if mounted else local assets/)")
    parser.add_argument("--catalog", type=str, default=str(DEFAULT_CATALOG_PATH), help="Path to asset_catalog.json")
    parser.add_argument("--mode", choices=["auto", "sdxl", "flux", "procedural"], default="auto")
    parser.add_argument("--force", action="store_true", help="Regenerate even if valid files already exist")
    args = parser.parse_args()

    out_p = Path(args.output_dir) if args.output_dir else None
    build_asset_library(output_dir=out_p, catalog_path=Path(args.catalog), mode=args.mode, force=args.force)


if __name__ == "__main__":
    main()
