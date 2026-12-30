#!/usr/bin/env python3
"""Automated Alpha-Matting & White/Grey Halo Cleaner for Transparent 2D Character & Prop PNGs."""

import sys
from pathlib import Path
from typing import Tuple
import numpy as np
from PIL import Image


def clean_rgba_alpha(
    im: Image.Image,
    matte_thresh: int = 185,
    alpha_floor: int = 16,
    opaque_thresh: int = 235,
) -> Image.Image:
    """Remove stray semi-transparent specks and white/grey anti-aliasing edge halos from RGBA artwork."""
    rgba = im.convert("RGBA")
    arr = np.array(rgba, dtype=np.uint8)
    rgb = arr[..., :3].astype(np.int16)
    alpha = arr[..., 3].copy()

    # 1. Zero out barely-visible alpha dust
    alpha[alpha <= alpha_floor] = 0

    # 2. Identify bright, low-saturation fringe pixels (typical white/grey matte halos)
    fringe = (alpha > alpha_floor) & (alpha < opaque_thresh)
    if np.any(fringe):
        mn = rgb.min(axis=2)
        mx = rgb.max(axis=2)
        is_bright_neutral = (mn >= matte_thresh) & ((mx - mn) <= 38)
        halo_mask = fringe & is_bright_neutral

        if np.any(halo_mask):
            # Gather RGB from neighboring interior solid pixels (3x3 weighted spread)
            solid = alpha >= opaque_thresh
            weight_acc = np.zeros(alpha.shape, dtype=np.float32)
            rgb_acc = np.zeros((*alpha.shape, 3), dtype=np.float32)
            rgb_f = arr[..., :3].astype(np.float32)

            for dy in (-2, -1, 0, 1, 2):
                for dx in (-2, -1, 0, 1, 2):
                    if dy == 0 and dx == 0:
                        continue
                    shifted_solid = np.roll(np.roll(solid, dy, axis=0), dx, axis=1)
                    shifted_rgb = np.roll(np.roll(rgb_f, dy, axis=0), dx, axis=1)
                    w = 1.0 / (abs(dy) + abs(dx))
                    m = shifted_solid.astype(np.float32) * w
                    weight_acc += m
                    rgb_acc += shifted_rgb * m[..., None]

            has_neighbor = halo_mask & (weight_acc > 0.0)
            out_rgb = arr[..., :3].copy()
            for c in range(3):
                decontam = np.clip(rgb_acc[..., c] / np.maximum(weight_acc, 1e-5), 0, 255).astype(np.uint8)
                out_rgb[..., c] = np.where(has_neighbor, decontam, out_rgb[..., c])

            # Suppress isolated outer bright fringe pixels that had no solid neighbor
            orphan_halo = halo_mask & (weight_acc == 0.0)
            alpha[orphan_halo] = 0
            # Tighten alpha smoothly on repaired edge pixels
            alpha[has_neighbor] = np.clip(alpha[has_neighbor].astype(np.int16) - 24, 0, 255).astype(np.uint8)
            arr[..., :3] = out_rgb

    arr[..., 3] = alpha
    return Image.fromarray(arr, mode="RGBA")


def clean_png_file(path: Path, out_path: Path = None) -> Tuple[int, int]:
    """Clean one PNG in-place (or to out_path); returns (removed_speck_pixels, total_transparent_pixels)."""
    with Image.open(path) as raw:
        before_a = np.array(raw.convert("RGBA"))[..., 3]
        cleaned = clean_rgba_alpha(raw)
    after_a = np.array(cleaned)[..., 3]
    removed = int(((before_a > 0) & (after_a == 0)).sum())
    cleaned.save(out_path or path, format="PNG")
    return removed, int((after_a == 0).sum())


def clean_directory_pngs(folder: Path) -> int:
    count = 0
    for png in sorted(folder.rglob("*.png")):
        clean_png_file(png)
        count += 1
    return count


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python3 src/clean_alpha.py <png_or_directory>")
        sys.exit(1)
    target = Path(sys.argv[1])
    if target.is_dir():
        n = clean_directory_pngs(target)
        print(f"[ALPHA] Cleaned {n} PNG files in {target}")
    elif target.is_file():
        rem, transp = clean_png_file(target)
        print(f"[ALPHA] Cleaned {target.name} (removed {rem} halo/dust px, transparent={transp} px)")
