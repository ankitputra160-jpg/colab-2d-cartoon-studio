#!/usr/bin/env python3
"""Skin-tone-safe outfit hue/saturation swapper for Anti-Reused-Content episode variation."""

from typing import Dict, Tuple, Union
import numpy as np
from PIL import Image

NAMED_PALETTES: Dict[str, Tuple[float, float, float]] = {
    # (target_hue_deg or delta_deg, sat_scale, val_scale) -> treated as hue shift + tint
    "sky_blue_kurta_v1": (0.0, 1.0, 1.0),
    "saffron_festive": (-165.0, 1.20, 1.05),
    "emerald_village": (-55.0, 1.15, 0.96),
    "crimson_royal": (155.0, 1.18, 0.94),
    "mustard_warm": (-145.0, 1.15, 1.04),
    "indigo_night": (35.0, 1.15, 0.88),
    "raju_potter_cycle": (18.0, 1.06, 1.02),
    "meera_village_cycle": (-22.0, 1.08, 1.0),
    "seth_merchant_cycle": (45.0, 1.05, 0.98),
}


def _rgb_to_hsv_np(rgb: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized RGB [0..1] -> HSV (H in [0..360), S in [0..1], V in [0..1])."""
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    diff = mx - mn

    h = np.zeros_like(mx)
    mask = diff > 1e-6
    r_m = mask & (mx == r)
    g_m = mask & (mx == g)
    b_m = mask & (mx == b)

    h[r_m] = (60.0 * ((g[r_m] - b[r_m]) / diff[r_m])) % 360.0
    h[g_m] = (60.0 * ((b[g_m] - r[g_m]) / diff[g_m]) + 120.0) % 360.0
    h[b_m] = (60.0 * ((r[b_m] - g[b_m]) / diff[b_m]) + 240.0) % 360.0

    s = np.where(mx > 1e-6, diff / np.maximum(mx, 1e-6), 0.0)
    v = mx
    return h, s, v


def _hsv_to_rgb_np(h: np.ndarray, s: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Vectorized HSV -> RGB [0..1]."""
    c = v * s
    x = c * (1.0 - np.abs(((h / 60.0) % 2.0) - 1.0))
    m = v - c

    h6 = (h // 60.0).astype(np.int32) % 6
    z = np.zeros_like(c)

    r1 = np.select([h6 == 0, h6 == 1, h6 == 2, h6 == 3, h6 == 4, h6 == 5], [c, x, z, z, x, c], default=z)
    g1 = np.select([h6 == 0, h6 == 1, h6 == 2, h6 == 3, h6 == 4, h6 == 5], [x, c, c, x, z, z], default=z)
    b1 = np.select([h6 == 0, h6 == 1, h6 == 2, h6 == 3, h6 == 4, h6 == 5], [z, z, x, c, c, x], default=z)
    return np.stack([np.clip(r1 + m, 0.0, 1.0), np.clip(g1 + m, 0.0, 1.0), np.clip(b1 + m, 0.0, 1.0)], axis=-1)


def swap_outfit_palette(
    image: Image.Image,
    palette_or_deg: Union[str, float, None],
) -> Image.Image:
    """Shift clothing hue/saturation while strictly protecting face, skin tones, hair, and outlines."""
    if not palette_or_deg:
        return image

    if isinstance(palette_or_deg, str):
        if palette_or_deg not in NAMED_PALETTES:
            # Deterministic fallback hue shift derived from palette name
            hue_deg = float((sum(ord(ch) for ch in palette_or_deg) * 37) % 300 - 150)
            sat_scale, val_scale = 1.12, 1.0
        else:
            hue_deg, sat_scale, val_scale = NAMED_PALETTES[palette_or_deg]
    else:
        hue_deg = float(palette_or_deg)
        sat_scale, val_scale = 1.10, 1.0

    if abs(hue_deg) < 1e-3 and abs(sat_scale - 1.0) < 1e-3 and abs(val_scale - 1.0) < 1e-3:
        return image

    rgba = image.convert("RGBA")
    arr = np.array(rgba, dtype=np.float32)
    rgb = arr[..., :3] / 255.0
    alpha = arr[..., 3]

    h, s, v = _rgb_to_hsv_np(rgb)

    # Protect:
    # 1. Transparent pixels
    # 2. Head/face region (top 26% of standing full-body portrait)
    # 3. Warm skin-tone pixels (hue 6..42 deg, moderate saturation, medium-high value)
    # 4. Dark outlines, eyebrows, hair, eyes (low value) and pure white sclera/dhoti highlights
    H_px, W_px = alpha.shape
    y_norm = np.linspace(0.0, 1.0, H_px, dtype=np.float32)[:, None]

    is_opaque = alpha > 20.0
    below_head = y_norm > 0.25
    is_skin = ((h >= 5.0) & (h <= 42.0) & (s >= 0.16) & (s <= 0.72) & (v >= 0.30) & (v <= 0.92))
    is_dark_ink_or_hair = v < 0.26
    is_neutral_white_cream = (s < 0.14) & (v > 0.78)

    outfit_mask = is_opaque & below_head & (~is_skin) & (~is_dark_ink_or_hair) & (~is_neutral_white_cream)

    new_h = np.where(outfit_mask, (h + hue_deg) % 360.0, h)
    new_s = np.where(outfit_mask, np.clip(s * sat_scale, 0.0, 0.95), s)
    new_v = np.where(outfit_mask, np.clip(v * val_scale, 0.0, 0.98), v)

    conv_rgb = np.round(_hsv_to_rgb_np(new_h, new_s, new_v) * 255.0)
    out_rgb = np.where(outfit_mask[..., None], conv_rgb, arr[..., :3]).astype(np.uint8)
    out_arr = np.dstack([out_rgb, arr[..., 3].astype(np.uint8)])
    return Image.fromarray(out_arr, mode="RGBA")
