#!/usr/bin/env python3
"""Skin-safe HSV outfit recoloring & modular character remix/assembly."""

from typing import Dict, Iterable, Optional, Tuple, Union
import numpy as np
from PIL import Image

NAMED_PALETTES: Dict[str, Tuple[float, float, float]] = {
    "default": (0.0, 1.0, 1.0),
    "saffron_festive": (24.0, 1.25, 1.05),
    "emerald_village": (128.0, 1.15, 0.96),
    "royal_indigo": (230.0, 1.20, 0.94),
    "crimson_mela": (348.0, 1.28, 0.98),
    "teal_monsoon": (176.0, 1.18, 0.95),
    "magenta_silk": (310.0, 1.22, 1.00),
    "mustard_harvest": (44.0, 1.25, 1.02),
    "plum_night": (278.0, 1.18, 0.92),
    "maroon_elder": (356.0, 1.15, 0.85),
    "sky_school": (204.0, 1.12, 1.04),
    "terracotta_potter": (14.0, 1.20, 0.94),
    "olive_forest": (88.0, 1.10, 0.92),
}


def _rgb_to_hsv_np(rgb: np.ndarray) -> np.ndarray:
    """Convert float RGB [0..1] array (..., 3) to HSV [0..1]."""
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    df = mx - mn

    h = np.zeros_like(mx)
    nz = df > 1e-6
    rm = (mx == r) & nz
    gm = (mx == g) & nz
    bm = (mx == b) & nz
    h[rm] = ((g[rm] - b[rm]) / df[rm]) % 6.0
    h[gm] = ((b[gm] - r[gm]) / df[gm]) + 2.0
    h[bm] = ((r[bm] - g[bm]) / df[bm]) + 4.0
    h = (h / 6.0) % 1.0

    s = np.where(mx > 1e-6, df / np.maximum(mx, 1e-6), 0.0)
    return np.stack([h, s, mx], axis=-1)


def _hsv_to_rgb_np(hsv: np.ndarray) -> np.ndarray:
    """Convert float HSV [0..1] array (..., 3) to RGB [0..1]."""
    h, s, v = hsv[..., 0] * 6.0, hsv[..., 1], hsv[..., 2]
    i = np.floor(h).astype(np.int32) % 6
    f = h - np.floor(h)
    p = v * (1.0 - s)
    q = v * (1.0 - f * s)
    t = v * (1.0 - (1.0 - f) * s)

    out = np.zeros_like(hsv)
    for k, vals in [
        (0, (v, t, p)),
        (1, (q, v, p)),
        (2, (p, v, t)),
        (3, (p, q, v)),
        (4, (t, p, v)),
        (5, (v, p, q)),
    ]:
        m = i == k
        out[m, 0], out[m, 1], out[m, 2] = vals[0][m], vals[1][m], vals[2][m]
    return np.clip(out, 0.0, 1.0)


def extract_skin_tone(
    image: Image.Image,
    head_region: Optional[Tuple[float, float, float, float]] = None,
) -> Optional[Tuple[float, float, float]]:
    """Estimate median RGB skin tone [0..255] inside head region, ignoring outlines/whites."""
    im = image.convert("RGBA")
    arr = np.array(im)
    h_im, w_im = arr.shape[:2]
    if head_region is not None:
        x0 = max(0, int(round(head_region[0] * w_im)))
        y0 = max(0, int(round(head_region[1] * h_im)))
        x1 = min(w_im, int(round(head_region[2] * w_im)))
        y1 = min(h_im, int(round(head_region[3] * h_im)))
        arr = arr[y0:y1, x0:x1]
    if arr.size == 0:
        return None
    rgb = arr[:, :, :3].astype(np.float32)
    alpha = arr[:, :, 3]
    lum = rgb.mean(axis=-1)
    # Typical cartoon skin: opaque, not black ink, not pure sclera white, warm R >= B
    mask = (
        (alpha > 200)
        & (lum > 75.0)
        & (lum < 245.0)
        & (rgb[:, :, 0] >= rgb[:, :, 2] - 4.0)
    )
    if int(mask.sum()) < 25:
        return None
    med = np.median(rgb[mask], axis=0)
    return (float(med[0]), float(med[1]), float(med[2]))


def _resolve_palette_params(palette_or_deg: Union[str, float, None]) -> Tuple[float, float, float]:
    """Resolve named palette or degree shift into (hue_shift_deg, sat_mult, val_mult)."""
    if palette_or_deg is None or palette_or_deg == "default":
        return (0.0, 1.0, 1.0)
    if isinstance(palette_or_deg, (int, float)):
        return (float(palette_or_deg), 1.0, 1.0)
    return NAMED_PALETTES.get(str(palette_or_deg), (0.0, 1.0, 1.0))


def swap_outfit_palette(
    image: Image.Image,
    palette_or_deg: Union[str, float, None],
    protect_head_top: bool = True,
    skin_rgb: Optional[Tuple[float, float, float]] = None,
    shift_hue: bool = False,
) -> Image.Image:
    """Shift outfit colors cleanly while strictly protecting skin, eyes, teeth, ink, and alpha."""
    im = image.convert("RGBA")
    if palette_or_deg is None or palette_or_deg == "default":
        return im.copy()

    hue_val, sat_mult, val_mult = _resolve_palette_params(palette_or_deg)
    arr = np.array(im)
    h_im, w_im = arr.shape[:2]
    rgb = arr[:, :, :3].astype(np.float32) / 255.0
    alpha = arr[:, :, 3]
    hsv = _rgb_to_hsv_np(rgb)

    if protect_head_top:
        ys = np.arange(h_im)[:, None] / float(max(h_im, 1))
        body_region = ys >= 0.20
    else:
        body_region = np.ones((h_im, w_im), dtype=bool)

    h_deg = hsv[:, :, 0] * 360.0
    is_skin_hue = (h_deg >= 8.0) & (h_deg <= 46.0) & (hsv[:, :, 1] < 0.72) & (hsv[:, :, 2] > 0.38)
    if skin_rgb is not None:
        sr = np.array(skin_rgb, dtype=np.float32).reshape(1, 1, 3)
        skin_dist = np.linalg.norm(arr[:, :, :3].astype(np.float32) - sr, axis=-1)
        is_skin_hue = is_skin_hue | (skin_dist < 44.0)

    is_ink = hsv[:, :, 2] < 0.22
    is_white_or_eye = (hsv[:, :, 1] < 0.14) & (hsv[:, :, 2] > 0.80)
    is_colorful = hsv[:, :, 1] >= 0.18

    mask = (alpha > 20) & body_region & (~is_skin_hue) & (~is_ink) & (~is_white_or_eye) & is_colorful
    if mask.any():
        if isinstance(palette_or_deg, (int, float)) or shift_hue:
            hsv[mask, 0] = (hsv[mask, 0] + (hue_val / 360.0)) % 1.0
        else:
            # Map colorful cloth pixels cleanly toward target palette hue
            hsv[mask, 0] = (hue_val % 360.0) / 360.0
        hsv[mask, 1] = np.clip(hsv[mask, 1] * sat_mult, 0.15, 0.92)
        hsv[mask, 2] = np.clip(hsv[mask, 2] * val_mult, 0.22, 0.96)
        out_rgb = (_hsv_to_rgb_np(hsv) * 255.0).round().astype(np.uint8)
        arr[:, :, :3] = out_rgb

    return Image.fromarray(arr, mode="RGBA")


def tint_white_base_part(
    image: Image.Image,
    target_rgb: Tuple[int, int, int],
) -> Image.Image:
    """Multiply-tint bright/white base artwork (like RGS_Dev CC0) while keeping dark outlines crisp."""
    im = image.convert("RGBA")
    arr = np.array(im).astype(np.float32)
    alpha = arr[:, :, 3:4]
    rgb = arr[:, :, :3] / 255.0
    lum = rgb.mean(axis=-1, keepdims=True)
    tint = np.array(target_rgb, dtype=np.float32).reshape(1, 1, 3) / 255.0
    # Preserve dark ink (<0.28 luminance), tint bright areas smoothly
    ink_keep = np.clip((lum - 0.18) / 0.20, 0.0, 1.0)
    tinted = rgb * (1.0 - ink_keep) + (rgb * tint) * ink_keep
    out = np.concatenate([np.clip(tinted * 255.0, 0, 255), alpha], axis=-1).round().astype(np.uint8)
    return Image.fromarray(out, mode="RGBA")


def remix_saral_sheet(
    sheet_im: Image.Image,
    regions: Dict[str, Tuple[float, float, float, float]],
    palette_name: str,
    outfit_regions: Iterable[str] = (
        "body", "upper_arm_L", "forearm_L", "upper_arm_R", "forearm_R",
        "leg_upper_L", "leg_lower_L", "leg_upper_R", "leg_lower_R",
    ),
) -> Image.Image:
    """Clone a Saral-style modular sheet and recolor only clothing parts, protecting skin/head."""
    out = sheet_im.convert("RGBA").copy()
    w_im, h_im = out.size
    skin_rgb = extract_skin_tone(out, regions.get("head"))

    for rname in outfit_regions:
        box = regions.get(rname)
        if not box:
            continue
        x0 = max(0, int(round(box[0] * w_im)))
        y0 = max(0, int(round(box[1] * h_im)))
        x1 = min(w_im, int(round(box[2] * w_im)))
        y1 = min(h_im, int(round(box[3] * h_im)))
        if x1 <= x0 or y1 <= y0:
            continue
        crop = out.crop((x0, y0, x1, y1))
        recolored = swap_outfit_palette(
            crop,
            palette_name,
            protect_head_top=False,
            skin_rgb=skin_rgb,
        )
        out.paste(recolored, (x0, y0))
    return out


def mix_saral_characters(
    head_sheet: Image.Image,
    body_sheet: Image.Image,
    regions: Dict[str, Tuple[float, float, float, float]],
    palette_name: Optional[str] = None,
) -> Image.Image:
    """Combine facial/hair identity from head_sheet with body/limb outfit from body_sheet."""
    base = body_sheet.convert("RGBA").copy()
    head_src = head_sheet.convert("RGBA")
    if head_src.size != base.size:
        head_src = head_src.resize(base.size, Image.Resampling.LANCZOS)

    w_im, h_im = base.size
    head_prefixes = ("head", "hair_", "brow_", "mouth_", "eye_")
    for rname, box in regions.items():
        if not any(rname.startswith(p) for p in head_prefixes):
            continue
        x0 = max(0, int(round(box[0] * w_im)))
        y0 = max(0, int(round(box[1] * h_im)))
        x1 = min(w_im, int(round(box[2] * w_im)))
        y1 = min(h_im, int(round(box[3] * h_im)))
        if x1 > x0 and y1 > y0:
            base.paste(head_src.crop((x0, y0, x1, y1)), (x0, y0))

    if palette_name and palette_name != "default":
        base = remix_saral_sheet(base, regions, palette_name)
    return base


def _fit_center(src: Image.Image, box_px: Tuple[int, int, int, int], pad: float = 0.08) -> Tuple[Image.Image, Tuple[int, int]]:
    """Resize src preserving aspect ratio to fit inside box_px with padding."""
    x0, y0, x1, y1 = box_px
    bw = max(4, int((x1 - x0) * (1.0 - 2 * pad)))
    bh = max(4, int((y1 - y0) * (1.0 - 2 * pad)))
    scale = min(bw / max(src.width, 1), bh / max(src.height, 1))
    nw, nh = max(2, int(round(src.width * scale))), max(2, int(round(src.height * scale)))
    resized = src.resize((nw, nh), Image.Resampling.LANCZOS)
    px = x0 + (x1 - x0 - nw) // 2
    py = y0 + (y1 - y0 - nh) // 2
    return resized, (px, py)


def _norm_to_px(box: Tuple[float, float, float, float], w: int, h: int) -> Tuple[int, int, int, int]:
    return (int(round(box[0] * w)), int(round(box[1] * h)), int(round(box[2] * w)), int(round(box[3] * h)))


def assemble_kenney_character_sheet(
    parts: Dict[str, Image.Image],
    regions: Dict[str, Tuple[float, float, float, float]],
    sheet_size: Tuple[int, int] = (1024, 1024),
) -> Image.Image:
    """Pack Kenney Modular/Toon HD parts into a standardized kenney_modular_v1 1024x1024 RGBA sheet."""
    w, h = sheet_size
    sheet = Image.new("RGBA", sheet_size, (0, 0, 0, 0))

    # Build composed head (skin head + eyes + nose + brows + hair) without baking mouth
    head_base = parts["head"].convert("RGBA").copy()
    hw, hh = head_base.size
    face_canvas = Image.new("RGBA", (int(hw * 1.45), int(hh * 1.45)), (0, 0, 0, 0))
    fx = (face_canvas.width - hw) // 2
    fy = (face_canvas.height - hh) // 2 + int(hh * 0.08)
    face_canvas.alpha_composite(head_base, (fx, fy))

    if "eye" in parts and parts["eye"] is not None:
        eye = parts["eye"].convert("RGBA")
        ey = fy + int(hh * 0.42) - eye.height // 2
        face_canvas.alpha_composite(eye, (fx + int(hw * 0.34) - eye.width // 2, ey))
        face_canvas.alpha_composite(eye, (fx + int(hw * 0.66) - eye.width // 2, ey))
    if "nose" in parts and parts["nose"] is not None:
        nose = parts["nose"].convert("RGBA")
        face_canvas.alpha_composite(nose, (fx + (hw - nose.width) // 2, fy + int(hh * 0.56) - nose.height // 2))
    if "brow" in parts and parts["brow"] is not None:
        brow = parts["brow"].convert("RGBA")
        by = fy + int(hh * 0.28) - brow.height // 2
        bw_half = brow.resize((max(4, int(hw * 0.26)), max(4, brow.height)), Image.Resampling.LANCZOS)
        face_canvas.alpha_composite(bw_half, (fx + int(hw * 0.34) - bw_half.width // 2, by))
        face_canvas.alpha_composite(bw_half.transpose(Image.Transpose.FLIP_LEFT_RIGHT), (fx + int(hw * 0.66) - bw_half.width // 2, by))
    if "hair" in parts and parts["hair"] is not None:
        hair = parts["hair"].convert("RGBA")
        scale_h = (hw * 1.05) / max(hair.width, 1)
        hair_r = hair.resize((max(4, int(hair.width * scale_h)), max(4, int(hair.height * scale_h))), Image.Resampling.LANCZOS)
        face_canvas.alpha_composite(hair_r, (fx + (hw - hair_r.width) // 2, max(0, fy - int(hair_r.height * 0.32))))

    hb = face_canvas.getbbox()
    if hb:
        face_canvas = face_canvas.crop(hb)

    # Compose body = shirt + pants_top if separate
    body_base = parts["shirt"].convert("RGBA").copy()
    if "pants_top" in parts and parts["pants_top"] is not None:
        pt = parts["pants_top"].convert("RGBA")
        comp = Image.new("RGBA", (max(body_base.width, pt.width), body_base.height + int(pt.height * 0.6)), (0, 0, 0, 0))
        comp.alpha_composite(body_base, ((comp.width - body_base.width) // 2, 0))
        comp.alpha_composite(pt, ((comp.width - pt.width) // 2, body_base.height - int(pt.height * 0.35)))
        body_base = comp

    # Compose arm & leg
    arm_base = parts["arm"].convert("RGBA").copy()
    if "sleeve" in parts and parts["sleeve"] is not None:
        sl = parts["sleeve"].convert("RGBA")
        arm_base.alpha_composite(sl.resize((arm_base.width, min(arm_base.height, sl.height)), Image.Resampling.LANCZOS), (0, 0))

    leg_base = parts["leg"].convert("RGBA").copy()
    if "pants_leg" in parts and parts["pants_leg"] is not None:
        pl = parts["pants_leg"].convert("RGBA")
        leg_base.alpha_composite(pl.resize((leg_base.width, int(leg_base.height * 0.85)), Image.Resampling.LANCZOS), (0, 0))
    if "shoe" in parts and parts["shoe"] is not None:
        sh = parts["shoe"].convert("RGBA")
        sh_r = sh.resize((max(4, leg_base.width), max(4, int(leg_base.height * 0.28))), Image.Resampling.LANCZOS)
        leg_base.alpha_composite(sh_r, (0, leg_base.height - sh_r.height))

    # Split vertical upper/lower arm & leg cleanly when not split natively
    ua_im = arm_base.crop((0, 0, arm_base.width, max(4, int(arm_base.height * 0.56))))
    fa_im = arm_base.crop((0, max(0, int(arm_base.height * 0.44)), arm_base.width, arm_base.height))
    ul_im = leg_base.crop((0, 0, leg_base.width, max(4, int(leg_base.height * 0.55))))
    ll_im = leg_base.crop((0, max(0, int(leg_base.height * 0.45)), leg_base.width, leg_base.height))

    mapping = {
        "head": face_canvas,
        "body": body_base,
        "upper_arm_L": ua_im,
        "upper_arm_R": ua_im.transpose(Image.Transpose.FLIP_LEFT_RIGHT),
        "forearm_L": fa_im,
        "forearm_R": fa_im.transpose(Image.Transpose.FLIP_LEFT_RIGHT),
        "leg_upper_L": ul_im,
        "leg_upper_R": ul_im.transpose(Image.Transpose.FLIP_LEFT_RIGHT),
        "leg_lower_L": ll_im,
        "leg_lower_R": ll_im.transpose(Image.Transpose.FLIP_LEFT_RIGHT),
        "hand_open": parts["hand"].convert("RGBA"),
        "hand_fist": parts["hand"].convert("RGBA"),
        "mouth_idle": parts["mouth_idle"].convert("RGBA"),
        "mouth_happy": parts["mouth_happy"].convert("RGBA"),
        "mouth_scared": parts["mouth_scared"].convert("RGBA"),
        "mouth_angry": parts["mouth_angry"].convert("RGBA"),
        "mouth_shocked": parts["mouth_shocked"].convert("RGBA"),
    }

    for key, src_im in mapping.items():
        if key not in regions:
            continue
        fitted, pos = _fit_center(src_im, _norm_to_px(regions[key], w, h))
        sheet.alpha_composite(fitted, pos)
    return sheet


def assemble_rgs_character_sheet(
    parts: Dict[str, Image.Image],
    regions: Dict[str, Tuple[float, float, float, float]],
    outfit_rgb: Tuple[int, int, int],
    hair_rgb: Tuple[int, int, int],
    skin_rgb: Tuple[int, int, int],
    sheet_size: Tuple[int, int] = (1024, 1024),
) -> Image.Image:
    """Assemble tinted CC0 RGS_Dev 2048x2048 parts into rgs_modular_v1 1024x1024 RGBA sheet."""
    w, h = sheet_size
    sheet = Image.new("RGBA", sheet_size, (0, 0, 0, 0))

    head_t = tint_white_base_part(parts["head"], skin_rgb)
    body_t = tint_white_base_part(parts["body"], outfit_rgb)
    hair_t = tint_white_base_part(parts["hair"], hair_rgb)
    eyes_t = parts["eyes"].convert("RGBA")
    hand_l = tint_white_base_part(parts["hand_L"], skin_rgb)
    hand_r = tint_white_base_part(parts["hand_R"], skin_rgb)
    foot_l = tint_white_base_part(parts["foot_L"], outfit_rgb)
    foot_r = tint_white_base_part(parts["foot_R"], outfit_rgb)

    # Composite aligned full-canvas head + eyes + hair, then tight crop
    comp_head = Image.new("RGBA", head_t.size, (0, 0, 0, 0))
    comp_head.alpha_composite(head_t)
    comp_head.alpha_composite(eyes_t)
    comp_head.alpha_composite(hair_t)
    hb = comp_head.getbbox()
    head_crop = comp_head.crop(hb) if hb else comp_head

    def _crop_nz(im: Image.Image) -> Image.Image:
        b = im.getbbox()
        return im.crop(b) if b else im

    body_crop = _crop_nz(body_t)
    hl_crop = _crop_nz(hand_l)
    hr_crop = _crop_nz(hand_r)
    fl_crop = _crop_nz(foot_l)
    fr_crop = _crop_nz(foot_r)

    mapping = {
        "head": head_crop,
        "body": body_crop,
        "upper_arm_L": hl_crop,
        "upper_arm_R": hr_crop,
        "forearm_L": hl_crop,
        "forearm_R": hr_crop,
        "leg_upper_L": fl_crop,
        "leg_upper_R": fr_crop,
        "leg_lower_L": fl_crop,
        "leg_lower_R": fr_crop,
        "hand_open": hl_crop,
        "hand_fist": hr_crop,
        "mouth_idle": _crop_nz(parts["mouth_idle"]),
        "mouth_happy": _crop_nz(parts["mouth_happy"]),
        "mouth_scared": _crop_nz(parts["mouth_scared"]),
        "mouth_angry": _crop_nz(parts["mouth_angry"]),
        "mouth_shocked": _crop_nz(parts["mouth_shocked"]),
    }

    for key, src_im in mapping.items():
        if key not in regions:
            continue
        fitted, pos = _fit_center(src_im, _norm_to_px(regions[key], w, h))
        sheet.alpha_composite(fitted, pos)
    return sheet
