#!/usr/bin/env python3
"""2.5D TV-Cartoon Studio Animator: Auto Speaker/Reaction Close-Ups, RMS Lip-Sync, Blinking, Gestures, Parallax Scroll & Vanish FX."""

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont, features

from asset_manifest import (
    AssetLibrary,
    crop_atlas_frame,
    load_sprite_atlas,
    resolve_asset,
    resolve_asset_file,
    resolve_asset_root,
)
from outfit_swap import swap_outfit_palette
from lipsync_rhubarb import viseme_at
from puppet_rig_engine import (
    PuppetRigRenderer,
    SpriteSheetAnimator,
    apply_ambient_lighting,
    draw_ground_contact_shadow,
    select_puppet_preset,
)

CROSS_DISSOLVE_SEC = 0.35

DEVANAGARI_FONT_CANDIDATES = [
    "/usr/share/fonts/truetype/noto/NotoSansDevanagari-Bold.ttf",
    "/usr/share/fonts/opentype/noto/NotoSansDevanagari-Bold.ttf",
    "/usr/share/fonts/truetype/noto/NotoSansDevanagari-Regular.ttf",
    "/system/fonts/NotoSansDevanagari-VF.ttf",
    "/system/fonts/NotoSansDevanagariUI-VF.ttf",
]


def ease_in_out_cubic(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return 4 * t * t * t if t < 0.5 else 1 - pow(-2 * t + 2, 3) / 2


def load_devanagari_font(size: int) -> ImageFont.FreeTypeFont:
    kwargs = {}
    if hasattr(features, "check") and features.check("raqm"):
        kwargs["layout_engine"] = ImageFont.Layout.RAQM
    for fp in DEVANAGARI_FONT_CANDIDATES:
        if Path(fp).exists():
            try:
                return ImageFont.truetype(fp, size=size, **kwargs)
            except Exception:
                try:
                    return ImageFont.truetype(fp, size=size)
                except Exception:
                    continue
    return ImageFont.load_default()


def chunk_caption_words(text: str, max_words: int = 5) -> List[str]:
    words = text.strip().split()
    if not words:
        return []
    return [" ".join(words[i:i + max_words]) for i in range(0, len(words), max_words)]


def draw_shorts_caption(canvas: Image.Image, text: str, line_prog: float, font: ImageFont.FreeTypeFont) -> None:
    """Render RAQM-shaped Devanagari word-chunk caption at ~80% height for 9:16 Shorts."""
    chunks = chunk_caption_words(text, max_words=5)
    if not chunks:
        return
    idx = min(len(chunks) - 1, max(0, int(line_prog * len(chunks))))
    caption = chunks[idx]

    W, H = canvas.size
    draw = ImageDraw.Draw(canvas, "RGBA")
    bbox = draw.textbbox((0, 0), caption, font=font)
    tw = max(1, bbox[2] - bbox[0])
    th = max(1, bbox[3] - bbox[1])
    pad_x, pad_y = 34, 20
    cx = W // 2
    cy = int(H * 0.80)
    box = (cx - tw // 2 - pad_x, cy - th // 2 - pad_y, cx + tw // 2 + pad_x, cy + th // 2 + pad_y)
    draw.rounded_rectangle(box, radius=22, fill=(14, 16, 26, 205), outline=(255, 210, 92, 220), width=3)
    draw.text((cx - tw // 2 - bbox[0], cy - th // 2 - bbox[1]), caption, font=font, fill=(255, 255, 255, 255))


def apply_horizontal_motion_blur(im: Image.Image, radius: int = 6) -> Image.Image:
    """Fast directional horizontal blur for moving train/scenery or vanish effect."""
    if radius <= 1:
        return im
    arr = np.array(im, dtype=np.float32)
    k = min(15, max(3, int(radius) | 1))
    out = np.zeros_like(arr)
    half = k // 2
    for dx in range(-half, half + 1):
        out += np.roll(arr, dx, axis=1)
    out /= float(k)
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode=im.mode)


def render_scrolling_parallax_layer(
    stage: Image.Image,
    layer_img: Image.Image,
    t_sec: float,
    scroll_speed_x: float = -0.18,
    y_frac: float = 0.0,
) -> None:
    """Tile and scroll a seamless horizontal scenery layer behind foreground windows/cutouts."""
    W, H = stage.size
    lw, lh = layer_img.size
    offset = int((t_sec * scroll_speed_x * lw)) % lw
    y_px = int(H * y_frac)
    # Blit wrapped tiles across full stage width
    x = -offset
    if x > 0:
        x -= lw
    while x < W:
        if layer_img.mode == "RGBA":
            stage.alpha_composite(layer_img, dest=(x, y_px))
        else:
            stage.paste(layer_img, (x, y_px))
        x += lw


def apply_vanish_fx(im: Image.Image, t_sec: float, vanish_cfg: Optional[Dict[str, Any]]) -> Tuple[Optional[Image.Image], float]:
    """Smooth 0.8s alpha fade-out + soft upward mist dissolve; returns (processed_img_or_None, opacity)."""
    if not vanish_cfg:
        return im, 1.0
    v_start = float(vanish_cfg.get("start_sec", 0.0))
    v_dur = max(0.05, float(vanish_cfg.get("duration_sec", 0.8)))
    if t_sec < v_start:
        return im, 1.0
    prog = (t_sec - v_start) / v_dur
    if prog >= 1.0:
        return None, 0.0
    eased = ease_in_out_cubic(prog)
    opacity = max(0.0, 1.0 - eased)
    mist = im.filter(ImageFilter.GaussianBlur(radius=max(0.5, 14.0 * eased)))
    arr = np.array(mist, dtype=np.float32)
    arr[..., :3] = np.clip(arr[..., :3] * (1.0 - 0.35 * eased) + 215.0 * (0.35 * eased), 0.0, 255.0)
    arr[..., 3] *= opacity
    dissolved = Image.fromarray(arr.astype(np.uint8), mode="RGBA")
    rise_px = int(round(im.height * 0.08 * eased))
    if rise_px > 0:
        shifted = Image.new("RGBA", im.size, (0, 0, 0, 0))
        shifted.alpha_composite(dissolved.crop((0, rise_px, im.width, im.height)), dest=(0, 0))
        dissolved = shifted
    return dissolved, opacity


def load_scene_scale_rules(rules_path: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
    """Load character-to-background scale and ground-plane rules from configs/scene_scale_rules.json."""
    cand = Path(rules_path) if rules_path else (Path(__file__).resolve().parent.parent / "configs" / "scene_scale_rules.json")
    if cand.exists():
        return json.loads(cand.read_text(encoding="utf-8"))
    return {
        "min_actor_separation_x": 0.18,
        "rules": {
            "wide_outdoor": {"scale_min": 0.38, "scale_max": 0.45, "default_scale": 0.42, "ground_y_min": 0.85, "ground_y_max": 0.90, "default_y": 0.88},
            "medium_closeup": {"scale_min": 0.58, "scale_max": 0.68, "default_scale": 0.62, "ground_y_min": 0.88, "ground_y_max": 0.94, "default_y": 0.90},
            "train_interior_seated": {"scale_min": 0.42, "scale_max": 0.48, "default_scale": 0.45, "ground_y_min": 0.84, "ground_y_max": 0.92, "default_y": 0.88},
        },
    }


def classify_scene_scale_rule(scene_cfg: Dict[str, Any]) -> str:
    """Determine scale rule profile from scene shot_type, background, or seated actors."""
    explicit = str(scene_cfg.get("scale_profile", "")).strip()
    if explicit:
        return explicit
    bg = str(scene_cfg.get("background", "")).lower()
    mood = str(scene_cfg.get("mood", "")).lower()
    has_seated = any(a.get("sitting", False) for a in scene_cfg.get("actors", []))
    if has_seated or "train" in bg or "train" in mood:
        return "train_interior_seated"
    return "wide_outdoor"


def enforce_actor_separation(actors: List[Dict[str, Any]], min_sep: float = 0.18) -> None:
    """Enforce horizontal spacing >= min_sep between actors in a scene to prevent overlap."""
    if len(actors) < 2:
        return
    ordered = sorted(actors, key=lambda a: float(a.get("x", 0.5)))
    for i in range(1, len(ordered)):
        prev_x = float(ordered[i - 1].get("x", 0.5))
        cur_x = float(ordered[i].get("x", 0.5))
        if cur_x - prev_x < min_sep:
            ordered[i]["x"] = min(0.92, round(prev_x + min_sep, 4))


def apply_scene_scale_rules(scene_cfg: Dict[str, Any], rules_cfg: Dict[str, Any]) -> None:
    """Clamp actor scale & y ground-plane to scene_scale_rules and enforce horizontal separation."""
    if scene_cfg.get("enforce_scale_rules", True) is False:
        return
    prof_name = classify_scene_scale_rule(scene_cfg)
    rule = rules_cfg.get("rules", {}).get(prof_name)
    if not rule:
        return
    s_min, s_max = float(rule["scale_min"]), float(rule["scale_max"])
    y_min, y_max = float(rule["ground_y_min"]), float(rule["ground_y_max"])
    for act in scene_cfg.get("actors", []):
        if act.get("scale") is None:
            act["scale"] = float(rule["default_scale"])
        else:
            act["scale"] = max(s_min, min(s_max, float(act["scale"])))
        if act.get("y") is None:
            act["y"] = float(rule["default_y"])
        else:
            act["y"] = max(y_min, min(y_max, float(act["y"])))
    if prof_name == "train_interior_seated" and not scene_cfg.get("seat_mask_overlay") and rule.get("seat_mask"):
        scene_cfg["seat_mask_overlay"] = rule["seat_mask"]
    enforce_actor_separation(scene_cfg.get("actors", []), float(rules_cfg.get("min_actor_separation_x", 0.18)))


def crop_zoom_pan_stage(
    stage_img: Image.Image,
    out_w: int,
    out_h: int,
    zoom: float,
    focus_x: float = 0.5,
    focus_y: float = 0.5,
) -> Image.Image:
    """Apply virtual camera zoom & focus crop on the unified scene stage."""
    bw, bh = stage_img.size
    target_aspect = out_w / max(1, out_h)
    src_aspect = bw / max(1, bh)

    if src_aspect > target_aspect:
        base_h = bh
        base_w = int(round(bh * target_aspect))
    else:
        base_w = bw
        base_h = int(round(bw / target_aspect))

    zoom = max(1.0, zoom)
    cw = max(2, int(base_w / zoom))
    ch = max(2, int(base_h / zoom))
    cx_center = int(bw * focus_x)
    cy_center = int(bh * focus_y)
    cx = max(0, min(bw - cw, cx_center - cw // 2))
    cy = max(0, min(bh - ch, cy_center - ch // 2))

    if cw == bw and ch == bh and (out_w, out_h) == (bw, bh):
        return stage_img
    return stage_img.crop((cx, cy, cx + cw, cy + ch)).resize((out_w, out_h), Image.Resampling.BILINEAR)


def composite_actor(
    canvas: Image.Image,
    actor_img: Image.Image,
    x_frac: float,
    y_frac: float,
    scale_h: float,
    facing: str,
    breath_dy: float,
    squash_x: float,
    stretch_y: float,
    tilt_deg: float,
    pivot: Tuple[float, float] = (0.5, 1.0),
) -> None:
    W, H = canvas.size
    target_h = max(10, int(H * scale_h * stretch_y))
    aspect = actor_img.width / max(1, actor_img.height)
    target_w = max(10, int(target_h * aspect * squash_x))
    im = actor_img.resize((target_w, target_h), Image.Resampling.BILINEAR)

    piv_x, piv_y = pivot
    if facing == "left":
        im = im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        piv_x = 1.0 - piv_x
    if abs(tilt_deg) > 0.15:
        im = im.rotate(tilt_deg, resample=Image.Resampling.BILINEAR, expand=True)

    px = int(W * x_frac - im.width * piv_x)
    py = int(H * y_frac - im.height * piv_y + breath_dy)
    canvas.alpha_composite(im, dest=(px, py))


def build_scene_shot_cuts(
    scene_cfg: Dict[str, Any],
    s_start: float,
    s_end: float,
    lines: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Build dynamic TV-cartoon shot list: Wide Establishing, 1.7x-2.0x Speaker Close-Up, and Listener Reaction Cuts."""
    if scene_cfg.get("auto_cuts") is False:
        cam = scene_cfg.get("camera", {})
        return [{
            "start": s_start, "end": s_end, "type": "wide",
            "zoom_start": cam.get("zoom_start", 1.0), "zoom_end": cam.get("zoom_end", 1.06),
            "focus_x": 0.5 + cam.get("pan_x", 0.0), "focus_y": 0.5,
            "target_actor": None, "reaction_emotion": None,
        }]

    actors = scene_cfg.get("actors", [])
    actor_map = {a["id"]: a for a in actors}
    cam = scene_cfg.get("camera", {})
    shots: List[Dict[str, Any]] = []

    if not lines:
        # Subdivide non-timed scene into 3.5s wide/close-up beats
        dur = max(0.5, s_end - s_start)
        beat = min(4.0, max(2.5, dur / 2.0))
        cur = s_start
        idx = 0
        while cur < s_end - 0.05:
            nxt = min(s_end, cur + beat)
            if idx % 2 == 1 and actors:
                act = actors[(idx // 2) % len(actors)]
                shots.append({
                    "start": cur, "end": nxt, "type": "speaker_closeup",
                    "zoom_start": 1.75, "zoom_end": 1.84,
                    "focus_x": act["x"], "focus_y": max(0.28, act["y"] - act["scale"] * 0.62),
                    "target_actor": act["id"], "reaction_emotion": None,
                })
            else:
                shots.append({
                    "start": cur, "end": nxt, "type": "wide",
                    "zoom_start": cam.get("zoom_start", 1.0), "zoom_end": cam.get("zoom_end", 1.06),
                    "focus_x": 0.5 + cam.get("pan_x", 0.0), "focus_y": 0.5,
                    "target_actor": None, "reaction_emotion": None,
                })
            cur = nxt
            idx += 1
        return shots

    # Opening establishing wide shot (first 3.2s or first line's start)
    cursor = s_start
    for l_idx, ln in enumerate(lines):
        ls = max(cursor, float(ln.get("start_sec", cursor)))
        le = max(ls + 0.4, float(ln.get("end_sec", s_end)))
        spk = ln.get("speaker", "narrator")
        dur = le - ls

        # First beat in scene opens wide for 3.2s before cutting in
        if l_idx == 0:
            wide_end = min(le, ls + 2.8)
            shots.append({
                "start": cursor, "end": wide_end, "type": "wide",
                "zoom_start": cam.get("zoom_start", 1.0), "zoom_end": cam.get("zoom_end", 1.07),
                "focus_x": 0.5, "focus_y": 0.5,
                "target_actor": None, "reaction_emotion": None,
            })
            cursor = wide_end
            if cursor >= le - 0.5:
                continue
            ls = cursor
            dur = le - ls

        if spk in actor_map:
            act = actor_map[spk]
            others = [a for a in actors if a["id"] != spk]
            react_id = ln.get("reaction_speaker") or (others[0]["id"] if others else None)
            react_emo = ln.get("reaction_emotion", "shocked")

            if dur >= 3.6 and react_id and react_id in actor_map:
                # Split long dialogue: Speaker Close-Up -> Listener Reaction Cut -> Speaker Close-Up
                t1 = ls + dur * 0.48
                t2 = ls + dur * 0.74
                r_act = actor_map[react_id]
                shots.append({
                    "start": ls, "end": t1, "type": "speaker_closeup",
                    "zoom_start": 1.78, "zoom_end": 1.88,
                    "focus_x": act["x"], "focus_y": max(0.28, act["y"] - act["scale"] * 0.62),
                    "target_actor": spk, "reaction_emotion": None,
                })
                shots.append({
                    "start": t1, "end": t2, "type": "listener_reaction",
                    "zoom_start": 1.74, "zoom_end": 1.80,
                    "focus_x": r_act["x"], "focus_y": max(0.28, r_act["y"] - r_act["scale"] * 0.62),
                    "target_actor": react_id, "reaction_emotion": react_emo,
                })
                shots.append({
                    "start": t2, "end": le, "type": "speaker_closeup",
                    "zoom_start": 1.82, "zoom_end": 1.92,
                    "focus_x": act["x"], "focus_y": max(0.28, act["y"] - act["scale"] * 0.62),
                    "target_actor": spk, "reaction_emotion": None,
                })
            else:
                shots.append({
                    "start": ls, "end": le, "type": "speaker_closeup",
                    "zoom_start": 1.76, "zoom_end": 1.86,
                    "focus_x": act["x"], "focus_y": max(0.28, act["y"] - act["scale"] * 0.62),
                    "target_actor": spk, "reaction_emotion": None,
                })
        else:
            # Narrator beat: alternate Wide and 1.72x Medium/Close-Up every ~4.2s
            cur = ls
            sub_idx = 0
            while cur < le - 0.1:
                nxt = min(le, cur + 4.2)
                if sub_idx % 2 == 1 and actors:
                    act = actors[(l_idx + sub_idx) % len(actors)]
                    shots.append({
                        "start": cur, "end": nxt, "type": "speaker_closeup",
                        "zoom_start": 1.70, "zoom_end": 1.76,
                        "focus_x": act["x"], "focus_y": max(0.30, act["y"] - act["scale"] * 0.58),
                        "target_actor": act["id"], "reaction_emotion": None,
                    })
                else:
                    shots.append({
                        "start": cur, "end": nxt, "type": "wide",
                        "zoom_start": 1.01, "zoom_end": 1.07,
                        "focus_x": 0.5, "focus_y": 0.5,
                        "target_actor": None, "reaction_emotion": None,
                    })
                cur = nxt
                sub_idx += 1
        cursor = le

    if cursor < s_end - 0.05:
        shots.append({
            "start": cursor, "end": s_end, "type": "wide",
            "zoom_start": 1.02, "zoom_end": 1.0,
            "focus_x": 0.5, "focus_y": 0.5,
            "target_actor": None, "reaction_emotion": None,
        })
    return shots or [{
        "start": s_start, "end": s_end, "type": "wide",
        "zoom_start": 1.0, "zoom_end": 1.05, "focus_x": 0.5, "focus_y": 0.5,
        "target_actor": None, "reaction_emotion": None,
    }]


def _resolve_background(scene: Dict[str, Any], lib: Optional[AssetLibrary], asset_root: Path, W: int, H: int) -> Image.Image:
    if lib is not None and scene.get("background_id"):
        item = lib.get(scene["background_id"])
        if item:
            p = lib.resolve_path(item)
            if p.exists():
                return Image.open(p).convert("RGBA").resize((W, H), Image.Resampling.BILINEAR)
    if "background" in scene and scene["background"]:
        p = resolve_asset_file(scene["background"], asset_root=asset_root)
        if p.exists():
            return Image.open(p).convert("RGBA").resize((W, H), Image.Resampling.BILINEAR)
    if lib is not None:
        auto = scene.get("auto_pick_background")
        if auto:
            item = lib.pick(auto.get("category", "village_house_town_backgrounds"), tags=auto.get("tags"))
            if item:
                p = lib.resolve_path(item)
                if p.exists():
                    return Image.open(p).convert("RGBA").resize((W, H), Image.Resampling.BILINEAR)
    raise FileNotFoundError(f"Could not resolve background for scene {scene.get('id')}")


def select_lip_sync_pose(
    is_talking: bool,
    norm_amp: float,
    t_sec: float,
    s_prog: float,
    actor_cfg: Dict[str, Any],
    shot: Optional[Dict[str, Any]] = None,
) -> str:
    """Select sprite-atlas pose from real audio RMS amplitude, blink cadence, sitting state, and shot reaction."""
    aid = actor_cfg["id"]
    if shot and shot.get("type") == "listener_reaction" and shot.get("target_actor") == aid:
        if shot.get("reaction_emotion"):
            return str(shot["reaction_emotion"])

    if actor_cfg.get("pose") and not is_talking:
        return str(actor_cfg["pose"])

    if s_prog < 0.12 and actor_cfg.get("walk_in", False):
        return "walk_1" if int(t_sec * 6.0) % 2 == 0 else "walk_2"

    # Natural eye blink (~180ms every 3.4s, staggered by actor x)
    blink_phase = (t_sec + actor_cfg.get("x", 0.5) * 1.1) % 3.4
    if blink_phase < 0.18 and not is_talking:
        return "eyes_closed"

    if is_talking:
        if norm_amp >= 0.48:
            return "talk_both_hands" if int(t_sec * 3.0) % 3 == 0 else "talk_wide"
        if norm_amp >= 0.14:
            return "talk_one_hand" if int(t_sec * 3.0) % 3 == 0 else "talk_open"
        return "closed"

    if actor_cfg.get("sitting", False):
        return "sit_idle"
    if actor_cfg.get("emotion"):
        return str(actor_cfg["emotion"])
    return "stand_idle"


def _render_scene_frame(
    scene_cfg: Dict[str, Any],
    lines: List[Dict[str, Any]],
    shots: List[Dict[str, Any]],
    t_sec: float,
    s_start: float,
    s_end: float,
    f_idx: int,
    W: int,
    H: int,
    is_shorts: bool,
    bgs: Dict[str, Image.Image],
    parallax_cache: Dict[str, List[Tuple[Image.Image, float, float]]],
    overlays_cache: Dict[str, Image.Image],
    chars: Dict[str, Image.Image],
    atlases: Dict[str, Tuple[Image.Image, Dict[str, Any]]],
    rigs: Dict[str, PuppetRigRenderer],
    pose_crop_cache: Dict[Tuple[str, str], Tuple[Image.Image, Tuple[float, float]]],
    props_cache: Dict[str, Image.Image],
    rms: List[float],
    rms_p90: float,
    visemes: Dict[str, Any],
    caption_font: Optional[ImageFont.FreeTypeFont],
    sprite_strips: Optional[Dict[str, SpriteSheetAnimator]] = None,
    seat_masks_cache: Optional[Dict[str, Image.Image]] = None,
) -> Image.Image:
    sid = scene_cfg["id"]
    s_prog = (t_sec - s_start) / max(0.01, (s_end - s_start))

    # Build base stage at world resolution (bg + scrolling parallax + window/coach overlay)
    stage = bgs[sid].copy()
    for layer_img, speed_x, y_frac in parallax_cache.get(sid, []):
        render_scrolling_parallax_layer(stage, layer_img, t_sec, scroll_speed_x=speed_x, y_frac=y_frac)
    if sid in overlays_cache:
        stage.alpha_composite(overlays_cache[sid], dest=(0, 0))

    # Active shot cut
    active_shot = shots[-1]
    for sh in shots:
        if sh["start"] <= t_sec <= sh["end"] + 0.05:
            active_shot = sh
            break
    sh_prog = ease_in_out_cubic((t_sec - active_shot["start"]) / max(0.05, active_shot["end"] - active_shot["start"]))
    zoom = active_shot["zoom_start"] + (active_shot["zoom_end"] - active_shot["zoom_start"]) * sh_prog

    # Audio RMS & active speaker
    amp = rms[f_idx] if f_idx < len(rms) else (0.04 if (f_idx % 20) < 10 else 0.005)
    norm_amp = min(1.0, amp / max(0.02, rms_p90))
    speaking_id = None
    active_line = None
    for ln in lines:
        if ln.get("start_sec", 0.0) <= t_sec <= ln.get("end_sec", 0.0):
            speaking_id = ln["speaker"]
            active_line = ln
            break

    scale_mul = 0.72 if is_shorts else 1.0
    y_shift = -0.05 if is_shorts else 0.0

    for a_idx, actor in enumerate(scene_cfg.get("actors", [])):
        aid = actor["id"]
        is_talking = (speaking_id == aid) or (speaking_id is None and a_idx == 0 and norm_amp >= 0.14)
        breath_dy = math.sin(t_sec * 2.4 + a_idx * 1.3) * 3.5
        talk_energy = norm_amp if is_talking else 0.0
        stretch_y = 1.0 + 0.020 * talk_energy * abs(math.sin(t_sec * 12.0))
        squash_x = 1.0 / math.sqrt(stretch_y)
        tilt = math.sin(t_sec * 4.5 + a_idx) * (2.2 * talk_energy + 0.35)

        scene_mood = str(scene_cfg.get("mood") or scene_cfg.get("background", ""))
        stage_w_s, stage_h_s = stage.size

        # Walk/Run Sprite-Strip mode (e.g., SpriteAI / Kenney / RGS horizontal strip)
        strip_key = actor.get("sprite_strip") or aid
        if sprite_strips and (actor.get("use_sprite_strip") or (actor.get("pose") in ("walk", "run") and strip_key in sprite_strips)) and strip_key in sprite_strips:
            target_px_h = max(60, int(stage_h_s * actor["scale"] * scale_mul))
            anim_im, anim_piv = sprite_strips[strip_key].sample_frame(
                t_sec, target_h=target_px_h, facing=actor.get("facing", "right")
            )
            anim_im, opacity = apply_vanish_fx(anim_im, t_sec, actor.get("vanish"))
            if anim_im is None or opacity <= 0.01:
                continue
            anim_im = apply_ambient_lighting(anim_im, scene_mood)
            ax_frac = float(actor.get("x", 0.5))
            if actor.get("walk_speed_x"):
                ax_frac = (ax_frac + float(actor["walk_speed_x"]) * (t_sec - s_start)) % 1.15 - 0.05
            foot_x = int(stage_w_s * ax_frac)
            foot_y = int(stage_h_s * (actor["y"] + y_shift))
            if not actor.get("sitting", False):
                draw_ground_contact_shadow(stage, foot_x, foot_y - 4, anim_im.width, alpha_max=85)
            stage.alpha_composite(anim_im, dest=(int(foot_x - anim_im.width * anim_piv[0]), int(foot_y - anim_im.height * anim_piv[1])))
            continue

        if aid in rigs:
            preset, eye_state = select_puppet_preset(is_talking, norm_amp, t_sec, s_prog, actor, shot=active_shot)
            spk_key = speaking_id if speaking_id == aid else aid
            cues_by_spk = visemes.get("cues_by_speaker", {}) if visemes else {}
            frames_by_spk = visemes.get("frames_by_speaker", {}) if visemes else {}
            if is_talking and spk_key in frames_by_spk and f_idx < len(frames_by_spk[spk_key]):
                mv = frames_by_spk[spk_key][f_idx]
            elif is_talking and spk_key in cues_by_spk:
                mv = viseme_at(cues_by_spk[spk_key], t_sec)
            elif is_talking:
                mv = "X" if norm_amp < 0.12 else ("B" if norm_amp < 0.32 else ("C" if norm_amp < 0.62 else ("E" if int(t_sec * 8) % 2 else "D")))
            elif active_shot.get("type") == "listener_reaction" and active_shot.get("target_actor") == aid:
                mv = "E" if active_shot.get("reaction_emotion") in ("shock", "shocked") else "X"
            else:
                mv = "X"
            target_px_h = max(60, int(stage_h_s * actor["scale"] * scale_mul))
            actor_im, pivot = rigs[aid].render_character(
                target_px_h,
                preset,
                t_sec,
                viseme=mv,
                eye_state=eye_state,
                facing=actor.get("facing", "right"),
                talk_energy=talk_energy,
            )
            actor_im, opacity = apply_vanish_fx(actor_im, t_sec, actor.get("vanish"))
            if actor_im is None or opacity <= 0.01:
                continue
            actor_im = apply_ambient_lighting(actor_im, scene_mood)
            foot_x = int(stage_w_s * actor["x"])
            foot_y = int(stage_h_s * (actor["y"] + y_shift))
            if not actor.get("sitting", False):
                draw_ground_contact_shadow(stage, foot_x, foot_y - 6, actor_im.width, alpha_max=90)
            px = int(foot_x - actor_im.width * pivot[0])
            py = int(foot_y - actor_im.height * pivot[1])
            stage.alpha_composite(actor_im, dest=(px, py))
            continue

        if aid in atlases:
            pose_name = select_lip_sync_pose(is_talking, norm_amp, t_sec, s_prog, actor, shot=active_shot)
            key = (aid, pose_name)
            if key not in pose_crop_cache:
                a_img, a_meta = atlases[aid]
                pose_crop_cache[key] = crop_atlas_frame(a_img, a_meta, pose_name)
            actor_im, pivot = pose_crop_cache[key]
        else:
            actor_im = chars[aid]
            pivot = (0.5, 1.0)

        actor_im, opacity = apply_vanish_fx(actor_im, t_sec, actor.get("vanish"))
        if actor_im is None or opacity <= 0.01:
            continue

        actor_im = apply_ambient_lighting(actor_im, scene_mood)
        if not actor.get("sitting", False):
            draw_ground_contact_shadow(
                stage,
                int(stage.width * actor["x"]),
                int(stage.height * (actor["y"] + y_shift)) - 4,
                max(80, int(stage.height * actor["scale"] * scale_mul * 0.45)),
                alpha_max=82,
            )
        composite_actor(
            stage,
            actor_im,
            actor["x"],
            actor["y"] + y_shift,
            actor["scale"] * scale_mul,
            actor.get("facing", "right"),
            breath_dy,
            squash_x,
            stretch_y,
            tilt,
            pivot=pivot,
        )

    if seat_masks_cache and sid in seat_masks_cache:
        stage.alpha_composite(seat_masks_cache[sid], dest=(0, 0))

    for prop in scene_cfg.get("props", []):
        p_img = props_cache[prop["image"]]
        p_img, opacity = apply_vanish_fx(p_img, t_sec, prop.get("vanish"))
        if p_img is None or opacity <= 0.01:
            continue
        composite_actor(
            stage,
            p_img,
            prop["x"],
            prop["y"] + y_shift,
            prop["scale"] * scale_mul,
            "right",
            0.0,
            1.0,
            1.0,
            0.0,
            pivot=(0.5, 1.0),
        )

    # Apply virtual camera close-up / wide crop across the unified stage
    frame = crop_zoom_pan_stage(
        stage,
        W,
        H,
        zoom=zoom,
        focus_x=active_shot.get("focus_x", 0.5),
        focus_y=active_shot.get("focus_y", 0.5),
    )

    if is_shorts and active_line and caption_font is not None:
        l_prog = (t_sec - active_line["start_sec"]) / max(0.05, active_line["end_sec"] - active_line["start_sec"])
        draw_shorts_caption(frame, active_line["text"], l_prog, caption_font)

    return frame


def detect_video_encoder() -> List[str]:
    """Use h264_nvenc on verified CUDA GPU runtimes, else fast libx264 -preset veryfast."""
    try:
        import torch  # type: ignore
        has_cuda = bool(torch.cuda.is_available())
    except Exception:
        has_cuda = False
    if has_cuda:
        try:
            probe = subprocess.run(
                ["ffmpeg", "-y", "-f", "lavfi", "-i", "color=c=black:s=64x64:d=0.05", "-c:v", "h264_nvenc", "-f", "null", "-"],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=8,
            )
            if probe.returncode == 0:
                return ["-c:v", "h264_nvenc", "-preset", "p4", "-cq", "21", "-pix_fmt", "yuv420p"]
        except Exception:
            pass
    return ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "veryfast", "-crf", "21"]


def render_video(
    config_path: str,
    audio_path: str,
    out_mp4: str,
    timeline_path: Optional[str] = None,
    rms_path: Optional[str] = None,
    max_seconds: Optional[float] = None,
    ratio: Optional[str] = None,
    manifest_path: Optional[str] = None,
    visemes_path: Optional[str] = None,
):
    cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
    target_ratio = ratio or cfg.get("aspect_ratio", "16:9")
    is_shorts = target_ratio == "9:16"
    if is_shorts:
        W, H = 1080, 1920
    else:
        W, H = int(cfg.get("width", 1920)), int(cfg.get("height", 1080))
    FPS = int(cfg.get("fps", 30))

    asset_root = resolve_asset_root()
    try:
        lib: Optional[AssetLibrary] = AssetLibrary.auto_discover(manifest_path=manifest_path, asset_root=asset_root)
    except FileNotFoundError:
        lib = None

    rms = json.loads(Path(rms_path).read_text()) if (rms_path and Path(rms_path).exists()) else []
    rms_nonzero = [v for v in rms if v > 0.002]
    rms_p90 = float(np.percentile(rms_nonzero, 90)) if rms_nonzero else 0.08
    v_file = Path(visemes_path) if visemes_path else (Path(timeline_path).with_name("visemes_fps.json") if timeline_path else None)
    visemes = json.loads(v_file.read_text(encoding="utf-8")) if (v_file and v_file.exists()) else {}

    timeline = (
        json.loads(Path(timeline_path).read_text(encoding="utf-8"))
        if (timeline_path and Path(timeline_path).exists())
        else None
    )

    if timeline:
        total_dur = float(timeline["duration_sec"])
        scene_spans = [(s["scene_id"], float(s["start_sec"]), float(s["end_sec"]), s["lines"]) for s in timeline["timeline"]]
    else:
        total_dur = float(max_seconds or 12.0)
        n = len(cfg["scenes"])
        span = total_dur / max(1, n)
        scene_spans = []
        for i, s in enumerate(cfg["scenes"]):
            st, en = i * span, (i + 1) * span
            raw_lines = s.get("lines", [])
            l_span = (en - st) / max(1, len(raw_lines))
            timed_lines = [
                {
                    "speaker": ln.get("speaker", "narrator"),
                    "text": ln.get("text", ""),
                    "start_sec": st + li * l_span,
                    "end_sec": st + (li + 1) * l_span,
                }
                for li, ln in enumerate(raw_lines)
            ]
            scene_spans.append((s["id"], st, en, timed_lines))

    if max_seconds is not None:
        total_dur = min(total_dur, float(max_seconds))

    total_frames = max(1, int(round(total_dur * FPS)))

    # Preload backgrounds (at stage size) + scrolling parallax layers + window overlays
    stage_w, stage_h = (1920, 1080) if is_shorts else (W, H)
    bgs = {s["id"]: _resolve_background(s, lib, asset_root, stage_w, stage_h) for s in cfg["scenes"]}

    scale_rules = load_scene_scale_rules()
    parallax_cache: Dict[str, List[Tuple[Image.Image, float, float]]] = {}
    overlays_cache: Dict[str, Image.Image] = {}
    seat_masks_cache: Dict[str, Image.Image] = {}
    for s in cfg["scenes"]:
        apply_scene_scale_rules(s, scale_rules)
        sid = s["id"]
        layers = []
        for pl in s.get("parallax_layers", []):
            pl_ref = pl.get("image", "")
            if lib is not None and pl.get("asset_id"):
                pl_item = lib.get(pl["asset_id"])
                if pl_item and lib.resolve_path(pl_item).exists():
                    pl_ref = str(lib.resolve_path(pl_item))
            p_path = resolve_asset_file(pl_ref, asset_root=asset_root)
            if p_path.exists():
                lim = Image.open(p_path).convert("RGBA" if pl.get("alpha", 1.0) < 1.0 else "RGB")
                scale_h = float(pl.get("scale_h", 1.0))
                th = max(10, int(stage_h * scale_h))
                tw = max(10, int(th * (lim.width / max(1, lim.height))))
                lim = lim.resize((tw, th), Image.Resampling.BILINEAR)
                if pl.get("motion_blur", 0) > 1:
                    lim = apply_horizontal_motion_blur(lim, radius=int(pl["motion_blur"]))
                layers.append((lim, float(pl.get("scroll_speed_x", -0.18)), float(pl.get("y", 0.0))))
        if layers:
            parallax_cache[sid] = layers
        if s.get("foreground_overlay"):
            ov_p = resolve_asset_file(s["foreground_overlay"], asset_root=asset_root)
            if ov_p.exists():
                overlays_cache[sid] = Image.open(ov_p).convert("RGBA").resize((stage_w, stage_h), Image.Resampling.BILINEAR)
        if s.get("seat_mask_overlay"):
            sm_p = resolve_asset_file(s["seat_mask_overlay"], asset_root=asset_root)
            if sm_p.exists():
                seat_masks_cache[sid] = Image.open(sm_p).convert("RGBA").resize((stage_w, stage_h), Image.Resampling.BILINEAR)

    # Preload characters & sprite atlases + episode outfit palette swap
    episode_palette = cfg.get("anti_reused_content", {}).get("outfit_palette_shift")
    chars: Dict[str, Image.Image] = {}
    atlases: Dict[str, Tuple[Image.Image, Dict[str, Any]]] = {}
    rigs: Dict[str, PuppetRigRenderer] = {}
    pose_crop_cache: Dict[Tuple[str, str], Tuple[Image.Image, Tuple[float, float]]] = {}

    sprite_strips: Dict[str, SpriteSheetAnimator] = {}
    for cid, c in cfg.get("characters", {}).items():
        palette = c.get("outfit_shift", episode_palette)
        if c.get("sprite_strip"):
            sp = resolve_asset_file(c["sprite_strip"], asset_root=asset_root)
            if sp.exists():
                sprite_strips[cid] = SpriteSheetAnimator(sp)
        sheet_ref = c.get("sheet")
        if sheet_ref:
            sp = resolve_asset_file(sheet_ref, asset_root=asset_root)
            if sp.exists():
                rigs[cid] = PuppetRigRenderer(sp, c.get("layout", "saral_standard_v1"), palette_shift=palette)
                continue
        rig_ref = c.get("rig_json") or (f"assets/rigs/{c['rig_id']}.json" if c.get("rig_id") else None)
        if rig_ref:
            rig_p = resolve_asset_file(rig_ref, asset_root=asset_root)
            if rig_p.exists():
                r_meta = json.loads(rig_p.read_text(encoding="utf-8"))
                sheet_p = rig_p.parent / r_meta["sheet"]
                rigs[cid] = PuppetRigRenderer(sheet_p, r_meta, palette_shift=palette)
                continue
            # Auto-resolve from master assets_manifest.json if legacy rig was replaced
            try:
                resolved = resolve_asset(c.get("role", cid), "", "characters", asset_root=asset_root, style_group=c.get("style_group", cfg.get("style_group")))
                if resolved:
                    rp = resolve_asset_file(resolved["path"], asset_root=asset_root)
                    if rp.exists():
                        rigs[cid] = PuppetRigRenderer(rp, resolved.get("layout", "saral_standard_v1"), palette_shift=palette)
                        continue
            except Exception:
                pass
        atlas_ref = c.get("atlas_json") or c.get("atlas")
        if not atlas_ref and c.get("atlas_id") and lib is not None:
            aitem = lib.get(c["atlas_id"])
            if aitem:
                atlas_ref = aitem.get("atlas_json")
        if atlas_ref:
            a_img, a_meta = load_sprite_atlas(atlas_ref, asset_root=asset_root)
            if palette:
                a_img = swap_outfit_palette(a_img, palette)
            atlases[cid] = (a_img, a_meta)
            continue

        img_ref = c.get("image")
        if (not img_ref or not resolve_asset_file(img_ref, asset_root).exists()) and c.get("asset_id") and lib is not None:
            item = lib.get(c["asset_id"])
            if item:
                img_ref = item["path"]
        img_p = resolve_asset_file(img_ref, asset_root=asset_root)
        im = Image.open(img_p).convert("RGBA")
        if palette:
            im = swap_outfit_palette(im, palette)
        chars[cid] = im

    for s in cfg["scenes"]:
        for act in s.get("actors", []):
            st_ref = act.get("sprite_strip")
            if st_ref and st_ref not in sprite_strips:
                sp = resolve_asset_file(st_ref, asset_root=asset_root)
                if sp.exists():
                    sprite_strips[st_ref] = SpriteSheetAnimator(sp)

    props_cache: Dict[str, Image.Image] = {}
    for s in cfg["scenes"]:
        for p in s.get("props", []):
            key = p.get("image") or p.get("asset_id")
            if key and key not in props_cache:
                ref = p.get("image")
                if (not ref or not resolve_asset_file(ref, asset_root).exists()) and p.get("asset_id") and lib is not None:
                    item = lib.get(p["asset_id"])
                    if item:
                        ref = item["path"]
                props_cache[key] = Image.open(resolve_asset_file(ref, asset_root=asset_root)).convert("RGBA")
                p["image"] = key

    scene_map = {s["id"]: s for s in cfg["scenes"]}
    scene_shots = {
        sid: build_scene_shot_cuts(scene_map[sid], s_start, s_end, lines)
        for sid, s_start, s_end, lines in scene_spans
    }
    caption_font = load_devanagari_font(size=54) if is_shorts else None
    Path(out_mp4).parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{W}x{H}", "-pix_fmt", "rgb24", "-r", str(FPS),
        "-i", "-",
    ]
    if audio_path and Path(audio_path).exists():
        cmd += ["-i", str(audio_path), "-shortest"]
    cmd += detect_video_encoder() + [
        "-c:a", "aac", "-b:a", "192k", "-ar", "44100",
        "-movflags", "+faststart",
        str(out_mp4),
    ]

    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    try:
        for f_idx in range(total_frames):
            t_sec = f_idx / FPS
            sp_idx = 0
            for idx, sp in enumerate(scene_spans):
                next_start = scene_spans[idx + 1][1] if idx + 1 < len(scene_spans) else float("inf")
                if sp[1] <= t_sec < next_start:
                    sp_idx = idx
                    break

            sid, s_start, s_end, lines = scene_spans[sp_idx]
            curr_frame = _render_scene_frame(
                scene_map[sid], lines, scene_shots[sid], t_sec, s_start, s_end, f_idx, W, H, is_shorts,
                bgs, parallax_cache, overlays_cache, chars, atlases, rigs, pose_crop_cache, props_cache,
                rms, rms_p90, visemes, caption_font,
                sprite_strips=sprite_strips,
                seat_masks_cache=seat_masks_cache,
            )

            dt_in = t_sec - s_start
            if sp_idx > 0 and 0.0 <= dt_in < CROSS_DISSOLVE_SEC:
                prev_sid, p_start, p_end, p_lines = scene_spans[sp_idx - 1]
                prev_frame = _render_scene_frame(
                    scene_map[prev_sid], p_lines, scene_shots[prev_sid], t_sec, p_start, p_end, f_idx, W, H, is_shorts,
                    bgs, parallax_cache, overlays_cache, chars, atlases, rigs, pose_crop_cache, props_cache,
                    rms, rms_p90, visemes, caption_font,
                    sprite_strips=sprite_strips,
                    seat_masks_cache=seat_masks_cache,
                )
                blend_alpha = ease_in_out_cubic(dt_in / CROSS_DISSOLVE_SEC)
                curr_frame = Image.blend(prev_frame, curr_frame, blend_alpha)

            proc.stdin.write(curr_frame.convert("RGB").tobytes())
    finally:
        if proc.stdin:
            proc.stdin.close()
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"FFmpeg exited with code {ret}")
    print(f"[RENDER] Rendered {total_frames} frames ({total_dur:.2f}s, {W}x{H} {target_ratio}) -> {out_mp4}")


def main():
    parser = argparse.ArgumentParser(description="2.5D TV-Cartoon Studio Animator")
    parser.add_argument("config", help="Path to story_config.json")
    parser.add_argument("audio", help="Path to mastered MP3/WAV")
    parser.add_argument("out_mp4", help="Output MP4 path")
    parser.add_argument("timeline", nargs="?", default=None, help="Optional timeline.json")
    parser.add_argument("rms", nargs="?", default=None, help="Optional rms_30fps.json")
    parser.add_argument("--ratio", choices=["16:9", "9:16"], default=None, help="Output aspect ratio (default: 16:9)")
    parser.add_argument("--manifest", default=None, help="Optional asset_manifest.json path")
    parser.add_argument("--max-seconds", type=float, default=None, help="Optional cap on render duration")
    parser.add_argument("--visemes", default=None, help="Optional visemes_fps.json from Rhubarb Lip Sync")
    args = parser.parse_args()

    render_video(
        args.config,
        args.audio,
        args.out_mp4,
        timeline_path=args.timeline,
        rms_path=args.rms,
        max_seconds=args.max_seconds,
        ratio=args.ratio,
        manifest_path=args.manifest,
        visemes_path=args.visemes,
    )


if __name__ == "__main__":
    main()
