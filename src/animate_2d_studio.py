#!/usr/bin/env python3
"""2.5D Studio Cutout & Sprite-Atlas Animator.

Features:
- Auto-discovery via asset_manifest.json (Google Drive -> local fallback)
- Single RGBA cutout + JSON sprite-atlas animation with foot-pivot alignment
- Skin-tone-safe outfit palette swapping (Anti-Reused-Content)
- 12-principles motion: cubic Bezier camera zoom/pan, parallax, breathing, volume-preserving squash & stretch
- 0.35s scene cross-dissolve transitions
- 16:9 (1920x1080) YouTube default & 9:16 (1080x1920) Shorts mode with RAQM Devanagari captions
"""

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont, features

from asset_manifest import (
    AssetLibrary,
    crop_atlas_frame,
    load_sprite_atlas,
    resolve_asset_file,
    resolve_asset_root,
)
from outfit_swap import swap_outfit_palette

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


def crop_zoom_pan(bg_img: Image.Image, out_w: int, out_h: int, zoom: float, pan_x_frac: float) -> Image.Image:
    bw, bh = bg_img.size
    target_aspect = out_w / max(1, out_h)
    src_aspect = bw / max(1, bh)

    if src_aspect > target_aspect:
        # Source is wider than target (e.g. 16:9 bg cropped to 9:16 Shorts)
        base_h = bh
        base_w = int(round(bh * target_aspect))
    else:
        base_w = bw
        base_h = int(round(bw / target_aspect))

    cw = max(1, int(base_w / zoom))
    ch = max(1, int(base_h / zoom))
    max_dx = max(0, bw - cw)
    cx = int(max_dx * (0.5 + pan_x_frac))
    cx = max(0, min(max_dx, cx))
    cy = max(0, (bh - ch) // 2)
    return bg_img.crop((cx, cy, cx + cw, cy + ch)).resize((out_w, out_h), Image.Resampling.BICUBIC)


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
    im = actor_img.resize((target_w, target_h), Image.Resampling.LANCZOS)

    piv_x, piv_y = pivot
    if facing == "left":
        im = im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        piv_x = 1.0 - piv_x
    if abs(tilt_deg) > 0.05:
        im = im.rotate(tilt_deg, resample=Image.Resampling.BICUBIC, expand=True)

    px = int(W * x_frac - im.width * piv_x)
    py = int(H * y_frac - im.height * piv_y + breath_dy)
    canvas.alpha_composite(im, dest=(px, py))


def _resolve_background(scene: Dict[str, Any], lib: Optional[AssetLibrary], asset_root: Path) -> Image.Image:
    if "background" in scene and scene["background"]:
        p = resolve_asset_file(scene["background"], asset_root=asset_root)
        if p.exists():
            return Image.open(p).convert("RGB")
    if lib is not None:
        if scene.get("background_id"):
            item = lib.get(scene["background_id"])
            if item:
                p = lib.resolve_path(item)
                if p.exists():
                    return Image.open(p).convert("RGB")
        auto = scene.get("auto_pick_background")
        if auto:
            item = lib.pick(auto.get("category", "village_house_town_backgrounds"), tags=auto.get("tags"))
            if item:
                p = lib.resolve_path(item)
                if p.exists():
                    return Image.open(p).convert("RGB")
    raise FileNotFoundError(f"Could not resolve background for scene {scene.get('id')}")


def _select_atlas_pose(is_talking: bool, talk_energy: float, t_sec: float, s_prog: float, actor_cfg: Dict[str, Any]) -> str:
    if actor_cfg.get("pose"):
        return str(actor_cfg["pose"])
    if s_prog < 0.14 and actor_cfg.get("walk_in", False):
        return "walk_1" if int(t_sec * 6.0) % 2 == 0 else "walk_2"
    if is_talking and talk_energy > 0.18:
        return "talk_wide" if (int(t_sec * 8.0) % 2 == 0 and talk_energy > 0.45) else "talk_open"
    # Periodic natural blink (~180ms every 3.4 seconds)
    if (t_sec % 3.4) < 0.18:
        return "blink"
    return "idle"


def _render_scene_frame(
    scene_cfg: Dict[str, Any],
    lines: List[Dict[str, Any]],
    t_sec: float,
    s_start: float,
    s_end: float,
    f_idx: int,
    W: int,
    H: int,
    is_shorts: bool,
    bgs: Dict[str, Image.Image],
    chars: Dict[str, Image.Image],
    atlases: Dict[str, Tuple[Image.Image, Dict[str, Any]]],
    props_cache: Dict[str, Image.Image],
    rms: List[float],
    caption_font: Optional[ImageFont.FreeTypeFont],
) -> Image.Image:
    s_prog = (t_sec - s_start) / max(0.01, (s_end - s_start))
    eased = ease_in_out_cubic(s_prog)

    cam = scene_cfg.get("camera", {})
    z = cam.get("zoom_start", 1.0) + (cam.get("zoom_end", 1.06) - cam.get("zoom_start", 1.0)) * eased
    px = cam.get("pan_x", 0.0) * (eased - 0.5) * 2.0

    frame = crop_zoom_pan(bgs[scene_cfg["id"]], W, H, z, px).convert("RGBA")

    amp = rms[f_idx] if f_idx < len(rms) else (0.04 if (f_idx % 20) < 10 else 0.005)
    speaking_id = None
    active_line = None
    for ln in lines:
        if ln["start_sec"] <= t_sec <= ln["end_sec"]:
            speaking_id = ln["speaker"]
            active_line = ln
            break

    # Adjust vertical/scale slightly for 9:16 vertical framing
    scale_mul = 0.58 if is_shorts else 1.0
    y_shift = -0.10 if is_shorts else 0.0

    for a_idx, actor in enumerate(scene_cfg.get("actors", [])):
        aid = actor["id"]
        is_talking = (speaking_id == aid) or (speaking_id is None and a_idx == 0)
        breath_dy = math.sin(t_sec * 2.4 + a_idx * 1.3) * 4.5
        talk_energy = min(1.0, amp * 11.0) if is_talking else 0.0
        stretch_y = 1.0 + 0.022 * talk_energy * abs(math.sin(t_sec * 12.0))
        squash_x = 1.0 / math.sqrt(stretch_y)
        tilt = math.sin(t_sec * 5.0 + a_idx) * (2.6 * talk_energy + 0.45)

        if aid in atlases:
            a_img, a_meta = atlases[aid]
            pose_name = _select_atlas_pose(is_talking, talk_energy, t_sec, s_prog, actor)
            actor_im, pivot = crop_atlas_frame(a_img, a_meta, pose_name)
        else:
            actor_im = chars[aid]
            pivot = (0.5, 1.0)

        x_pos = actor["x"] - px * 0.12
        if is_shorts:
            x_pos = 0.5 + (x_pos - 0.5) * 0.78

        composite_actor(
            frame,
            actor_im,
            x_pos,
            actor["y"] + y_shift,
            actor["scale"] * scale_mul,
            actor.get("facing", "right"),
            breath_dy,
            squash_x,
            stretch_y,
            tilt,
            pivot=pivot,
        )

    for prop in scene_cfg.get("props", []):
        p_img = props_cache[prop["image"]]
        px_prop = prop["x"] - px * 0.18
        if is_shorts:
            px_prop = 0.5 + (px_prop - 0.5) * 0.78
        composite_actor(
            frame,
            p_img,
            px_prop,
            prop["y"] + y_shift,
            prop["scale"] * scale_mul,
            "right",
            0.0,
            1.0,
            1.0,
            0.0,
            pivot=(0.5, 1.0),
        )

    # 9:16 YouTube Shorts captions only (keep 16:9 clean without bottom subtitles)
    if is_shorts and active_line and caption_font is not None:
        l_prog = (t_sec - active_line["start_sec"]) / max(0.05, active_line["end_sec"] - active_line["start_sec"])
        draw_shorts_caption(frame, active_line["text"], l_prog, caption_font)

    return frame


def render_video(
    config_path: str,
    audio_path: str,
    out_mp4: str,
    timeline_path: Optional[str] = None,
    rms_path: Optional[str] = None,
    max_seconds: Optional[float] = None,
    ratio: Optional[str] = None,
    manifest_path: Optional[str] = None,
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

    # Preload backgrounds
    bgs = {s["id"]: _resolve_background(s, lib, asset_root) for s in cfg["scenes"]}

    # Preload characters & optional sprite atlases + episode outfit palette swap
    episode_palette = cfg.get("anti_reused_content", {}).get("outfit_palette_shift")
    chars: Dict[str, Image.Image] = {}
    atlases: Dict[str, Tuple[Image.Image, Dict[str, Any]]] = {}

    for cid, c in cfg.get("characters", {}).items():
        palette = c.get("outfit_shift", episode_palette)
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

    # Preload props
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
    cmd += [
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "medium", "-crf", "20",
        "-c:a", "aac", "-b:a", "192k", "-ar", "44100",
        "-movflags", "+faststart",
        str(out_mp4),
    ]

    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    try:
        for f_idx in range(total_frames):
            t_sec = f_idx / FPS
            sp_idx = len(scene_spans) - 1
            for idx, sp in enumerate(scene_spans):
                if sp[1] <= t_sec <= sp[2] + 0.05:
                    sp_idx = idx
                    break

            sid, s_start, s_end, lines = scene_spans[sp_idx]
            curr_frame = _render_scene_frame(
                scene_map[sid], lines, t_sec, s_start, s_end, f_idx, W, H, is_shorts,
                bgs, chars, atlases, props_cache, rms, caption_font,
            )

            # Smooth 0.35s cross-dissolve transition from previous scene
            dt_in = t_sec - s_start
            if sp_idx > 0 and 0.0 <= dt_in < CROSS_DISSOLVE_SEC:
                prev_sid, p_start, p_end, p_lines = scene_spans[sp_idx - 1]
                prev_frame = _render_scene_frame(
                    scene_map[prev_sid], p_lines, t_sec, p_start, p_end, f_idx, W, H, is_shorts,
                    bgs, chars, atlases, props_cache, rms, caption_font,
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
    parser = argparse.ArgumentParser(description="2.5D Studio Cutout & Sprite-Atlas Animator")
    parser.add_argument("config", help="Path to story_config.json")
    parser.add_argument("audio", help="Path to mastered MP3/WAV")
    parser.add_argument("out_mp4", help="Output MP4 path")
    parser.add_argument("timeline", nargs="?", default=None, help="Optional timeline.json")
    parser.add_argument("rms", nargs="?", default=None, help="Optional rms_30fps.json")
    parser.add_argument("--ratio", choices=["16:9", "9:16"], default=None, help="Output aspect ratio (default: 16:9)")
    parser.add_argument("--manifest", default=None, help="Optional asset_manifest.json path")
    parser.add_argument("--max-seconds", type=float, default=None, help="Optional cap on render duration")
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
    )


if __name__ == "__main__":
    main()
