#!/usr/bin/env python3
"""Modular 2048x2048 2D Skeletal Puppet-Rig Engine (MIT Randabones/Rigby2D-inspired FK + Rhubarb Lip-Sync)."""

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from PIL import Image, ImageDraw

try:
    import cv2  # type: ignore
    HAS_CV2 = True
except ImportError:
    cv2 = None
    HAS_CV2 = False

SHEET_SIZE = 2048
HAND_POSES = ("open", "fist", "point", "talk")
EYE_STATES = ("open", "blink", "closed", "happy", "sad", "shocked", "angry")
MOUTH_VISEMES = ("A", "B", "C", "D", "E", "F", "X")

ANIMATION_PRESETS: Dict[str, Dict[str, Any]] = {
    "idle_breathe": {
        "cycle_sec": 2.4,
        "curve": [0.42, 0.0, 0.58, 1.0],
        "keyframes": [
            {"t": 0.0, "torso": 0.0, "head": -1.5, "ua_L": 12.0, "fa_L": -10.0, "ua_R": -12.0, "fa_R": 10.0, "leg_L": 2.0, "leg_R": -2.0, "bob": 0.0, "hand_L": "open", "hand_R": "open"},
            {"t": 0.5, "torso": 1.2, "head": 1.5, "ua_L": 16.0, "fa_L": -14.0, "ua_R": -16.0, "fa_R": 14.0, "leg_L": 2.0, "leg_R": -2.0, "bob": -4.0, "hand_L": "open", "hand_R": "open"},
            {"t": 1.0, "torso": 0.0, "head": -1.5, "ua_L": 12.0, "fa_L": -10.0, "ua_R": -12.0, "fa_R": 10.0, "leg_L": 2.0, "leg_R": -2.0, "bob": 0.0, "hand_L": "open", "hand_R": "open"},
        ],
    },
    "walk_cycle": {
        "cycle_sec": 0.85,
        "curve": [0.35, 0.0, 0.65, 1.0],
        "keyframes": [
            {"t": 0.0, "torso": 5.0, "head": -2.0, "ua_L": 26.0, "fa_L": -18.0, "ua_R": -24.0, "fa_R": -20.0, "leg_L": -24.0, "leg_R": 22.0, "bob": 0.0, "hand_L": "open", "hand_R": "open"},
            {"t": 0.25, "torso": 6.5, "head": 1.0, "ua_L": 4.0, "fa_L": -16.0, "ua_R": -4.0, "fa_R": -16.0, "leg_L": 0.0, "leg_R": -4.0, "bob": -12.0, "hand_L": "open", "hand_R": "open"},
            {"t": 0.5, "torso": 5.0, "head": -2.0, "ua_L": -24.0, "fa_L": -20.0, "ua_R": 26.0, "fa_R": -18.0, "leg_L": 22.0, "leg_R": -24.0, "bob": 0.0, "hand_L": "open", "hand_R": "open"},
            {"t": 0.75, "torso": 6.5, "head": 1.0, "ua_L": -4.0, "fa_L": -16.0, "ua_R": 4.0, "fa_R": -16.0, "leg_L": -4.0, "leg_R": 0.0, "bob": -12.0, "hand_L": "open", "hand_R": "open"},
            {"t": 1.0, "torso": 5.0, "head": -2.0, "ua_L": 26.0, "fa_L": -18.0, "ua_R": -24.0, "fa_R": -20.0, "leg_L": -24.0, "leg_R": 22.0, "bob": 0.0, "hand_L": "open", "hand_R": "open"},
        ],
    },
    "sit_idle": {
        "cycle_sec": 2.8,
        "curve": [0.42, 0.0, 0.58, 1.0],
        "keyframes": [
            {"t": 0.0, "torso": -3.0, "head": 2.0, "ua_L": 18.0, "fa_L": -48.0, "ua_R": -18.0, "fa_R": 48.0, "leg_L": -68.0, "leg_R": -62.0, "bob": 42.0, "hand_L": "open", "hand_R": "open"},
            {"t": 0.5, "torso": -1.5, "head": -1.5, "ua_L": 22.0, "fa_L": -54.0, "ua_R": -22.0, "fa_R": 54.0, "leg_L": -68.0, "leg_R": -62.0, "bob": 39.0, "hand_L": "open", "hand_R": "open"},
            {"t": 1.0, "torso": -3.0, "head": 2.0, "ua_L": 18.0, "fa_L": -48.0, "ua_R": -18.0, "fa_R": 48.0, "leg_L": -68.0, "leg_R": -62.0, "bob": 42.0, "hand_L": "open", "hand_R": "open"},
        ],
    },
    "talk_one_hand": {
        "cycle_sec": 1.1,
        "curve": [0.25, 0.1, 0.25, 1.0],
        "keyframes": [
            {"t": 0.0, "torso": 2.0, "head": -4.0, "ua_L": 14.0, "fa_L": -14.0, "ua_R": -32.0, "fa_R": -58.0, "leg_L": 2.0, "leg_R": -2.0, "bob": 0.0, "hand_L": "open", "hand_R": "talk"},
            {"t": 0.45, "torso": 4.0, "head": 5.0, "ua_L": 16.0, "fa_L": -18.0, "ua_R": -52.0, "fa_R": -32.0, "leg_L": 2.0, "leg_R": -2.0, "bob": -5.0, "hand_L": "open", "hand_R": "talk"},
            {"t": 1.0, "torso": 2.0, "head": -4.0, "ua_L": 14.0, "fa_L": -14.0, "ua_R": -32.0, "fa_R": -58.0, "leg_L": 2.0, "leg_R": -2.0, "bob": 0.0, "hand_L": "open", "hand_R": "talk"},
        ],
    },
    "talk_both_hands": {
        "cycle_sec": 0.95,
        "curve": [0.25, 0.1, 0.25, 1.0],
        "keyframes": [
            {"t": 0.0, "torso": 3.0, "head": -5.0, "ua_L": 36.0, "fa_L": 54.0, "ua_R": -36.0, "fa_R": -54.0, "leg_L": 3.0, "leg_R": -3.0, "bob": -2.0, "hand_L": "talk", "hand_R": "talk"},
            {"t": 0.5, "torso": -2.0, "head": 6.0, "ua_L": 58.0, "fa_L": 30.0, "ua_R": -58.0, "fa_R": -30.0, "leg_L": 3.0, "leg_R": -3.0, "bob": -7.0, "hand_L": "open", "hand_R": "talk"},
            {"t": 1.0, "torso": 3.0, "head": -5.0, "ua_L": 36.0, "fa_L": 54.0, "ua_R": -36.0, "fa_R": -54.0, "leg_L": 3.0, "leg_R": -3.0, "bob": -2.0, "hand_L": "talk", "hand_R": "talk"},
        ],
    },
    "point": {
        "cycle_sec": 1.6,
        "curve": [0.2, 0.0, 0.2, 1.0],
        "keyframes": [
            {"t": 0.0, "torso": 5.0, "head": -3.0, "ua_L": 15.0, "fa_L": -15.0, "ua_R": -78.0, "fa_R": -6.0, "leg_L": 4.0, "leg_R": -4.0, "bob": -2.0, "hand_L": "fist", "hand_R": "point"},
            {"t": 0.5, "torso": 6.5, "head": -5.0, "ua_L": 18.0, "fa_L": -18.0, "ua_R": -85.0, "fa_R": 0.0, "leg_L": 4.0, "leg_R": -4.0, "bob": -4.0, "hand_L": "fist", "hand_R": "point"},
            {"t": 1.0, "torso": 5.0, "head": -3.0, "ua_L": 15.0, "fa_L": -15.0, "ua_R": -78.0, "fa_R": -6.0, "leg_L": 4.0, "leg_R": -4.0, "bob": -2.0, "hand_L": "fist", "hand_R": "point"},
        ],
    },
    "shock": {
        "cycle_sec": 1.2,
        "curve": [0.15, 0.85, 0.35, 1.0],
        "keyframes": [
            {"t": 0.0, "torso": -7.0, "head": -10.0, "ua_L": 62.0, "fa_L": 56.0, "ua_R": -62.0, "fa_R": -56.0, "leg_L": 6.0, "leg_R": -6.0, "bob": -8.0, "hand_L": "open", "hand_R": "open"},
            {"t": 0.5, "torso": -9.0, "head": -12.0, "ua_L": 68.0, "fa_L": 62.0, "ua_R": -68.0, "fa_R": -62.0, "leg_L": 6.0, "leg_R": -6.0, "bob": -12.0, "hand_L": "fist", "hand_R": "fist"},
            {"t": 1.0, "torso": -7.0, "head": -10.0, "ua_L": 62.0, "fa_L": 56.0, "ua_R": -62.0, "fa_R": -56.0, "leg_L": 6.0, "leg_R": -6.0, "bob": -8.0, "hand_L": "open", "hand_R": "open"},
        ],
    },
    "sad": {
        "cycle_sec": 2.6,
        "curve": [0.42, 0.0, 0.58, 1.0],
        "keyframes": [
            {"t": 0.0, "torso": 7.0, "head": 14.0, "ua_L": 6.0, "fa_L": -6.0, "ua_R": -6.0, "fa_R": 6.0, "leg_L": 0.0, "leg_R": 0.0, "bob": 5.0, "hand_L": "open", "hand_R": "open"},
            {"t": 0.5, "torso": 9.0, "head": 17.0, "ua_L": 4.0, "fa_L": -4.0, "ua_R": -4.0, "fa_R": 4.0, "leg_L": 0.0, "leg_R": 0.0, "bob": 7.0, "hand_L": "open", "hand_R": "open"},
            {"t": 1.0, "torso": 7.0, "head": 14.0, "ua_L": 6.0, "fa_L": -6.0, "ua_R": -6.0, "fa_R": 6.0, "leg_L": 0.0, "leg_R": 0.0, "bob": 5.0, "hand_L": "open", "hand_R": "open"},
        ],
    },
}


def cubic_bezier_eval(p1x: float, p1y: float, p2x: float, p2y: float, t: float) -> float:
    """Evaluate 1D cubic Bezier easing (Randabones bezier solver) for t in [0, 1]."""
    if t <= 0.0:
        return 0.0
    if t >= 1.0:
        return 1.0
    lo, hi, u = 0.0, 1.0, float(t)
    for _ in range(24):
        m = 1.0 - u
        x = 3.0 * m * m * u * p1x + 3.0 * m * u * u * p2x + u * u * u
        if abs(x - t) < 1e-6:
            break
        if x < t:
            lo = u
        else:
            hi = u
        u = 0.5 * (lo + hi)
    m = 1.0 - u
    return float(3.0 * m * m * u * p1y + 3.0 * m * u * u * p2y + u * u * u)


def sample_preset_pose(preset_name: str, t_sec: float, talk_energy: float = 0.0) -> Dict[str, Any]:
    """Interpolate hierarchical bone angles & hand poses from ANIMATION_PRESETS."""
    preset = ANIMATION_PRESETS.get(preset_name, ANIMATION_PRESETS["idle_breathe"])
    cycle = max(0.2, float(preset["cycle_sec"]))
    phase = (t_sec % cycle) / cycle
    c = preset.get("curve", [0.42, 0.0, 0.58, 1.0])
    kfs = preset["keyframes"]

    k0, k1 = kfs[0], kfs[-1]
    for i in range(len(kfs) - 1):
        if kfs[i]["t"] <= phase <= kfs[i + 1]["t"]:
            k0, k1 = kfs[i], kfs[i + 1]
            break

    span = max(1e-5, float(k1["t"]) - float(k0["t"]))
    local_t = max(0.0, min(1.0, (phase - float(k0["t"])) / span))
    f = cubic_bezier_eval(c[0], c[1], c[2], c[3], local_t)

    out: Dict[str, Any] = {}
    for key in ("torso", "head", "ua_L", "fa_L", "ua_R", "fa_R", "leg_L", "leg_R", "bob"):
        v0 = float(k0[key])
        v1 = float(k1[key])
        out[key] = v0 + (v1 - v0) * f
    out["hand_L"] = k0.get("hand_L", "open")
    out["hand_R"] = k0.get("hand_R", "open")

    # Modulate gesture intensity smoothly by live speech energy
    if talk_energy > 0.05 and preset_name in ("talk_one_hand", "talk_both_hands"):
        amp = 0.65 + 0.55 * min(1.0, talk_energy)
        out["ua_R"] *= amp
        out["fa_R"] *= amp
        out["head"] += math.sin(t_sec * 7.5) * 3.0 * talk_energy
    return out


def mat2d(x: float, y: float, rot_deg: float, sx: float = 1.0, sy: float = 1.0) -> Tuple[float, float, float, float, float, float]:
    """Build local 2D affine matrix [a, b, tx, c, d, ty] (matching Randabones FK)."""
    r = math.radians(rot_deg)
    cr, sr = math.cos(r), math.sin(r)
    return (cr * sx, -sr * sy, x, sr * sx, cr * sy, y)


def mat_mul(p: Tuple[float, float, float, float, float, float], l: Tuple[float, float, float, float, float, float]) -> Tuple[float, float, float, float, float, float]:
    """Compose parent affine matrix p with child local matrix l."""
    pa, pb, ptx, pc, pd, pty = p
    la, lb, ltx, lc, ld, lty = l
    return (
        pa * la + pb * lc,
        pa * lb + pb * ld,
        pa * ltx + pb * lty + ptx,
        pc * la + pd * lc,
        pc * lb + pd * ld,
        pc * ltx + pd * lty + pty,
    )


def apply_point(m: Tuple[float, float, float, float, float, float], x: float, y: float) -> Tuple[float, float]:
    return (m[0] * x + m[1] * y + m[2], m[3] * x + m[4] * y + m[5])


def solve_fk_skeleton(
    rig_meta: Dict[str, Any],
    pose_vals: Dict[str, Any],
    root_x: float = 300.0,
    root_y: float = 640.0,
    scale: float = 1.0,
    facing: str = "right",
) -> Dict[str, Tuple[float, float, float, float, float, float]]:
    """Compute world 2x3 affine transforms for every hierarchical bone starting at foot-grounded hips."""
    skel = rig_meta["skeleton"]
    flip_x = -1.0 if facing == "left" else 1.0
    bob = float(pose_vals.get("bob", 0.0))

    hips = mat2d(root_x, root_y + (skel["hips_y"] + bob) * scale, 0.0, scale * flip_x, scale)
    leg_L = mat_mul(hips, mat2d(skel["hip_L"][0], skel["hip_L"][1], pose_vals.get("leg_L", 0.0)))
    leg_R = mat_mul(hips, mat2d(skel["hip_R"][0], skel["hip_R"][1], pose_vals.get("leg_R", 0.0)))

    torso = mat_mul(hips, mat2d(0.0, 0.0, pose_vals.get("torso", 0.0)))
    head = mat_mul(torso, mat2d(skel["neck"][0], skel["neck"][1], pose_vals.get("head", 0.0)))

    ua_L = mat_mul(torso, mat2d(skel["shoulder_L"][0], skel["shoulder_L"][1], pose_vals.get("ua_L", 12.0)))
    fa_L = mat_mul(ua_L, mat2d(0.0, skel["upper_arm_len"], pose_vals.get("fa_L", -10.0)))
    hand_L = mat_mul(fa_L, mat2d(0.0, skel["forearm_len"], 0.0))

    ua_R = mat_mul(torso, mat2d(skel["shoulder_R"][0], skel["shoulder_R"][1], pose_vals.get("ua_R", -12.0)))
    fa_R = mat_mul(ua_R, mat2d(0.0, skel["upper_arm_len"], pose_vals.get("fa_R", 10.0)))
    hand_R = mat_mul(fa_R, mat2d(0.0, skel["forearm_len"], 0.0))

    return {
        "hips": hips,
        "leg_L": leg_L,
        "leg_R": leg_R,
        "torso": torso,
        "head": head,
        "upper_arm_L": ua_L,
        "forearm_L": fa_L,
        "hand_L": hand_L,
        "upper_arm_R": ua_R,
        "forearm_R": fa_R,
        "hand_R": hand_R,
    }


def export_to_rigby2d_json(rig_meta: Dict[str, Any]) -> Dict[str, Any]:
    """Export rig skeleton metadata into Rigby2D-compatible skeleton JSON (`rigby-snapshot/1`)."""
    skel = rig_meta["skeleton"]
    bones = [
        {"name": "root", "parent": -1, "length": 0, "setup": {"x": 0, "y": 0, "rotation": 0, "scaleX": 1, "scaleY": 1}, "inherit": "normal"},
        {"name": "hips", "parent": 0, "length": 0, "setup": {"x": 0, "y": skel["hips_y"], "rotation": 0, "scaleX": 1, "scaleY": 1}, "inherit": "normal"},
        {"name": "torso", "parent": 1, "length": abs(skel["neck"][1]), "setup": {"x": 0, "y": 0, "rotation": 0, "scaleX": 1, "scaleY": 1}, "inherit": "normal"},
        {"name": "head", "parent": 2, "length": 140, "setup": {"x": skel["neck"][0], "y": skel["neck"][1], "rotation": 0, "scaleX": 1, "scaleY": 1}, "inherit": "normal"},
        {"name": "upper_arm_L", "parent": 2, "length": skel["upper_arm_len"], "setup": {"x": skel["shoulder_L"][0], "y": skel["shoulder_L"][1], "rotation": 12, "scaleX": 1, "scaleY": 1}, "inherit": "normal"},
        {"name": "forearm_L", "parent": 4, "length": skel["forearm_len"], "setup": {"x": 0, "y": skel["upper_arm_len"], "rotation": -10, "scaleX": 1, "scaleY": 1}, "inherit": "normal"},
        {"name": "hand_L", "parent": 5, "length": 44, "setup": {"x": 0, "y": skel["forearm_len"], "rotation": 0, "scaleX": 1, "scaleY": 1}, "inherit": "normal"},
        {"name": "upper_arm_R", "parent": 2, "length": skel["upper_arm_len"], "setup": {"x": skel["shoulder_R"][0], "y": skel["shoulder_R"][1], "rotation": -12, "scaleX": 1, "scaleY": 1}, "inherit": "normal"},
        {"name": "forearm_R", "parent": 7, "length": skel["forearm_len"], "setup": {"x": 0, "y": skel["upper_arm_len"], "rotation": 10, "scaleX": 1, "scaleY": 1}, "inherit": "normal"},
        {"name": "hand_R", "parent": 8, "length": 44, "setup": {"x": 0, "y": skel["forearm_len"], "rotation": 0, "scaleX": 1, "scaleY": 1}, "inherit": "normal"},
        {"name": "leg_L", "parent": 1, "length": abs(skel["hips_y"]), "setup": {"x": skel["hip_L"][0], "y": skel["hip_L"][1], "rotation": 0, "scaleX": 1, "scaleY": 1}, "inherit": "normal"},
        {"name": "leg_R", "parent": 1, "length": abs(skel["hips_y"]), "setup": {"x": skel["hip_R"][0], "y": skel["hip_R"][1], "rotation": 0, "scaleX": 1, "scaleY": 1}, "inherit": "normal"},
    ]
    slots = [
        {"name": b["name"], "bone": idx, "attachments": [{"name": b["name"], "type": "region"}]}
        for idx, b in enumerate(bones) if idx >= 2
    ]
    return {
        "format": "rigby-snapshot/1",
        "name": rig_meta.get("rig_id", "character_rig"),
        "settings": {"fps": 24, "width": 1920, "height": 1080, "background": None, "frame": None},
        "bones": bones,
        "slots": slots,
        "animations": list(ANIMATION_PRESETS.keys()),
    }


def select_puppet_preset(
    is_talking: bool,
    norm_amp: float,
    t_sec: float,
    s_prog: float,
    actor_cfg: Dict[str, Any],
    shot: Optional[Dict[str, Any]] = None,
) -> Tuple[str, str]:
    """Choose hierarchical animation preset + eye state for the current frame."""
    aid = actor_cfg["id"]
    if shot and shot.get("type") == "listener_reaction" and shot.get("target_actor") == aid:
        re = str(shot.get("reaction_emotion", "shocked"))
        if re in ("shock", "shocked"):
            return "shock", "shocked"
        if re == "sad":
            return "sad", "sad"

    if actor_cfg.get("pose") in ANIMATION_PRESETS and not is_talking:
        p = str(actor_cfg["pose"])
        return p, ("sad" if p == "sad" else "shocked" if p == "shock" else "open")

    if s_prog < 0.14 and actor_cfg.get("walk_in", False):
        return "walk_cycle", "open"

    if actor_cfg.get("sitting", False):
        preset = "sit_idle"
    elif is_talking:
        if norm_amp >= 0.48:
            preset = "talk_both_hands"
        elif actor_cfg.get("gesture") == "point":
            preset = "point"
        elif norm_amp >= 0.12:
            preset = "talk_one_hand"
        else:
            preset = "idle_breathe"
    elif actor_cfg.get("emotion") == "sad":
        preset = "sad"
    else:
        preset = "idle_breathe"

    blink_phase = (t_sec + actor_cfg.get("x", 0.5) * 1.1) % 3.4
    if blink_phase < 0.14 and not is_talking:
        eye_state = "blink"
    elif 0.14 <= blink_phase < 0.22 and not is_talking:
        eye_state = "closed"
    else:
        emo = str(actor_cfg.get("emotion", "open"))
        eye_state = emo if emo in EYE_STATES else "open"
    return preset, eye_state


class PuppetRigRenderer:
    """Fast pre-cached modular RGBA puppet renderer using affine matrix compositing (cv2 or PIL)."""

    def __init__(self, png_path: Path, meta: Dict[str, Any], palette_shift: Optional[str] = None):
        self.meta = meta
        with Image.open(png_path) as raw_sheet:
            sheet = raw_sheet.convert("RGBA")
        self.parts: Dict[str, Image.Image] = {}
        self.pivots: Dict[str, Tuple[float, float]] = {}

        tint_parts = {"torso", "upper_arm_L", "upper_arm_R", "leg_L", "leg_R"}
        palette_mod = None
        if palette_shift:
            try:
                from outfit_swap import swap_outfit_palette
                palette_mod = swap_outfit_palette
            except Exception:
                palette_mod = None

        def _cache(name: str, entry: Dict[str, Any]):
            x, y, w, h = entry["x"], entry["y"], entry["w"], entry["h"]
            crop = sheet.crop((x, y, x + w, y + h))
            if palette_mod and palette_shift and name in tint_parts:
                crop = palette_mod(crop, palette_shift)
            self.parts[name] = crop
            self.pivots[name] = (w * entry["pivot"][0], h * entry["pivot"][1])

        for p_name in ("torso", "head", "upper_arm_L", "upper_arm_R", "forearm_L", "forearm_R", "leg_L", "leg_R"):
            _cache(p_name, meta["parts"][p_name])
        for hp in HAND_POSES:
            _cache(f"hand_{hp}", meta["parts"]["hand_poses"][hp])
        for es in EYE_STATES:
            _cache(f"eye_{es}", meta["parts"]["eye_states"][es])
        for mv in MOUTH_VISEMES:
            _cache(f"mouth_{mv}", meta["parts"]["mouth_visemes"][mv])

    def _warp_and_composite(
        self,
        canvas: Image.Image,
        part_key: str,
        world_m: Tuple[float, float, float, float, float, float],
    ) -> None:
        part_im = self.parts[part_key]
        px, py = self.pivots[part_key]
        # Shift origin of local part image to its pivot
        a, b, tx, c, d, ty = mat_mul(world_m, (1.0, 0.0, -px, 0.0, 1.0, -py))
        cw, ch = canvas.size

        if HAS_CV2:
            src = np.array(part_im, dtype=np.uint8)
            M = np.array([[a, b, tx], [c, d, ty]], dtype=np.float32)
            warped = cv2.warpAffine(
                src, M, (cw, ch),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=(0, 0, 0, 0),
            )
            dst = np.array(canvas, dtype=np.uint8)
            alpha = warped[:, :, 3:4].astype(np.float32) / 255.0
            out_rgb = warped[:, :, :3].astype(np.float32) * alpha + dst[:, :, :3].astype(np.float32) * (1.0 - alpha)
            out_a = np.maximum(dst[:, :, 3:4], warped[:, :, 3:4])
            merged = np.concatenate([out_rgb.astype(np.uint8), out_a.astype(np.uint8)], axis=2)
            canvas.paste(Image.fromarray(merged, mode="RGBA"), (0, 0))
            return

        # PIL C-backed AFFINE inverse transform
        det = a * d - b * c
        if abs(det) < 1e-8:
            return
        ia = d / det
        ib = -b / det
        itx = (b * ty - d * tx) / det
        ic = -c / det
        id_ = a / det
        ity = (c * tx - a * ty) / det
        warped_im = part_im.transform(
            (cw, ch),
            Image.Transform.AFFINE,
            (ia, ib, itx, ic, id_, ity),
            resample=Image.Resampling.BILINEAR,
        )
        canvas.alpha_composite(warped_im)

    def render_character(
        self,
        scale_px_h: int,
        preset_name: str,
        t_sec: float,
        viseme: str = "X",
        eye_state: str = "open",
        facing: str = "right",
        talk_energy: float = 0.0,
    ) -> Tuple[Image.Image, Tuple[float, float]]:
        """Render complete rigged character with locked face viseme & eyes onto a tight RGBA canvas."""
        base_h = float(self.meta.get("reference_height_px", 780.0))
        scale = max(0.15, scale_px_h / base_h)
        cw = max(180, int(round(880 * scale)))
        ch = max(200, int(round(880 * scale)))
        root_x, root_y = cw * 0.5, ch * 0.94

        pose_vals = sample_preset_pose(preset_name, t_sec, talk_energy=talk_energy)
        bones = solve_fk_skeleton(self.meta, pose_vals, root_x=root_x, root_y=root_y, scale=scale, facing=facing)
        canvas = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))

        # Back-to-front draw order
        self._warp_and_composite(canvas, "upper_arm_L", bones["upper_arm_L"])
        self._warp_and_composite(canvas, "forearm_L", bones["forearm_L"])
        self._warp_and_composite(canvas, f"hand_{pose_vals['hand_L']}", bones["hand_L"])

        self._warp_and_composite(canvas, "leg_L", bones["leg_L"])
        self._warp_and_composite(canvas, "leg_R", bones["leg_R"])
        self._warp_and_composite(canvas, "torso", bones["torso"])

        # Head + face-locked Eyes + Rhubarb Mouth
        head_m = bones["head"]
        self._warp_and_composite(canvas, "head", head_m)

        head_part = self.meta["parts"]["head"]
        hw, hh = head_part["w"], head_part["h"]
        hpx, hpy = hw * head_part["pivot"][0], hh * head_part["pivot"][1]
        fb = self.meta["face_box"]

        eye_dx = hw * fb["eye_center_norm"][0] - hpx
        eye_dy = hh * fb["eye_center_norm"][1] - hpy
        eye_key = f"eye_{eye_state if eye_state in EYE_STATES else 'open'}"
        eye_m = mat_mul(head_m, (1.0, 0.0, eye_dx, 0.0, 1.0, eye_dy))
        self._warp_and_composite(canvas, eye_key, eye_m)

        m_dx = hw * fb["mouth_center_norm"][0] - hpx
        m_dy = hh * fb["mouth_center_norm"][1] - hpy
        m_key = f"mouth_{viseme if viseme in MOUTH_VISEMES else 'X'}"
        mouth_m = mat_mul(head_m, (1.0, 0.0, m_dx, 0.0, 1.0, m_dy))
        self._warp_and_composite(canvas, m_key, mouth_m)

        # Front right arm
        self._warp_and_composite(canvas, "upper_arm_R", bones["upper_arm_R"])
        self._warp_and_composite(canvas, "forearm_R", bones["forearm_R"])
        self._warp_and_composite(canvas, f"hand_{pose_vals['hand_R']}", bones["hand_R"])

        return canvas, (0.5, 0.94)


# ---------------------------------------------------------------------------
# High-detail Modular 2048x2048 Starter Rig Generator (raju_rig & meera_rig)
# ---------------------------------------------------------------------------

def _draw_capsule(draw: ImageDraw.ImageDraw, x0: int, y0: int, x1: int, y1: int, r: int, fill: Tuple[int, int, int, int], outline: Tuple[int, int, int, int], width: int = 5):
    draw.line((x0, y0, x1, y1), fill=outline, width=r * 2 + width * 2)
    draw.ellipse((x0 - r - width, y0 - r - width, x0 + r + width, y0 + r + width), fill=outline)
    draw.ellipse((x1 - r - width, y1 - r - width, x1 + r + width, y1 + r + width), fill=outline)
    draw.line((x0, y0, x1, y1), fill=fill, width=r * 2)
    draw.ellipse((x0 - r, y0 - r, x0 + r, y0 + r), fill=fill)
    draw.ellipse((x1 - r, y1 - r, x1 + r, y1 + r), fill=fill)


def _draw_eye_pair(im: Image.Image, box: Tuple[int, int, int, int], state: str, iris: Tuple[int, int, int, int], brow: Tuple[int, int, int, int]):
    d = ImageDraw.Draw(im)
    x0, y0, w, h = box
    cy = y0 + h // 2
    lx = x0 + int(w * 0.28)
    rx = x0 + int(w * 0.72)
    ew = int(w * 0.125)
    eh = int(h * 0.19)

    for idx, ex in enumerate((lx, rx)):
        if state in ("blink", "closed"):
            arc_y = cy + (3 if state == "closed" else 0)
            d.arc((ex - ew, arc_y - eh // 2, ex + ew, arc_y + eh // 2), 10, 170, fill=(45, 28, 22, 255), width=5)
            d.line((ex - ew, cy - eh - 6, ex + ew, cy - eh - 6), fill=brow, width=5)
            continue
        if state == "happy":
            d.arc((ex - ew, cy - eh // 2, ex + ew, cy + eh // 2 + 6), 190, 350, fill=(45, 28, 22, 255), width=6)
            d.line((ex - ew, cy - eh - 8, ex + ew, cy - eh - 10), fill=brow, width=5)
            continue

        s_eh = int(eh * (1.28 if state == "shocked" else 0.92 if state == "sad" else 1.0))
        d.ellipse((ex - ew, cy - s_eh, ex + ew, cy + s_eh), fill=(252, 252, 254, 255), outline=(45, 28, 22, 255), width=4)
        ir = int(min(ew, s_eh) * (0.55 if state == "shocked" else 0.72))
        d.ellipse((ex - ir, cy - ir, ex + ir, cy + ir), fill=iris)
        pr = max(4, int(ir * 0.55))
        d.ellipse((ex - pr, cy - pr, ex + pr, cy + pr), fill=(22, 16, 14, 255))
        d.ellipse((ex - ir + 3, cy - ir + 3, ex - ir + 9, cy - ir + 9), fill=(255, 255, 255, 255))

        # Expressive eyebrow
        by = cy - s_eh - 10
        if state == "sad":
            tilt = -6 if idx == 0 else 6
            d.line((ex - ew, by - tilt, ex + ew, by + tilt), fill=brow, width=6)
        elif state == "angry":
            tilt = 7 if idx == 0 else -7
            d.line((ex - ew, by - tilt, ex + ew, by + tilt), fill=brow, width=6)
        elif state == "shocked":
            d.arc((ex - ew, by - 10, ex + ew, by + 6), 190, 350, fill=brow, width=6)
        else:
            d.arc((ex - ew, by - 5, ex + ew, by + 7), 190, 350, fill=brow, width=5)


def _draw_mouth_viseme(im: Image.Image, box: Tuple[int, int, int, int], viseme: str):
    d = ImageDraw.Draw(im)
    x0, y0, w, h = box
    cx, cy = x0 + w // 2, y0 + h // 2
    mw = int(w * 0.17)
    lip = (165, 68, 72, 255)
    outline = (62, 24, 24, 255)
    cav = (88, 22, 32, 255)
    tongue = (224, 118, 128, 255)

    if viseme == "X":
        d.arc((cx - mw, cy - 10, cx + mw, cy + 12), 15, 165, fill=outline, width=5)
    elif viseme == "A":
        d.line((cx - mw, cy, cx + mw, cy), fill=outline, width=6)
        d.line((cx - mw + 6, cy + 3, cx + mw - 6, cy + 3), fill=lip, width=3)
    elif viseme == "B":
        mh = 9
        d.rounded_rectangle((cx - mw, cy - mh, cx + mw, cy + mh), radius=8, fill=(248, 248, 252, 255), outline=outline, width=4)
        d.line((cx - mw + 4, cy, cx + mw - 4, cy), fill=(180, 180, 190, 255), width=2)
    elif viseme == "C":
        mh = 12
        d.ellipse((cx - mw, cy - mh, cx + mw, cy + mh), fill=cav, outline=outline, width=4)
        d.chord((cx - mw + 5, cy - mh + 2, cx + mw - 5, cy - 2), 180, 360, fill=(248, 248, 252, 255))
        d.chord((cx - mw + 8, cy + 2, cx + mw - 8, cy + mh - 2), 0, 180, fill=tongue)
    elif viseme == "D":
        mh = 18
        d.ellipse((cx - mw, cy - mh, cx + mw, cy + mh), fill=cav, outline=outline, width=4)
        d.chord((cx - mw + 6, cy - mh + 2, cx + mw - 6, cy - 6), 180, 360, fill=(248, 248, 252, 255))
        d.chord((cx - mw + 8, cy + 4, cx + mw - 8, cy + mh - 2), 0, 180, fill=tongue)
    elif viseme == "E":
        rw, rh = int(mw * 0.72), 14
        d.ellipse((cx - rw, cy - rh, cx + rw, cy + rh), fill=cav, outline=outline, width=4)
        d.chord((cx - rw + 6, cy + 4, cx + rw - 6, cy + rh - 2), 0, 180, fill=tongue)
    elif viseme == "F":
        mh = 9
        d.rounded_rectangle((cx - mw, cy - mh, cx + mw, cy + mh), radius=6, fill=lip, outline=outline, width=4)
        d.rectangle((cx - mw + 5, cy - mh + 2, cx + mw - 5, cy + 1), fill=(248, 248, 252, 255))


def generate_starter_rig_character(char_style: str, out_dir: Path) -> Tuple[Path, Path]:
    """Generate a standardized 2048x2048 modular RGBA character sheet + JSON rig map."""
    out_dir.mkdir(parents=True, exist_ok=True)
    is_female = char_style.lower().startswith("meera")
    rig_id = "meera_rig" if is_female else "raju_rig"

    skin = (224, 168, 126, 255) if not is_female else (232, 182, 142, 255)
    skin_shadow = (196, 138, 98, 255)
    outline = (46, 28, 22, 255)
    hair = (34, 24, 22, 255)
    iris = (58, 34, 22, 255)
    top_col = (218, 42, 128, 255) if is_female else (82, 148, 228, 255)
    top_shade = (176, 28, 98, 255) if is_female else (54, 112, 186, 255)
    bottom_col = (204, 34, 118, 255) if is_female else (236, 224, 212, 255)
    shoe_col = (128, 76, 44, 255)

    sheet = Image.new("RGBA", (SHEET_SIZE, SHEET_SIZE), (0, 0, 0, 0))
    d = ImageDraw.Draw(sheet)

    # 1. Head slot: (64, 64, 480, 480) - clean face without eyes or mouth
    hx, hy, hw, hh = 64, 64, 480, 480
    hcx, hcy = hx + hw // 2, hy + int(hh * 0.50)
    # Neck
    d.rounded_rectangle((hcx - 32, hcy + 95, hcx + 32, hy + int(hh * 0.89)), radius=16, fill=skin_shadow, outline=outline, width=5)
    # Back hair for Meera + braid
    if is_female:
        d.ellipse((hcx - 126, hcy - 140, hcx + 126, hcy + 115), fill=hair, outline=outline, width=5)
        d.rounded_rectangle((hcx - 110, hcy + 30, hcx - 64, hy + hh - 18), radius=22, fill=hair, outline=outline, width=4)
        for fy in range(hcy + 65, hy + hh - 35, 34):
            d.ellipse((hcx - 98, fy, hcx - 76, fy + 18), fill=(252, 248, 232, 255))
    # Ears
    d.ellipse((hcx - 118, hcy - 20, hcx - 82, hcy + 34), fill=skin_shadow, outline=outline, width=5)
    d.ellipse((hcx + 82, hcy - 20, hcx + 118, hcy + 34), fill=skin_shadow, outline=outline, width=5)
    if is_female:
        d.ellipse((hcx - 108, hcy + 26, hcx - 90, hcy + 46), fill=(242, 196, 62, 255), outline=outline, width=3)
        d.ellipse((hcx + 90, hcy + 26, hcx + 108, hcy + 46), fill=(242, 196, 62, 255), outline=outline, width=3)
    # Clean Face Oval
    d.ellipse((hcx - 98, hcy - 118, hcx + 98, hcy + 118), fill=skin, outline=outline, width=5)
    # Soft cheek blush + subtle nose curve
    d.ellipse((hcx - 72, hcy + 16, hcx - 38, hcy + 36), fill=(238, 152, 134, 130))
    d.ellipse((hcx + 38, hcy + 16, hcx + 72, hcy + 36), fill=(238, 152, 134, 130))
    d.arc((hcx - 9, hcy + 4, hcx + 9, hcy + 24), 10, 165, fill=skin_shadow, width=4)
    # Front Hair / Bindi
    if not is_female:
        d.chord((hcx - 104, hcy - 134, hcx + 104, hcy - 8), 180, 360, fill=hair, outline=outline, width=5)
        d.ellipse((hcx - 102, hcy - 76, hcx - 72, hcy - 16), fill=hair)
        d.ellipse((hcx + 72, hcy - 76, hcx + 102, hcy - 16), fill=hair)
        d.polygon([(hcx - 70, hcy - 78), (hcx - 5, hcy - 52), (hcx + 85, hcy - 82), (hcx + 60, hcy - 115)], fill=hair)
        d.arc((hcx - 34, hcy + 88, hcx + 34, hcy + 110), 20, 160, fill=(132, 92, 72, 120), width=3)
    else:
        d.chord((hcx - 106, hcy - 134, hcx + 106, hcy + 4), 178, 362, fill=hair, outline=outline, width=5)
        d.ellipse((hcx - 7, hcy - 44, hcx + 7, hcy - 30), fill=(192, 24, 58, 255))

    # 2. Torso slot: (600, 64, 480, 480) - waist/hip pivot at y_crop=432, shoulders at y_crop=216
    tx, ty, tw, th = 600, 64, 480, 480
    tcx = tx + tw // 2
    if is_female:
        d.polygon([(tcx - 84, ty + 210), (tcx + 84, ty + 210), (tcx + 98, ty + 436), (tcx - 98, ty + 436)], fill=top_col, outline=outline)
        d.line([(tcx - 84, ty + 210), (tcx + 84, ty + 210), (tcx + 98, ty + 436), (tcx - 98, ty + 436), (tcx - 84, ty + 210)], fill=outline, width=6)
        d.polygon([(tcx - 80, ty + 210), (tcx - 24, ty + 210), (tcx + 94, ty + 432), (tcx + 26, ty + 432)], fill=top_shade, outline=outline)
        d.line((tcx - 26, ty + 212, tcx + 90, ty + 432), fill=(246, 206, 78, 255), width=6)
    else:
        d.rounded_rectangle((tcx - 88, ty + 208, tcx + 88, ty + 436), radius=34, fill=top_col, outline=outline, width=6)
        d.line((tcx, ty + 212, tcx, ty + 320), fill=top_shade, width=5)
        for by in (ty + 238, ty + 268, ty + 298):
            d.ellipse((tcx - 5, by, tcx + 5, by + 10), fill=outline)
        d.rectangle((tcx - 82, ty + 400, tcx + 82, ty + 430), fill=top_shade)

    # 3. Limbs (upper_arm_L/R: 136px, forearm_L/R: 126px, leg_L/R: 258px)
    _draw_capsule(d, 1210, 120, 1210, 256, 24, top_col, outline, width=5)     # upper_arm_L
    _draw_capsule(d, 1370, 120, 1370, 256, 24, top_col, outline, width=5)     # upper_arm_R
    _draw_capsule(d, 1530, 120, 1530, 246, 20, skin, outline, width=5)        # forearm_L
    _draw_capsule(d, 1690, 120, 1690, 246, 20, skin, outline, width=5)        # forearm_R
    if is_female:
        d.rectangle((1508, 222, 1552, 238), fill=(244, 198, 58, 255), outline=outline, width=3)
        d.rectangle((1668, 222, 1712, 238), fill=(244, 198, 58, 255), outline=outline, width=3)

    # Leg_L & Leg_R: (1160, 420) and (1360, 420)
    for lx in (1220, 1420):
        _draw_capsule(d, lx, 470, lx, 690, 34, bottom_col, outline, width=5)
        d.ellipse((lx - 32, 682, lx + 46, 728), fill=shoe_col, outline=outline, width=5)

    # 4. Hand Poses at y=820
    hand_boxes = {}
    for idx, hp in enumerate(HAND_POSES):
        hx0, hy0, hw0, hh0 = 80 + idx * 200, 780, 140, 140
        cx0, cy0 = hx0 + 70, hy0 + 58
        if hp == "open":
            d.ellipse((cx0 - 26, cy0 - 24, cx0 + 26, cy0 + 28), fill=skin, outline=outline, width=4)
            for fx in (-18, -6, 6, 18):
                _draw_capsule(d, cx0 + fx, cy0 + 18, cx0 + fx, cy0 + 46, 5, skin, outline, width=3)
        elif hp == "fist":
            d.rounded_rectangle((cx0 - 28, cy0 - 20, cx0 + 28, cy0 + 28), radius=14, fill=skin, outline=outline, width=4)
            d.line((cx0 - 18, cy0 + 8, cx0 + 18, cy0 + 8), fill=outline, width=3)
        elif hp == "point":
            d.ellipse((cx0 - 22, cy0 - 18, cx0 + 22, cy0 + 20), fill=skin, outline=outline, width=4)
            _draw_capsule(d, cx0 + 6, cy0 + 12, cx0 + 36, cy0 + 42, 6, skin, outline, width=3)
        else:  # talk
            d.ellipse((cx0 - 24, cy0 - 22, cx0 + 24, cy0 + 24), fill=skin, outline=outline, width=4)
            _draw_capsule(d, cx0 + 14, cy0 + 10, cx0 + 28, cy0 + 38, 6, skin, outline, width=3)
            _draw_capsule(d, cx0 - 12, cy0 + 14, cx0 - 14, cy0 + 40, 5, skin, outline, width=3)
        hand_boxes[hp] = {"x": hx0, "y": hy0, "w": hw0, "h": hh0, "pivot": [0.5, 0.25]}

    # 5. Eye states at y=1020
    eye_boxes = {}
    for idx, es in enumerate(EYE_STATES):
        ex0, ey0, ew0, eh0 = 64 + idx * 270, 1020, 240, 120
        _draw_eye_pair(sheet, (ex0, ey0, ew0, eh0), es, iris=iris, brow=hair)
        eye_boxes[es] = {"x": ex0, "y": ey0, "w": ew0, "h": eh0, "pivot": [0.5, 0.5]}

    # 6. Mouth visemes A..F, X at y=1240
    mouth_boxes = {}
    for idx, mv in enumerate(MOUTH_VISEMES):
        mx0, my0, mw0, mh0 = 64 + idx * 270, 1240, 220, 140
        _draw_mouth_viseme(sheet, (mx0, my0, mw0, mh0), mv)
        mouth_boxes[mv] = {"x": mx0, "y": my0, "w": mw0, "h": mh0, "pivot": [0.5, 0.5]}

    png_path = out_dir / f"{rig_id}.png"
    json_path = out_dir / f"{rig_id}.json"
    sheet.save(png_path, format="PNG")

    rig_meta: Dict[str, Any] = {
        "schema_version": "2.0",
        "rig_id": rig_id,
        "sheet": png_path.name,
        "sheet_size": [SHEET_SIZE, SHEET_SIZE],
        "reference_height_px": 780,
        "face_box": {
            "eye_center_norm": [0.50, 0.48],
            "mouth_center_norm": [0.50, 0.63],
            "eye_width_norm": 0.44,
            "mouth_width_norm": 0.24,
        },
        "skeleton": {
            "hips_y": -258.0,
            "neck": [0.0, -214.0],
            "shoulder_L": [-82.0, -198.0],
            "shoulder_R": [82.0, -198.0],
            "upper_arm_len": 136.0,
            "forearm_len": 126.0,
            "hip_L": [-42.0, -10.0],
            "hip_R": [42.0, -10.0],
        },
        "parts": {
            "head": {"x": 64, "y": 64, "w": 480, "h": 480, "pivot": [0.5, 0.88]},
            "torso": {"x": 600, "y": 64, "w": 480, "h": 480, "pivot": [0.5, 0.90]},
            "upper_arm_L": {"x": 1140, "y": 64, "w": 140, "h": 310, "pivot": [0.5, 0.18]},
            "upper_arm_R": {"x": 1300, "y": 64, "w": 140, "h": 310, "pivot": [0.5, 0.18]},
            "forearm_L": {"x": 1460, "y": 64, "w": 140, "h": 310, "pivot": [0.5, 0.18]},
            "forearm_R": {"x": 1620, "y": 64, "w": 140, "h": 310, "pivot": [0.5, 0.18]},
            "leg_L": {"x": 1130, "y": 410, "w": 180, "h": 350, "pivot": [0.5, 0.17]},
            "leg_R": {"x": 1330, "y": 410, "w": 180, "h": 350, "pivot": [0.5, 0.17]},
            "hand_poses": hand_boxes,
            "eye_states": eye_boxes,
            "mouth_visemes": mouth_boxes,
        },
    }
    rig_meta["rigby2d_export"] = export_to_rigby2d_json(rig_meta)
    json_path.write_text(json.dumps(rig_meta, indent=2), encoding="utf-8")
    return png_path, json_path


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent / "assets" / "rigs"
    for name in ("raju", "meera"):
        p, j = generate_starter_rig_character(name, root)
        print(f"[RIG] Generated 2048x2048 modular puppet rig -> {p} & {j}")
