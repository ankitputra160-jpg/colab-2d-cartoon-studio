#!/usr/bin/env python3
"""Modular 2D Skeletal Puppet-Rig Engine & Sprite-Sheet Animator.

Supports real downloaded/assembled modular RGBA sheets:
- Saral Toons FREE modular sheets (`saral_standard_v1`)
- Kenney Modular / Toon HD sheets (`kenney_modular_v1`)
- RGS_Dev CC0 modular sheets (`rgs_modular_v1`)
- SpriteAI / Kenney / RGS horizontal walk/run sprite strips (`SpriteSheetAnimator`)

NOTE: Code-drawn PIL geometric cartoon generation is permanently disabled.
"""

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
from PIL import Image, ImageFilter

try:
    import cv2  # type: ignore
    HAS_CV2 = True
except ImportError:
    cv2 = None
    HAS_CV2 = False

REPO_ROOT = Path(__file__).resolve().parent.parent
SHEET_SIZE = 2048
HAND_POSES = ("open", "fist", "point", "talk")
EYE_STATES = ("open", "blink", "closed", "happy", "sad", "shocked", "angry")
MOUTH_VISEMES = ("A", "B", "C", "D", "E", "F", "X")

ANIMATION_PRESETS: Dict[str, Dict[str, Any]] = {
    "idle_breathe": {
        "cycle_sec": 2.6,
        "curve": [0.42, 0.0, 0.58, 1.0],
        "keyframes": [
            {"t": 0.0, "torso": 0.0, "head": -1.2, "ua_L": -4.0, "fa_L": -10.0, "ua_R": 4.0, "fa_R": 10.0, "hand_rot_L": -3.0, "hand_rot_R": 3.0, "leg_L": 1.0, "leg_R": -1.0, "bob": 0.0, "hand_L": "open", "hand_R": "open"},
            {"t": 0.5, "torso": 0.8, "head": 1.2, "ua_L": -2.0, "fa_L": -14.0, "ua_R": 6.0, "fa_R": 14.0, "hand_rot_L": 2.0, "hand_rot_R": -2.0, "leg_L": 1.0, "leg_R": -1.0, "bob": -2.5, "hand_L": "open", "hand_R": "open"},
            {"t": 1.0, "torso": 0.0, "head": -1.2, "ua_L": -4.0, "fa_L": -10.0, "ua_R": 4.0, "fa_R": 10.0, "hand_rot_L": -3.0, "hand_rot_R": 3.0, "leg_L": 1.0, "leg_R": -1.0, "bob": 0.0, "hand_L": "open", "hand_R": "open"},
        ],
    },
    "walk_cycle": {
        "cycle_sec": 0.85,
        "curve": [0.35, 0.0, 0.65, 1.0],
        "keyframes": [
            {"t": 0.0, "torso": 3.5, "head": -1.8, "ua_L": 16.0, "fa_L": -22.0, "ua_R": -12.0, "fa_R": 24.0, "hand_rot_L": -4.0, "hand_rot_R": 4.0, "leg_L": -20.0, "leg_R": 18.0, "bob": 0.0, "hand_L": "open", "hand_R": "open"},
            {"t": 0.25, "torso": 4.5, "head": 1.0, "ua_L": 4.0, "fa_L": -18.0, "ua_R": -4.0, "fa_R": 18.0, "hand_rot_L": 0.0, "hand_rot_R": 0.0, "leg_L": 0.0, "leg_R": -4.0, "bob": -8.0, "hand_L": "open", "hand_R": "open"},
            {"t": 0.5, "torso": 3.5, "head": -1.8, "ua_L": -12.0, "fa_L": -24.0, "ua_R": 16.0, "fa_R": 22.0, "hand_rot_L": 4.0, "hand_rot_R": -4.0, "leg_L": 18.0, "leg_R": -20.0, "bob": 0.0, "hand_L": "open", "hand_R": "open"},
            {"t": 0.75, "torso": 4.5, "head": 1.0, "ua_L": -4.0, "fa_L": -18.0, "ua_R": 4.0, "fa_R": 18.0, "hand_rot_L": 0.0, "hand_rot_R": 0.0, "leg_L": -4.0, "leg_R": 0.0, "bob": -8.0, "hand_L": "open", "hand_R": "open"},
            {"t": 1.0, "torso": 3.5, "head": -1.8, "ua_L": 16.0, "fa_L": -22.0, "ua_R": -12.0, "fa_R": 24.0, "hand_rot_L": -4.0, "hand_rot_R": 4.0, "leg_L": -20.0, "leg_R": 18.0, "bob": 0.0, "hand_L": "open", "hand_R": "open"},
        ],
    },
    "sit_idle": {
        "cycle_sec": 2.8,
        "curve": [0.42, 0.0, 0.58, 1.0],
        "keyframes": [
            {"t": 0.0, "torso": -1.5, "head": 1.5, "ua_L": -6.0, "fa_L": -38.0, "ua_R": 8.0, "fa_R": 42.0, "hand_rot_L": -5.0, "hand_rot_R": 6.0, "leg_L": -56.0, "leg_R": -52.0, "bob": 34.0, "hand_L": "open", "hand_R": "open"},
            {"t": 0.5, "torso": -0.8, "head": -1.5, "ua_L": -4.0, "fa_L": -44.0, "ua_R": 12.0, "fa_R": 52.0, "hand_rot_L": -2.0, "hand_rot_R": 9.0, "leg_L": -56.0, "leg_R": -52.0, "bob": 31.0, "hand_L": "open", "hand_R": "talk"},
            {"t": 1.0, "torso": -1.5, "head": 1.5, "ua_L": -6.0, "fa_L": -38.0, "ua_R": 8.0, "fa_R": 42.0, "hand_rot_L": -5.0, "hand_rot_R": 6.0, "leg_L": -56.0, "leg_R": -52.0, "bob": 34.0, "hand_L": "open", "hand_R": "open"},
        ],
    },
    "talk_one_hand": {
        "cycle_sec": 1.35,
        "curve": [0.42, 0.0, 0.58, 1.0],
        "keyframes": [
            {"t": 0.0, "torso": 1.5, "head": -3.0, "ua_L": -5.0, "fa_L": -12.0, "ua_R": 6.0, "fa_R": 28.0, "hand_rot_L": -2.0, "hand_rot_R": 4.0, "leg_L": 1.0, "leg_R": -1.0, "bob": 0.0, "hand_L": "open", "hand_R": "talk"},
            {"t": 0.45, "torso": 2.8, "head": 3.5, "ua_L": -3.0, "fa_L": -15.0, "ua_R": 16.0, "fa_R": 62.0, "hand_rot_L": 0.0, "hand_rot_R": 9.0, "leg_L": 1.0, "leg_R": -1.0, "bob": -3.0, "hand_L": "open", "hand_R": "talk"},
            {"t": 0.78, "torso": 2.0, "head": -1.5, "ua_L": -4.0, "fa_L": -13.0, "ua_R": 10.0, "fa_R": 42.0, "hand_rot_L": -2.0, "hand_rot_R": -5.0, "leg_L": 1.0, "leg_R": -1.0, "bob": -1.5, "hand_L": "open", "hand_R": "open"},
            {"t": 1.0, "torso": 1.5, "head": -3.0, "ua_L": -5.0, "fa_L": -12.0, "ua_R": 6.0, "fa_R": 28.0, "hand_rot_L": -2.0, "hand_rot_R": 4.0, "leg_L": 1.0, "leg_R": -1.0, "bob": 0.0, "hand_L": "open", "hand_R": "talk"},
        ],
    },
    "talk_both_hands": {
        "cycle_sec": 1.45,
        "curve": [0.42, 0.0, 0.58, 1.0],
        "keyframes": [
            {"t": 0.0, "torso": 1.5, "head": -3.5, "ua_L": -8.0, "fa_L": -26.0, "ua_R": 12.0, "fa_R": 54.0, "hand_rot_L": -4.0, "hand_rot_R": 8.0, "leg_L": 1.5, "leg_R": -1.5, "bob": -1.5, "hand_L": "open", "hand_R": "talk"},
            {"t": 0.35, "torso": 2.5, "head": 2.5, "ua_L": -14.0, "fa_L": -56.0, "ua_R": 6.0, "fa_R": 32.0, "hand_rot_L": -8.0, "hand_rot_R": 3.0, "leg_L": 1.5, "leg_R": -1.5, "bob": -4.0, "hand_L": "talk", "hand_R": "open"},
            {"t": 0.70, "torso": -1.0, "head": 4.0, "ua_L": -10.0, "fa_L": -42.0, "ua_R": 18.0, "fa_R": 66.0, "hand_rot_L": -5.0, "hand_rot_R": 10.0, "leg_L": 1.5, "leg_R": -1.5, "bob": -3.0, "hand_L": "talk", "hand_R": "talk"},
            {"t": 1.0, "torso": 1.5, "head": -3.5, "ua_L": -8.0, "fa_L": -26.0, "ua_R": 12.0, "fa_R": 54.0, "hand_rot_L": -4.0, "hand_rot_R": 8.0, "leg_L": 1.5, "leg_R": -1.5, "bob": -1.5, "hand_L": "open", "hand_R": "talk"},
        ],
    },
    "point": {
        "cycle_sec": 1.6,
        "curve": [0.42, 0.0, 0.58, 1.0],
        "keyframes": [
            {"t": 0.0, "torso": 3.0, "head": -2.5, "ua_L": -6.0, "fa_L": -14.0, "ua_R": 18.0, "fa_R": 58.0, "hand_rot_L": 0.0, "hand_rot_R": 6.0, "leg_L": 2.5, "leg_R": -2.5, "bob": -2.0, "hand_L": "open", "hand_R": "point"},
            {"t": 0.5, "torso": 4.0, "head": -4.0, "ua_L": -4.0, "fa_L": -18.0, "ua_R": 21.0, "fa_R": 66.0, "hand_rot_L": 0.0, "hand_rot_R": 9.0, "leg_L": 2.5, "leg_R": -2.5, "bob": -3.5, "hand_L": "open", "hand_R": "point"},
            {"t": 1.0, "torso": 3.0, "head": -2.5, "ua_L": -6.0, "fa_L": -14.0, "ua_R": 18.0, "fa_R": 58.0, "hand_rot_L": 0.0, "hand_rot_R": 6.0, "leg_L": 2.5, "leg_R": -2.5, "bob": -2.0, "hand_L": "open", "hand_R": "point"},
        ],
    },
    "shock": {
        "cycle_sec": 1.2,
        "curve": [0.25, 0.85, 0.45, 1.0],
        "keyframes": [
            {"t": 0.0, "torso": -4.0, "head": -6.0, "ua_L": -12.0, "fa_L": -58.0, "ua_R": 14.0, "fa_R": 62.0, "hand_rot_L": -8.0, "hand_rot_R": 8.0, "leg_L": 4.0, "leg_R": -4.0, "bob": -4.0, "hand_L": "open", "hand_R": "open"},
            {"t": 0.5, "torso": -6.0, "head": -8.0, "ua_L": -14.0, "fa_L": -66.0, "ua_R": 18.0, "fa_R": 68.0, "hand_rot_L": -10.0, "hand_rot_R": 10.0, "leg_L": 4.0, "leg_R": -4.0, "bob": -7.0, "hand_L": "open", "hand_R": "open"},
            {"t": 1.0, "torso": -4.0, "head": -6.0, "ua_L": -12.0, "fa_L": -58.0, "ua_R": 14.0, "fa_R": 62.0, "hand_rot_L": -8.0, "hand_rot_R": 8.0, "leg_L": 4.0, "leg_R": -4.0, "bob": -4.0, "hand_L": "open", "hand_R": "open"},
        ],
    },
    "sad": {
        "cycle_sec": 2.6,
        "curve": [0.42, 0.0, 0.58, 1.0],
        "keyframes": [
            {"t": 0.0, "torso": 5.0, "head": 10.0, "ua_L": -4.0, "fa_L": -12.0, "ua_R": 4.0, "fa_R": 12.0, "hand_rot_L": 0.0, "hand_rot_R": 0.0, "leg_L": 0.0, "leg_R": 0.0, "bob": 3.0, "hand_L": "open", "hand_R": "open"},
            {"t": 0.5, "torso": 7.0, "head": 13.0, "ua_L": -2.0, "fa_L": -16.0, "ua_R": 2.0, "fa_R": 16.0, "hand_rot_L": 0.0, "hand_rot_R": 0.0, "leg_L": 0.0, "leg_R": 0.0, "bob": 5.0, "hand_L": "open", "hand_R": "open"},
            {"t": 1.0, "torso": 5.0, "head": 10.0, "ua_L": -4.0, "fa_L": -12.0, "ua_R": 4.0, "fa_R": 12.0, "hand_rot_L": 0.0, "hand_rot_R": 0.0, "leg_L": 0.0, "leg_R": 0.0, "bob": 3.0, "hand_L": "open", "hand_R": "open"},
        ],
    },
}


def cubic_bezier_eval(p1x: float, p1y: float, p2x: float, p2y: float, t: float) -> float:
    """Evaluate 1D cubic Bezier easing (Randabones solver) for t in [0, 1]."""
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


def clamp_human_arm_pose(pose_vals: Dict[str, Any]) -> Dict[str, Any]:
    """Enforce anatomical shoulder (-15..+22 deg) and elbow-first forearm limits (zero T-pose/backward bend)."""
    pose_vals["ua_L"] = max(-15.0, min(22.0, float(pose_vals.get("ua_L", -4.0))))
    pose_vals["ua_R"] = max(-15.0, min(22.0, float(pose_vals.get("ua_R", 4.0))))
    pose_vals["fa_L"] = max(-70.0, min(-6.0, float(pose_vals.get("fa_L", -12.0))))
    pose_vals["fa_R"] = max(6.0, min(70.0, float(pose_vals.get("fa_R", 12.0))))
    pose_vals["hand_rot_L"] = max(-10.0, min(10.0, float(pose_vals.get("hand_rot_L", 0.0))))
    pose_vals["hand_rot_R"] = max(-10.0, min(10.0, float(pose_vals.get("hand_rot_R", 0.0))))
    return pose_vals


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
    for key in ("torso", "head", "ua_L", "fa_L", "ua_R", "fa_R", "hand_rot_L", "hand_rot_R", "leg_L", "leg_R", "bob"):
        v0, v1 = float(k0.get(key, 0.0)), float(k1.get(key, 0.0))
        out[key] = v0 + (v1 - v0) * f
    out["hand_L"] = k0.get("hand_L", "open")
    out["hand_R"] = k0.get("hand_R", "open")

    if talk_energy > 0.05 and preset_name in ("talk_one_hand", "talk_both_hands", "sit_idle"):
        amp = 0.72 + 0.35 * min(1.0, talk_energy)
        out["fa_R"] *= amp
        out["head"] += math.sin(t_sec * 6.8) * 2.5 * talk_energy
    return clamp_human_arm_pose(out)


def mat2d(x: float, y: float, rot_deg: float, sx: float = 1.0, sy: float = 1.0) -> Tuple[float, float, float, float, float, float]:
    """Build local 2D affine matrix [a, b, tx, c, d, ty]."""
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
    """Compute world 2x3 affine transforms for every hierarchical bone starting at grounded feet."""
    skel = rig_meta["skeleton"]
    flip_x = -1.0 if facing == "left" else 1.0
    bob = float(pose_vals.get("bob", 0.0))

    hips = mat2d(root_x, root_y + (skel["hips_y"] + bob) * scale, 0.0, scale * flip_x, scale)
    leg_L = mat_mul(hips, mat2d(skel["hip_L"][0], skel["hip_L"][1], pose_vals.get("leg_L", 0.0)))
    leg_R = mat_mul(hips, mat2d(skel["hip_R"][0], skel["hip_R"][1], pose_vals.get("leg_R", 0.0)))
    leg_u_len = float(skel.get("leg_upper_len", 160.0))
    knee_L_vec = skel.get("knee_L_vec", [0.0, leg_u_len])
    knee_R_vec = skel.get("knee_R_vec", [0.0, leg_u_len])
    knee_ang_L = max(-10.0, -pose_vals.get("leg_L", 0.0) * 0.45) if pose_vals.get("leg_L", 0.0) > 5.0 else 0.0
    knee_ang_R = max(-10.0, -pose_vals.get("leg_R", 0.0) * 0.45) if pose_vals.get("leg_R", 0.0) > 5.0 else 0.0
    if pose_vals.get("leg_L", 0.0) < -30.0:
        knee_ang_L = 75.0
        knee_ang_R = 72.0
    leg_lower_L = mat_mul(leg_L, mat2d(float(knee_L_vec[0]), float(knee_L_vec[1]), knee_ang_L))
    leg_lower_R = mat_mul(leg_R, mat2d(float(knee_R_vec[0]), float(knee_R_vec[1]), knee_ang_R))

    torso = mat_mul(hips, mat2d(0.0, 0.0, pose_vals.get("torso", 0.0)))
    head = mat_mul(torso, mat2d(skel["neck"][0], skel["neck"][1], pose_vals.get("head", 0.0)))

    elbow_L_vec = skel.get("elbow_L_vec", [0.0, skel["upper_arm_len"]])
    elbow_R_vec = skel.get("elbow_R_vec", [0.0, skel["upper_arm_len"]])
    wrist_L_vec = skel.get("wrist_L_vec", [0.0, skel["forearm_len"]])
    wrist_R_vec = skel.get("wrist_R_vec", [0.0, skel["forearm_len"]])

    pose_c = clamp_human_arm_pose(dict(pose_vals))
    ua_L = mat_mul(torso, mat2d(skel["shoulder_L"][0], skel["shoulder_L"][1], pose_c["ua_L"]))
    fa_L = mat_mul(ua_L, mat2d(float(elbow_L_vec[0]), float(elbow_L_vec[1]), pose_c["fa_L"]))
    hand_L = mat_mul(fa_L, mat2d(float(wrist_L_vec[0]), float(wrist_L_vec[1]), pose_c["hand_rot_L"]))

    ua_R = mat_mul(torso, mat2d(skel["shoulder_R"][0], skel["shoulder_R"][1], pose_c["ua_R"]))
    fa_R = mat_mul(ua_R, mat2d(float(elbow_R_vec[0]), float(elbow_R_vec[1]), pose_c["fa_R"]))
    hand_R = mat_mul(fa_R, mat2d(float(wrist_R_vec[0]), float(wrist_R_vec[1]), pose_c["hand_rot_R"]))

    return {
        "hips": hips,
        "leg_L": leg_L,
        "leg_R": leg_R,
        "leg_lower_L": leg_lower_L,
        "leg_lower_R": leg_lower_R,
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
        "settings": {"fps": 30, "width": 1920, "height": 1080, "background": None, "frame": None},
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
        re_emo = str(shot.get("reaction_emotion", "shocked"))
        if re_emo in ("shock", "shocked"):
            return "shock", "shocked"
        if re_emo == "sad":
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


def _load_layout_spec(layout_name: str) -> Dict[str, Any]:
    """Load calibrated normalized layout spec from configs/rig_layouts.json."""
    layouts_p = REPO_ROOT / "configs" / "rig_layouts.json"
    data = json.loads(layouts_p.read_text(encoding="utf-8"))["layouts"]
    spec = data[layout_name]
    if "same_as" in spec:
        base = dict(data[spec["same_as"]])
        base.update({k: v for k, v in spec.items() if k != "same_as"})
        return base
    return spec


def _limb_anchors(im: Image.Image, inset_px: float = 5.0) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    """Return (top_pivot_xy, bottom_attach_offset_dx_dy) computed from tight opaque limb pixels."""
    arr = np.array(im.convert("RGBA"))[..., 3] > 60
    h, w = arr.shape
    ys, xs = np.where(arr)
    if len(ys) < 10:
        return ((w * 0.5, h * 0.15), (0.0, h * 0.72))
    top_band = ys <= (ys.min() + max(4, int(h * 0.16)))
    bot_band = ys >= (ys.max() - max(4, int(h * 0.16)))
    px = float(xs[top_band].mean())
    py = float(ys[top_band].mean()) + inset_px * 0.4
    bx = float(xs[bot_band].mean())
    by = float(ys[bot_band].mean()) - inset_px
    return ((px, py), (bx - px, max(12.0, by - py)))


def _detect_saral_eye_anchor(
    head_im: Image.Image,
) -> Tuple[Optional[Tuple[float, float]], Optional[Tuple[Tuple[float, float], Tuple[float, float]]], Optional[Tuple[int, int, int]]]:
    """Locate interior eye-cutout left/right centers + median skin RGB."""
    arr = np.array(head_im.convert("RGBA"))
    h, w = arr.shape[:2]
    a = arr[..., 3] > 50
    has_up = np.maximum.accumulate(a, axis=0)
    has_dn = np.maximum.accumulate(a[::-1], axis=0)[::-1]
    has_lt = np.maximum.accumulate(a, axis=1)
    has_rt = np.maximum.accumulate(a[:, ::-1], axis=1)[:, ::-1]
    holes = (~a) & has_up & has_dn & has_lt & has_rt

    band = np.zeros_like(holes)
    band[int(h * 0.28):int(h * 0.64), int(w * 0.18):int(w * 0.82)] = True
    eh = holes & band
    ys, xs = np.where(eh)
    eye_mid = None
    eye_pair = None
    if len(ys) >= 16:
        mid_x = float(xs.mean())
        left_m = xs < mid_x
        right_m = xs >= mid_x
        if np.any(left_m) and np.any(right_m):
            lx, ly = float(xs[left_m].mean()), float(ys[left_m].mean())
            rx, ry = float(xs[right_m].mean()), float(ys[right_m].mean())
            eye_pair = ((lx, ly), (rx, ry))
            eye_mid = ((lx + rx) * 0.5, (ly + ry) * 0.5)
        else:
            eye_mid = (mid_x, float(ys.mean()))

    rgb = arr[..., :3].astype(np.float32)
    lum = rgb.mean(axis=-1)
    skin_mask = a & (lum > 90) & (lum < 245) & (rgb[..., 0] >= rgb[..., 2] - 4)
    skin_rgb = None
    if int(skin_mask.sum()) > 30:
        med = np.median(rgb[skin_mask], axis=0)
        skin_rgb = (int(med[0]), int(med[1]), int(med[2]))
    return eye_mid, eye_pair, skin_rgb


def _warp_pil_onto(
    dst_im: Image.Image,
    part_im: Image.Image,
    px: float,
    py: float,
    world_m: Tuple[float, float, float, float, float, float],
) -> None:
    """Zero-NumPy C-accelerated PIL affine warp + alpha_composite onto RGBA dst_im."""
    a, b, tx, c, d, ty = mat_mul(world_m, (1.0, 0.0, -px, 0.0, 1.0, -py))
    det = a * d - b * c
    if abs(det) < 1e-8:
        return
    ia, ib, itx = d / det, -b / det, (b * ty - d * tx) / det
    ic, id_, ity = -c / det, a / det, (c * tx - a * ty) / det
    # Compute tight destination bounding box of the 4 transformed part corners to avoid full-canvas transform
    pw, ph = part_im.size
    xs = [tx, a * pw + tx, b * ph + tx, a * pw + b * ph + tx]
    ys = [ty, c * pw + ty, d * ph + ty, c * pw + d * ph + ty]
    x0 = max(0, int(math.floor(min(xs))) - 2)
    y0 = max(0, int(math.floor(min(ys))) - 2)
    x1 = min(dst_im.width, int(math.ceil(max(xs))) + 2)
    y1 = min(dst_im.height, int(math.ceil(max(ys))) + 2)
    if x1 <= x0 or y1 <= y0:
        return
    bw, bh = x1 - x0, y1 - y0
    # Shift inverse transform into local ROI [x0:x1, y0:y1]
    loc_tx = ia * x0 + ib * y0 + itx
    loc_ty = ic * x0 + id_ * y0 + ity
    patch = part_im.transform(
        (bw, bh),
        Image.Transform.AFFINE,
        (ia, ib, loc_tx, ic, id_, loc_ty),
        resample=Image.Resampling.BILINEAR,
    )
    dst_im.alpha_composite(patch, dest=(x0, y0))


def _warp_and_composite_arr(
    dst_arr: np.ndarray,
    part_arr: np.ndarray,
    px: float,
    py: float,
    world_m: Tuple[float, float, float, float, float, float],
) -> None:
    """Fast affine warp + premultiplied-safe alpha composite onto RGBA uint8 dst_arr."""
    a, b, tx, c, d, ty = mat_mul(world_m, (1.0, 0.0, -px, 0.0, 1.0, -py))
    ch, cw = dst_arr.shape[:2]

    if HAS_CV2:
        M = np.array([[a, b, tx], [c, d, ty]], dtype=np.float32)
        warped = cv2.warpAffine(
            part_arr, M, (cw, ch),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0, 0),
        )
    else:
        det = a * d - b * c
        if abs(det) < 1e-8:
            return
        ia, ib, itx = d / det, -b / det, (b * ty - d * tx) / det
        ic, id_, ity = -c / det, a / det, (c * tx - a * ty) / det
        warped_im = Image.fromarray(part_arr, mode="RGBA").transform(
            (cw, ch),
            Image.Transform.AFFINE,
            (ia, ib, itx, ic, id_, ity),
            resample=Image.Resampling.BILINEAR,
        )
        warped = np.array(warped_im, dtype=np.uint8)

    w_a = warped[:, :, 3:4].astype(np.float32) / 255.0
    if not np.any(w_a > 0.004):
        return
    dst_a = dst_arr[:, :, 3:4].astype(np.float32) / 255.0
    out_a = w_a + dst_a * (1.0 - w_a)
    safe_a = np.maximum(out_a, 1e-5)
    out_rgb = (
        warped[:, :, :3].astype(np.float32) * w_a
        + dst_arr[:, :, :3].astype(np.float32) * dst_a * (1.0 - w_a)
    ) / safe_a
    dst_arr[:, :, :3] = np.clip(out_rgb, 0, 255).astype(np.uint8)
    dst_arr[:, :, 3:4] = np.clip(out_a * 255.0, 0, 255).astype(np.uint8)


class PuppetRigRenderer:
    """Fast modular RGBA puppet renderer supporting Saral Toons, Kenney, RGS, and rig metadata."""

    def __init__(
        self,
        png_path: Union[str, Path],
        meta_or_layout: Union[Dict[str, Any], str] = "saral_standard_v1",
        palette_shift: Optional[str] = None,
    ):
        self.png_path = Path(png_path)
        with Image.open(self.png_path) as raw_sheet:
            sheet = raw_sheet.convert("RGBA")

        self.parts: Dict[str, Image.Image] = {}
        self.part_arrs: Dict[str, np.ndarray] = {}
        self.pivots: Dict[str, Tuple[float, float]] = {}

        if isinstance(meta_or_layout, str) or "regions" in (meta_or_layout or {}):
            layout_name = meta_or_layout if isinstance(meta_or_layout, str) else meta_or_layout.get("layout", "saral_standard_v1")
            self.layout_name = layout_name
            layout_spec = meta_or_layout if isinstance(meta_or_layout, dict) else _load_layout_spec(layout_name)
            self._init_from_layout(sheet, layout_spec, palette_shift=palette_shift)
        else:
            self.layout_name = "custom_json_v1"
            self._init_from_part_meta(sheet, meta_or_layout, palette_shift=palette_shift)

    def _register_part(self, name: str, im: Image.Image, pivot_xy: Tuple[float, float]) -> None:
        rgba = im.convert("RGBA")
        self.parts[name] = rgba
        self.part_arrs[name] = np.array(rgba, dtype=np.uint8)
        self.pivots[name] = (float(pivot_xy[0]), float(pivot_xy[1]))

    def _init_from_part_meta(self, sheet: Image.Image, meta: Dict[str, Any], palette_shift: Optional[str]) -> None:
        self.meta = meta
        self.mode = "custom_json"
        tint_parts = {"torso", "upper_arm_L", "upper_arm_R", "leg_L", "leg_R"}
        palette_mod = None
        if palette_shift:
            from outfit_swap import swap_outfit_palette
            palette_mod = swap_outfit_palette

        def _cache(name: str, entry: Dict[str, Any]) -> None:
            x, y, w, h = int(entry["x"]), int(entry["y"]), int(entry["w"]), int(entry["h"])
            crop = sheet.crop((x, y, x + w, y + h))
            if palette_mod and palette_shift and name in tint_parts:
                crop = palette_mod(crop, palette_shift, protect_head_top=False)
            self._register_part(name, crop, (w * entry["pivot"][0], h * entry["pivot"][1]))

        for p_name in ("torso", "head", "upper_arm_L", "upper_arm_R", "forearm_L", "forearm_R", "leg_L", "leg_R"):
            if p_name in meta.get("parts", {}):
                _cache(p_name, meta["parts"][p_name])
        for hp in HAND_POSES:
            if hp in meta["parts"].get("hand_poses", {}):
                _cache(f"hand_{hp}", meta["parts"]["hand_poses"][hp])
        for es in EYE_STATES:
            if es in meta["parts"].get("eye_states", {}):
                _cache(f"eye_{es}", meta["parts"]["eye_states"][es])
        for mv in MOUTH_VISEMES:
            if mv in meta["parts"].get("mouth_visemes", {}):
                _cache(f"mouth_{mv}", meta["parts"]["mouth_visemes"][mv])

    def _init_from_layout(self, sheet: Image.Image, layout_spec: Dict[str, Any], palette_shift: Optional[str]) -> None:
        regions = layout_spec["regions"]
        sw, sh = sheet.size
        self.mode = "saral" if self.layout_name.startswith("saral") else "kenney_rgs"

        palette_mod = None
        skin_rgb = None
        if palette_shift and palette_shift != "default":
            from outfit_swap import extract_skin_tone, swap_outfit_palette
            palette_mod = swap_outfit_palette
            skin_rgb = extract_skin_tone(sheet, tuple(regions["head"]))

        tint_regions = {"body", "upper_arm_L", "forearm_L", "upper_arm_R", "forearm_R", "leg_upper_L", "leg_lower_L", "leg_upper_R", "leg_lower_R"}

        raw_crops: Dict[str, Optional[Image.Image]] = {}
        for rname, box in regions.items():
            x0 = max(0, int(round(box[0] * sw)))
            y0 = max(0, int(round(box[1] * sh)))
            x1 = min(sw, int(round(box[2] * sw)))
            y1 = min(sh, int(round(box[3] * sh)))
            crop = sheet.crop((x0, y0, x1, y1))
            bb = crop.getbbox()
            if bb is None:
                raw_crops[rname] = None
                continue
            tc = crop.crop(bb)
            if palette_mod and palette_shift and rname in tint_regions:
                tc = palette_mod(tc, palette_shift, protect_head_top=False, skin_rgb=skin_rgb)
            raw_crops[rname] = tc

        body_im = raw_crops.get("body")
        head_im = raw_crops.get("head")
        if body_im is None or head_im is None:
            raise ValueError(f"Modular sheet {self.png_path} missing required 'body' or 'head' regions")

        bw, bh = body_im.size
        hw, hh = head_im.size
        piv_spec = layout_spec.get("pivots", {})

        # Auto-calibrate full-robe/saree vs two-piece pants skeleton directly from tight pixel sizes!
        has_upper_leg = raw_crops.get("leg_upper_L") is not None and raw_crops.get("leg_upper_R") is not None
        is_robe_rig = (self.mode == "saral") and ((not has_upper_leg) or bh > max(540, int(sh * 0.27)))

        if has_upper_leg:
            lu = raw_crops["leg_upper_L"]
            ll = raw_crops.get("leg_lower_L")
            leg_u_h = lu.height if lu else int(bh * 0.36)
            leg_l_h = ll.height if ll else int(bh * 0.38)
            hips_y = -(leg_u_h + leg_l_h * 0.85)
        else:
            ll = raw_crops.get("leg_lower_L")
            leg_u_h = 20.0
            leg_l_h = ll.height if ll else 80.0
            hips_y = -(leg_l_h * 0.65)

        # Register torso, head, hair first cleanly
        bp = piv_spec.get("body", [0.50, 0.92])
        self._register_part("torso", body_im, (bw * bp[0], bh * bp[1]))
        hp = piv_spec.get("head", [0.50, 0.84])
        self._register_part("head", head_im, (hw * hp[0], hh * hp[1]))

        if raw_crops.get("hair_back") is not None:
            hb = raw_crops["hair_back"]
            self._register_part("hair_back", hb, (hb.width * 0.5, hb.height * 0.80))
        if raw_crops.get("hair_front") is not None:
            hf = raw_crops["hair_front"]
            self._register_part("hair_front", hf, (hf.width * 0.5, hf.height * 0.78))

        # Auto-compute exact top/distal anchors on arms, hands, and legs so every joint snaps seamlessly!
        limb_vecs: Dict[str, Tuple[float, float]] = {}
        for k in ("upper_arm_L", "upper_arm_R", "forearm_L", "forearm_R"):
            im = raw_crops.get(k) or raw_crops.get(k.replace("_R", "_L")) or raw_crops.get(k.replace("_L", "_R"))
            if im is not None:
                top_p, dist_v = _limb_anchors(im, inset_px=10.0)
                self._register_part(k, im, top_p)
                limb_vecs[k] = dist_v

        for hname in HAND_POSES:
            im = raw_crops.get(f"hand_{hname}") or raw_crops.get("hand_open") or raw_crops.get("hand_fist")
            if im is not None:
                top_p, _ = _limb_anchors(im, inset_px=4.0)
                self._register_part(f"hand_{hname}", im, top_p)

        for side in ("L", "R"):
            uk, lk = f"leg_upper_{side}", f"leg_lower_{side}"
            uim, lim = raw_crops.get(uk), raw_crops.get(lk)
            if uim is not None:
                top_p, dist_v = _limb_anchors(uim, inset_px=8.0)
                self._register_part(uk, uim, top_p)
                limb_vecs[uk] = dist_v
            if lim is not None:
                top_p, _ = _limb_anchors(lim, inset_px=6.0)
                self._register_part(lk, lim, top_p)

        ua_len = limb_vecs.get("upper_arm_L", (0.0, bh * 0.30))[1]
        fa_len = limb_vecs.get("forearm_L", (0.0, bh * 0.28))[1]

        # Compute shoulder anchors from actual upper-torso opaque pixels so flared sarees never cause shoulder gaps
        body_arr_a = np.array(body_im)[..., 3] > 60
        top_band = body_arr_a[int(bh * 0.08):max(1, int(bh * 0.26)), :]
        _ty, _tx = np.where(top_band)
        if len(_tx) > 12:
            sh_x_l = float(np.percentile(_tx, 14)) - bw * bp[0]
            sh_x_r = float(np.percentile(_tx, 86)) - bw * bp[0]
            sh_x = max(bw * 0.14, min(bw * 0.30, 0.5 * (abs(sh_x_l) + abs(sh_x_r)) * 0.88))
        else:
            sh_x = bw * (0.26 if not is_robe_rig else 0.20)
        sh_y = -bh * (0.76 if self.mode == "saral" else 0.78)
        neck_y = -bh * (0.85 if self.mode == "saral" else 0.90)
        hip_dx = bw * (0.18 if not is_robe_rig else 0.15)
        ref_h = abs(hips_y) + bh * 0.88 + hh * 0.90
        self.is_robe_rig = is_robe_rig

        self.meta = {
            "schema_version": "2.0",
            "rig_id": self.png_path.stem,
            "layout": self.layout_name,
            "reference_height_px": float(max(320.0, ref_h)),
            "skeleton": {
                "hips_y": float(hips_y),
                "neck": [0.0, float(neck_y)],
                "shoulder_L": [-float(sh_x), float(sh_y)],
                "shoulder_R": [float(sh_x), float(sh_y)],
                "upper_arm_len": float(ua_len),
                "forearm_len": float(fa_len),
                "leg_upper_len": float(limb_vecs.get("leg_upper_L", (0.0, leg_u_h * 0.82))[1]),
                "elbow_L_vec": list(limb_vecs.get("upper_arm_L", (0.0, ua_len))),
                "elbow_R_vec": list(limb_vecs.get("upper_arm_R", (0.0, ua_len))),
                "wrist_L_vec": list(limb_vecs.get("forearm_L", (0.0, fa_len))),
                "wrist_R_vec": list(limb_vecs.get("forearm_R", (0.0, fa_len))),
                "knee_L_vec": list(limb_vecs.get("leg_upper_L", (0.0, leg_u_h * 0.82))),
                "knee_R_vec": list(limb_vecs.get("leg_upper_R", (0.0, leg_u_h * 0.82))),
                "hip_L": [-float(hip_dx), 0.0],
                "hip_R": [float(hip_dx), 0.0],
            },
        }
        self.meta["rigby2d_export"] = export_to_rigby2d_json(self.meta)

        eye_pt, eye_pair, skin_med = _detect_saral_eye_anchor(head_im)
        self.saral_has_cutout_eyes = eye_pt is not None and raw_crops.get("eye_ball") is not None
        self.face_eye_pair = eye_pair
        if eye_pt is not None:
            ex, ey = eye_pt
        else:
            ex, ey = hw * 0.50, hh * 0.48
        self.face_eye_xy = (ex, ey)
        mouth_drop = 0.14 if (ey / max(hh, 1)) > 0.54 else 0.22
        self.face_mouth_xy = (ex, min(hh * 0.78, ey + hh * mouth_drop))

        if raw_crops.get("eye_white") is not None:
            ew = raw_crops["eye_white"]
            self._register_part("eye_white", ew, (ew.width * 0.5, ew.height * 0.5))
        if raw_crops.get("eye_ball") is not None:
            eb = raw_crops["eye_ball"]
            self._register_part("eye_ball", eb, (eb.width * 0.5, eb.height * 0.5))

        el = raw_crops.get("eye_lid")
        if el is None:
            # Synthesize skin-toned blink strip cleanly matching cheek color
            col = skin_med or (210, 160, 125)
            el = Image.new("RGBA", (max(24, int(hw * 0.54)), max(12, int(hh * 0.14))), (*col, 255))
        self._register_part("eye_lid", el, (el.width * 0.5, el.height * 0.5))

        brow_map = layout_spec.get("brow_map", {})
        for es in EYE_STATES:
            bkey = brow_map.get(es, "brow_idle")
            bim = raw_crops.get(bkey) or raw_crops.get("brow_idle")
            if bim is not None:
                self._register_part(f"brow_{es}", bim, (bim.width * 0.5, bim.height * 0.5))

        # Viseme mapping A..F, X -> real PNG mouth crops
        vmap = layout_spec.get("viseme_map", {
            "X": "mouth_idle", "A": "mouth_idle", "B": "mouth_angry",
            "C": "mouth_happy", "D": "mouth_scared", "E": "mouth_shocked", "F": "mouth_angry",
        })
        fallback_mouth = raw_crops.get("mouth_idle") or raw_crops.get("mouth_happy")
        for mv in MOUTH_VISEMES:
            src_key = vmap.get(mv, "mouth_idle")
            mim = raw_crops.get(src_key) or fallback_mouth
            if mim is not None:
                self._register_part(f"mouth_{mv}", mim, (mim.width * 0.5, mim.height * 0.5))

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
        """Render complete modular puppet with locked eye blink + Rhubarb lip visemes onto RGBA canvas."""
        base_h = float(self.meta.get("reference_height_px", 780.0))
        scale = max(0.12, scale_px_h / base_h)
        cw = max(180, int(round(920 * scale)))
        ch = max(240, int(round(1180 * scale)))
        root_x, root_y = cw * 0.5, ch * 0.94

        pose_vals = sample_preset_pose(preset_name, t_sec, talk_energy=talk_energy)
        bones = solve_fk_skeleton(self.meta, pose_vals, root_x=root_x, root_y=root_y, scale=scale, facing=facing)
        if HAS_CV2:
            dst_arr = np.zeros((ch, cw, 4), dtype=np.uint8)
            dst_im = None
        else:
            dst_arr = None
            dst_im = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))

        def _draw(part_key: str, m: Tuple[float, float, float, float, float, float]) -> None:
            if part_key not in self.part_arrs:
                return
            px, py = self.pivots[part_key]
            if HAS_CV2 and dst_arr is not None:
                _warp_and_composite_arr(dst_arr, self.part_arrs[part_key], px, py, m)
            elif dst_im is not None:
                _warp_pil_onto(dst_im, self.parts[part_key], px, py, m)

        # Back-to-front hierarchical render order
        head_m = bones["head"]
        if "hair_back" in self.part_arrs:
            hb_im = self.parts["hair_back"]
            if hb_im.height >= hb_im.width * 0.45:
                hpx_b = self.pivots["head"][1]
                _draw("hair_back", mat_mul(head_m, (0.92, 0.0, 0.0, 0.0, 0.92, -hpx_b * 0.10)))

        # Left arm (far arm)
        _draw("upper_arm_L", bones["upper_arm_L"])
        _draw("forearm_L", bones["forearm_L"])
        _draw(f"hand_{pose_vals.get('hand_L', 'open')}", bones["hand_L"])

        # Legs
        if self.mode == "custom_json":
            _draw("leg_L", bones["leg_L"])
            _draw("leg_R", bones["leg_R"])
        else:
            if not getattr(self, "is_robe_rig", False):
                _draw("leg_upper_L", bones["leg_L"])
                _draw("leg_lower_L", bones["leg_lower_L"])
                _draw("leg_upper_R", bones["leg_R"])
                _draw("leg_lower_R", bones["leg_lower_R"])
            else:
                # Saree/robe characters show feet subtly beneath robe
                _draw("leg_lower_L", bones["leg_L"])
                _draw("leg_lower_R", bones["leg_R"])

        # Torso (sits over legs cleanly)
        _draw("torso", bones["torso"])

        # Head + Face-locked Eyes, Brows, Eyelids & Rhubarb Mouth
        if self.mode == "custom_json":
            _draw("head", head_m)
            head_part = self.meta["parts"]["head"]
            hw, hh = head_part["w"], head_part["h"]
            hpx, hpy = hw * head_part["pivot"][0], hh * head_part["pivot"][1]
            fb = self.meta["face_box"]
            eye_m = mat_mul(head_m, (1.0, 0.0, hw * fb["eye_center_norm"][0] - hpx, 0.0, 1.0, hh * fb["eye_center_norm"][1] - hpy))
            _draw(f"eye_{eye_state if eye_state in EYE_STATES else 'open'}", eye_m)
            mouth_m = mat_mul(head_m, (1.0, 0.0, hw * fb["mouth_center_norm"][0] - hpx, 0.0, 1.0, hh * fb["mouth_center_norm"][1] - hpy))
            _draw(f"mouth_{viseme if viseme in MOUTH_VISEMES else 'X'}", mouth_m)
        else:
            hpx, hpy = self.pivots["head"]
            ex, ey = self.face_eye_xy
            mx, my = self.face_mouth_xy
            eye_dx, eye_dy = ex - hpx, ey - hpy
            mouth_dx, mouth_dy = mx - hpx, my - hpy

            # 1. Cutout eyes behind Saral face mask
            eye_sep_px = (
                abs(self.face_eye_pair[1][0] - self.face_eye_pair[0][0])
                if getattr(self, "face_eye_pair", None)
                else self.parts["head"].width * 0.28
            )
            if "eye_white" in self.part_arrs:
                ew_im = self.parts["eye_white"]
                ew_sx = min(0.85, (eye_sep_px * 1.48) / max(ew_im.width, 1))
                _draw("eye_white", mat_mul(head_m, (ew_sx, 0.0, eye_dx, 0.0, 0.88, eye_dy)))
            if "eye_ball" in self.part_arrs:
                gaze_x = math.sin(t_sec * 1.3) * 1.8 if eye_state == "open" else 0.0
                if getattr(self, "face_eye_pair", None):
                    (lx, ly), (rx, ry) = self.face_eye_pair
                    _draw("eye_ball", mat_mul(head_m, (1.05, 0.0, (lx - hpx) + gaze_x, 0.0, 1.05, ly - hpy)))
                    _draw("eye_ball", mat_mul(head_m, (1.05, 0.0, (rx - hpx) + gaze_x, 0.0, 1.05, ry - hpy)))
                else:
                    sep = max(14.0, self.parts["head"].width * 0.13)
                    _draw("eye_ball", mat_mul(head_m, (1.05, 0.0, eye_dx - sep + gaze_x, 0.0, 1.05, eye_dy)))
                    _draw("eye_ball", mat_mul(head_m, (1.05, 0.0, eye_dx + sep + gaze_x, 0.0, 1.05, eye_dy)))

            # 2. Face head shell
            _draw("head", head_m)

            # 3. Blinking eyelid overlay when eyes blink/closed
            if eye_state in ("blink", "closed") and "eye_lid" in self.part_arrs:
                el_im = self.parts["eye_lid"]
                el_sx = min(0.82, (eye_sep_px * 1.42) / max(el_im.width, 1))
                blink_sy = 0.65 if eye_state == "blink" else 1.0
                _draw("eye_lid", mat_mul(head_m, (el_sx, 0.0, eye_dx, 0.0, blink_sy, eye_dy)))

            # 4. Expressive eyebrows
            brow_key = f"brow_{eye_state if eye_state in EYE_STATES else 'open'}"
            if brow_key in self.part_arrs:
                brow_dy = eye_dy - max(15.0, self.parts["head"].height * 0.10)
                _draw(brow_key, mat_mul(head_m, (0.90, 0.0, eye_dx, 0.0, 0.90, brow_dy)))

            # 5. Front hair / Witch hat resting above forehead
            if "hair_front" in self.part_arrs:
                _draw("hair_front", mat_mul(head_m, (0.92, 0.0, 0.0, 0.0, 0.92, -hpy * 0.56)))

            # 6. Face-locked Rhubarb Mouth Viseme
            m_key = f"mouth_{viseme if viseme in MOUTH_VISEMES else 'X'}"
            if m_key in self.part_arrs:
                m_scale = 0.90 if self.mode == "saral" else 1.65
                _draw(m_key, mat_mul(head_m, (m_scale, 0.0, mouth_dx, 0.0, m_scale, mouth_dy)))

        # Front Right Arm
        _draw("upper_arm_R", bones["upper_arm_R"])
        _draw("forearm_R", bones["forearm_R"])
        _draw(f"hand_{pose_vals.get('hand_R', 'open')}", bones["hand_R"])

        return (Image.fromarray(dst_arr, mode="RGBA") if dst_arr is not None else dst_im), (0.5, 0.94)


class SpriteSheetAnimator:
    """Animate downloaded horizontal walk/run/idle sprite strips locked cleanly on foot baseline."""

    def __init__(self, atlas_json_path: Union[str, Path]):
        self.json_path = Path(atlas_json_path)
        meta = json.loads(self.json_path.read_text(encoding="utf-8"))
        img_path = self.json_path.parent / meta["image"]
        with Image.open(img_path) as raw:
            strip = raw.convert("RGBA")
        self.fps = int(meta.get("fps", 10))
        piv = meta.get("pivot", {"x": 0.5, "y": 1.0})
        self.pivot = (float(piv.get("x", 0.5)), float(piv.get("y", 1.0)))
        self.frames: List[Image.Image] = []
        for _, rect in sorted(meta.get("frames", {}).items()):
            x, y, w, h = int(rect["x"]), int(rect["y"]), int(rect["w"]), int(rect["h"])
            self.frames.append(strip.crop((x, y, x + w, y + h)))

    def sample_frame(self, t_sec: float, target_h: int = 480, facing: str = "right") -> Tuple[Image.Image, Tuple[float, float]]:
        """Sample animation loop frame resized smoothly to target_h with ground pivot."""
        idx = int(t_sec * self.fps) % max(1, len(self.frames))
        fr = self.frames[idx]
        if facing == "left":
            fr = fr.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        scale = target_h / float(max(fr.height, 1))
        nw = max(4, int(round(fr.width * scale)))
        nh = max(4, int(round(fr.height * scale)))
        return fr.resize((nw, nh), Image.Resampling.LANCZOS), self.pivot


def apply_ambient_lighting(rgba_im: Image.Image, scene_mood: str = "") -> Image.Image:
    """Apply subtle ambient color-temperature tint so characters blend naturally into scene lighting."""
    mood = (scene_mood or "").lower()
    if any(k in mood for k in ("night", "horror", "moon", "train", "dark", "ghost", "spooky")):
        tint = np.array([0.82, 0.90, 1.15], dtype=np.float32)
    elif any(k in mood for k in ("sunset", "evening", "dusk", "panchayat", "golden")):
        tint = np.array([1.14, 1.00, 0.82], dtype=np.float32)
    elif any(k in mood for k in ("forest", "jungle", "nature")):
        tint = np.array([0.93, 1.02, 0.94], dtype=np.float32)
    elif any(k in mood for k in ("house", "indoor", "cozy", "kitchen")):
        tint = np.array([1.04, 0.98, 0.90], dtype=np.float32)
    else:
        return rgba_im

    arr = np.array(rgba_im.convert("RGBA")).astype(np.float32)
    arr[..., :3] = np.clip(arr[..., :3] * tint.reshape(1, 1, 3), 0.0, 255.0)
    return Image.fromarray(arr.astype(np.uint8), mode="RGBA")


def draw_ground_contact_shadow(
    stage: Image.Image,
    foot_x_px: int,
    foot_y_px: int,
    char_width_px: int,
    alpha_max: int = 92,
) -> None:
    """Composite a soft blurred elliptical ground contact shadow right under character feet."""
    rx = max(24, int(char_width_px * 0.28))
    ry = max(8, int(rx * 0.22))
    pw, ph = rx * 2 + 28, ry * 2 + 24
    pad_im = Image.new("RGBA", (pw, ph), (0, 0, 0, 0))
    arr = np.zeros((ph, pw, 4), dtype=np.uint8)
    yy, xx = np.ogrid[:ph, :pw]
    cy, cx = ph * 0.5, pw * 0.5
    dist2 = ((xx - cx) / max(rx, 1)) ** 2 + ((yy - cy) / max(ry, 1)) ** 2
    falloff = np.clip(1.0 - dist2, 0.0, 1.0) ** 1.6
    arr[..., 0] = 18
    arr[..., 1] = 20
    arr[..., 2] = 26
    arr[..., 3] = (falloff * alpha_max).astype(np.uint8)
    pad_im = Image.fromarray(arr, mode="RGBA").filter(ImageFilter.GaussianBlur(radius=4.5))
    stage.alpha_composite(pad_im, (foot_x_px - pw // 2, foot_y_px - ph // 2))


def generate_starter_rig_character(*args: Any, **kwargs: Any) -> Tuple[Path, Path]:
    """Disabled legacy stub: PIL geometric character generation is permanently banned."""
    raise RuntimeError(
        "Code-drawn PIL geometric characters are permanently disabled. "
        "Fetch real free/CC0 modular character sheets with src/fetch_free_assets.py."
    )
