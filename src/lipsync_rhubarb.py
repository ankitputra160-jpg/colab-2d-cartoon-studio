#!/usr/bin/env python3
"""Rhubarb Lip Sync integration (6-shape A-F + X mouth cues) with automatic Linux setup & RMS phonetic fallback."""

import bisect
import json
import os
import platform
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import soundfile as sf

RHUBARB_VERSION = "1.14.0"
RHUBARB_LINUX_URL = (
    f"https://github.com/DanielSWolf/rhubarb-lip-sync/releases/download/"
    f"v{RHUBARB_VERSION}/Rhubarb-Lip-Sync-{RHUBARB_VERSION}-Linux.zip"
)

CANONICAL_VISEMES = ("A", "B", "C", "D", "E", "F", "X")
VISEME_MAP = {
    "A": "A",
    "B": "B",
    "C": "C",
    "D": "D",
    "E": "E",
    "F": "F",
    "G": "B",
    "H": "C",
    "X": "X",
}


def find_rhubarb_binary(search_dirs: Optional[List[Path]] = None) -> Optional[Path]:
    """Locate an executable rhubarb binary from env, PATH, or standard cache directories."""
    env_bin = os.environ.get("RHUBARB_BIN", "").strip()
    if env_bin and Path(env_bin).is_file():
        return Path(env_bin)

    which_bin = shutil.which("rhubarb")
    if which_bin:
        return Path(which_bin)

    candidates = list(search_dirs or []) + [
        Path("/usr/local/bin/rhubarb"),
        Path("/usr/local/share/rhubarb/rhubarb"),
        Path("/content/tools/rhubarb/rhubarb"),
        Path.home() / ".cache/rhubarb/rhubarb",
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def ensure_rhubarb_binary(install_dir: Optional[Path] = None, allow_download: bool = True) -> Optional[Path]:
    """Return path to Rhubarb binary, auto-downloading v1.14.0 on x86_64 Linux if missing."""
    existing = find_rhubarb_binary([install_dir / "rhubarb"] if install_dir else None)
    if existing:
        return existing

    if not allow_download:
        return None

    sys_name = platform.system().lower()
    machine = platform.machine().lower()
    if sys_name != "linux" or machine not in ("x86_64", "amd64"):
        return None

    target_dir = install_dir or (Path.home() / ".cache/rhubarb")
    target_dir.mkdir(parents=True, exist_ok=True)
    zip_path = target_dir / f"rhubarb-{RHUBARB_VERSION}.zip"
    try:
        urllib.request.urlretrieve(RHUBARB_LINUX_URL, str(zip_path))
        with zipfile.ZipFile(str(zip_path), "r") as zf:
            zf.extractall(str(target_dir))
        zip_path.unlink(missing_ok=True)
        for p in target_dir.rglob("rhubarb"):
            if p.is_file():
                os.chmod(p, 0o755)
                # Ensure parent folder holds bin + res cleanly
                if p.parent != target_dir:
                    for item in p.parent.iterdir():
                        dest = target_dir / item.name
                        if not dest.exists():
                            shutil.move(str(item), str(dest))
                    final_bin = target_dir / "rhubarb"
                    if final_bin.is_file():
                        os.chmod(final_bin, 0o755)
                        return final_bin
                return p
    except Exception as exc:
        print(f"[LIPSYNC] Rhubarb auto-setup skipped ({exc}); using RMS phonetic fallback.")
        zip_path.unlink(missing_ok=True)
    return None


def _rms_phonetic_cues(wav_path: str, offset_sec: float = 0.0, step_sec: float = 0.045) -> List[Dict[str, Any]]:
    """Deterministic speech-envelope 6-shape viseme cues when Rhubarb binary is unavailable."""
    wav, sr = sf.read(wav_path, dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    total_dur = len(wav) / max(1, sr)
    if total_dur <= 0.01:
        return [{"start": round(offset_sec, 3), "end": round(offset_sec + 0.1, 3), "value": "X"}]

    hop = max(1, int(round(sr * step_sec)))
    energies = []
    for i in range(0, len(wav), hop):
        seg = wav[i : i + hop]
        energies.append(float(np.sqrt(np.mean(seg ** 2) + 1e-12)))

    nz = [e for e in energies if e > 0.004]
    ref = float(np.percentile(nz, 88)) if nz else 0.06
    cues: List[Dict[str, Any]] = []
    open_cycle = ("B", "C", "D", "E", "C", "F", "B", "D")

    for idx, e in enumerate(energies):
        t0 = offset_sec + idx * step_sec
        t1 = min(offset_sec + total_dur, t0 + step_sec)
        norm = min(1.0, e / max(0.02, ref))
        if norm < 0.09:
            v = "X"
        elif norm < 0.22:
            v = "A" if idx % 3 == 0 else "B"
        elif norm < 0.45:
            v = "C" if idx % 2 == 0 else "F"
        elif norm < 0.72:
            v = "E" if idx % 3 == 1 else "C"
        else:
            v = open_cycle[idx % len(open_cycle)]

        if cues and cues[-1]["value"] == v:
            cues[-1]["end"] = round(t1, 3)
        else:
            cues.append({"start": round(t0, 3), "end": round(t1, 3), "value": v})
    return cues


def extract_viseme_cues(
    wav_path: str,
    rhubarb_bin: Optional[Path] = None,
    offset_sec: float = 0.0,
) -> Tuple[List[Dict[str, Any]], str]:
    """Run DanielSWolf/rhubarb-lip-sync (--recognizer phonetic -f json) or RMS fallback."""
    wp = Path(wav_path)
    if not wp.exists():
        return [{"start": round(offset_sec, 3), "end": round(offset_sec + 0.2, 3), "value": "X"}], "missing"

    bin_path = rhubarb_bin or find_rhubarb_binary()
    if bin_path is not None:
        try:
            proc = subprocess.run(
                [str(bin_path), "--recognizer", "phonetic", "-f", "json", str(wp)],
                capture_output=True,
                text=True,
                timeout=90,
                check=True,
            )
            data = json.loads(proc.stdout)
            raw_cues = data.get("mouthCues", [])
            if raw_cues:
                cues = [
                    {
                        "start": round(offset_sec + float(c["start"]), 3),
                        "end": round(offset_sec + float(c["end"]), 3),
                        "value": VISEME_MAP.get(str(c.get("value", "X")).upper(), "X"),
                    }
                    for c in raw_cues
                ]
                return cues, "rhubarb"
        except Exception as exc:
            print(f"[LIPSYNC] Rhubarb failed on {wp.name} ({exc}); falling back to RMS phonetic cues.")

    return _rms_phonetic_cues(str(wp), offset_sec=offset_sec), "rms_fallback"


def viseme_at(cues: List[Dict[str, Any]], t_sec: float) -> str:
    """Fast O(log N) lookup of canonical mouth viseme (A..F, X) at timestamp t_sec."""
    if not cues:
        return "X"
    starts = [c["start"] for c in cues]
    idx = bisect.bisect_right(starts, t_sec) - 1
    if idx < 0:
        return "X"
    c = cues[idx]
    if c["start"] <= t_sec <= c["end"] + 0.02:
        return VISEME_MAP.get(str(c.get("value", "X")), "X")
    return "X"


def build_viseme_timeline(
    timeline_meta: Dict[str, Any],
    out_json: Optional[Path] = None,
    allow_download: bool = False,
) -> Dict[str, Any]:
    """Generate per-speaker Rhubarb 6-shape viseme cues across all lines in timeline.json."""
    rhubarb_bin = ensure_rhubarb_binary(allow_download=allow_download)
    speaker_cues: Dict[str, List[Dict[str, Any]]] = {}
    backends_used: set = set()

    for scene in timeline_meta.get("timeline", []):
        for ln in scene.get("lines", []):
            spk = str(ln.get("speaker", "narrator"))
            clip = ln.get("clip")
            st = float(ln.get("start_sec", 0.0))
            if not clip or not Path(clip).exists():
                continue
            cues, backend = extract_viseme_cues(clip, rhubarb_bin=rhubarb_bin, offset_sec=st)
            backends_used.add(backend)
            speaker_cues.setdefault(spk, []).extend(cues)

    for spk in speaker_cues:
        speaker_cues[spk].sort(key=lambda c: c["start"])

    fps = int(timeline_meta.get("fps", 24))
    dur = float(timeline_meta.get("duration_sec", 0.0))
    total_frames = max(1, int(round(dur * fps)))

    # Pre-sample per-frame visemes per speaker for instant O(1) lookup in renderer
    frames_by_speaker: Dict[str, List[str]] = {}
    for spk, cues in speaker_cues.items():
        frames_by_speaker[spk] = [viseme_at(cues, f / max(1, fps)) for f in range(total_frames)]

    payload = {
        "fps": fps,
        "duration_sec": dur,
        "backend": "rhubarb" if "rhubarb" in backends_used else "rms_fallback",
        "backends_used": sorted(backends_used),
        "cues_by_speaker": speaker_cues,
        "frames_by_speaker": frames_by_speaker,
    }
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python3 src/lipsync_rhubarb.py output/audio/timeline.json output/audio/visemes_fps.json [--download]")
        sys.exit(1)
    tl = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    dl = "--download" in sys.argv[3:]
    res = build_viseme_timeline(tl, out_json=Path(sys.argv[2]), allow_download=dl)
    print(f"[LIPSYNC] Generated visemes ({res['backend']}) for {len(res['cues_by_speaker'])} speaker(s) -> {sys.argv[2]}")
