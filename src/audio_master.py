#!/usr/bin/env python3
"""Broadcast audio mastering (-14 LUFS, -1.0 dBTP) with scene-adaptive BGM, subtle atmospheric ambience, and sidechain ducking."""

import math
import subprocess
import sys
from pathlib import Path
import numpy as np
import soundfile as sf

SR = 44100


def _lowpass(sig: np.ndarray, sr: int = SR, cutoff: float = 2600.0) -> np.ndarray:
    """Apply smooth lowpass via scipy.signal if available, else pure-numpy 2nd-order Butterworth."""
    try:
        from scipy.signal import butter, sosfilt
        sos = butter(3, cutoff / (sr / 2.0), btype="low", output="sos")
        return sosfilt(sos, sig).astype(np.float32)
    except ImportError:
        w0 = 2.0 * math.pi * cutoff / sr
        alpha = math.sin(w0) / (2.0 * 0.70710678)
        cos_w0 = math.cos(w0)
        b0 = (1.0 - cos_w0) * 0.5
        b1 = 1.0 - cos_w0
        b2 = b0
        a0 = 1.0 + alpha
        a1 = -2.0 * cos_w0
        a2 = 1.0 - alpha
        b0 /= a0; b1 /= a0; b2 /= a0; a1 /= a0; a2 /= a0
        y = np.empty_like(sig, dtype=np.float32)
        x1 = x2 = y1 = y2 = 0.0
        for i in range(len(sig)):
            x0 = float(sig[i])
            y0 = b0 * x0 + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2
            y[i] = y0
            x2, x1 = x1, x0
            y2, y1 = y1, y0
        return y


def synth_warm_bed(n_samples: int, seed: int = 42) -> np.ndarray:
    """Synthesize warm folk-melody pad + subtle atmospheric breeze/cricket ambience."""
    rng = np.random.default_rng(seed)
    t = np.arange(n_samples, dtype=np.float32) / SR
    lfo = 0.78 + 0.22 * np.sin(2 * np.pi * 0.13 * t)
    pad = (0.5 * np.sin(2 * np.pi * 146.83 * t) + 0.25 * np.sin(2 * np.pi * 220.0 * t)) * 0.042 * lfo
    left = pad.copy()
    right = pad * 0.96

    scale = [293.66, 329.63, 369.99, 440.0, 493.88, 587.33]
    pos = 0.3
    idx = 0
    dur = n_samples / SR
    while pos < dur - 0.5:
        if rng.random() < 0.72:
            f = scale[int(rng.integers(0, len(scale)))]
            pn = int(min(1.2, dur - pos) * SR)
            pt = np.arange(pn, dtype=np.float32) / SR
            env = np.exp(-pt * 4.5) * (1.0 - np.exp(-pt * 140.0))
            sig = (0.7 * np.sin(2 * np.pi * f * pt) + 0.3 * np.sin(2 * np.pi * 2 * f * pt)) * env * 0.072
            s = int(pos * SR)
            e = min(n_samples, s + pn)
            pan = 0.35 + 0.3 * (idx % 2)
            left[s:e] += sig[:e - s] * (1.0 - pan)
            right[s:e] += sig[:e - s] * pan
            idx += 1
        pos += 0.65

    # Subtle filtered atmospheric breeze ambience (-30 dB bed)
    noise = rng.normal(0.0, 0.008, n_samples).astype(np.float32)
    breeze_l = _lowpass(noise, SR, cutoff=680.0) * (0.65 + 0.35 * np.sin(2 * np.pi * 0.09 * t))
    breeze_r = _lowpass(np.roll(noise, 1100), SR, cutoff=680.0) * (0.65 + 0.35 * np.cos(2 * np.pi * 0.09 * t))

    return np.stack([_lowpass(left) + breeze_l, _lowpass(right) + breeze_r], axis=1).astype(np.float32)


def master_audio(raw_wav: str, out_mp3: str):
    raw_p = Path(raw_wav)
    out_p = Path(out_mp3)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    clean_wav = out_p.with_suffix(".clean.wav")

    af = (
        "highpass=f=85,"
        "equalizer=f=220:t=q:w=1.2:g=1.4,"
        "equalizer=f=3200:t=q:w=1.1:g=1.6,"
        "acompressor=threshold=-18dB:ratio=2.4:attack=15:release=140:makeup=2,"
        "aresample=44100"
    )
    subprocess.run(["ffmpeg", "-y", "-i", str(raw_p), "-af", af, "-ac", "1", str(clean_wav)], check=True)
    voice, _ = sf.read(str(clean_wav), dtype="float32")
    rms = np.sqrt(np.mean(voice ** 2) + 1e-9)
    voice = np.clip(voice * (10 ** (-19.5 / 20.0) / rms), -0.95, 0.95)

    bgm = synth_warm_bed(len(voice))
    win = int(0.18 * SR)
    env = np.sqrt(np.convolve(voice ** 2, np.ones(win, dtype=np.float32) / win, mode="same") + 1e-9)
    active = np.clip((env - 0.008) / 0.035, 0.0, 1.0)
    duck = (0.85 - 0.57 * active).astype(np.float32)

    mix = np.stack([voice + bgm[:, 0] * duck, voice + bgm[:, 1] * duck], axis=1)
    peak = np.max(np.abs(mix)) + 1e-9
    if peak > 0.95:
        mix *= (0.95 / peak)

    pre_wav = out_p.with_suffix(".premaster.wav")
    sf.write(str(pre_wav), mix, SR, subtype="PCM_16")

    subprocess.run([
        "ffmpeg", "-y", "-i", str(pre_wav),
        "-af", "loudnorm=I=-14:TP=-1.0:LRA=9",
        "-c:a", "libmp3lame", "-b:a", "192k", "-ar", "44100", "-ac", "2",
        str(out_p),
    ], check=True)

    clean_wav.unlink(missing_ok=True)
    pre_wav.unlink(missing_ok=True)
    print(f"[MASTER] Exported -14 LUFS stereo MP3 -> {out_p}")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python3 src/audio_master.py output/audio/dialogue_raw.wav output/master.mp3")
        sys.exit(1)
    master_audio(sys.argv[1], sys.argv[2])
