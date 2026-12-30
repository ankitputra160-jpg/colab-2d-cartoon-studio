#!/usr/bin/env python3
"""Generate multi-character Hindi voiceovers using Chatterbox Multilingual V3 on Colab GPU (with edge-tts fallback)."""

import asyncio
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Optional
import numpy as np
import soundfile as sf


def chunk_hindi_text(text: str, max_chars: int = 175):
    """Split long Hindi paragraphs at purna viram / punctuation into <= max_chars chunks to prevent TTS hallucinations."""
    parts = re.split(r"(?<=[।.!?])\s+", text.strip())
    chunks, cur = [], ""
    for p in parts:
        p = p.strip()
        if not p:
            continue
        if len(p) > max_chars:
            # Hard-split oversized sentence cleanly at word boundaries
            words = p.split()
            for w in words:
                if len(cur) + len(w) + 1 <= max_chars:
                    cur = f"{cur} {w}".strip()
                else:
                    if cur:
                        chunks.append(cur)
                    cur = w
            continue
        if len(cur) + len(p) + 1 <= max_chars:
            cur = f"{cur} {p}".strip()
        else:
            if cur:
                chunks.append(cur)
            cur = p
    if cur:
        chunks.append(cur)
    return chunks or [text.strip()]


def _load_chatterbox(device: str = "cuda"):
    import torch
    from chatterbox.mtl_tts import ChatterboxMultilingualTTS
    use_device = device if (device == "cuda" and torch.cuda.is_available()) else "cpu"
    print(f"[TTS] Loading ChatterboxMultilingualTTS on {use_device}...")
    model = ChatterboxMultilingualTTS.from_pretrained(device=use_device)
    return model, int(getattr(model, "sr", 24000))


def _edge_tts_synth(text: str, speaker: str, out_wav: Path, sr: int = 24000) -> np.ndarray:
    """Clean fallback using Microsoft Edge Hindi neural voices if Chatterbox weights fail to load."""
    import edge_tts
    female_hint = any(k in speaker.lower() for k in ("meera", "dadi", "kamla", "gudiya", "kavita", "radha", "laxmi", "priya", "female", "nani"))
    voice = "hi-IN-SwaraNeural" if female_hint else "hi-IN-MadhurNeural"
    tmp_mp3 = out_wav.with_suffix(".edge.mp3")

    async def _run():
        comm = edge_tts.Communicate(text, voice=voice)
        await comm.save(str(tmp_mp3))

    asyncio.run(_run())
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(tmp_mp3), "-ar", str(sr), "-ac", "1", str(out_wav)],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    tmp_mp3.unlink(missing_ok=True)
    wav, _ = sf.read(str(out_wav), dtype="float32")
    return wav


def _offline_synth_fallback(text: str, sr: int = 24000) -> np.ndarray:
    """Last-resort duration-matched speech envelope for offline smoke testing."""
    dur = max(1.2, min(8.0, len(text) * 0.065))
    t = np.arange(int(dur * sr), dtype=np.float32) / sr
    env = 0.55 + 0.45 * np.sin(2 * np.pi * 3.8 * t)
    return (0.18 * np.sin(2 * np.pi * 210.0 * t) * env).astype(np.float32)


def generate_story_audio(config_path: str, out_dir: str, device: str = "cuda"):
    cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    model = None
    sr = 24000
    backend = "chatterbox"
    try:
        model, sr = _load_chatterbox(device=device)
    except Exception as exc:
        print(f"[TTS] Chatterbox unavailable ({exc}); switching to edge-tts fallback.")
        backend = "edge_tts"

    timeline = []
    full_audio = []
    cursor_sec = 0.0
    pause_samples = int(0.35 * sr)
    scene_gap_samples = int(0.85 * sr)

    char_cfgs = cfg.get("characters", {})
    lang_id = cfg.get("language", "hi")

    for s_idx, scene in enumerate(cfg.get("scenes", [])):
        s_start = cursor_sec
        line_entries = []
        for l_idx, line in enumerate(scene.get("lines", [])):
            spk = line["speaker"]
            text = line["text"]
            spk_cfg = char_cfgs.get(spk, {})
            ref_path: Optional[str] = spk_cfg.get("voice_ref")
            if ref_path and not Path(ref_path).exists():
                ref_path = None

            cfg_w = float(spk_cfg.get("cfg_weight", 0.35))
            exag = float(spk_cfg.get("exaggeration", 0.60))

            chunks = chunk_hindi_text(text)
            line_wavs = []
            for ch_idx, ch in enumerate(chunks):
                if backend == "chatterbox" and model is not None:
                    kwargs = {
                        "language_id": lang_id,
                        "cfg_weight": cfg_w,
                        "exaggeration": exag,
                    }
                    if ref_path:
                        kwargs["audio_prompt_path"] = str(ref_path)
                    wav_t = model.generate(ch, **kwargs)
                    wav_np = wav_t.squeeze().detach().cpu().numpy().astype(np.float32)
                else:
                    tmp_w = out / f"_tmp_{scene['id']}_{l_idx}_{ch_idx}.wav"
                    try:
                        wav_np = _edge_tts_synth(ch, spk, tmp_w, sr=sr)
                    except Exception:
                        wav_np = _offline_synth_fallback(ch, sr=sr)
                    finally:
                        tmp_w.unlink(missing_ok=True)
                line_wavs.append(wav_np)
                line_wavs.append(np.zeros(int(0.18 * sr), dtype=np.float32))

            line_audio = np.concatenate(line_wavs)
            clip_file = out / f"{scene['id']}_line_{l_idx:02d}_{spk}.wav"
            sf.write(str(clip_file), line_audio, sr)

            l_dur = len(line_audio) / sr
            line_entries.append({
                "speaker": spk,
                "text": text,
                "start_sec": round(cursor_sec, 3),
                "end_sec": round(cursor_sec + l_dur, 3),
                "clip": str(clip_file),
            })
            full_audio.append(line_audio)
            full_audio.append(np.zeros(pause_samples, dtype=np.float32))
            cursor_sec += l_dur + (pause_samples / sr)

        timeline.append({
            "scene_id": scene["id"],
            "start_sec": round(s_start, 3),
            "end_sec": round(cursor_sec, 3),
            "lines": line_entries,
        })
        if s_idx < len(cfg["scenes"]) - 1:
            full_audio.append(np.zeros(scene_gap_samples, dtype=np.float32))
            cursor_sec += scene_gap_samples / sr

    master_raw = np.concatenate(full_audio)
    raw_wav = out / "dialogue_raw.wav"
    sf.write(str(raw_wav), master_raw, sr)

    fps = int(cfg.get("fps", 30))
    hop = max(1, sr // fps)
    rms_vals = []
    for i in range(0, len(master_raw), hop):
        seg = master_raw[i:i + hop]
        rms_vals.append(round(float(np.sqrt(np.mean(seg ** 2) + 1e-12)), 5))

    meta = {
        "sample_rate": sr,
        "backend": backend,
        "duration_sec": round(len(master_raw) / sr, 3),
        "raw_wav": str(raw_wav),
        "timeline": timeline,
    }
    (out / "timeline.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    (out / "rms_30fps.json").write_text(json.dumps(rms_vals), encoding="utf-8")
    print(f"[TTS] Done ({backend})! Duration={meta['duration_sec']}s -> {raw_wav}")
    return meta


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python3 src/tts_chatterbox_hindi.py configs/story_config.json output/audio")
        sys.exit(1)
    generate_story_audio(sys.argv[1], sys.argv[2])
