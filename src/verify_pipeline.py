#!/usr/bin/env python3
"""15-Point Automated Verification Suite for Colab 2D Cartoon Studio."""

import json
import os
import py_compile
import subprocess
import sys
from pathlib import Path
import numpy as np
import soundfile as sf
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
CHECKS = []


def check(num: int, name: str, cond: bool, detail: str = ""):
    status = "PASS" if cond else "FAIL"
    CHECKS.append((num, name, status, detail))
    print(f"[{status}] Check {num:02d}/15: {name} {('- ' + detail) if detail else ''}")
    if not cond:
        raise AssertionError(f"Check {num} failed: {name} ({detail})")


def main():
    # 1. Core directory structure
    req_files = [
        "AGENT_MASTER_PROMPT.md", "README.md", ".gitignore", "requirements.txt", "verify_pipeline.py",
        "configs/story_config.json", "configs/episode_01_story.json", "configs/character_rig_schema.json",
        "configs/asset_catalog.json", "configs/rig_layouts.json",
        "assets/overlays/train_window_frame.png", "assets/asset_manifest.json",
        "assets/atlases/atlas_raju_motion.png", "assets/atlases/atlas_raju_motion.json",
        "notebooks/Colab_2D_Cartoon_Studio.ipynb",
        "src/tts_chatterbox_hindi.py", "src/audio_master.py", "src/animate_2d_studio.py",
        "src/generate_asset_library.py", "src/asset_manifest.py", "src/outfit_swap.py",
        "src/fetch_free_assets.py", "src/clean_alpha.py",
        "src/youtube_metadata.py", "src/telegram_colab_bot.py", "src/render_from_topic.py",
        "src/lipsync_rhubarb.py", "src/puppet_rig_engine.py",
        ".github/workflows/render_cartoon.yml", "scripts/cloudflare_worker.js", "tests/test_studio.py",
    ]
    missing = [f for f in req_files if not (ROOT / f).exists()]
    check(1, "Repository file structure complete", len(missing) == 0, f"missing={missing}")

    # 2. Python syntax compile check across all src/*.py & tests/*.py
    py_files = list((ROOT / "src").glob("*.py")) + list((ROOT / "tests").glob("*.py"))
    for pf in py_files:
        py_compile.compile(str(pf), doraise=True)
    check(2, "All Python scripts & tests compile cleanly", len(py_files) >= 12, f"{len(py_files)} scripts")

    # 3. story_config.json valid schema
    cfg = json.loads((ROOT / "configs/story_config.json").read_text(encoding="utf-8"))
    check(3, "story_config.json schema valid", "scenes" in cfg and "characters" in cfg and len(cfg["scenes"]) >= 4,
          f"{len(cfg['scenes'])} scenes")

    # 4. character_rig_schema.json, rig_layouts.json & asset_catalog.json valid
    rig = json.loads((ROOT / "configs/character_rig_schema.json").read_text(encoding="utf-8"))
    layouts = json.loads((ROOT / "configs/rig_layouts.json").read_text(encoding="utf-8"))
    catalog = json.loads((ROOT / "configs/asset_catalog.json").read_text(encoding="utf-8"))
    cat_counts = {k: len(v) for k, v in catalog.get("categories", {}).items()}
    cats_ok = len(cat_counts) == 6 and all(15 <= cnt <= 20 for cnt in cat_counts.values())
    check(4, "Rig schema, calibrated rig_layouts & 6-category catalog valid",
          "bones" in rig and "saral_standard_v1" in layouts.get("layouts", {}) and cats_ok, str(cat_counts))

    # 5. Colab Notebook valid JSON & GPU metadata
    nb = json.loads((ROOT / "notebooks/Colab_2D_Cartoon_Studio.ipynb").read_text(encoding="utf-8"))
    nb_src = "\n".join("".join(c.get("source", [])) for c in nb.get("cells", []))
    check(5, "Colab .ipynb valid JSON with GPU metadata & asset builders",
          nb.get("nbformat") == 4 and len(nb.get("cells", [])) >= 6
          and nb["metadata"].get("accelerator") == "GPU"
          and "fetch_free_assets.py" in nb_src and "generate_asset_library.py" in nb_src,
          f"{len(nb['cells'])} cells")

    # 6. All starter background plates exist and are 1920x1080 RGB
    bgs = list((ROOT / "assets/backgrounds").glob("*.png"))
    bg_ok = len(bgs) >= 4 and all(Image.open(b).size == (1920, 1080) for b in bgs)
    check(6, "All background plates 1920x1080 PNG", bg_ok, f"{len(bgs)} plates")

    # 7. Character PNGs & sample sprite atlas have TRUE transparency (>15% transparent pixels) & foot pivot
    chars = list((ROOT / "assets/characters").glob("*.png"))
    atlas_png = ROOT / "assets/atlases/atlas_raju_motion.png"
    atlas_json = json.loads((ROOT / "assets/atlases/atlas_raju_motion.json").read_text(encoding="utf-8"))
    char_alpha_ok = len(chars) >= 3 and atlas_json.get("pivot", {}).get("y") == 1.0
    alpha_info = []
    for c in chars + [atlas_png]:
        im = Image.open(c)
        if im.mode != "RGBA":
            char_alpha_ok = False
        a = np.array(im)[:, :, 3]
        pct = float(np.mean(a == 0) * 100.0)
        alpha_info.append(f"{c.name}:{pct:.0f}%alpha")
        if pct < 15.0:
            char_alpha_ok = False
    check(7, "Character PNGs & sprite atlas have true transparent RGBA + foot pivot", char_alpha_ok, ", ".join(alpha_info))

    # 8. Legal asset policy + PIL geometric rigs permanently removed
    banned_in_urls = "chromatoons.com" in (ROOT / "assets_manifest.json").read_text(encoding="utf-8").lower() if (ROOT / "assets_manifest.json").exists() else False
    banned_present = banned_in_urls or ("chromatoons.com" in (ROOT / "src/generate_asset_library.py").read_text(encoding="utf-8").lower())
    no_pil_rigs = not (ROOT / "assets/rigs/raju_rig.png").exists() and not (ROOT / "assets/rigs/meera_rig.png").exists()
    check(8, "Legal CC0/free policy enforced & code-drawn PIL rigs eliminated", not banned_present and no_pil_rigs)

    # 9. Zero broken asset references in story_config.json & valid manifests (>=100 chars if fetched)
    manifest = json.loads((ROOT / "assets/asset_manifest.json").read_text(encoding="utf-8"))
    broken = []
    for cid, c in cfg["characters"].items():
        if c.get("image") and not (ROOT / c["image"]).exists():
            broken.append(c["image"])
    for s in cfg["scenes"]:
        if not (ROOT / s["background"]).exists():
            broken.append(s["background"])
        for p in s.get("props", []):
            if not (ROOT / p["image"]).exists():
                broken.append(p["image"])
    master_ok = True
    master_detail = f"broken={broken}"
    if (ROOT / "assets_manifest.json").exists():
        mm = json.loads((ROOT / "assets_manifest.json").read_text(encoding="utf-8"))
        mc = int(mm.get("summary", {}).get("total_characters", 0))
        master_ok = mc >= 100 and (ROOT / "CREDITS.txt").exists()
        master_detail = f"master_chars={mc}, broken={broken}"
    manifest_ok = len(manifest.get("categories", {})) == 6 and len(broken) == 0 and master_ok
    check(9, "Zero broken references, CREDITS.txt & manifests valid", manifest_ok, master_detail)

    # 10. .gitignore protects secrets, bulk downloaded/generated assets, weights, and large MP4s
    gi = (ROOT / ".gitignore").read_text(encoding="utf-8")
    check(10, ".gitignore blocks .env, tokens, weights, bulk assets, and MP4s",
          all(k in gi for k in [".env", "*.safetensors", "*.mp4", "assets/characters_modular/", "assets/backgrounds_2d/", "assets/generated/"]))

    # 11. No file in repository exceeds 15 MB GitHub safety cap
    oversized = [
        str(p.relative_to(ROOT))
        for p in ROOT.rglob("*")
        if p.is_file() and ".git" not in p.parts and "tmp_verify" not in p.parts
        and "characters_modular" not in p.parts and "animations_walk_run" not in p.parts and "backgrounds_2d" not in p.parts
        and ".cache" not in p.parts and p.stat().st_size > 15 * 1024 * 1024
    ]
    check(11, "All tracked repository files GitHub-safe (<15 MB each)", len(oversized) == 0, f"oversized={oversized}")

    # 12. FFmpeg & libx264/libmp3lame availability
    ff_out = subprocess.check_output(["ffmpeg", "-encoders"], text=True, stderr=subprocess.DEVNULL)
    check(12, "FFmpeg supports libx264, aac, and libmp3lame",
          all(enc in ff_out for enc in ["libx264", "aac", "libmp3lame"]))

    # 13. Smoke-test audio_master.py (real -14 LUFS MP3 generation)
    tmp = ROOT / "tmp_verify"
    tmp.mkdir(exist_ok=True)
    sr = 24000
    t = np.arange(int(3.0 * sr), dtype=np.float32) / sr
    test_voice = (0.25 * np.sin(2 * np.pi * 240 * t) * (0.5 + 0.5 * np.sin(2 * np.pi * 3 * t))).astype(np.float32)
    sf.write(str(tmp / "test_voice.wav"), test_voice, sr)
    subprocess.run([sys.executable, str(ROOT / "src/audio_master.py"),
                    str(tmp / "test_voice.wav"), str(tmp / "test_master.mp3")], check=True)
    mp3_ok = (tmp / "test_master.mp3").exists() and (tmp / "test_master.mp3").stat().st_size > 10000
    check(13, "audio_master.py produces valid mastered MP3", mp3_ok)

    # 14. Smoke-test animate_2d_studio.py (real 2.0s 1920x1080 MP4 render + ffprobe check)
    sys.path.insert(0, str(ROOT / "src"))
    import animate_2d_studio
    old_cwd = os.getcwd()
    try:
        os.chdir(ROOT)
        animate_2d_studio.render_video(
            "configs/story_config.json",
            str(tmp / "test_master.mp3"),
            str(tmp / "test_smoke.mp4"),
            max_seconds=2.0,
        )
    finally:
        os.chdir(old_cwd)
    probe = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(tmp / "test_smoke.mp4")
    ], text=True))
    v_s = next((s for s in probe["streams"] if s["codec_type"] == "video"), {})
    a_s = next((s for s in probe["streams"] if s["codec_type"] == "audio"), {})
    render_ok = (v_s.get("codec_name") == "h264" and v_s.get("pix_fmt") == "yuv420p"
                 and int(v_s.get("width", 0)) == 1920 and int(v_s.get("height", 0)) == 1080
                 and a_s.get("codec_name") == "aac")
    check(14, "animate_2d_studio.py renders valid 1920x1080 H.264/AAC MP4", render_ok,
          f"{v_s.get('width')}x{v_s.get('height')} {v_s.get('codec_name')}/{v_s.get('pix_fmt')}/{a_s.get('codec_name')}")

    # 15. Extract preview frame from smoke MP4 & verify non-blank RGB contrast
    subprocess.run(["ffmpeg", "-y", "-ss", "0.5", "-i", str(tmp / "test_smoke.mp4"),
                    "-frames:v", "1", str(tmp / "smoke_preview.jpg")], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    prev_arr = np.array(Image.open(tmp / "smoke_preview.jpg"))
    std_val = float(prev_arr.std())
    check(15, "Rendered smoke frame has rich visual contrast (non-blank)", std_val > 25.0, f"std={std_val:.1f}")

    print("\nALL 15/15 VERIFICATION CHECKS PASSED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
