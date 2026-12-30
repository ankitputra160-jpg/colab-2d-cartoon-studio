# Colab 2D Cartoon Studio

Automated **Google Colab GPU (T4 / L4 / A100)** + **Chatterbox Multilingual V3 (Hindi)** + **108-Asset (18 per category) 2D Cutout & Sprite-Atlas Animation Studio**.

## Key Features
- **6-Category Automated Asset Library (`configs/asset_catalog.json` & `src/generate_asset_library.py`):**
  1. `male_characters` (18 distinct Indian village/town characters, transparent RGBA)
  2. `female_characters` (18 distinct Indian women & girls, transparent RGBA)
  3. `motion_poses_atlases` (18 multi-pose sprite atlases with JSON coordinates & foot-pivot `pivot.y = 1.0`)
  4. `village_house_town_backgrounds` (18 empty 1920x1080 16:9 village/house/town scenes)
  5. `nature_mountain_forest_river_backgrounds` (18 empty 1920x1080 16:9 nature/mountain/forest/river scenes)
  6. `props_animals` (18 transparent RGBA props & animals)
- **Resumable Google Drive Persistence:** Bulk generated PNGs live in `/content/drive/MyDrive/Colab_2D_Cartoon_Studio/assets/` via `asset_manifest.json` so GitHub remains lightweight.
- **Hybrid Asset Generation:** Uses `FLUX.1-schnell` / `SDXL-Turbo` + `rembg` edge-clean alpha matting on Colab GPU, with a modular cutout & procedural fallback when running on CPU.
- **Hindi Multi-Character TTS & Broadcast Mastering:** `ChatterboxMultilingualTTS` (`language_id="hi"`, `<=175` char chunking, `edge-tts` fallback) mastered to `-14 LUFS / -1.0 dBTP` stereo MP3 (`src/audio_master.py`).
- **2.5D Cutout & Sprite-Atlas Animator (`src/animate_2d_studio.py`):** Cubic Bezier camera zoom/pan, volume-preserving squash & stretch, `0.35s` scene cross-dissolve, episode outfit palette swap (`src/outfit_swap.py`), `16:9` (1920x1080) YouTube default and `--ratio 9:16` Shorts mode with RAQM Devanagari captions.

## Quick Verification
```bash
python3 -m compileall src tests
python3 -m unittest discover -s tests -v
python3 src/verify_pipeline.py
```

## Google Colab Usage
Open `notebooks/Colab_2D_Cartoon_Studio.ipynb` in Google Colab, select **T4 / L4 / A100 GPU**, and run Cells 1–5 top-to-bottom.
