#!/usr/bin/env python3
"""Unit test suite for Colab 2D Cartoon Studio."""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

import animate_2d_studio as anim
import asset_manifest as am
import generate_asset_library as gal
import outfit_swap as oswap
import tts_chatterbox_hindi as tts
import telegram_colab_bot as tgbot
import youtube_metadata as ytmeta


class TestStudioPipeline(unittest.TestCase):
    def test_asset_catalog_has_15_to_20_per_category(self):
        catalog = json.loads((REPO_ROOT / "configs/asset_catalog.json").read_text(encoding="utf-8"))
        cats = catalog["categories"]
        self.assertEqual(set(cats.keys()), set(am.REQUIRED_CATEGORIES))
        for cat_name, items in cats.items():
            self.assertGreaterEqual(len(items), 15, f"{cat_name} has < 15 assets")
            self.assertLessEqual(len(items), 20, f"{cat_name} has > 20 assets")
            ids = [it["id"] for it in items]
            self.assertEqual(len(ids), len(set(ids)), f"Duplicate IDs in {cat_name}")

    def test_manifest_loading_and_colab_path_fallback(self):
        old_env = os.environ.get("COLAB_STUDIO_ASSET_ROOT")
        try:
            os.environ["COLAB_STUDIO_ASSET_ROOT"] = "/nonexistent/drive/assets"
            resolved = am.resolve_asset_root()
            self.assertEqual(resolved, am.LOCAL_ASSET_ROOT)
            lib = am.AssetLibrary.auto_discover()
            self.assertEqual(len(lib.by_category), 6)
            picked = lib.pick("male_characters", tags=["potter"])
            self.assertIsNotNone(picked)
            self.assertEqual(picked["id"], "male_raju_potter")
            self.assertTrue(lib.resolve_path(picked).exists())
        finally:
            if old_env is None:
                os.environ.pop("COLAB_STUDIO_ASSET_ROOT", None)
            else:
                os.environ["COLAB_STUDIO_ASSET_ROOT"] = old_env

    def test_rgba_transparency_and_zero_opaque_white_bg(self):
        for p in (REPO_ROOT / "assets/characters").glob("*.png"):
            im = Image.open(p)
            self.assertEqual(im.mode, "RGBA")
            arr = np.array(im)
            transparent_pct = float(np.mean(arr[:, :, 3] == 0) * 100.0)
            self.assertGreater(transparent_pct, 15.0, f"{p.name} lacks transparency")
            self.assertEqual(int(arr[0, 0, 3]), 0, f"{p.name} top-left corner is not transparent")

    def test_sprite_atlas_cropping_with_foot_pivot(self):
        atlas_img, atlas_meta = am.load_sprite_atlas("assets/atlases/atlas_raju_motion.json")
        self.assertEqual(atlas_meta["pivot"], {"x": 0.5, "y": 1.0})
        for frame_name in ("idle", "walk_1", "talk_open", "blink"):
            cropped, pivot = am.crop_atlas_frame(atlas_img, atlas_meta, frame_name)
            self.assertEqual(cropped.mode, "RGBA")
            self.assertEqual(cropped.size, (320, 480))
            self.assertEqual(pivot, (0.5, 1.0))
            alpha = np.array(cropped)[:, :, 3]
            self.assertGreater(float(np.mean(alpha > 0)), 0.10)
            self.assertGreater(float(np.mean(alpha == 0)), 0.30)

        canvas = Image.new("RGBA", (640, 480), (0, 0, 0, 0))
        frame_im, pivot = am.crop_atlas_frame(atlas_img, atlas_meta, "idle")
        anim.composite_actor(canvas, frame_im, 0.5, 0.90, 0.5, "right", 0.0, 1.0, 1.0, 0.0, pivot=pivot)
        ys = np.where(np.array(canvas)[:, :, 3] > 20)[0]
        self.assertTrue(len(ys) > 0)
        self.assertAlmostEqual(int(ys.max()), int(480 * 0.90), delta=6)

    def test_hindi_text_chunking(self):
        long_hindi = (
            "चंदनपुर गाँव की सुबह हमेशा राजू कुम्हार के चाक की मीठी आवाज़ से शुरू होती थी। "
            "राजू हर दिन मिट्टी के सुंदर घड़े बनाता था और पूरे गाँव में उनकी बहुत प्रशंसा होती थी। "
            "एक दिन सेठ जी ने उससे सौ नक्काशीदार घड़े बनाने को कहा और राजू ने पूरी लगन से काम शुरू किया!"
        )
        chunks = tts.chunk_hindi_text(long_hindi, max_chars=175)
        self.assertGreaterEqual(len(chunks), 2)
        for ch in chunks:
            self.assertLessEqual(len(ch), 175)

    def test_bezier_easing_math(self):
        self.assertAlmostEqual(anim.ease_in_out_cubic(-0.5), 0.0)
        self.assertAlmostEqual(anim.ease_in_out_cubic(0.0), 0.0)
        self.assertAlmostEqual(anim.ease_in_out_cubic(0.5), 0.5)
        self.assertAlmostEqual(anim.ease_in_out_cubic(1.0), 1.0)
        self.assertAlmostEqual(anim.ease_in_out_cubic(1.5), 1.0)
        vals = [anim.ease_in_out_cubic(i / 10.0) for i in range(11)]
        self.assertEqual(vals, sorted(vals))

    def test_outfit_swap_preserves_face_and_alpha(self):
        raju = Image.open(REPO_ROOT / "assets/characters/char_raju_front.png").convert("RGBA")
        swapped = oswap.swap_outfit_palette(raju, "saffron_festive")
        self.assertEqual(swapped.size, raju.size)
        a_orig = np.array(raju)
        a_swap = np.array(swapped)
        np.testing.assert_array_equal(a_orig[:, :, 3], a_swap[:, :, 3])
        top_h = int(raju.height * 0.20)
        np.testing.assert_array_equal(a_orig[:top_h, :, :3], a_swap[:top_h, :, :3])
        mid_diff = np.abs(
            a_orig[int(raju.height * 0.35):int(raju.height * 0.65), :, :3].astype(int)
            - a_swap[int(raju.height * 0.35):int(raju.height * 0.65), :, :3].astype(int)
        ).mean()
        self.assertGreater(mid_diff, 5.0)

    def test_configs_and_youtube_metadata(self):
        cfg = json.loads((REPO_ROOT / "configs/story_config.json").read_text(encoding="utf-8"))
        rig = json.loads((REPO_ROOT / "configs/character_rig_schema.json").read_text(encoding="utf-8"))
        self.assertIn("anti_reused_content", cfg)
        self.assertIn("bones", rig)
        meta = ytmeta.build_youtube_metadata(cfg)
        self.assertLessEqual(len(meta["tags_csv"]), 500)
        self.assertGreaterEqual(len(meta["hashtags"]), 10)
        self.assertLessEqual(len(meta["hashtags"]), 15)

    def test_shorts_caption_chunking_and_draw(self):
        chunks = anim.chunk_caption_words("एक दो तीन चार पाँच छह सात", max_words=5)
        self.assertEqual(chunks, ["एक दो तीन चार पाँच", "छह सात"])
        canvas = Image.new("RGBA", (1080, 1920), (30, 40, 50, 255))
        font = anim.load_devanagari_font(48)
        anim.draw_shorts_caption(canvas, "राजू कुम्हार ने सुंदर घड़ा बनाया", 0.5, font)
        band = np.array(canvas)[int(1920 * 0.75):int(1920 * 0.85), :, :3]
        self.assertGreater(float(band.std()), 15.0)

    def test_procedural_asset_library_builder_creates_all_108_assets(self):
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "assets"
            manifest = gal.build_asset_library(output_dir=out_dir, mode="procedural")
            self.assertEqual(len(manifest["categories"]), 6)
            for cat, count in manifest["category_counts"].items():
                self.assertEqual(count, 18, f"Expected 18 in {cat}")
                for entry in manifest["categories"][cat]:
                    self.assertTrue(entry["ready"], f"{entry['id']} failed validation")
                    self.assertTrue((out_dir / entry["path"]).exists())


    def test_telegram_command_parsing(self):
        self.assertEqual(tgbot.parse_telegram_command("/status@mybot"), {"command": "/status", "arg": "", "ratio": "16:9"})
        self.assertEqual(tgbot.parse_telegram_command("/assets"), {"command": "/assets", "arg": "", "ratio": "16:9"})
        self.assertEqual(tgbot.parse_telegram_command("/stop"), {"command": "/stop", "arg": "", "ratio": "16:9"})
        c1 = tgbot.parse_telegram_command("/cartoon राजू और जादुई लालटेन")
        self.assertEqual(c1, {"command": "/cartoon", "arg": "राजू और जादुई लालटेन", "ratio": "16:9"})
        c2 = tgbot.parse_telegram_command("/cartoon राजू और जादुई लालटेन shorts")
        self.assertEqual(c2, {"command": "/cartoon", "arg": "राजू और जादुई लालटेन", "ratio": "9:16"})
        c3 = tgbot.parse_telegram_command("/cartoon 9:16 चंदनपुर की कहानी")
        self.assertEqual(c3, {"command": "/cartoon", "arg": "चंदनपुर की कहानी", "ratio": "9:16"})

    def test_telegram_story_config_generation_and_status(self):
        cfg_16 = tgbot.build_cartoon_story_config("जादुई लालटेन की कहानी", ratio="16:9", episode_num=2)
        self.assertEqual((cfg_16["width"], cfg_16["height"]), (1920, 1080))
        self.assertEqual(len(cfg_16["scenes"]), 4)
        for s in cfg_16["scenes"]:
            self.assertTrue(Path(s["background"]).exists())

        script = "एक दिन राजू ने नदी किनारे एक चमकता पत्थर देखा। मीरा ने कहा इसे गाँव के मंदिर में रख दो। सेठ जी को लालच आया पर सच जीत गया।"
        cfg_9 = tgbot.build_cartoon_story_config(script, ratio="9:16", episode_num=3)
        self.assertEqual((cfg_9["width"], cfg_9["height"]), (1080, 1920))
        self.assertIn("राजू ने नदी किनारे", cfg_9["scenes"][0]["lines"][0]["text"])

        status_msg = tgbot.format_status_message(state="idle")
        self.assertIn("State: IDLE", status_msg)
        self.assertIn("Assets Ready:", status_msg)

    def test_telegram_handle_message_and_credentials_env(self):
        sent = []
        orig_send = tgbot.send_telegram_text
        try:
            tgbot.send_telegram_text = lambda tok, cid, msg: sent.append((cid, msg)) or True
            st = {"status": "idle", "job": "", "episode_num": 1}
            self.assertTrue(tgbot.handle_message("/status", "12345", "tok", am.LOCAL_ASSET_ROOT, REPO_ROOT / "output", st))
            self.assertIn("Colab 2D Cartoon Studio", sent[-1][1])
            self.assertFalse(tgbot.handle_message("/stop", "12345", "tok", am.LOCAL_ASSET_ROOT, REPO_ROOT / "output", st))
            self.assertIn("Stopping", sent[-1][1])
        finally:
            tgbot.send_telegram_text = orig_send

        old_tok = os.environ.get("CARTOON_TELEGRAM_BOT_TOKEN")
        old_cid = os.environ.get("TELEGRAM_CHAT_ID")
        try:
            os.environ["CARTOON_TELEGRAM_BOT_TOKEN"] = "123:test_token_only"
            os.environ["TELEGRAM_CHAT_ID"] = "111222, 333444"
            tok, cids = tgbot.load_telegram_credentials()
            self.assertEqual(tok, "123:test_token_only")
            self.assertEqual(cids, {"111222", "333444"})
        finally:
            if old_tok is None:
                os.environ.pop("CARTOON_TELEGRAM_BOT_TOKEN", None)
            else:
                os.environ["CARTOON_TELEGRAM_BOT_TOKEN"] = old_tok
            if old_cid is None:
                os.environ.pop("TELEGRAM_CHAT_ID", None)
            else:
                os.environ["TELEGRAM_CHAT_ID"] = old_cid

if __name__ == "__main__":
    unittest.main()
