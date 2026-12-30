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
        for frame_name in ("stand_idle", "sit_idle", "talk_one_hand", "talk_both_hands", "eyes_closed", "closed", "shocked", "walk_1"):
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

    def test_tv_shot_cuts_and_lip_sync_poses(self):
        scene_cfg = {
            "id": "sc1",
            "actors": [
                {"id": "raju", "x": 0.32, "y": 0.95, "scale": 0.65, "sitting": True},
                {"id": "meera", "x": 0.68, "y": 0.95, "scale": 0.63, "sitting": True},
            ],
        }
        lines = [
            {"speaker": "raju", "text": "पहला संवाद", "start_sec": 0.0, "end_sec": 7.5, "reaction_speaker": "meera", "reaction_emotion": "shocked"},
            {"speaker": "meera", "text": "दूसरा संवाद", "start_sec": 8.0, "end_sec": 12.5},
        ]
        shots = anim.build_scene_shot_cuts(scene_cfg, 0.0, 13.0, lines)
        types = [s["type"] for s in shots]
        self.assertIn("wide", types)
        self.assertIn("speaker_closeup", types)
        self.assertIn("listener_reaction", types)
        for sh in shots:
            if sh["type"] in ("speaker_closeup", "listener_reaction"):
                self.assertGreaterEqual(sh["zoom_start"], 1.70)
                self.assertLessEqual(sh["zoom_end"], 2.00)

        # Lip-sync RMS & blink selection
        self.assertEqual(anim.select_lip_sync_pose(False, 0.02, 1.5, 0.2, scene_cfg["actors"][0]), "sit_idle")
        self.assertEqual(anim.select_lip_sync_pose(False, 0.02, 3.1, 0.2, scene_cfg["actors"][0]), "eyes_closed")
        self.assertIn(anim.select_lip_sync_pose(True, 0.25, 1.5, 0.2, scene_cfg["actors"][0]), ("talk_open", "talk_one_hand"))
        self.assertIn(anim.select_lip_sync_pose(True, 0.75, 1.5, 0.2, scene_cfg["actors"][0]), ("talk_wide", "talk_both_hands"))

    def test_scrolling_parallax_and_vanish_fx(self):
        stage1 = Image.new("RGBA", (640, 360), (0, 0, 0, 255))
        stage2 = Image.new("RGBA", (640, 360), (0, 0, 0, 255))
        layer = Image.new("RGB", (640, 360), (20, 40, 80))
        ImageDraw_mod = __import__("PIL.ImageDraw", fromlist=["ImageDraw"])
        ImageDraw_mod.Draw(layer).rectangle((100, 50, 220, 250), fill=(240, 200, 80))
        anim.render_scrolling_parallax_layer(stage1, layer, t_sec=0.0, scroll_speed_x=-0.25)
        anim.render_scrolling_parallax_layer(stage2, layer, t_sec=1.0, scroll_speed_x=-0.25)
        self.assertGreater(np.abs(np.array(stage1, dtype=int) - np.array(stage2, dtype=int)).mean(), 5.0)

        prop = Image.new("RGBA", (120, 120), (200, 120, 60, 255))
        v_cfg = {"start_sec": 10.0, "duration_sec": 0.4}
        mid, op = anim.apply_vanish_fx(prop, 10.2, v_cfg)
        self.assertIsNotNone(mid)
        self.assertLess(op, 0.9)
        gone, op_end = anim.apply_vanish_fx(prop, 10.5, v_cfg)
        self.assertIsNone(gone)
        self.assertEqual(op_end, 0.0)

    def test_episode_01_story_config_and_reverb_sfx(self):
        ep = json.loads((REPO_ROOT / "configs/episode_01_story.json").read_text(encoding="utf-8"))
        self.assertEqual(len(ep["scenes"]), 6)
        self.assertEqual((ep["width"], ep["height"], ep["fps"]), (1920, 1080, 24))
        words = sum(len(ln["text"].split()) for s in ep["scenes"] for ln in s["lines"])
        self.assertGreaterEqual(words, 650)
        self.assertLessEqual(words, 1150)
        self.assertTrue(any(ln.get("effect") == "reverb" for s in ep["scenes"] for ln in s["lines"]))
        self.assertTrue(any(s.get("parallax_layers") for s in ep["scenes"]))

        # Test FFmpeg aecho reverb helper
        with tempfile.TemporaryDirectory() as td:
            sr = 24000
            t = np.arange(sr, dtype=np.float32) / sr
            wav = (0.2 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
            out_wav = tts.apply_voice_effect(wav, sr, "reverb", Path(td))
            self.assertGreaterEqual(len(out_wav), len(wav))
            self.assertGreater(float(np.abs(out_wav[:len(wav)] - wav).mean()), 0.005)


    def test_cloud_worker_workflow_and_topic_config(self):
        import render_from_topic as rft
        worker_js = (REPO_ROOT / "scripts/cloudflare_worker.js").read_text(encoding="utf-8")
        self.assertIn("render_cartoon.yml", worker_js)
        self.assertIn("TELEGRAM_BOT_TOKEN", worker_js)
        self.assertIn("/cartoon", worker_js)
        self.assertNotIn("9016476931", worker_js)

        wf_yml = (REPO_ROOT / ".github/workflows/render_cartoon.yml").read_text(encoding="utf-8")
        self.assertIn("workflow_dispatch:", wf_yml)
        self.assertIn("src/render_from_topic.py", wf_yml)

        cfg = rft.build_topic_story_config("जादुई लालटेन", ratio="9:16", duration_mode="episode")
        self.assertEqual((cfg["width"], cfg["height"]), (1080, 1920))
        self.assertEqual(len(cfg["scenes"]), 4)
        self.assertTrue(any(s.get("parallax_layers") for s in cfg["scenes"]))


    def test_rhubarb_lipsync_extraction_and_visemes(self):
        import lipsync_rhubarb as lr
        import soundfile as sf
        from unittest.mock import patch, MagicMock
        with tempfile.TemporaryDirectory() as td:
            wav_p = Path(td) / "line.wav"
            sr = 24000
            t = np.arange(sr, dtype=np.float32) / sr
            sig = np.where((t > 0.15) & (t < 0.80), 0.25 * np.sin(2 * np.pi * 240 * t), 0.0).astype(np.float32)
            sf.write(str(wav_p), sig, sr)

            cues, backend = lr.extract_viseme_cues(str(wav_p), rhubarb_bin=None, offset_sec=1.0)
            self.assertEqual(backend, "rms_fallback")
            self.assertTrue(len(cues) >= 3)
            self.assertEqual(lr.viseme_at(cues, 1.02), "X")
            self.assertIn(lr.viseme_at(cues, 1.45), lr.CANONICAL_VISEMES)

            fake_json = json.dumps({
                "mouthCues": [
                    {"start": 0.0, "end": 0.1, "value": "X"},
                    {"start": 0.1, "end": 0.3, "value": "D"},
                    {"start": 0.3, "end": 0.5, "value": "G"},
                ]
            })
            fake_bin = Path(td) / "rhubarb"
            fake_bin.write_text("stub", encoding="utf-8")
            with patch("lipsync_rhubarb.subprocess.run", return_value=MagicMock(stdout=fake_json)):
                rcues, rback = lr.extract_viseme_cues(str(wav_p), rhubarb_bin=fake_bin, offset_sec=2.0)
            self.assertEqual(rback, "rhubarb")
            self.assertEqual(lr.viseme_at(rcues, 2.2), "D")
            self.assertEqual(lr.viseme_at(rcues, 2.4), "B")

    def test_modular_puppet_rig_parts_kinematics_and_face_lock(self):
        import puppet_rig_engine as pre
        with self.assertRaises(RuntimeError):
            pre.generate_starter_rig_character("raju")

        manifest = json.loads((REPO_ROOT / "assets_manifest.json").read_text(encoding="utf-8"))
        saral_entry = next(c for c in manifest["characters"] if c["id"] == "saral_raju_potter")
        kenney_entry = next(c for c in manifest["characters"] if c["layout"] == "kenney_modular_v1")

        for entry in (saral_entry, kenney_entry):
            sheet_p = REPO_ROOT / "assets" / entry["path"]
            self.assertTrue(sheet_p.exists(), f"Missing real character sheet: {sheet_p}")
            ren = pre.PuppetRigRenderer(sheet_p, entry["layout"])
            for k in ("head", "torso", "upper_arm_L", "forearm_R", "mouth_D", "mouth_X"):
                self.assertIn(k, ren.parts)

            m_rest = pre.solve_fk_skeleton(ren.meta, pre.sample_preset_pose("idle_breathe", 0.0))
            m_lean = pre.solve_fk_skeleton(ren.meta, {"torso": 25.0, "head": 0.0, "ua_L": 10.0, "fa_L": 0.0, "ua_R": -10.0, "fa_R": 0.0, "leg_L": 0.0, "leg_R": 0.0, "bob": 0.0})
            self.assertNotAlmostEqual(m_rest["head"][2], m_lean["head"][2], places=1)

            im_x, _ = ren.render_character(520, "talk_one_hand", 0.3, viseme="X", eye_state="open")
            im_d, _ = ren.render_character(520, "talk_one_hand", 0.3, viseme="D", eye_state="open")
            diff = np.abs(np.array(im_x, dtype=int) - np.array(im_d, dtype=int))
            self.assertGreater(diff[:int(im_x.height * 0.55), :, :].max(), 25)
            self.assertEqual(int(diff[int(im_x.height * 0.62):, :, :].max()), 0)

    def test_clean_alpha_removes_white_halo_and_preserves_opaque(self):
        import clean_alpha as calpha
        arr = np.zeros((32, 32, 4), dtype=np.uint8)
        arr[8:24, 8:24] = [210, 140, 90, 255]  # Solid interior body
        arr[12:16, 12:16] = [255, 255, 255, 255]  # Opaque sclera white must stay!
        arr[4, 4] = [250, 250, 250, 120]  # Stray isolated white halo speck -> removed
        cleaned = np.array(calpha.clean_rgba_alpha(Image.fromarray(arr, mode="RGBA")))
        self.assertEqual(int(cleaned[4, 4, 3]), 0)
        self.assertEqual(int(cleaned[13, 13, 3]), 255)
        self.assertEqual(int(cleaned[10, 10, 0]), 210)

    def test_fetch_manifest_over_100_chars_legal_and_resolve_asset(self):
        import fetch_free_assets as ffa
        with self.assertRaises(ValueError):
            ffa._assert_legal_url("https://chromatoons.com/free-pack.zip")

        manifest = json.loads((REPO_ROOT / "assets_manifest.json").read_text(encoding="utf-8"))
        summary = manifest["summary"]
        self.assertGreaterEqual(int(summary["total_characters"]), 100)
        self.assertGreaterEqual(int(summary["total_animations"]), 10)
        self.assertGreaterEqual(int(summary["total_backgrounds"]), 15)
        self.assertTrue((REPO_ROOT / "CREDITS.txt").exists())

        hero = am.resolve_asset("hero man", "indian village", "characters")
        witch = am.resolve_asset("chudail witch", "horror night", "characters")
        bg_night = am.resolve_asset("", "horror night moon", "backgrounds")
        walk_strip = am.resolve_asset("walk hero", "", "animations")
        self.assertIsNotNone(hero)
        self.assertIsNotNone(witch)
        self.assertIsNotNone(bg_night)
        self.assertIsNotNone(walk_strip)
        self.assertIn("saral", hero["layout"])
        self.assertTrue((REPO_ROOT / "assets" / hero["path"]).exists())

    def test_ground_shadow_and_ambient_lighting_and_sprite_strip(self):
        import puppet_rig_engine as pre
        stage = Image.new("RGBA", (640, 360), (200, 210, 220, 255))
        pre.draw_ground_contact_shadow(stage, 320, 300, 180)
        self.assertLess(int(np.array(stage)[300, 320, 0]), 180)

        char_im = Image.new("RGBA", (64, 64), (220, 180, 140, 255))
        night_im = pre.apply_ambient_lighting(char_im, "horror night")
        narr = np.array(night_im)
        self.assertLess(int(narr[32, 32, 0]), 210)
        self.assertEqual(int(narr[32, 32, 3]), 255)



    def test_v13_scale_rules_arm_clamps_and_style_isolation(self):
        from animate_2d_studio import apply_scene_scale_rules, load_scene_scale_rules
        from asset_manifest import get_style_group, resolve_asset
        from puppet_rig_engine import ANIMATION_PRESETS, sample_preset_pose

        rules = load_scene_scale_rules()
        sc = {
            "id": "sc_test",
            "background": "backgrounds_2d/bg_village_morning.png",
            "actors": [
                {"id": "raju", "x": 0.40, "y": 0.99, "scale": 0.85},
                {"id": "meera", "x": 0.45, "y": 0.99, "scale": 0.85},
            ],
        }
        apply_scene_scale_rules(sc, rules)
        self.assertLessEqual(sc["actors"][0]["scale"], 0.45)
        self.assertGreaterEqual(sc["actors"][0]["scale"], 0.38)
        self.assertLessEqual(sc["actors"][0]["y"], 0.90)
        self.assertGreaterEqual(round(abs(sc["actors"][1]["x"] - sc["actors"][0]["x"]), 4), 0.18)

        for pname in ANIMATION_PRESETS:
            for t in (0.0, 0.25, 0.5, 0.75):
                pose = sample_preset_pose(pname, t, talk_energy=1.0)
                self.assertGreaterEqual(pose["ua_L"], -15.0)
                self.assertLessEqual(pose["ua_L"], 22.0)
                self.assertGreaterEqual(pose["ua_R"], -15.0)
                self.assertLessEqual(pose["ua_R"], 22.0)

        res = resolve_asset("farmer", "village", "characters", style_group="indian_2d_saral")
        self.assertIsNotNone(res)
        self.assertEqual(get_style_group(res), "indian_2d_saral")

if __name__ == "__main__":
    unittest.main()
