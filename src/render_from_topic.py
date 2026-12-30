#!/usr/bin/env python3
"""Render a complete Hindi/English 2D Cartoon MP4 directly from a topic or script (Cloud/CPU & Colab GPU)."""

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

SRC_DIR = Path(__file__).resolve().parent
REPO_ROOT = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from asset_manifest import AssetLibrary, REQUIRED_CATEGORIES, load_master_manifest, resolve_asset, resolve_asset_file, resolve_asset_root
from telegram_colab_bot import (
    build_cartoon_story_config,
    load_telegram_credentials,
    send_telegram_text,
    send_telegram_video,
)
from youtube_metadata import build_youtube_metadata


def _pick_ready(lib: Optional[AssetLibrary], category: str, tags: List[str], fallback_rel: str) -> str:
    if lib is not None:
        item = lib.pick(category, tags=tags, require_ready=True)
        if item and lib.resolve_path(item).exists():
            return str(lib.resolve_path(item))
    return str((REPO_ROOT / fallback_rel).resolve())


def build_topic_story_config(
    topic: str,
    ratio: str = "16:9",
    duration_mode: str = "short",
    language: str = "hi",
    asset_root: Optional[Path] = None,
    episode_num: int = 1,
) -> Dict[str, Any]:
    """Build either a fast 4-scene short cartoon or a richer multi-scene episode config using sprite atlases."""
    root = asset_root or resolve_asset_root()
    if duration_mode != "episode":
        cfg = build_cartoon_story_config(topic, ratio=ratio, asset_root=root, episode_num=episode_num)
        cfg["language"] = language
        cfg["fps"] = 24
        try:
            for cname, role in (("raju", "hero man"), ("meera", "heroine woman saree")):
                res = resolve_asset(role, clean_topic_mood := ("horror night" if "ghost" in topic.lower() or "chudail" in topic.lower() or "भूत" in topic else "village"), "characters", asset_root=root, style_group="indian_2d_saral")
                if res and cname in cfg.get("characters", {}):
                    sp = resolve_asset_file(res["path"], asset_root=root)
                    if sp.exists():
                        cfg["characters"][cname]["sheet"] = str(sp)
                        cfg["characters"][cname]["layout"] = res.get("layout", "saral_standard_v1")
        except Exception:
            pass
        for sc in cfg.get("scenes", []):
            for ln in sc.get("lines", []):
                if sc["id"] == "scene_03":
                    ln["effect"] = "reverb"
        return cfg

    try:
        lib: Optional[AssetLibrary] = AssetLibrary.auto_discover(asset_root=root)
    except Exception:
        lib = None

    clean = (topic or "चाँदपुर का चमत्कारी घंटाघर").strip()[:110]
    w, h = (1080, 1920) if ratio == "9:16" else (1920, 1080)
    bg_m = _pick_ready(lib, "village_house_town_backgrounds", ["morning", "village"], "assets/backgrounds/bg_village_morning.png")
    bg_h = _pick_ready(lib, "village_house_town_backgrounds", ["interior", "house"], "assets/backgrounds/bg_cozy_house_interior.png")
    bg_mkt = _pick_ready(lib, "village_house_town_backgrounds", ["market", "town"], "assets/backgrounds/bg_village_market.png")
    bg_ev = _pick_ready(lib, "village_house_town_backgrounds", ["evening", "panchayat"], "assets/backgrounds/bg_evening_panchayat.png")
    prop_pot = _pick_ready(lib, "props_animals", ["pot", "clay"], "assets/props/prop_magic_pot.png")
    slug = re.sub(r"[^a-z0-9]+", "_", clean.lower()).strip("_")[:36] or f"hindi_cartoon_ep{episode_num:03d}"

    atlas_raju = str((REPO_ROOT / "assets/atlases/atlas_raju_motion.json").resolve())
    raju_img = _pick_ready(lib, "male_characters", ["potter", "hero"], "assets/characters/char_raju_front.png")
    meera_img = _pick_ready(lib, "female_characters", ["woman", "heroine"], "assets/characters/char_meera_front.png")
    seth_img = _pick_ready(lib, "male_characters", ["merchant", "elder"], "assets/characters/char_seth_front.png")

    chars: Dict[str, Any] = {
        "raju": {"image": raju_img, "voice_ref": str((REPO_ROOT / "assets/voices/raju_ref.wav").resolve()), "cfg_weight": 0.35, "exaggeration": 0.62},
        "meera": {"image": meera_img, "voice_ref": str((REPO_ROOT / "assets/voices/meera_ref.wav").resolve()), "cfg_weight": 0.35, "exaggeration": 0.64},
        "seth": {"image": seth_img, "voice_ref": str((REPO_ROOT / "assets/voices/seth_ref.wav").resolve()), "cfg_weight": 0.30, "exaggeration": 0.72},
    }
    try:
        ep_mood = "horror night" if any(k in clean.lower() for k in ("ghost", "chudail", "horror", "भूत", "चुड़ैल")) else "indian village"
        for cname, role in (("raju", "hero man"), ("meera", "heroine woman saree"), ("seth", "elder merchant")):
            res = resolve_asset(role, ep_mood, "characters", asset_root=root, style_group="indian_2d_saral")
            if res:
                sp = resolve_asset_file(res["path"], asset_root=root)
                if sp.exists():
                    chars[cname]["sheet"] = str(sp)
                    chars[cname]["layout"] = res.get("layout", "saral_standard_v1")
    except Exception:
        pass

    return {
        "project_name": slug,
        "language": language,
        "aspect_ratio": ratio,
        "width": w,
        "height": h,
        "fps": 30,
        "anti_reused_content": {
            "episode_id": f"ep_{episode_num:03d}",
            "outfit_palette_shift": "emerald_village",
            "unique_opening_hook": True,
            "unique_ending_beat": True,
            "script_adaptation_rule": "original_ai_cartoon_story",
        },
        "characters": chars,
        "scenes": [
            {
                "id": "scene_01",
                "background": bg_m,
                "camera": {"zoom_start": 1.0, "zoom_end": 1.07, "pan_x": 0.02},
                "actors": [
                    {"id": "raju", "x": 0.32, "y": 0.94, "scale": 0.62, "facing": "right"},
                    {"id": "seth", "x": 0.70, "y": 0.94, "scale": 0.64, "facing": "left"},
                ],
                "props": [{"image": prop_pot, "x": 0.50, "y": 0.93, "scale": 0.22}],
                "lines": [
                    {"speaker": "narrator", "text": f"चंदनपुर गाँव में आज हर तरफ {clean} का रहस्य गूँज रहा था। सुबह होते ही पूरे गाँव के लोग चौपाल के पास जमा हो गए।"},
                    {"speaker": "raju", "text": f"अरे सेठ जी, यह {clean} कोई साधारण बात नहीं है! हमें शाम होने से पहले इसका सच पता लगाना ही होगा।", "reaction_speaker": "seth", "reaction_emotion": "shocked"},
                ],
            },
            {
                "id": "scene_02",
                "background": bg_h,
                "camera": {"zoom_start": 1.02, "zoom_end": 1.08, "pan_x": -0.02},
                "actors": [
                    {"id": "raju", "x": 0.32, "y": 0.95, "scale": 0.65, "facing": "right"},
                    {"id": "meera", "x": 0.68, "y": 0.95, "scale": 0.63, "facing": "left"},
                ],
                "props": [],
                "lines": [
                    {"speaker": "meera", "text": f"राजू भैया, दादाजी की पुरानी किताब में {clean} से जुड़ा एक खास नक्शा छिपा था। देखो, उसमें पहाड़ी वाले रास्ते का निशान बना है!", "reaction_speaker": "raju", "reaction_emotion": "shocked"},
                    {"speaker": "raju", "text": "शाबाश मीरा! अब बिल्कुल देर नहीं करनी है, हम अभी अगली रेलगाड़ी से पहाड़ी की तरफ निकलते हैं।", "reaction_speaker": "meera", "reaction_emotion": "happy"},
                ],
            },
            {
                "id": "scene_03",
                "background": bg_mkt,
                "parallax_layers": [
                    {"image": str((REPO_ROOT / "assets/backgrounds/bg_evening_panchayat.png").resolve()), "scroll_speed_x": -0.22, "motion_blur": 8, "y": 0.0, "scale_h": 1.0}
                ],
                "foreground_overlay": str((REPO_ROOT / "assets/overlays/train_window_frame.png").resolve()),
                "camera": {"zoom_start": 1.0, "zoom_end": 1.04, "pan_x": 0.0},
                "actors": [
                    {"id": "meera", "x": 0.42, "y": 0.98, "scale": 0.62, "facing": "right", "sitting": True},
                    {"id": "raju", "x": 0.72, "y": 0.98, "scale": 0.64, "facing": "left", "sitting": True},
                ],
                "props": [],
                "lines": [
                    {"speaker": "narrator", "text": "छुक-छुक करती ट्रेन रात के अंधेरे में पहाड़ों की तरफ दौड़ रही थी, और खिड़की के बाहर गाँव की रोशनियाँ तेजी से पीछे छूट रही थीं।"},
                    {"speaker": "meera", "text": "राजू भैया, बाहर देखो! जैसे ही रात गहरी हुई, नक्शे की लकीरें चमकने लगी हैं। क्या सच में कोई रहस्य हमारा इंतजार कर रहा है?", "effect": "reverb", "reaction_speaker": "raju", "reaction_emotion": "shocked"},
                ],
            },
            {
                "id": "scene_04",
                "background": bg_ev,
                "camera": {"zoom_start": 1.06, "zoom_end": 1.0, "pan_x": 0.0},
                "actors": [
                    {"id": "raju", "x": 0.30, "y": 0.95, "scale": 0.62, "facing": "right"},
                    {"id": "meera", "x": 0.50, "y": 0.95, "scale": 0.60, "facing": "right"},
                    {"id": "seth", "x": 0.74, "y": 0.95, "scale": 0.65, "facing": "left"},
                ],
                "props": [{"image": prop_pot, "x": 0.16, "y": 0.94, "scale": 0.22}],
                "lines": [
                    {"speaker": "seth", "text": "बच्चों तुमने सच साबित कर दिखाया! लालच नहीं, बल्कि हिम्मत और सच्चाई ही असली खजाना है।", "reaction_speaker": "raju", "reaction_emotion": "happy"},
                    {"speaker": "narrator", "text": f"इस तरह {clean} ने पूरे चंदनपुर गाँव को एकता, ईमानदारी और साहस की अनमोल सीख दी।"},
                ],
            },
        ],
    }


def ensure_assets_ready(asset_root: Path) -> Path:
    master_file = asset_root / "assets_manifest.json"
    if master_file.exists():
        try:
            m = load_master_manifest(manifest_path=master_file, asset_root=asset_root)
            if int(m.get("summary", {}).get("total_characters", 0)) >= 100:
                return master_file
        except Exception:
            pass
    subprocess.run([sys.executable, str(SRC_DIR / "fetch_free_assets.py"), "--asset-root", str(asset_root)], check=True)
    return master_file if master_file.exists() else (asset_root / "asset_manifest.json")


def render_from_topic(
    topic: str,
    ratio: str = "16:9",
    duration_mode: str = "short",
    language: str = "hi",
    output_dir: Optional[Path] = None,
    send_telegram: bool = False,
    release_url: str = "",
    chat_id_override: str = "",
) -> Dict[str, Any]:
    asset_root = resolve_asset_root()
    manifest_file = ensure_assets_ready(asset_root)

    ts = time.strftime("%Y%m%d_%H%M%S")
    out_dir = Path(output_dir or (REPO_ROOT / "output" / f"cloud_{ts}"))
    audio_dir = out_dir / "audio"
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = build_topic_story_config(
        topic=topic,
        ratio=ratio,
        duration_mode=duration_mode,
        language=language,
        asset_root=asset_root,
    )
    cfg_path = out_dir / "story_config.json"
    cfg_path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")

    subprocess.run([sys.executable, str(SRC_DIR / "tts_chatterbox_hindi.py"), str(cfg_path), str(audio_dir)], check=True)
    master_mp3 = out_dir / "master_story.mp3"
    subprocess.run([sys.executable, str(SRC_DIR / "audio_master.py"), str(audio_dir / "dialogue_raw.wav"), str(master_mp3)], check=True)

    out_mp4 = out_dir / f"cartoon_{ratio.replace(':', 'x')}.mp4"
    subprocess.run([
        sys.executable, str(SRC_DIR / "animate_2d_studio.py"),
        str(cfg_path), str(master_mp3), str(out_mp4),
        str(audio_dir / "timeline.json"), str(audio_dir / "rms_30fps.json"),
        "--ratio", ratio,
        "--manifest", str(manifest_file),
    ], check=True)

    yt_meta = build_youtube_metadata(cfg)
    meta_path = out_dir / "youtube_metadata.json"
    meta_path.write_text(json.dumps(yt_meta, indent=2, ensure_ascii=False), encoding="utf-8")

    result = {
        "mp4": str(out_mp4),
        "metadata": str(meta_path),
        "story_config": str(cfg_path),
        "size_bytes": out_mp4.stat().st_size if out_mp4.exists() else 0,
        "title": yt_meta["title"],
    }

    if send_telegram:
        notify_telegram_result(out_mp4, yt_meta, release_url=release_url, chat_id_override=chat_id_override)

    return result


def notify_telegram_result(
    out_mp4: Path,
    yt_meta: Dict[str, Any],
    release_url: str = "",
    chat_id_override: str = "",
) -> None:
    token, chats = load_telegram_credentials()
    target_chats = [chat_id_override.strip()] if chat_id_override.strip() else sorted(chats)
    if not token or not target_chats:
        print("[RENDER-TOPIC] Telegram token/chat_id not set; skipping notification.")
        return

    for cid in target_chats:
        sent = send_telegram_video(token, cid, out_mp4, caption=yt_meta.get("title", "2D Cartoon Ready"))
        msg_lines = [
            f"✅ 2D Cartoon Render Complete!\n📌 Title: {yt_meta.get('title', '')}",
        ]
        if release_url:
            msg_lines.append(f"⬇️ Download MP4: {release_url}")
        elif not sent:
            msg_lines.append(f"📦 File >50 MB saved at: {out_mp4}")
        msg_lines.append(f"\n📝 Description:\n{yt_meta.get('description', '')[:1200]}")
        msg_lines.append(f"\n🏷️ Tags: {yt_meta.get('tags_csv', '')}")
        send_telegram_text(token, cid, "\n".join(msg_lines))


def main():
    parser = argparse.ArgumentParser(description="Generate a Hindi/English 2D Cartoon MP4 from a topic")
    parser.add_argument("--topic", required=True, help="Story topic or short Hindi script")
    parser.add_argument("--ratio", choices=["16:9", "9:16"], default="16:9")
    parser.add_argument("--duration-mode", choices=["short", "episode"], default="short")
    parser.add_argument("--language", choices=["hi", "en"], default="hi")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--send-telegram", action="store_true")
    parser.add_argument("--release-url", default="")
    parser.add_argument("--chat-id", default="")
    parser.add_argument("--notify-only-mp4", default=None, help="Skip render and only send existing MP4 + metadata")
    parser.add_argument("--notify-only-meta", default=None)
    args = parser.parse_args()

    if args.notify_only_mp4 and args.notify_only_meta:
        yt_meta = json.loads(Path(args.notify_only_meta).read_text(encoding="utf-8"))
        notify_telegram_result(
            Path(args.notify_only_mp4),
            yt_meta,
            release_url=args.release_url,
            chat_id_override=args.chat_id,
        )
        return

    res = render_from_topic(
        topic=args.topic,
        ratio=args.ratio,
        duration_mode=args.duration_mode,
        language=args.language,
        output_dir=Path(args.output_dir) if args.output_dir else None,
        send_telegram=args.send_telegram,
        release_url=args.release_url,
        chat_id_override=args.chat_id,
    )
    print(json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
