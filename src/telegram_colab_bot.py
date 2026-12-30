#!/usr/bin/env python3
"""Telegram Remote Control Bot for Colab 2D Cartoon Studio.

Commands:
  /status                          - GPU model, VRAM, Google Drive asset count (out of 108), idle/busy state
  /assets                          - Run/resume src/generate_asset_library.py on Colab GPU
  /cartoon <topic or Hindi script> - Generate story_config.json, Hindi TTS, -14 LUFS audio, render MP4, send to Telegram
                                     (defaults to 16:9; include '9:16' or 'shorts' for YouTube Shorts)
  /stop                            - Stop bot polling cleanly and optionally unassign Colab runtime

Security:
  - Never hardcodes secrets. Reads CARTOON_TELEGRAM_BOT_TOKEN / TELEGRAM_BOT_TOKEN and
    TELEGRAM_CHAT_ID / TELEGRAM_CHAT_IDS from Google Colab userdata, environment variables, or .env.
"""

import argparse
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

SRC_DIR = Path(__file__).resolve().parent
REPO_ROOT = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from asset_manifest import AssetLibrary, REQUIRED_CATEGORIES, load_master_manifest, resolve_asset, resolve_asset_file, resolve_asset_root
from youtube_metadata import build_youtube_metadata

TELEGRAM_MAX_VIDEO_BYTES = 49_500_000  # 50 MB Bot API limit

EPISODE_PALETTES = [
    "saffron_festive",
    "emerald_village",
    "crimson_royal",
    "mustard_warm",
    "indigo_night",
]


def get_authorized_chat_ids(raw: Optional[str] = None) -> Set[str]:
    """Parse authorized numeric Telegram chat IDs separated by comma, semicolon, or whitespace."""
    val = raw if raw is not None else (os.environ.get("TELEGRAM_CHAT_ID") or os.environ.get("TELEGRAM_CHAT_IDS") or "")
    return {tok.strip() for tok in re.split(r"[,;\s]+", val) if tok.strip()}


def _read_dotenv_value(keys: List[str], env_path: Optional[Path] = None) -> str:
    p = env_path or (REPO_ROOT / ".env")
    if not p.exists():
        return ""
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k in keys and v:
            return v
    return ""


def load_telegram_credentials() -> Tuple[str, Set[str]]:
    """Load Bot Token & Authorized Chat IDs from Colab userdata -> env -> local .env."""
    token = ""
    chat_raw = ""

    # 1. Google Colab Secrets (google.colab.userdata)
    try:
        from google.colab import userdata  # type: ignore
        for tk in ("CARTOON_TELEGRAM_BOT_TOKEN", "TELEGRAM_BOT_TOKEN"):
            try:
                val = userdata.get(tk)
                if val:
                    token = str(val).strip()
                    break
            except Exception:
                pass
        for ck in ("TELEGRAM_CHAT_ID", "TELEGRAM_CHAT_IDS"):
            try:
                val = userdata.get(ck)
                if val:
                    chat_raw = str(val).strip()
                    break
            except Exception:
                pass
    except ImportError:
        pass

    # 2. Environment variables
    if not token:
        token = (os.environ.get("CARTOON_TELEGRAM_BOT_TOKEN") or os.environ.get("TELEGRAM_BOT_TOKEN") or "").strip()
    if not chat_raw:
        chat_raw = (os.environ.get("TELEGRAM_CHAT_ID") or os.environ.get("TELEGRAM_CHAT_IDS") or "").strip()

    # 3. Local gitignored .env fallback
    if not token:
        token = _read_dotenv_value(["CARTOON_TELEGRAM_BOT_TOKEN", "TELEGRAM_BOT_TOKEN"])
    if not chat_raw:
        chat_raw = _read_dotenv_value(["TELEGRAM_CHAT_ID", "TELEGRAM_CHAT_IDS"])

    return token, get_authorized_chat_ids(chat_raw)


def parse_telegram_command(text: str) -> Dict[str, Any]:
    """Parse /status, /assets, /cartoon <topic/script> [9:16|shorts], /stop, /help."""
    raw = (text or "").strip()
    if not raw:
        return {"command": "unknown", "arg": "", "ratio": "16:9"}

    parts = raw.split(None, 1)
    cmd = parts[0].split("@")[0].lower()
    arg = parts[1].strip() if len(parts) > 1 else ""

    ratio = "16:9"
    if cmd == "/cartoon" and arg:
        if re.search(r"(?:^|\s)(?:--ratio\s+9:16|--9:16|9:16|--shorts|\bshorts\b)(?:\s|$)", arg, re.IGNORECASE):
            ratio = "9:16"
            arg = re.sub(
                r"(?:^|\s)(?:--ratio\s+9:16|--9:16|9:16|--shorts|\bshorts\b)(?=\s|$)",
                " ",
                arg,
                flags=re.IGNORECASE,
            ).strip()
        elif re.search(r"(?:^|\s)(?:--ratio\s+16:9|--16:9|16:9)(?:\s|$)", arg, re.IGNORECASE):
            arg = re.sub(
                r"(?:^|\s)(?:--ratio\s+16:9|--16:9|16:9)(?=\s|$)",
                " ",
                arg,
                flags=re.IGNORECASE,
            ).strip()

    return {"command": cmd, "arg": arg, "ratio": ratio}


def get_gpu_status() -> Dict[str, Any]:
    """Detect GPU name and VRAM via PyTorch CUDA or nvidia-smi."""
    try:
        import torch
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            return {
                "available": True,
                "name": props.name,
                "vram_gb": round(float(props.total_memory) / (1024.0 ** 3), 1),
            }
    except Exception:
        pass
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        if out:
            name, mem_mb = [x.strip() for x in out.splitlines()[0].split(",", 1)]
            return {"available": True, "name": name, "vram_gb": round(float(mem_mb) / 1024.0, 1)}
    except Exception:
        pass
    return {"available": False, "name": "CPU (No CUDA GPU)", "vram_gb": 0.0}


def get_asset_library_status(asset_root: Optional[Path] = None) -> Dict[str, Any]:
    """Return ready asset count vs total cataloged assets (preferring 100+ master manifest)."""
    root = asset_root or resolve_asset_root()
    try:
        master = load_master_manifest(asset_root=root)
        sm = master.get("summary", {})
        c_n = int(sm.get("total_characters", len(master.get("characters", []))))
        a_n = int(sm.get("total_animations", len(master.get("animations", []))))
        b_n = int(sm.get("total_backgrounds", len(master.get("backgrounds", []))))
        if c_n > 0:
            return {
                "asset_root": str(root),
                "ready": c_n + a_n + b_n,
                "total": max(100, c_n) + a_n + b_n,
                "per_category": {
                    "characters": f"{c_n}/100+",
                    "animations": f"{a_n}",
                    "backgrounds": f"{b_n}",
                },
            }
    except Exception:
        pass
    try:
        lib = AssetLibrary.auto_discover(asset_root=root)
        total = sum(len(v) for v in lib.by_category.values())
        ready = sum(1 for cat in REQUIRED_CATEGORIES for it in lib.by_category.get(cat, []) if it.get("ready"))
        per_cat = {
            cat: f"{sum(1 for it in lib.by_category.get(cat, []) if it.get('ready'))}/{len(lib.by_category.get(cat, []))}"
            for cat in REQUIRED_CATEGORIES
        }
        return {"asset_root": str(root), "ready": ready, "total": total, "per_category": per_cat}
    except Exception:
        return {"asset_root": str(root), "ready": 0, "total": 108, "per_category": {}}


def format_status_message(state: str = "idle", current_job: str = "", asset_root: Optional[Path] = None) -> str:
    gpu = get_gpu_status()
    assets = get_asset_library_status(asset_root=asset_root)
    lines = [
        "🎬 Colab 2D Cartoon Studio — Status",
        f"• State: {state.upper()}" + (f" ({current_job})" if current_job else ""),
        f"• GPU: {gpu['name']} ({gpu['vram_gb']} GB VRAM)" if gpu["available"] else "• GPU: CPU Mode",
        f"• Assets Ready: {assets['ready']}/{assets['total']} ({assets['asset_root']})",
    ]
    if assets["per_category"]:
        lines.append("• Categories: " + ", ".join(f"{k.split('_')[0]}={v}" for k, v in assets["per_category"].items()))
    return "\n".join(lines)


def _pick_ready_asset_path(lib: Optional[AssetLibrary], category: str, tags: List[str], fallback_rel: str) -> str:
    if lib is not None:
        item = lib.pick(category, tags=tags, require_ready=True)
        if item and lib.resolve_path(item).exists():
            return str(lib.resolve_path(item))
    return str((REPO_ROOT / fallback_rel).resolve())


def build_cartoon_story_config(
    topic_or_script: str,
    ratio: str = "16:9",
    asset_root: Optional[Path] = None,
    episode_num: int = 1,
) -> Dict[str, Any]:
    """Generate a ready-to-render 4-scene Hindi story_config.json from a topic or Hindi script."""
    clean_input = (topic_or_script or "राजू कुम्हार और अनोखा घड़ा").strip()
    root = asset_root or resolve_asset_root()
    try:
        lib: Optional[AssetLibrary] = AssetLibrary.auto_discover(asset_root=root)
    except Exception:
        lib = None

    raju_img = _pick_ready_asset_path(lib, "male_characters", ["potter", "hero"], "assets/characters/char_raju_front.png")
    meera_img = _pick_ready_asset_path(lib, "female_characters", ["woman", "heroine"], "assets/characters/char_meera_front.png")
    seth_img = _pick_ready_asset_path(lib, "male_characters", ["merchant", "elder"], "assets/characters/char_seth_front.png")

    bg_morning = _pick_ready_asset_path(lib, "village_house_town_backgrounds", ["morning", "village"], "assets/backgrounds/bg_village_morning.png")
    bg_home = _pick_ready_asset_path(lib, "village_house_town_backgrounds", ["interior", "house"], "assets/backgrounds/bg_cozy_house_interior.png")
    bg_market = _pick_ready_asset_path(lib, "village_house_town_backgrounds", ["market", "town"], "assets/backgrounds/bg_village_market.png")
    bg_evening = _pick_ready_asset_path(lib, "village_house_town_backgrounds", ["evening", "panchayat"], "assets/backgrounds/bg_evening_panchayat.png")
    prop_pot = _pick_ready_asset_path(lib, "props_animals", ["pot", "clay"], "assets/props/prop_magic_pot.png")

    # Split multi-sentence Hindi script if provided, else synthesize a 4-beat Hindi moral story
    raw_sentences = [s.strip() for s in re.split(r"(?<=[।.!?])\s+|\n+", clean_input) if s.strip()]
    if len(raw_sentences) >= 3:
        s_texts = raw_sentences[:4]
        while len(s_texts) < 4:
            s_texts.append("सच्ची मेहनत और ईमानदारी से हर मुश्किल आसान हो जाती है।")
    else:
        topic_short = clean_input[:110]
        s_texts = [
            f"चंदनपुर गाँव में आज हर तरफ {topic_short} की चर्चा हो रही थी।",
            f"राजू ने मीरा से कहा, आज हमें {topic_short} को पूरी सच्चाई और लगन से पूरा करना है!",
            f"सेठ जी ने हैरान होकर पूछा, क्या तुम सच में {topic_short} का यह अनोखा काम समय पर कर पाओगे?",
            f"आखिरकार {topic_short} ने पूरे गाँव को सिखाया कि मेहनत और नेकी की हमेशा जीत होती है।",
        ]

    palette = EPISODE_PALETTES[episode_num % len(EPISODE_PALETTES)]
    slug = re.sub(r"[^a-z0-9]+", "_", clean_input.lower()).strip("_")[:36] or f"hindi_cartoon_ep{episode_num:03d}"
    w, h = (1080, 1920) if ratio == "9:16" else (1920, 1080)

    cfg: Dict[str, Any] = {
        "project_name": slug,
        "language": "hi",
        "aspect_ratio": ratio,
        "width": w,
        "height": h,
        "fps": 30,
        "anti_reused_content": {
            "episode_id": f"ep_{episode_num:03d}",
            "outfit_palette_shift": palette,
            "unique_opening_hook": True,
            "unique_ending_beat": True,
            "script_adaptation_rule": "90_percent_story_10_percent_fresh_phrasing",
        },
        "characters": {
            "raju": {
                "role": "hero",
                "image": raju_img,
                "voice_ref": str((REPO_ROOT / "assets/voices/raju_ref.wav").resolve()),
                "cfg_weight": 0.35,
                "exaggeration": 0.60,
            },
            "meera": {
                "role": "heroine",
                "image": meera_img,
                "voice_ref": str((REPO_ROOT / "assets/voices/meera_ref.wav").resolve()),
                "cfg_weight": 0.35,
                "exaggeration": 0.62,
            },
            "seth": {
                "role": "elder",
                "image": seth_img,
                "voice_ref": str((REPO_ROOT / "assets/voices/seth_ref.wav").resolve()),
                "cfg_weight": 0.30,
                "exaggeration": 0.72,
            },
        },
        "scenes": [
            {
                "id": "scene_01",
                "background": bg_morning,
                "camera": {"zoom_start": 1.0, "zoom_end": 1.07, "pan_x": 0.02},
                "actors": [{"id": "raju", "x": 0.36, "y": 0.94, "scale": 0.62, "facing": "right"}],
                "props": [{"image": prop_pot, "x": 0.58, "y": 0.92, "scale": 0.24}],
                "lines": [{"speaker": "narrator", "text": s_texts[0]}],
            },
            {
                "id": "scene_02",
                "background": bg_home,
                "camera": {"zoom_start": 1.02, "zoom_end": 1.07, "pan_x": -0.02},
                "actors": [
                    {"id": "raju", "x": 0.32, "y": 0.95, "scale": 0.65, "facing": "right"},
                    {"id": "meera", "x": 0.68, "y": 0.95, "scale": 0.63, "facing": "left"},
                ],
                "props": [{"image": prop_pot, "x": 0.50, "y": 0.92, "scale": 0.22}],
                "lines": [{"speaker": "raju", "text": s_texts[1]}],
            },
            {
                "id": "scene_03",
                "background": bg_market,
                "camera": {"zoom_start": 1.0, "zoom_end": 1.08, "pan_x": 0.015},
                "actors": [
                    {"id": "seth", "x": 0.30, "y": 0.95, "scale": 0.67, "facing": "right"},
                    {"id": "raju", "x": 0.70, "y": 0.95, "scale": 0.64, "facing": "left"},
                ],
                "props": [],
                "lines": [{"speaker": "seth", "text": s_texts[2]}],
            },
            {
                "id": "scene_04",
                "background": bg_evening,
                "camera": {"zoom_start": 1.06, "zoom_end": 1.0, "pan_x": 0.0},
                "actors": [
                    {"id": "raju", "x": 0.30, "y": 0.95, "scale": 0.62, "facing": "right"},
                    {"id": "meera", "x": 0.48, "y": 0.95, "scale": 0.60, "facing": "right"},
                    {"id": "seth", "x": 0.72, "y": 0.95, "scale": 0.65, "facing": "left"},
                ],
                "props": [],
                "lines": [{"speaker": "narrator", "text": s_texts[3]}],
            },
        ],
    }
    try:
        mood = "horror night" if any(k in clean_input.lower() for k in ("ghost", "horror", "bhoot", "chudail", "भूत", "चुड़ैल", "डरावनी")) else "indian village"
        for cid, role in (("raju", "hero man"), ("meera", "heroine woman saree"), ("seth", "elder tantrik" if "horror" in mood else "elder merchant")):
            res = resolve_asset(role, mood, "characters", asset_root=root, style_group="indian_2d_saral")
            if res:
                rp = resolve_asset_file(res["path"], asset_root=root)
                if rp.exists():
                    cfg["characters"][cid]["sheet"] = str(rp)
                    cfg["characters"][cid]["layout"] = res.get("layout", "saral_standard_v1")
        for sc in cfg["scenes"]:
            sc_mood = mood if "sc" else "village"
            bgr = resolve_asset("", sc.get("mood", mood), "backgrounds", asset_root=root)
            if bgr:
                bp = resolve_asset_file(bgr["path"], asset_root=root)
                if bp.exists():
                    sc["background"] = str(bp)
    except Exception:
        pass
    return cfg


def telegram_api_request(
    bot_token: str,
    method: str,
    payload: Optional[Dict[str, Any]] = None,
    timeout: int = 35,
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    url = f"https://api.telegram.org/bot{bot_token}/{method}"
    data = json.dumps(payload or {}).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            parsed = json.loads(resp.read().decode("utf-8"))
            return (parsed if parsed.get("ok") else None), None
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="ignore")
        return None, f"HTTP {exc.code}: {err_body[:240]}"
    except Exception as exc:
        return None, str(exc)


def send_telegram_text(bot_token: str, chat_id: str, text: str) -> bool:
    res, _ = telegram_api_request(
        bot_token,
        "sendMessage",
        {"chat_id": str(chat_id), "text": text[:4000], "disable_web_page_preview": True},
        timeout=20,
    )
    return bool(res)


def send_telegram_video(bot_token: str, chat_id: str, video_path: Path, caption: str = "") -> bool:
    if not video_path.exists():
        return False
    size = video_path.stat().st_size
    if size <= 0 or size > TELEGRAM_MAX_VIDEO_BYTES:
        return False

    boundary = "----TGCartoonVideoBoundary92a1"
    fields = [("chat_id", str(chat_id)), ("supports_streaming", "true"), ("caption", caption[:1020])]
    body = bytearray()
    for fname, val in fields:
        body.extend(f'--{boundary}\r\nContent-Disposition: form-data; name="{fname}"\r\n\r\n{val}\r\n'.encode("utf-8"))
    body.extend(
        f'--{boundary}\r\nContent-Disposition: form-data; name="video"; filename="{video_path.name}"\r\n'
        f"Content-Type: video/mp4\r\n\r\n".encode("utf-8")
    )
    body.extend(video_path.read_bytes())
    body.extend(f"\r\n--{boundary}--\r\n".encode("utf-8"))

    req = urllib.request.Request(
        f"https://api.telegram.org/bot{bot_token}/sendVideo",
        data=bytes(body),
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    try:
        with urllib.request.urlopen(req, timeout=180) as resp:
            parsed = json.loads(resp.read().decode("utf-8"))
            return bool(parsed.get("ok"))
    except Exception:
        return False


def _run_cartoon_pipeline(
    topic: str,
    ratio: str,
    drive_out: Path,
    asset_root: Path,
    episode_num: int,
) -> Tuple[Path, Dict[str, Any]]:
    ts = time.strftime("%Y%m%d_%H%M%S")
    job_dir = REPO_ROOT / "output" / f"tg_{ts}"
    audio_dir = job_dir / "audio"
    job_dir.mkdir(parents=True, exist_ok=True)

    cfg = build_cartoon_story_config(topic, ratio=ratio, asset_root=asset_root, episode_num=episode_num)
    cfg_path = job_dir / "story_config.json"
    cfg_path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")

    subprocess.run([sys.executable, str(SRC_DIR / "tts_chatterbox_hindi.py"), str(cfg_path), str(audio_dir)], check=True)
    master_mp3 = job_dir / "master_story.mp3"
    subprocess.run([sys.executable, str(SRC_DIR / "audio_master.py"), str(audio_dir / "dialogue_raw.wav"), str(master_mp3)], check=True)

    out_mp4 = job_dir / f"cartoon_{ratio.replace(':', 'x')}_{ts}.mp4"
    subprocess.run([
        sys.executable, str(SRC_DIR / "animate_2d_studio.py"),
        str(cfg_path), str(master_mp3), str(out_mp4),
        str(audio_dir / "timeline.json"), str(audio_dir / "rms_30fps.json"),
        "--ratio", ratio,
    ], check=True)

    yt_meta = build_youtube_metadata(cfg)
    (job_dir / "youtube_metadata.json").write_text(json.dumps(yt_meta, indent=2, ensure_ascii=False), encoding="utf-8")

    drive_out.mkdir(parents=True, exist_ok=True)
    final_drive_mp4 = drive_out / out_mp4.name
    final_drive_mp4.write_bytes(out_mp4.read_bytes())
    (drive_out / f"youtube_metadata_{ts}.json").write_text(json.dumps(yt_meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return final_drive_mp4, yt_meta


def handle_message(
    text: str,
    chat_id: str,
    bot_token: str,
    asset_root: Path,
    drive_out: Path,
    state: Dict[str, Any],
) -> bool:
    """Handle one authorized Telegram command. Returns False if /stop was requested."""
    parsed = parse_telegram_command(text)
    cmd = parsed["command"]
    arg = parsed["arg"]
    ratio = parsed["ratio"]

    if cmd in ("/start", "/help"):
        send_telegram_text(
            bot_token,
            chat_id,
            "🎬 Colab 2D Cartoon Studio Bot Ready!\n\n"
            "Commands:\n"
            "• /status — GPU, VRAM, Drive asset count (out of 108) & state\n"
            "• /assets — Generate/resume 108-asset library on Colab GPU\n"
            "• /cartoon <topic or Hindi script> — Render 16:9 cartoon (add '9:16' or 'shorts' for Shorts)\n"
            "• /id — Show your Telegram Chat ID\n"
            "• /stop — Stop bot & unassign Colab GPU runtime",
        )
        return True

    if cmd == "/id":
        send_telegram_text(bot_token, chat_id, f"🪪 Your Telegram Chat ID: {chat_id}")
        return True

    if cmd == "/status":
        send_telegram_text(bot_token, chat_id, format_status_message(state["status"], state["job"], asset_root=asset_root))
        return True

    if cmd == "/assets":
        state["status"] = "busy"
        state["job"] = "building_assets"
        send_telegram_text(bot_token, chat_id, f"🎨 Starting/resuming 108-asset library build in {asset_root}...")
        try:
            subprocess.run(
                [sys.executable, str(SRC_DIR / "fetch_free_assets.py"), "--asset-root", str(asset_root)],
                check=True,
            )
            info = get_asset_library_status(asset_root=asset_root)
            send_telegram_text(bot_token, chat_id, f"✅ Asset Library Ready: {info['ready']}/{info['total']} assets validated in Google Drive!")
        except Exception as exc:
            send_telegram_text(bot_token, chat_id, f"❌ Asset generation failed: {exc}")
        finally:
            state["status"] = "idle"
            state["job"] = ""
        return True

    if cmd == "/cartoon":
        if not arg:
            send_telegram_text(bot_token, chat_id, "⚠️ Usage: /cartoon <topic or Hindi script> [9:16|shorts]")
            return True
        state["status"] = "busy"
        state["job"] = f"rendering {ratio}"
        state["episode_num"] += 1
        send_telegram_text(bot_token, chat_id, f"🎬 Rendering {ratio} Hindi 2D Cartoon for: {arg[:120]}...")
        try:
            mp4_path, yt_meta = _run_cartoon_pipeline(arg, ratio, drive_out, asset_root, state["episode_num"])
            sent = send_telegram_video(bot_token, chat_id, mp4_path, caption=yt_meta["title"])
            if not sent:
                send_telegram_text(
                    bot_token,
                    chat_id,
                    f"📦 Video >50 MB or upload skipped. Saved safely in Google Drive:\n{mp4_path}",
                )
            send_telegram_text(
                bot_token,
                chat_id,
                f"✅ Render Complete!\n"
                f"📌 Title: {yt_meta['title']}\n\n"
                f"📝 Description:\n{yt_meta['description'][:1500]}\n\n"
                f"🏷️ Tags: {yt_meta['tags_csv']}",
            )
        except Exception as exc:
            send_telegram_text(bot_token, chat_id, f"❌ Cartoon render failed: {exc}")
        finally:
            state["status"] = "idle"
            state["job"] = ""
        return True

    if cmd == "/stop":
        send_telegram_text(bot_token, chat_id, "🛑 Stopping Colab 2D Cartoon Studio bot and releasing GPU runtime...")
        return False

    send_telegram_text(bot_token, chat_id, "ℹ️ Unknown command. Send /help for /status, /assets, /cartoon, or /stop.")
    return True


def run_polling_bot(
    poll_timeout: int = 25,
    unassign_on_stop: bool = True,
    max_polls: Optional[int] = None,
) -> None:
    token, allowed_ids = load_telegram_credentials()
    if not token:
        raise RuntimeError("Telegram bot token missing. Set CARTOON_TELEGRAM_BOT_TOKEN or TELEGRAM_BOT_TOKEN in Colab Secrets / .env.")
    if not allowed_ids:
        raise RuntimeError("Authorized chat ID missing. Set TELEGRAM_CHAT_ID in Colab Secrets / .env.")

    asset_root = resolve_asset_root()
    drive_out = Path("/content/drive/MyDrive/Colab_2D_Cartoon_Studio/outputs")
    if not drive_out.parent.exists():
        drive_out = REPO_ROOT / "output"

    state: Dict[str, Any] = {"status": "idle", "job": "", "episode_num": 1}

    for cid in allowed_ids:
        send_telegram_text(token, cid, "✅ Colab 2D Cartoon Studio Bot Connected!\n" + format_status_message(asset_root=asset_root))

    offset = 0
    polls = 0
    running = True
    print(f"[TG-BOT] Polling started for {len(allowed_ids)} authorized chat(s)...")
    while running:
        if max_polls is not None and polls >= max_polls:
            break
        polls += 1
        data, err = telegram_api_request(
            token,
            "getUpdates",
            {"offset": offset, "timeout": poll_timeout, "allowed_updates": ["message"]},
            timeout=poll_timeout + 10,
        )
        if err and "409" in err:
            raise RuntimeError(
                "Telegram HTTP 409 Conflict: This bot token already has an active webhook (e.g. @aivideoenginebot Cloudflare Worker). "
                "Use a dedicated CARTOON_TELEGRAM_BOT_TOKEN in Colab Secrets so the documentary webhook stays undisturbed."
            )
        if not data:
            time.sleep(2)
            continue

        for upd in data.get("result", []):
            offset = max(offset, int(upd.get("update_id", 0)) + 1)
            msg = upd.get("message") or {}
            chat_id = str((msg.get("chat") or {}).get("id") or "")
            text = str(msg.get("text") or "").strip()
            if not chat_id or not text or chat_id not in allowed_ids:
                continue
            running = handle_message(text, chat_id, token, asset_root, drive_out, state)
            if not running:
                break

    if not running and unassign_on_stop:
        try:
            from google.colab import runtime  # type: ignore
            print("[TG-BOT] Unassigning Colab runtime to save compute units...")
            runtime.unassign()
        except Exception:
            pass


def run_colab_bridge(port: int = 8787) -> None:
    """Expose local HTTP bridge (/health, /assets, /render) for Cloudflare Worker tunnel with zero Telegram 409 conflict."""
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    token, allowed_ids = load_telegram_credentials()
    asset_root = resolve_asset_root()
    drive_out = Path("/content/drive/MyDrive/Colab_2D_Cartoon_Studio/outputs")
    if not drive_out.parent.exists():
        drive_out = REPO_ROOT / "output"
    bridge_secret = os.environ.get("WEBHOOK_SECRET") or os.environ.get("COLAB_BRIDGE_SECRET") or ""
    state: Dict[str, Any] = {"status": "idle", "job": "", "episode_num": 1}

    class BridgeHandler(BaseHTTPRequestHandler):
        def _json(self, code: int, obj: Dict[str, Any]):
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            if self.path.startswith("/health"):
                gpu = get_gpu_status()
                assets = get_asset_library_status(asset_root=asset_root)
                self._json(200, {
                    "ok": True,
                    "state": state["status"],
                    "gpu": f"{gpu['name']} ({gpu['vram_gb']} GB)" if gpu["available"] else "CPU",
                    "assets_ready": assets["ready"],
                })
                return
            self._json(404, {"ok": False})

        def do_POST(self):
            if bridge_secret and self.headers.get("X-Bridge-Secret", "") != bridge_secret:
                self._json(403, {"ok": False, "error": "Forbidden"})
                return
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8") or "{}") if length else {}
            cid = str(body.get("chat_id") or (sorted(allowed_ids)[0] if allowed_ids else ""))

            if self.path.startswith("/assets"):
                def _job_assets():
                    handle_message("/assets", cid, token, asset_root, drive_out, state)
                threading.Thread(target=_job_assets, daemon=True).start()
                self._json(200, {"ok": True, "queued": "assets"})
                return

            if self.path.startswith("/render"):
                topic = str(body.get("topic") or "राजू कुम्हार और सुनहरी लालटेन")
                ratio = "9:16" if body.get("ratio") == "9:16" else "16:9"
                def _job_render():
                    cmd = f"/cartoon {topic}" + (" 9:16" if ratio == "9:16" else "")
                    handle_message(cmd, cid, token, asset_root, drive_out, state)
                threading.Thread(target=_job_render, daemon=True).start()
                self._json(200, {"ok": True, "queued": "render"})
                return

            self._json(404, {"ok": False})

        def log_message(self, *args):
            pass

    print(f"[TG-BRIDGE] Listening on http://127.0.0.1:{port} (ready for Cloudflare Tunnel)")
    HTTPServer(("127.0.0.1", port), BridgeHandler).serve_forever()


def main():
    parser = argparse.ArgumentParser(description="Telegram Remote Control Bot for Colab 2D Cartoon Studio")
    parser.add_argument("--no-unassign", action="store_true", help="Do not call google.colab.runtime.unassign() on /stop")
    parser.add_argument("--max-polls", type=int, default=None, help="Optional max poll iterations (for testing)")
    parser.add_argument("--bridge-port", type=int, default=None, help="Run HTTP bridge for Cloudflare Worker instead of Telegram polling")
    args = parser.parse_args()
    if args.bridge_port:
        run_colab_bridge(port=args.bridge_port)
    else:
        run_polling_bot(unassign_on_stop=not args.no_unassign, max_polls=args.max_polls)


if __name__ == "__main__":
    main()
