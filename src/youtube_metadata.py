#!/usr/bin/env python3
"""Generate YouTube-safe Hindi/Hinglish metadata (title, description, 10-15 hashtags, <=500-char tags)."""

import json
import sys
from pathlib import Path
from typing import Any, Dict, List


def build_youtube_metadata(cfg: Dict[str, Any]) -> Dict[str, Any]:
    title_raw = cfg.get("project_name", "hindi_kahani").replace("_", " ").title()
    scenes = cfg.get("scenes", [])
    opening = scenes[0]["lines"][0]["text"] if scenes and scenes[0].get("lines") else "एक प्रेरणादायक हिन्दी कहानी।"
    ending = scenes[-1]["lines"][-1]["text"] if scenes and scenes[-1].get("lines") else "सच्ची मेहनत की हमेशा जीत होती है।"

    title = f"{title_raw} | Hindi Kahani | Moral Story in Hindi"
    hashtags: List[str] = [
        "#HindiKahani", "#HindiStories", "#MoralStories", "#Kahaniya",
        "#HindiCartoon", "#BedtimeStories", "#DesiKahani", "#VillageStory",
        "#2DAnimation", "#KahaniSuno", "#HindiMoralStory", "#StoryTimeHindi",
    ]
    description = (
        f"{title}\n\n"
        f"{opening}\n"
        f"{ending}\n\n"
        "अगर आपको यह कहानी पसंद आई तो वीडियो को Like और चैनल को Subscribe जरूर करें!\n\n"
        + " ".join(hashtags)
    )

    candidate_tags = [
        "hindi kahani", "hindi stories", "moral story in hindi", "hindi cartoon story",
        "village story hindi", "bedtime hindi kahani", "jadui ghada", "hindi moral kahaniya",
        "2d cartoon hindi", "desi kahaniya", "inspiring hindi story", "new hindi kahani",
    ]
    tags_str = ""
    accepted_tags: List[str] = []
    for t in candidate_tags:
        nxt = f"{tags_str}, {t}" if tags_str else t
        if len(nxt) <= 500:
            tags_str = nxt
            accepted_tags.append(t)

    return {
        "title": title[:100],
        "description": description,
        "hashtags": hashtags[:15],
        "tags": accepted_tags,
        "tags_csv": tags_str,
        "tags_length": len(tags_str),
    }


def main():
    if len(sys.argv) < 3:
        print("Usage: python3 src/youtube_metadata.py configs/story_config.json output/youtube_metadata.json")
        sys.exit(1)
    cfg = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    meta = build_youtube_metadata(cfg)
    out = Path(sys.argv[2])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[YT] Saved YouTube metadata ({meta['tags_length']} tag chars, {len(meta['hashtags'])} hashtags) -> {out}")


if __name__ == "__main__":
    main()
