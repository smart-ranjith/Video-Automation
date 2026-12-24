#!/usr/bin/env python3
"""keyword_engine.py – Live High-Demand YouTube Keyword & Suggested-Topic Miner.

Uses YouTube's public autocomplete API (zero API key required) to fetch real
high-demand queries viewers actively search right now, and injects them
cleanly (no spam/keyword stuffing) into:
  1. Script generation prompts (so spoken audio + title match real search demand)
  2. Video description (first 150 chars + natural Related Topics line)
  3. YouTube Video Tags (<= 12 clean, high-intent tags)

CLI test:
    python tools/keyword_engine.py
"""
import json
import re
import requests

STOP = {
    "the", "a", "an", "of", "for", "to", "in", "on", "and", "or", "is", "are", "was",
    "were", "with", "your", "you", "my", "this", "that", "it", "how", "what", "why",
    "shorts", "inside", "before", "after", "minute", "minutes", "second", "seconds",
    "until", "under", "above", "through", "against", "time", "survive", "escape",
    "cracks", "hours", "hour", "way", "out",
}

NOISE_TOKENS = {
    "dhruv", "rathee", "mrbeast", "professor", "podcast", "movie", "trailer", "song",
    "music", "bgm", "ringtone", "whatsapp", "status", "minecraft", "gta", "roblox",
    "fortnite", "pubg", "free", "download", "reaction", "hindi", "tamil", "telugu",
    "urdu", "malayalam", "anime", "cartoon", "audiobook", "asmr", "haunted",
    "haven", "havens", "tolkien", "hobbit", "lord", "rings", "wiki", "lyrics",
}

NICHE_SEEDS = {
    "true_survival": [
        "impossible survival story",
        "true survival stories shorts",
        "scary rescue story",
        "trapped underground rescue",
    ],
    "dark_psychology": [
        "dark psychology facts",
        "psychology tricks shorts",
        "brain illusion explained",
        "human psychology manipulation",
    ],
    "chilling_mysteries": [
        "unsolved ocean mystery",
        "unexplained mysteries true story",
        "deep sea discovery scary",
        "real unsolved disappearances",
    ],
    "forbidden_secrets": [
        "forbidden places on earth",
        "classified history secrets",
        "hidden underground vault",
        "secret government bunker",
    ],
}


def fetch_youtube_suggest(query: str, max_results: int = 8, timeout: float = 5.0) -> list[str]:
    """Query YouTube's live search autocomplete endpoint for high-demand phrases."""
    q = re.sub(r"\s+", " ", (query or "").strip())
    if len(q) < 2:
        return []
    try:
        r = requests.get(
            "https://suggestqueries.google.com/complete/search",
            params={"client": "firefox", "ds": "yt", "q": q},
            timeout=timeout,
        )
        if r.status_code == 200:
            data = r.json()
            if isinstance(data, list) and len(data) >= 2 and isinstance(data[1], list):
                out = []
                for item in data[1]:
                    s = re.sub(r"\s+", " ", str(item)).strip()
                    w_tokens = re.findall(r"[a-zA-Z0-9]+", s.lower())
                    if (
                        3 <= len(s) <= 48
                        and 2 <= len(w_tokens) <= 5
                        and not any(nt in w_tokens for nt in NOISE_TOKENS)
                    ):
                        out.append(s)
                return out[:max_results]
    except Exception:
        pass
    return []


def get_niche_high_demand_keywords(
    archetype_id: str | None = None,
    seed_topics: list[str] | None = None,
    max_keywords: int = 12,
) -> list[str]:
    """Collect live high-demand YouTube search queries for the active niche & top winners."""
    seeds = list(NICHE_SEEDS.get(archetype_id or "", NICHE_SEEDS["chilling_mysteries"]))

    # Also mine 1-2 seeds from recent top-performing titles
    for raw_t in (seed_topics or [])[:2]:
        clean = re.sub(r"\([^)]*\)", "", str(raw_t)).replace("#Shorts", "").replace("#shorts", "")
        tokens = [w for w in re.findall(r"[a-zA-Z]{3,}", clean.lower()) if w not in STOP]
        if len(tokens) >= 2:
            seeds.append(" ".join(tokens[:2]))

    collected = []
    seen = set()
    for s in seeds[:5]:
        suggestions = fetch_youtube_suggest(s, max_results=5)
        for kw in ([s] + suggestions):
            k = kw.lower()
            if k not in seen:
                seen.add(k)
                collected.append(kw)
                if len(collected) >= max_keywords:
                    return collected
    return collected[:max_keywords]


def extract_core_subject_phrase(title: str, seo_tags: list[str] | None = None) -> str:
    """Pull a crisp 2-3 word searchable topic phrase from the video title or primary SEO tag."""
    clean_title = re.sub(r"#shorts?\b", "", (title or ""), flags=re.I)
    tokens = [w for w in re.findall(r"[a-zA-Z]{3,}", clean_title.lower()) if w not in STOP]
    if len(tokens) >= 2:
        return " ".join(tokens[:3])
    if seo_tags:
        return str(seo_tags[0]).strip()
    return "unexplained mystery"


def enrich_content_keywords(
    content: dict,
    archetype_id: str | None = None,
    channel_tags: list[str] | None = None,
) -> list[str]:
    """Mine live YouTube Suggest keywords matched to this exact video and enrich content metadata."""
    title = (content.get("title") or "").strip()
    existing_seo = [str(t).strip() for t in (content.get("seo_tags") or []) if str(t).strip()]
    core_phrase = extract_core_subject_phrase(title, existing_seo)

    # Query YouTube Suggest using both the exact subject and "subject + shorts / story"
    live_queries = []
    for seed in (core_phrase, f"{core_phrase} story", existing_seo[0] if existing_seo else ""):
        if seed:
            live_queries.extend(fetch_youtube_suggest(seed, max_results=6))

    # Merge: LLM primary tags -> live YouTube Suggest high-demand phrases -> niche/channel tags
    merged = []
    seen = set()
    for candidate in (existing_seo + live_queries + (channel_tags or [])):
        clean = re.sub(r"[#<>]", "", str(candidate)).strip()
        clean = re.sub(r"\s+", " ", clean)
        if not (3 <= len(clean) <= 50):
            continue
        key = clean.lower()
        if key not in seen:
            seen.add(key)
            merged.append(clean)

    top_demand = [q for q in live_queries if q.lower() not in {t.lower() for t in existing_seo[:2]}][:5]
    if not top_demand:
        top_demand = merged[:4]

    content["_high_demand_keywords"] = top_demand
    content["seo_tags"] = merged[:14]

    print(f"🔎 Live High-Demand Keywords ({len(top_demand)} matched for '{core_phrase}'): {', '.join(top_demand[:5])}")
    return top_demand


if __name__ == "__main__":
    niche_kws = get_niche_high_demand_keywords("true_survival")
    print("Niche High-Demand Queries:", json.dumps(niche_kws, indent=2))
    sample = {
        "title": "4-Minute Frozen Lake Helicopter Crash Rescue #Shorts",
        "seo_tags": ["helicopter crash survival", "frozen lake rescue"],
        "description": "Four minutes submerged under freezing ice after a catastrophic helicopter crash.",
    }
    enrich_content_keywords(sample, archetype_id="true_survival")
    print("Enriched seo_tags:", sample["seo_tags"])
