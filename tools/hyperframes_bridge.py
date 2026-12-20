#!/usr/bin/env python3
"""hyperframes_bridge.py – Hybrid HyperFrames HTML/CSS/GSAP scene renderer.

Renders broadcast-grade 1080x1920 motion-graphic scenes (Counter, Bar Chart,
Before-vs-After, Editorial Quote) using HeyGen HyperFrames + GSAP, so they can
drop cleanly into MoviePy's B-roll timeline in generator.py.

Automatically checks for Node/HyperFrames + FFmpeg/FFprobe + Chrome and falls
back cleanly (returns None / False) if any runtime dependency is unavailable,
so automated daily uploads are never blocked.
"""
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SCENES_DIR = os.path.join(ROOT, "hyperframes_scenes")
TEMPLATE_HTML = os.path.join(SCENES_DIR, "index.html")
VENDOR_DIR = os.path.join(SCENES_DIR, "vendor")


def _find_hyperframes_cmd() -> list[str] | None:
    """Locate the local hyperframes CLI binary (preferred) or npx fallback."""
    bin_dir = os.path.join(SCENES_DIR, "node_modules", ".bin")
    candidates = [
        os.path.join(bin_dir, "hyperframes.cmd" if os.name == "nt" else "hyperframes"),
        shutil.which("hyperframes"),
    ]
    for c in candidates:
        if c and os.path.exists(c):
            return [c]
    npx_path = shutil.which("npx")
    if npx_path and os.path.exists(os.path.join(SCENES_DIR, "node_modules", "hyperframes")):
        return [npx_path, "--yes", "hyperframes"]
    return None


def _resolve_ffmpeg_env() -> tuple[dict, bool]:
    """Build subprocess env with FFmpeg/FFprobe paths if discoverable."""
    env = os.environ.copy()
    ffmpeg = env.get("HYPERFRAMES_FFMPEG_PATH") or shutil.which("ffmpeg")
    ffprobe = env.get("HYPERFRAMES_FFPROBE_PATH") or shutil.which("ffprobe")

    if not ffmpeg:
        sibling = os.path.join(ROOT, "youtube-automation-agent", "node_modules", "ffmpeg-static",
                               "ffmpeg.exe" if os.name == "nt" else "ffmpeg")
        if os.path.exists(sibling):
            ffmpeg = sibling
    if ffmpeg:
        env["HYPERFRAMES_FFMPEG_PATH"] = ffmpeg
    if ffprobe:
        env["HYPERFRAMES_FFPROBE_PATH"] = ffprobe

    return env, bool(ffmpeg and ffprobe)


def is_hyperframes_ready() -> tuple[bool, str]:
    """Check whether HyperFrames CLI + FFmpeg + FFprobe are available."""
    if not os.path.exists(TEMPLATE_HTML):
        return False, f"Template missing: {TEMPLATE_HTML}"
    cmd = _find_hyperframes_cmd()
    if not cmd:
        return False, "HyperFrames CLI not installed (run npm install inside hyperframes_scenes/)"
    _, has_media = _resolve_ffmpeg_env()
    if not has_media:
        return False, "FFmpeg and FFprobe must both be installed/on PATH for HyperFrames render"
    return True, f"Ready ({cmd[0]})"


def _map_theme(brief=None) -> str:
    palette = (getattr(brief, "color_palette", "") or "").lower() if brief else ""
    if "sepia" in palette or "gold" in palette or "earth" in palette:
        return "sepia"
    if "crimson" in palette or "red" in palette or "blood" in palette:
        return "crimson"
    return "neon"


def extract_motion_payload_from_content(content: dict, brief=None) -> dict:
    """Derive the highest-impact HyperFrames scene spec from script & metadata."""
    explicit = content.get("motion_card")
    if isinstance(explicit, dict) and explicit.get("card_type"):
        return explicit

    theme = _map_theme(brief)
    script = (content.get("script") or "").strip()
    title = (content.get("title") or "").replace("#Shorts", "").replace("#shorts", "").strip()
    series_badge = (content.get("_series_badge") or "CINE-MIND FILE").strip()
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", script) if s.strip()]

    # 1. Look for a strong concrete numeric statistic for an animated Counter card
    stat_re = re.compile(
        r"(\$?\d[\d,]*(?:\.\d+)?)\s*(%|percent|km|meters?|metres?|miles?|seconds?|minutes?|hours?|years?|million|billion|db|decibels|°[cf])?",
        re.I,
    )
    best_stat = None
    best_sentence = ""
    for sent in sentences[:6]:
        for m in stat_re.finditer(sent):
            raw_num = m.group(1).replace("$", "").replace(",", "")
            try:
                val = float(raw_num)
            except ValueError:
                continue
            if val <= 1 or (1900 <= val <= 2030 and not m.group(2)):
                continue  # skip plain calendar years like 1998 as counter targets
            unit = (m.group(2) or "").strip()
            suffix = "%" if unit.lower() == "percent" else (f" {unit}" if unit and not unit.startswith("%") else unit)
            if m.group(1).startswith("$"):
                suffix = f"M{suffix}" if "million" in sent.lower() and "m" not in suffix.lower() else suffix
            best_stat = (val, suffix)
            best_sentence = sent
            break
        if best_stat:
            break

    if best_stat:
        val, suffix = best_stat
        return {
            "card_type": "counter",
            "theme": theme,
            "label": "VERIFIED ANOMALY",
            "target": val,
            "suffix": suffix,
            "subtext": best_sentence[:92],
            "series_badge": series_badge,
        }

    # 2. Check for contrast/reveal sentences -> Before vs After split card
    if len(sentences) >= 2:
        for idx, s in enumerate(sentences[1:], start=1):
            if re.search(r"\b(actually|truth|instead|wrong|but in reality|nobody knew)\b", s, re.I):
                return {
                    "card_type": "before_vs_after",
                    "theme": theme,
                    "label": "DOCUMENTED SHIFT",
                    "before_text": sentences[idx - 1][:56],
                    "after_text": s[:56],
                    "series_badge": series_badge,
                }

    # 3. Fallback: bold editorial Quote / Hook card highlighting a peak line
    peak_line = sentences[min(1, len(sentences) - 1)] if sentences else title
    return {
        "card_type": "quote",
        "theme": theme,
        "label": "CASE EVIDENCE",
        "headline": (title or peak_line)[:74],
        "subtext": peak_line[:88] if peak_line != title else "",
        "series_badge": series_badge,
    }


def render_hyperframes_scene(
    output_path: str,
    duration: float = 2.6,
    variables: dict | None = None,
    fps: int = 24,
    timeout_sec: int = 120,
) -> bool:
    """Render hyperframes_scenes/index.html to an MP4 clip with exact duration & variables."""
    ready, msg = is_hyperframes_ready()
    if not ready:
        print(f"ℹ️ HyperFrames skipped: {msg}")
        return False

    cmd_base = _find_hyperframes_cmd()
    env, _ = _resolve_ffmpeg_env()
    dur = max(0.8, round(float(duration), 2))
    vars_dict = variables or {}

    build_dir = tempfile.mkdtemp(prefix="hf_scene_")
    try:
        with open(TEMPLATE_HTML, encoding="utf-8") as fh:
            html_src = fh.read()
        # Synchronize composition duration to exact MoviePy clip slot duration
        html_src = re.sub(
            r'data-duration="[0-9.]+"',
            f'data-duration="{dur}"',
            html_src,
            count=1,
        )
        html_out = os.path.join(build_dir, "index.html")
        with open(html_out, "w", encoding="utf-8") as fh:
            fh.write(html_src)

        if os.path.exists(VENDOR_DIR):
            shutil.copytree(VENDOR_DIR, os.path.join(build_dir, "vendor"), dirs_exist_ok=True)

        vars_path = os.path.join(build_dir, "vars.json")
        with open(vars_path, "w", encoding="utf-8") as fh:
            json.dump(vars_dict, fh)

        abs_out = os.path.abspath(output_path)
        os.makedirs(os.path.dirname(abs_out) or ".", exist_ok=True)

        cmd = cmd_base + [
            "render",
            "-c",
            html_out,
            "--variables-file",
            vars_path,
            "--fps",
            str(int(fps)),
            "--quality",
            "looks",
            "--no-browser-gpu",
            "--quiet",
            "-o",
            abs_out,
        ]
        proc = subprocess.run(
            cmd,
            cwd=SCENES_DIR,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
        )
        if proc.returncode == 0 and os.path.exists(abs_out) and os.path.getsize(abs_out) > 10_000:
            return True
        err_tail = (proc.stderr or proc.stdout or "").strip()[-300:]
        print(f"⚠️ HyperFrames render exited {proc.returncode}: {err_tail}")
        return False
    except Exception as e:
        print(f"⚠️ HyperFrames render error: {e}")
        return False
    finally:
        shutil.rmtree(build_dir, ignore_errors=True)


def maybe_render_hybrid_scene(
    content: dict,
    brief=None,
    out_path: str = "media/clip_hf_0.mp4",
    duration: float = 2.6,
    fps: int = 24,
) -> str | None:
    """High-level entry point for generator.py: renders 1 HyperFrames scene clip or returns None."""
    payload = extract_motion_payload_from_content(content, brief=brief)
    print(f"🎞️ HyperFrames Hybrid Card: type='{payload.get('card_type')}', theme='{payload.get('theme')}'...")
    ok = render_hyperframes_scene(
        output_path=out_path,
        duration=duration,
        variables=payload,
        fps=fps,
    )
    if ok:
        print(f"   ✅ HyperFrames rendered {out_path} ({os.path.getsize(out_path) // 1024} KB)")
        return out_path
    return None


if __name__ == "__main__":
    ready, info = is_hyperframes_ready()
    print("HyperFrames ready:", ready, "|", info)
    sample = extract_motion_payload_from_content({
        "title": "97% of the Ocean Floor Remains Unmapped #Shorts",
        "script": "Over 97% of Earth's deep ocean floor has never been mapped in high resolution. Scientists only noticed the acoustic signal at 10,900 meters.",
        "_series_badge": "DARK CASE #99",
    })
    print("Extracted payload:", json.dumps(sample, indent=2))
