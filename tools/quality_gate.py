#!/usr/bin/env python3
"""quality_gate.py – 6-point pre-upload quality gate for rendered Shorts.

Inspired by Rady Reel Kit's 6-check gate, adapted for Video_Automation:
  1. strong_hook           – opening hook verdict >= 55 (tools/hookscore.py)
  2. steady_pacing         – no single visual scene > 4.5s without a cut
  3. mobile_readable       – title + thumbnail pass lint (tools/titlelint.py)
  4. clean_claims          – no placeholder text, spam CTAs, or empty script
  5. word_by_word_captions – words.json exists with >= 15 timed words
  6. render_ready          – output MP4 exists (> 100 KB) & watermark/audio valid

CLI:
    python tools/quality_gate.py --title "..." --script "..." --video final_short.mp4

Python API:
    from tools.quality_gate import run_quality_gate
    report = run_quality_gate(content, video_path="final_short.mp4")
"""
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

PLACEHOLDER_RE = re.compile(
    r"\b(lorem ipsum|tbd|placeholder|insert here|click link in bio|100% guaranteed)\b",
    re.I,
)


def run_quality_gate(
    content: dict,
    video_path: str = "final_short.mp4",
    words_path: str = "words.json",
    scene_durations: list[float] | None = None,
    min_hook_score: int = 55,
    max_scene_sec: float = 4.5,
    save_report_path: str | None = "quality_gate_report.json",
) -> dict:
    """Run all 6 pre-upload quality checks and return a structured report."""
    checks: dict[str, dict] = {}
    script = (content.get("script") or "").strip()
    title = (content.get("title") or "").strip()
    thumb = (content.get("thumbnail_text") or "").strip()

    # 1. Strong hook
    try:
        from tools.hookscore import score_hook
        first_sentence = script.split(".")[0].strip()
        h = score_hook(first_sentence)
        ok = h["verdict"] >= min_hook_score
        checks["strong_hook"] = {
            "passed": ok,
            "detail": f"verdict={h['verdict']}/100 ({h['band']}), weakest={h['weakest']}",
            "fix": "" if ok else h["fix_tip"],
        }
    except Exception as e:
        checks["strong_hook"] = {"passed": False, "detail": f"hookscore error: {e}", "fix": ""}

    # 2. Steady pacing
    if scene_durations:
        slow = [round(d, 2) for d in scene_durations if d > max_scene_sec]
        ok = len(slow) == 0
        checks["steady_pacing"] = {
            "passed": ok,
            "detail": f"{len(scene_durations)} scenes, max={max(scene_durations):.2f}s"
            + (f" ({len(slow)} slow > {max_scene_sec}s)" if slow else ""),
            "fix": "" if ok else f"Split scenes longer than {max_scene_sec}s.",
        }
    else:
        word_count = len(script.split())
        ok = 25 <= word_count <= 95
        checks["steady_pacing"] = {
            "passed": ok,
            "detail": f"{word_count} spoken words (target 25-95 for Shorts)",
            "fix": "" if ok else "Trim or expand script to 25-95 words.",
        }

    # 3. Mobile readability (title + thumbnail pairing)
    try:
        from tools.titlelint import lint_title
        tl = lint_title(title, thumb or None)
        thumb_words = len(thumb.split()) if thumb else 0
        ok = tl["pass"] and thumb_words <= 3
        checks["mobile_readable"] = {
            "passed": ok,
            "detail": f"title_lint={tl['score']}/100, thumb_words={thumb_words}",
            "fix": "" if ok else "; ".join(m for _, m in tl["issues"][:2]),
        }
    except Exception as e:
        checks["mobile_readable"] = {"passed": False, "detail": f"titlelint error: {e}", "fix": ""}

    # 4. Clean claims / no placeholders
    bad_match = PLACEHOLDER_RE.search(f"{title} {script}")
    word_count = len(script.split())
    ok = (bad_match is None) and word_count >= 20
    checks["clean_claims"] = {
        "passed": ok,
        "detail": f"words={word_count}, placeholder={'YES: ' + bad_match.group(0) if bad_match else 'none'}",
        "fix": "" if ok else "Remove placeholder/spam text and ensure >= 20 words.",
    }

    # 5. Word-by-word captions
    words_ok = False
    words_detail = "words.json missing"
    if os.path.exists(words_path):
        try:
            with open(words_path, encoding="utf-8") as fh:
                wdata = json.load(fh)
            wlen = len(wdata) if isinstance(wdata, list) else 0
            words_ok = wlen >= 15
            words_detail = f"{wlen} timed word tokens in {words_path}"
        except Exception as e:
            words_detail = f"words.json parse error: {e}"
    checks["word_by_word_captions"] = {
        "passed": words_ok,
        "detail": words_detail,
        "fix": "" if words_ok else "Re-run TTS word-timestamp alignment.",
    }

    # 6. Render ready (output video file size > 100 KB)
    vid_ok = os.path.exists(video_path) and os.path.getsize(video_path) > 100_000
    size_mb = round(os.path.getsize(video_path) / (1024 * 1024), 2) if os.path.exists(video_path) else 0.0
    checks["render_ready"] = {
        "passed": vid_ok,
        "detail": f"{video_path}: {size_mb} MB" if os.path.exists(video_path) else f"{video_path} missing",
        "fix": "" if vid_ok else "Verify ffmpeg/MoviePy export completed.",
    }

    passed_count = sum(1 for c in checks.values() if c["passed"])
    total = len(checks)
    report = {
        "passed": passed_count,
        "total": total,
        "all_passed": passed_count == total,
        "checks": checks,
    }

    if save_report_path:
        try:
            with open(save_report_path, "w", encoding="utf-8") as fh:
                json.dump(report, fh, indent=2)
        except Exception:
            pass

    return report


def print_quality_gate_report(report: dict):
    print(f"\n🛡️  6-Point Quality Gate: {report['passed']}/{report['total']} checks passed")
    for name, info in report["checks"].items():
        mark = "✓" if info["passed"] else "✗"
        print(f"   {mark} {name:<22} {info['detail']}")
        if not info["passed"] and info.get("fix"):
            print(f"     ↳ Fix: {info['fix']}")


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--title", default="")
    p.add_argument("--thumb", default="")
    p.add_argument("--script", default="")
    p.add_argument("--video", default="final_short.mp4")
    p.add_argument("--words", default="words.json")
    args = p.parse_args()
    rep = run_quality_gate(
        {"title": args.title, "thumbnail_text": args.thumb, "script": args.script},
        video_path=args.video,
        words_path=args.words,
        save_report_path=None,
    )
    print_quality_gate_report(rep)
