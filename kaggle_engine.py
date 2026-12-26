"""Kaggle GPU LTX-Video integration for Video_Automation.

Runs Lightricks/LTX-Video-0.9.5 (9:16 vertical, bfloat16, 256x256 VAE tiling)
on Kaggle's free GPU T4 x2 via the Kaggle Python SDK, with support for local
pre-rendered drop-in clips under ``kaggle_clips/``.
"""

import base64
import io
import json
import logging
import os
import re
import shutil
import tempfile
import time
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from PIL import Image

logger = logging.getLogger("kaggle_engine")

DEFAULT_KERNEL_SLUG = "videofactory-ltx-worker"
DEFAULT_KERNEL_TITLE = "VideoFactory LTX Worker"
DEFAULT_SCENE_INDICES = (0, 3)

NEGATIVE_PROMPT = (
    "worst quality, inconsistent motion, morphing, warping, melting, disfigured, deformed, "
    "extra limbs, extra heads, blurred face, jittery, motion smear, double exposure, ghosting, "
    "artifacts, color banding, streaks, overexposed"
)

_WORKER_SCRIPT_TEMPLATE = '''import base64
import gc
import inspect
import io
import os
import subprocess
import sys
import time

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

subprocess.run(["nvidia-smi"], check=False)
subprocess.check_call([
    sys.executable, "-m", "pip", "install", "-q", "--no-cache-dir", "-U",
    "git+https://github.com/huggingface/diffusers.git",
    "transformers", "accelerate", "sentencepiece", "protobuf", "imageio[ffmpeg]",
])

import numpy as np
import torch
from PIL import Image
from diffusers import LTXImageToVideoPipeline
from diffusers.utils import export_to_video

OUTPUT_DIR = "/kaggle/working"
os.makedirs(OUTPUT_DIR, exist_ok=True)

MODEL_ID = "Lightricks/LTX-Video-0.9.5"
PRIMARY_W, PRIMARY_H = __PRIMARY_W__, __PRIMARY_H__
FALLBACK_W, FALLBACK_H = 384, 576
EXPORT_SCALE = 2
NUM_FRAMES = __NUM_FRAMES__
NUM_STEPS = __NUM_STEPS__
GUIDANCE = __GUIDANCE__
NEGATIVE_PROMPT = __NEGATIVE_PROMPT_JSON__
SCENES = __SCENES_JSON__


def to_pil(frame):
    if isinstance(frame, Image.Image):
        return frame.convert("RGB")
    if torch.is_tensor(frame):
        frame = frame.detach().cpu().float().numpy()
    arr = np.asarray(frame)
    if arr.dtype != np.uint8:
        arr = (np.clip(arr, 0, 1) * 255.0).round().astype(np.uint8)
    return Image.fromarray(arr).convert("RGB")


def check_frames(frames, label):
    arr = np.stack([np.asarray(to_pil(f), dtype=np.float32) for f in frames])
    mean_val = float(arr.mean())
    std_val = float(arr.std())
    clipped_pct = float(((arr <= 1.0) | (arr >= 254.0)).mean() * 100.0)
    frame_diff = float(np.abs(arr[1:] - arr[:-1]).mean()) if len(arr) > 1 else 0.0
    print(
        f"[{label}] shape={arr.shape}, mean={mean_val:.2f}, std={std_val:.2f}, "
        f"clipped={clipped_pct:.1f}%, motion_diff={frame_diff:.2f}"
    )
    if std_val < 5.0:
        raise RuntimeError(f"[{label}] Degenerate flat/black output detected (std={std_val:.2f})")


print(f"Loading {MODEL_ID} in bfloat16...")
pipe = LTXImageToVideoPipeline.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.bfloat16,
    low_cpu_mem_usage=True,
)

print(f"Encoding {len(SCENES)} scene prompt(s) on CUDA...")
pipe.text_encoder.to("cuda")
encoded_prompts = []
with torch.no_grad():
    for scene in SCENES:
        pe, pam, npe, npam = pipe.encode_prompt(
            prompt=scene["prompt"],
            negative_prompt=NEGATIVE_PROMPT,
            do_classifier_free_guidance=True,
            num_videos_per_prompt=1,
            device=torch.device("cuda"),
            dtype=torch.bfloat16,
        )
        encoded_prompts.append((pe, pam, npe, npam))

pipe.text_encoder.to("cpu")
del pipe.text_encoder
pipe.text_encoder = None
gc.collect()
torch.cuda.empty_cache()

pipe.enable_model_cpu_offload()
if hasattr(pipe, "vae") and hasattr(pipe.vae, "enable_tiling"):
    pipe.vae.enable_tiling()
    if getattr(pipe.vae, "tile_sample_min_height", 0) > 256:
        pipe.vae.tile_sample_min_height = 256
    if getattr(pipe.vae, "tile_sample_min_width", 0) > 256:
        pipe.vae.tile_sample_min_width = 256
    if getattr(pipe.vae, "tile_sample_stride_height", 0) >= 256:
        pipe.vae.tile_sample_stride_height = 192
    if getattr(pipe.vae, "tile_sample_stride_width", 0) >= 256:
        pipe.vae.tile_sample_stride_width = 192

sig_params = set(inspect.signature(pipe.__call__).parameters.keys())
extra_kwargs = {}
if "decode_timestep" in sig_params:
    extra_kwargs["decode_timestep"] = 0.05
if "decode_noise_scale" in sig_params:
    extra_kwargs["decode_noise_scale"] = 0.025
if "frame_rate" in sig_params:
    extra_kwargs["frame_rate"] = 24


def run_once(img, pe, pam, npe, npam, width, height, seed):
    return pipe(
        image=img.resize((width, height), Image.Resampling.LANCZOS),
        prompt_embeds=pe,
        prompt_attention_mask=pam,
        negative_prompt_embeds=npe,
        negative_prompt_attention_mask=npam,
        width=width,
        height=height,
        num_frames=NUM_FRAMES,
        num_inference_steps=NUM_STEPS,
        guidance_scale=GUIDANCE,
        generator=torch.Generator(device="cuda").manual_seed(seed),
        **extra_kwargs,
    ).frames[0]


active_w, active_h = PRIMARY_W, PRIMARY_H
for i, (scene, (pe, pam, npe, npam)) in enumerate(zip(SCENES, encoded_prompts)):
    idx = int(scene["index"])
    src_img = Image.open(io.BytesIO(base64.b64decode(scene["image_b64"]))).convert("RGB")
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    frames = None
    oom_hit = False
    try:
        print(f"Generating scene {idx} ({active_w}x{active_h}, {NUM_FRAMES} frames)...")
        frames = run_once(src_img, pe, pam, npe, npam, active_w, active_h, 501 + idx)
    except torch.cuda.OutOfMemoryError:
        oom_hit = True

    if oom_hit:
        # Run cleanup outside the except block so traceback locals don't retain CUDA tensors.
        gc.collect()
        torch.cuda.empty_cache()
        active_w, active_h = FALLBACK_W, FALLBACK_H
        print(f"Retrying scene {idx} at fallback {active_w}x{active_h}...")
        frames = run_once(src_img, pe, pam, npe, npam, active_w, active_h, 501 + idx)

    clip_frames = [to_pil(f) for f in frames]
    check_frames(clip_frames, f"scene_{idx}")
    export_w, export_h = active_w * EXPORT_SCALE, active_h * EXPORT_SCALE
    upscaled = [f.resize((export_w, export_h), Image.Resampling.LANCZOS) for f in clip_frames]
    out_mp4 = os.path.join(OUTPUT_DIR, f"kaggle_scene_{idx}.mp4")
    export_to_video(upscaled, out_mp4, fps=24)
    print(f"Saved {out_mp4} in {time.time() - t0:.1f}s (Peak VRAM: {torch.cuda.max_memory_allocated() / 1e9:.2f} GB)")

    del frames, clip_frames, upscaled
    gc.collect()
    torch.cuda.empty_cache()
'''


def _env_flag_enabled(name: str, default: bool = True) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() not in {"0", "false", "no", "off"}


def _normalize_env_tokens() -> None:
    """Promote KGAT_ tokens accidentally placed in KAGGLE_KEY to KAGGLE_API_TOKEN."""
    key = (os.environ.get("KAGGLE_KEY") or "").strip()
    if key.upper().startswith(("KGAT_", "KGRT_")) and not os.environ.get("KAGGLE_API_TOKEN"):
        os.environ["KAGGLE_API_TOKEN"] = key
        os.environ.pop("KAGGLE_KEY", None)


def has_kaggle_credentials() -> bool:
    """Return True if Kaggle API credentials exist in env vars or ~/.kaggle files."""
    _normalize_env_tokens()
    if (os.environ.get("KAGGLE_API_TOKEN") or os.environ.get("KAGGLE_TOKEN") or "").strip():
        return True
    if (os.environ.get("KAGGLE_USERNAME") or "").strip() and (os.environ.get("KAGGLE_KEY") or "").strip():
        return True
    kaggle_dir = os.path.expanduser("~/.kaggle")
    return any(
        os.path.isfile(os.path.join(kaggle_dir, name))
        for name in ("access_token", "kaggle.json", "oauth_token")
    )


def is_kaggle_available() -> bool:
    """Return True when Kaggle video generation is enabled, configured, and SDK is importable."""
    if not _env_flag_enabled("ENABLE_KAGGLE_VIDEO", default=True):
        return False
    if not has_kaggle_credentials():
        return False
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi  # noqa: F401
        return True
    except Exception:
        return False


def resolve_kaggle_scene_indices(total_scenes: int) -> Tuple[int, ...]:
    """Parse KAGGLE_SCENE_INDICES ('0,3' default, or 'all'/'*' for every scene)."""
    raw = os.environ.get("KAGGLE_SCENE_INDICES", "").strip()
    if raw.lower() in {"all", "*"}:
        return tuple(range(max(0, total_scenes)))
    indices: List[int] = []
    if raw:
        for part in raw.split(","):
            part = part.strip()
            if part.isdigit():
                idx = int(part)
                if 0 <= idx < total_scenes and idx not in indices:
                    indices.append(idx)
        return tuple(indices)
    return tuple(i for i in DEFAULT_SCENE_INDICES if 0 <= i < total_scenes)


def ingest_local_kaggle_clips(
    target_indices: Iterable[int],
    out_dir: str = "media",
    clips_dir: Optional[str] = None,
) -> Dict[int, str]:
    """Copy pre-rendered Kaggle MP4s from ``kaggle_clips/`` if present for target indices."""
    src_dir = (clips_dir or os.environ.get("KAGGLE_CLIPS_DIR") or "kaggle_clips").strip()
    if not os.path.isdir(src_dir):
        return {}

    os.makedirs(out_dir, exist_ok=True)
    copied: Dict[int, str] = {}
    for idx in target_indices:
        for candidate_name in (f"clip_{idx}.mp4", f"kaggle_scene_{idx}.mp4", f"clip_{idx + 1:02d}.mp4"):
            src_path = os.path.join(src_dir, candidate_name)
            if os.path.isfile(src_path) and os.path.getsize(src_path) > 50_000:
                dst_path = os.path.join(out_dir, f"clip_{idx}.mp4")
                shutil.copy2(src_path, dst_path)
                copied[idx] = dst_path
                logger.info("Using local Kaggle clip %s -> %s", src_path, dst_path)
                break
    return copied


def build_ltx_scene_prompt(raw_prompt: str, visual_theme: str = "") -> str:
    """Wrap a generator scene prompt into an anti-morphing LTX-Video I2V prompt."""
    base = re.sub(r"\s+", " ", (raw_prompt or "").strip()).rstrip(".")
    theme = re.sub(r"\s+", " ", (visual_theme or "").strip()).rstrip(".")
    parts = [p for p in (base, theme) if p]
    parts.append(
        "smooth steady cinematic camera drift, crisp sharp details, stable anatomy and geometry, "
        "natural subtle atmospheric motion, vertical 9:16 framing"
    )
    return ", ".join(parts)


def _encode_keyframe_b64(image_path: str, width: int, height: int) -> str:
    with Image.open(image_path) as im:
        rgb = im.convert("RGB").resize((width, height), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=92)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _build_worker_script(
    scene_items: Sequence[dict],
    width: int = 384,
    height: int = 672,
    num_frames: int = 65,
    num_steps: int = 42,
    guidance: float = 3.0,
) -> str:
    script = _WORKER_SCRIPT_TEMPLATE
    replacements = {
        "__PRIMARY_W__": str(int(width)),
        "__PRIMARY_H__": str(int(height)),
        "__NUM_FRAMES__": str(int(num_frames)),
        "__NUM_STEPS__": str(int(num_steps)),
        "__GUIDANCE__": str(float(guidance)),
        "__NEGATIVE_PROMPT_JSON__": json.dumps(NEGATIVE_PROMPT),
        "__SCENES_JSON__": json.dumps(list(scene_items)),
    }
    for token, value in replacements.items():
        script = script.replace(token, value)
    return script


def _resolve_kaggle_owner(api) -> Optional[str]:
    owner = (os.environ.get("KAGGLE_USERNAME") or "").strip()
    if owner:
        return owner
    cfg_user = (getattr(api, "config_values", {}) or {}).get("username")
    if isinstance(cfg_user, str) and cfg_user.strip():
        return cfg_user.strip()
    kaggle_json = os.path.expanduser("~/.kaggle/kaggle.json")
    if os.path.isfile(kaggle_json):
        try:
            with open(kaggle_json, encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data.get("username"), str) and data["username"].strip():
                return data["username"].strip()
        except Exception:
            pass
    return None


def _status_name(status_response) -> str:
    raw = (
        status_response.get("status")
        if isinstance(status_response, dict)
        else getattr(status_response, "status", "")
    )
    if hasattr(raw, "name"):
        return str(raw.name).upper()
    return str(raw or "").split(".")[-1].upper()


def _failure_message(status_response) -> str:
    if isinstance(status_response, dict):
        return str(status_response.get("failureMessage") or status_response.get("failure_message") or "")
    return str(getattr(status_response, "failure_message", "") or getattr(status_response, "failureMessage", "") or "")


def generate_kaggle_scenes(
    scene_specs: Sequence[dict],
    timeout_min: Optional[int] = None,
    poll_interval: int = 20,
    queue_timeout_min: Optional[float] = None,
) -> Dict[int, str]:
    """Push and run a batch of 9:16 LTX-Video I2V scenes on Kaggle GPU T4 x2.

    Each item in ``scene_specs`` must provide:
        ``index`` (int), ``prompt`` (str), ``visual_theme`` (str),
        ``keyframe_path`` (str), and ``out_path`` (str).

    Returns a mapping ``{scene_index: out_path}`` for all successfully retrieved MP4s.
    """
    if not scene_specs:
        return {}
    if not is_kaggle_available():
        logger.info("Kaggle engine unavailable (missing credentials or disabled); skipping.")
        return {}

    from kaggle.api.kaggle_api_extended import KaggleApi

    width = int(os.environ.get("KAGGLE_VIDEO_WIDTH", "384"))
    height = int(os.environ.get("KAGGLE_VIDEO_HEIGHT", "672"))
    num_frames = int(os.environ.get("KAGGLE_NUM_FRAMES", "65"))
    num_steps = int(os.environ.get("KAGGLE_NUM_STEPS", "42"))
    guidance = float(os.environ.get("KAGGLE_GUIDANCE_SCALE", "3.0"))
    max_wait_min = timeout_min if timeout_min is not None else int(os.environ.get("KAGGLE_TIMEOUT_MIN", "25"))
    if queue_timeout_min is not None:
        queue_wait_min = float(queue_timeout_min)
    else:
        raw_qt = (os.environ.get("KAGGLE_QUEUE_TIMEOUT_MIN") or "5").strip()
        try:
            queue_wait_min = float(raw_qt)
        except ValueError:
            queue_wait_min = 5.0

    scene_items = []
    targets_by_idx: Dict[int, str] = {}
    for spec in scene_specs:
        kf_path = spec["keyframe_path"]
        if not os.path.isfile(kf_path):
            logger.warning("Skipping scene %s: missing keyframe %s", spec["index"], kf_path)
            continue
        idx = int(spec["index"])
        scene_items.append(
            {
                "index": idx,
                "prompt": build_ltx_scene_prompt(spec.get("prompt", ""), spec.get("visual_theme", "")),
                "image_b64": _encode_keyframe_b64(kf_path, width, height),
            }
        )
        targets_by_idx[idx] = spec["out_path"]

    if not scene_items:
        return {}

    try:
        api = KaggleApi()
        api.authenticate()
    except (Exception, SystemExit) as e:
        logger.warning("Kaggle authentication failed: %s", e)
        return {}

    owner = _resolve_kaggle_owner(api)
    if not owner:
        logger.warning("Could not resolve Kaggle username; set KAGGLE_USERNAME in env.")
        return {}

    slug = (os.environ.get("KAGGLE_KERNEL_SLUG") or DEFAULT_KERNEL_SLUG).strip().lower()
    title = (os.environ.get("KAGGLE_KERNEL_TITLE") or DEFAULT_KERNEL_TITLE).strip()
    kernel_id = f"{owner}/{slug}"

    with tempfile.TemporaryDirectory(prefix="kaggle_ltx_") as tmp_dir:
        push_dir = os.path.join(tmp_dir, "push")
        out_dir = os.path.join(tmp_dir, "out")
        os.makedirs(push_dir, exist_ok=True)
        os.makedirs(out_dir, exist_ok=True)

        script_path = os.path.join(push_dir, "run_kaggle_ltx.py")
        with open(script_path, "w", encoding="utf-8") as f:
            f.write(
                _build_worker_script(
                    scene_items,
                    width=width,
                    height=height,
                    num_frames=num_frames,
                    num_steps=num_steps,
                    guidance=guidance,
                )
            )

        metadata = {
            "id": kernel_id,
            "title": title,
            "code_file": "run_kaggle_ltx.py",
            "language": "python",
            "kernel_type": "script",
            "is_private": True,
            "enable_gpu": True,
            "enable_tpu": False,
            "enable_internet": True,
            "machine_shape": "NvidiaTeslaT4",
            "dataset_sources": [],
            "competition_sources": [],
            "kernel_sources": [],
            "model_sources": [],
        }
        with open(os.path.join(push_dir, "kernel-metadata.json"), "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)

        try:
            logger.info("Pushing %d scene(s) to Kaggle kernel %s (GPU T4 x2)...", len(scene_items), kernel_id)
            api.kernels_push(
                push_dir,
                timeout=str(max(1800, max_wait_min * 60)),
                acc="NvidiaTeslaT4",
            )
        except Exception as e:
            logger.warning("Kaggle kernels_push failed: %s", e)
            return {}

        start_ts = time.time()
        deadline = start_ts + max_wait_min * 60
        queue_deadline = (start_ts + queue_wait_min * 60) if queue_wait_min > 0 else None
        started_running = False
        last_status = ""
        while time.time() < deadline:
            try:
                resp = api.kernels_status(kernel_id)
                st = _status_name(resp)
                if st != last_status:
                    logger.info("Kaggle kernel %s status: %s", kernel_id, st)
                    last_status = st
                if st in {"RUNNING", "COMPLETE"}:
                    started_running = True
                if st == "COMPLETE":
                    break
                if st in {"ERROR", "CANCEL_REQUESTED", "CANCEL_ACKNOWLEDGED"}:
                    logger.warning("Kaggle kernel %s stopped (%s): %s", kernel_id, st, _failure_message(resp))
                    return {}
                if (
                    not started_running
                    and queue_deadline is not None
                    and st in {"QUEUED", "PENDING", ""}
                    and time.time() >= queue_deadline
                ):
                    logger.warning(
                        "Kaggle kernel %s remained %s for > %g min; failing fast to stock/parallax fallback.",
                        kernel_id,
                        st or "QUEUED",
                        queue_wait_min,
                    )
                    return {}
            except Exception as e:
                logger.warning("Kaggle status poll warning: %s", e)
            time.sleep(poll_interval)
        else:
            logger.warning("Kaggle kernel %s timed out after %d minutes; falling back.", kernel_id, max_wait_min)
            return {}

        try:
            api.kernels_output(
                kernel_id,
                path=out_dir,
                file_pattern=r"kaggle_scene_\d+\.mp4$",
                force=True,
                quiet=True,
            )
        except Exception as e:
            logger.warning("Kaggle kernels_output failed: %s", e)
            return {}

        results: Dict[int, str] = {}
        for idx, dst_path in targets_by_idx.items():
            src_mp4 = os.path.join(out_dir, f"kaggle_scene_{idx}.mp4")
            if os.path.isfile(src_mp4) and os.path.getsize(src_mp4) > 50_000:
                os.makedirs(os.path.dirname(os.path.abspath(dst_path)), exist_ok=True)
                shutil.copy2(src_mp4, dst_path)
                results[idx] = dst_path
                logger.info("Retrieved Kaggle AI video clip for scene %d -> %s", idx, dst_path)
        return results
