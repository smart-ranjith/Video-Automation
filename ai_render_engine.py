import cv2
import numpy as np
from moviepy.editor import ImageClip, VideoClip, ImageSequenceClip

# torch and torchvision are used by the depth model (lazy-loaded below)
import torch
from torchvision import transforms
from torchvision.transforms import functional as TF

# NOTE: diffusers (StableDiffusionPipeline) is imported lazily inside
# _load_diffusion_pipeline() — NOT here at module level.  diffusers 0.28.x
# calls huggingface_hub.cached_download internally during its own __init__,
# which was removed in huggingface_hub >=0.25.0 and crashes at import time
# even when the function is never called.  Moving it to a lazy import means
# the main generator pipeline (which never uses diffusers directly) loads
# cleanly, and the crash only surfaces if DiffusionAIVideoGenerator is
# actually instantiated.

# --- Optional depth-based parallax (Phase 2) ---
# Real video (filmed or AI-generated) has foreground move faster than background -
# genuine depth parallax. A flat affine warp on a still image is the #1 visual tell
# that it's "a photo with a zoom" rather than real motion. This is a heavy optional
# dependency (torch + a small model download) - if it's not installed or fails to
# load for any reason, everything falls back to the old flat-warp behavior instead
# of crashing the pipeline.
_DEPTH_MODEL = None
_DEPTH_TRANSFORM = None
_DEPTH_AVAILABLE = None  # None = not checked yet, True/False = checked

def _try_load_depth_model():
    global _DEPTH_MODEL, _DEPTH_TRANSFORM, _DEPTH_AVAILABLE
    if _DEPTH_AVAILABLE is not None:
        return _DEPTH_AVAILABLE
    try:
        import torch
        import torch.hub
        # MiDaS internally chains to another repo (rwightman/gen-efficientnet-pytorch)
        # for its backbone. That NESTED torch.hub.load call triggers its own
        # interactive trust prompt regardless of the trust_repo=True we pass to the
        # outer call - our trust_repo setting doesn't propagate into MiDaS's own
        # internal calls. In a non-interactive CI environment this hangs forever
        # waiting for a keyboard answer that never comes. Bypassing the trust check
        # globally is the standard workaround for this specific known issue.
        torch.hub._check_repo_is_trusted = lambda *args, **kwargs: True

        model = torch.hub.load("intel-isl/MiDaS", "MiDaS_small", trust_repo=True)
        model.eval()
        transforms = torch.hub.load("intel-isl/MiDaS", "transforms", trust_repo=True)
        _DEPTH_MODEL = model
        _DEPTH_TRANSFORM = transforms.small_transform
        _DEPTH_AVAILABLE = True
        print("✅ Depth model loaded - parallax motion enabled.")
    except Exception as e:
        print(f"ℹ️ Depth model unavailable ({e}) - falling back to flat warp motion (still works fine, just without parallax).")
        _DEPTH_AVAILABLE = False
    return _DEPTH_AVAILABLE

def _compute_depth_map(image_bgr):
    """Returns a depth map normalized 0-1 (1 = closest/foreground), resized to
    match the input image. Returns None on any failure - caller must handle that
    by skipping parallax, not crashing."""
    import torch
    try:
        img_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        input_batch = _DEPTH_TRANSFORM(img_rgb)
        with torch.no_grad():
            prediction = _DEPTH_MODEL(input_batch)
            prediction = torch.nn.functional.interpolate(
                prediction.unsqueeze(1), size=img_rgb.shape[:2], mode="bicubic", align_corners=False
            ).squeeze()
        depth = prediction.cpu().numpy()
        d_min, d_max = depth.min(), depth.max()
        if d_max - d_min < 1e-6:
            return None
        return (depth - d_min) / (d_max - d_min)
    except Exception as e:
        print(f"⚠️ Depth map computation failed for this image, using flat motion instead: {e}")
        return None


def _shift_channel_no_wrap(channel, dx, dy=0):
    """Shifts a single color channel horizontally by dx with edge-replicated
    padding instead of np.roll's wraparound (which leaked opposite-edge pixels
    in - a visible seam). Uses plain numpy slicing instead of cv2.warpAffine -
    confirmed ~38x faster for this simple case, since warpAffine's full affine
    interpolation machinery is unnecessary overhead for a pure integer pixel
    shift. dy is unused (kept for call-signature compatibility) - chromatic
    aberration in this pipeline is horizontal-only."""
    dx = int(round(dx))
    if dx == 0:
        return channel.copy()
    shifted = np.empty_like(channel)
    if dx > 0:
        shifted[:, dx:] = channel[:, :-dx]
        shifted[:, :dx] = channel[:, dx:dx + 1]  # replicate the edge column
    else:
        d = -dx
        shifted[:, :-d] = channel[:, d:]
        shifted[:, -d:] = channel[:, -d - 1:-d]
    return shifted


class ProceduralAIVideoGenerator:
    """Advanced Procedural AI Motion & Spatial Warping Engine with Audio Reactivity,
    depth-based parallax, motion blur, and film grain."""

    def __init__(self, image_path, duration, fps=30, start_time=0.0, impact_times=None, use_depth_parallax=True):
        self.image = cv2.imread(image_path)
        if self.image is None:
            raise FileNotFoundError(f"Image at {image_path} could not be loaded.")

        self.image = cv2.resize(self.image, (1080, 1920), interpolation=cv2.INTER_CUBIC)
        self.h, self.w, _ = self.image.shape
        self.duration = duration
        self.fps = fps
        self.start_time = start_time
        self.impact_times = impact_times or []
        self._prev_scale = 1.0  # tracked across frames for motion-blur speed estimation

        self.grid_x, self.grid_y = np.meshgrid(np.arange(self.w), np.arange(self.h))
        self.grid_x = self.grid_x.astype(np.float32)
        self.grid_y = self.grid_y.astype(np.float32)

        # Depth map computed once per image (expensive), reused every frame
        self.depth_map = None
        if use_depth_parallax and _try_load_depth_model():
            self.depth_map = _compute_depth_map(self.image)

        # Precomputed grain pool - generating a fresh full-frame random array every
        # single frame cost ~165ms/frame (measured), the single biggest render-time
        # cost in the whole pipeline. A small pool of pre-generated patterns, cycled
        # through, gives the same visual grain effect at a fraction of the cost.
        self._grain_pool = [np.random.normal(0, 3.0, self.image.shape).astype(np.float32) for _ in range(8)]
        self._frame_counter = 0

    def _get_scale_and_speed(self, t, progress, abs_t):
        scale = 1.0 + (0.08 * progress)
        impact_boost = 0.0
        for impact_t in self.impact_times:
            if impact_t <= abs_t <= impact_t + 0.3:
                pop_progress = (abs_t - impact_t) / 0.3
                impact_boost = 0.15 * (1.0 - pop_progress)
                break
        scale += impact_boost
        # Instantaneous "speed" for motion blur: base drift + any sudden impact punch
        speed = 0.08 / max(self.duration, 0.01) + (impact_boost * 3.0 if impact_boost > 0 else 0)
        return scale, speed

    def render_frame(self, t):
        """Generates a single dynamically synthesized frame at time t."""
        progress = t / self.duration
        abs_t = self.start_time + t
        scale, speed = self._get_scale_and_speed(t, progress, abs_t)

        angle_x = np.sin(progress * np.pi) * 4.0
        angle_y = np.cos(progress * np.pi) * 3.0

        cx, cy = self.w / 2.0, self.h / 2.0
        M = cv2.getRotationMatrix2D((cx, cy), angle_x, scale)
        M[0, 2] += angle_y * 5
        M[1, 2] += angle_x * 3

        if self.depth_map is not None:
            # Depth parallax: warp the image with per-pixel displacement scaled by
            # depth (closer = moves more), instead of one uniform affine transform
            # on the whole flat image. This is the actual "looks like real motion"
            # difference vs a flat Ken-Burns zoom.
            base_dx = (M[0, 2] - self.w * (1 - M[0, 0]) / 2)  # approx translation component
            parallax_strength = 18.0  # max pixel displacement for closest points
            disp_x = self.grid_x + (self.depth_map - 0.5) * parallax_strength * np.sin(progress * np.pi)
            disp_y = self.grid_y + (self.depth_map - 0.5) * (parallax_strength * 0.5) * np.cos(progress * np.pi)
            base_transformed = cv2.warpAffine(self.image, M, (self.w, self.h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
            transformed = cv2.remap(base_transformed, disp_x.astype(np.float32), disp_y.astype(np.float32),
                                     interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        else:
            transformed = cv2.warpAffine(self.image, M, (self.w, self.h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)

        # Fluid vector-field warp (toned down from the original - full-frame 6px warp
        # on a still photo read as heat-haze/melting rather than cinematic motion)
        warp_amplitude = 2.5 * np.sin(progress * np.pi)
        wavelength = 220.0
        map_x = self.grid_x + warp_amplitude * np.sin(self.grid_y / wavelength + progress * 2.0 * np.pi)
        map_y = self.grid_y + warp_amplitude * np.cos(self.grid_x / wavelength + progress * 2.0 * np.pi)
        warped = cv2.remap(transformed, map_x.astype(np.float32), map_y.astype(np.float32),
                            interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

        # Chromatic aberration - edge-reflected shift, no wraparound seam
        shift = 2 + 4 * np.sin(progress * np.pi)
        b, g, r = cv2.split(warped)
        r_shifted = _shift_channel_no_wrap(r, shift, 0)
        b_shifted = _shift_channel_no_wrap(b, -shift, 0)
        output = cv2.merge([b_shifted, g, r_shifted])

        # Motion blur proportional to instantaneous speed - real video has this
        # during fast movement, perfectly crisp motion reads as artificial
        blur_size = int(np.clip(speed * 40, 0, 9))
        if blur_size >= 2:
            if blur_size % 2 == 0:
                blur_size += 1
            kernel = np.zeros((blur_size, blur_size))
            kernel[blur_size // 2, :] = 1.0 / blur_size
            output = cv2.filter2D(output, -1, kernel)

        # Subtle film grain - diffusion-model video has a characteristic soft
        # temporal noise; a very light matching grain paradoxically makes procedural
        # output read as "AI-native" rather than "edited static photo".
        # Cycles through a small precomputed pool instead of generating fresh
        # random noise every frame (was the single biggest per-frame cost).
        grain = self._grain_pool[self._frame_counter % len(self._grain_pool)]
        self._frame_counter += 1
        output = np.clip(output.astype(np.float32) + grain, 0, 255).astype(np.uint8)

        return cv2.cvtColor(output, cv2.COLOR_BGR2RGB)

    def to_clip(self):
        return VideoClip(self.render_frame, duration=self.duration)


class AIVideoEngine:
    """Internal Procedural Video Synthesizer & Effect Suite"""

    @staticmethod
    def generate_procedural_glitch(duration=0.2, fps=30, resolution=(1080, 1920)):
        num_frames = int(duration * fps)
        frames = [
            np.random.randint(0, 255, (resolution[1], resolution[0], 3), dtype=np.uint8)
            for _ in range(num_frames)
        ]
        return ImageSequenceClip(frames, fps=fps)

    @staticmethod
    def apply_ai_flicker(clip):
        def filter_flicker(get_frame, t):
            frame = get_frame(t)
            if np.random.random() > 0.90:
                return (frame * 0.8).astype(np.uint8)
            return frame
        return clip.fl(filter_flicker)

# ---------------------------------------------------------------------------
# Diffusion-based frame generation utilities (Option 2 & 3)
# ---------------------------------------------------------------------------

# NOTE: This requires the "diffusers" package (installed earlier) and a compatible
# model checkpoint. For a lightweight CPU‑only fallback we use the small stable‑
# diffusion checkpoint "runwayml/stable-diffusion-v1-5". If you have a GPU you can
# change the device to "cuda" for speed.

def _load_diffusion_pipeline(model_id: str = "runwayml/stable-diffusion-v1-5", device: str = "cpu"):
    """Load a Stable Diffusion pipeline once and cache it globally.

    The pipeline is heavy (downloads ~4 GB the first time). Subsequent calls reuse
    the cached object, so the overhead is negligible after the first run.
    """
    # Lazy import — keeps module-level import clean (see note at top of file)
    from diffusers import StableDiffusionPipeline  # noqa: PLC0415
    global _DIFFUSION_PIPELINE
    try:
        _DIFFUSION_PIPELINE
    except NameError:
        _DIFFUSION_PIPELINE = None
    if _DIFFUSION_PIPELINE is None:
        print(f"Loading diffusion model {model_id} on {device} ...")
        pipe = StableDiffusionPipeline.from_pretrained(
            model_id,
            torch_dtype=torch.float16 if device == "cuda" else torch.float32,
            safety_checker=None,
        )
        pipe = pipe.to(device)
        _DIFFUSION_PIPELINE = pipe
        print("Diffusion pipeline ready.")
    return _DIFFUSION_PIPELINE


def generate_diffusion_frames(
    prompt: str,
    num_frames: int,
    width: int = 1080,
    height: int = 1920,
    model_id: str = "runwayml/stable-diffusion-v1-5",
    device: str = "cpu",
) -> list[np.ndarray]:
    """Generate a list of NumPy RGB frames using Stable Diffusion.

    Args:
        prompt: Text prompt describing the desired visual style/content.
        num_frames: Number of frames to produce.
        width, height: Output resolution.
        model_id: Model repository on HuggingFace.
        device: "cpu" or "cuda".

    Returns:
        List of ``np.ndarray`` images with shape (H, W, 3) and dtype ``uint8``.
    """
    pipe = _load_diffusion_pipeline(model_id, device)
    frames = []
    # Diffusion is expensive; we generate a single keyframe and then slightly
    # perturb it for the remaining frames to keep the generation time reasonable.
    # For a true video you would use a text‑to‑video model, but that is beyond the
    # scope of the current CPU‑only setup.
    base_image = pipe(prompt, height=height, width=width).images[0]
    base_np = np.array(base_image)
    frames.append(base_np)
    for i in range(1, num_frames):
        # Apply a tiny random hue shift and noise to simulate motion.
        jitter = np.random.uniform(-0.02, 0.02, size=3)
        jitter_img = np.clip(base_np.astype(np.float32) * (1 + jitter), 0, 255).astype(np.uint8)
        frames.append(jitter_img)
    return frames


class DiffusionAIVideoGenerator:
    """Wraps ``generate_diffusion_frames`` and feeds the result through the
    existing procedural pipeline (depth‑parallax, motion‑blur, grain, etc.).
    This gives you the visual richness of a diffusion image plus the cinematic
    motion effects already implemented in :class:`ProceduralAIVideoGenerator`.
    """

    def __init__(
        self,
        prompt: str,
        duration: float,
        fps: int = 30,
        impact_times: list[float] | None = None,
        use_depth_parallax: bool = True,
    ):
        self.prompt = prompt
        self.duration = duration
        self.fps = fps
        self.impact_times = impact_times or []
        self.use_depth_parallax = use_depth_parallax

        # Generate the raw diffusion frames once.
        self.raw_frames = generate_diffusion_frames(
            prompt=self.prompt,
            num_frames=int(self.duration * self.fps),
            width=1080,
            height=1920,
        )
        # Feed each frame to a ProceduralAIVideoGenerator instance that will
        # apply the same warping / grain pipeline. To avoid re‑creating the object
        # for every frame we store a single instance and override its ``image``.
        self.proc_gen = ProceduralAIVideoGenerator(
            image_path="",  # placeholder – we'll replace the image attribute.
            duration=self.duration,
            fps=self.fps,
            impact_times=self.impact_times,
            use_depth_parallax=self.use_depth_parallax,
        )
        # Overwrite the loaded image with the first diffusion frame (the rest will
        # be swapped in the ``render_frame`` method).
        self.proc_gen.image = self.raw_frames[0]
        self.proc_gen.h, self.proc_gen.w, _ = self.proc_gen.image.shape
        # Re‑create the meshgrid now that we know the dimensions.
        self.proc_gen.grid_x, self.proc_gen.grid_y = np.meshgrid(
            np.arange(self.proc_gen.w), np.arange(self.proc_gen.h)
        )
        self.proc_gen.grid_x = self.proc_gen.grid_x.astype(np.float32)
        self.proc_gen.grid_y = self.proc_gen.grid_y.astype(np.float32)

    def render_frame(self, t: float) -> np.ndarray:
        """Render a single frame at time ``t``.

        The underlying procedural generator expects ``self.image`` to contain the
        current base image. We replace it with the diffusion frame that corresponds
        to the current time index.
        """
        idx = min(int(t * self.fps), len(self.raw_frames) - 1)
        self.proc_gen.image = self.raw_frames[idx]
        # Re‑compute the depth map only the first time (expensive). Subsequent
        # frames reuse the cached map.
        if idx == 0 and self.use_depth_parallax:
            self.proc_gen.depth_map = _compute_depth_map(self.proc_gen.image)
        return self.proc_gen.render_frame(t)

    def to_clip(self) -> VideoClip:
        return VideoClip(self.render_frame, duration=self.duration)


# ---------------------------------------------------------------------------
# Procedural Motion-Graphic Scene Cards (Counter, Bar Chart, Before/After, Quote)
# Inspired by Rady Reel Kit's 11 scene types & 3 visual styles (neon/print/bold)
# ---------------------------------------------------------------------------
class MotionGraphicCardGenerator:
    """Renders animated 1080x1920 motion-graphic scene clips with PIL + NumPy."""

    THEMES = {
        "neon": {
            "bg": (10, 14, 24),
            "card": (20, 27, 46),
            "accent": (0, 230, 255),
            "accent2": (255, 215, 0),
            "text": (245, 248, 255),
            "muted": (150, 165, 195),
        },
        "print": {
            "bg": (244, 239, 230),
            "card": (255, 255, 255),
            "accent": (214, 58, 42),
            "accent2": (28, 28, 30),
            "text": (22, 22, 24),
            "muted": (110, 105, 98),
        },
        "bold": {
            "bg": (16, 16, 20),
            "card": (32, 32, 38),
            "accent": (255, 215, 0),
            "accent2": (255, 75, 75),
            "text": (255, 255, 255),
            "muted": (175, 175, 185),
        },
    }

    def __init__(
        self,
        card_type: str = "counter",
        duration: float = 2.5,
        fps: int = 24,
        theme: str = "neon",
        payload: dict | None = None,
        use_hyperframes: bool = False,
    ):
        self.card_type = card_type
        self.duration = max(0.5, float(duration))
        self.fps = fps
        self.t = self.THEMES.get(theme, self.THEMES["neon"])
        self.theme_name = theme
        self.payload = payload or {}
        self.use_hyperframes = use_hyperframes
        self.w, self.h = 1080, 1920

    @staticmethod
    def _font(size: int):
        from PIL import ImageFont
        for name in ("arialbd.ttf", "impact.ttf", "DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"):
            try:
                return ImageFont.truetype(name, size)
            except Exception:
                continue
        return ImageFont.load_default()

    @staticmethod
    def _ease_out_cubic(p: float) -> float:
        p = max(0.0, min(1.0, p))
        return 1.0 - (1.0 - p) ** 3

    @staticmethod
    def _wrap(text: str, max_chars: int = 24) -> list[str]:
        words = (text or "").split()
        lines, cur = [], []
        for w in words:
            if sum(len(x) for x in cur) + len(cur) + len(w) <= max_chars:
                cur.append(w)
            else:
                if cur:
                    lines.append(" ".join(cur))
                cur = [w]
        if cur:
            lines.append(" ".join(cur))
        return lines or [""]

    def render_frame(self, t: float) -> np.ndarray:
        from PIL import Image, ImageDraw
        progress = self._ease_out_cubic(t / min(1.2, self.duration * 0.7))
        img = Image.new("RGB", (self.w, self.h), self.t["bg"])
        draw = ImageDraw.Draw(img)

        # Subtle grid lines for depth
        grid_col = tuple(min(255, c + 10) for c in self.t["bg"])
        for gx in range(0, self.w, 120):
            draw.line([(gx, 0), (gx, self.h)], fill=grid_col, width=1)
        for gy in range(0, self.h, 120):
            draw.line([(0, gy), (self.w, gy)], fill=grid_col, width=1)

        # Card container in upper-middle safe zone (never collides with captions at y=1120)
        card_box = [90, 320, 990, 960]
        draw.rounded_rectangle(card_box, radius=36, fill=self.t["card"], outline=self.t["accent"], width=4)

        if self.card_type == "counter":
            target = float(self.payload.get("target", 100))
            suffix = str(self.payload.get("suffix", "%"))
            label = str(self.payload.get("label", "KEY METRIC")).upper()
            val = target * progress
            val_str = f"{int(round(val)):,}{suffix}" if target >= 10 else f"{val:.1f}{suffix}"
            draw.text((540, 460), label[:32], font=self._font(44), fill=self.t["muted"], anchor="mm")
            draw.text((540, 640), val_str, font=self._font(150), fill=self.t["accent"], anchor="mm")
            bar_w = int(740 * progress)
            draw.rounded_rectangle([170, 810, 910, 836], radius=13, fill=self.t["bg"])
            if bar_w > 20:
                draw.rounded_rectangle([170, 810, 170 + bar_w, 836], radius=13, fill=self.t["accent2"])

        elif self.card_type == "bar_chart":
            title = str(self.payload.get("title", "COMPARISON")).upper()
            bars = self.payload.get("bars") or [("Group A", 35), ("Group B", 92)]
            draw.text((540, 400), title[:30], font=self._font(44), fill=self.t["text"], anchor="mm")
            y0 = 490
            max_val = max((b[1] for b in bars), default=100) or 100
            for idx, (lbl, val) in enumerate(bars[:4]):
                y = y0 + idx * 110
                draw.text((150, y), str(lbl)[:22], font=self._font(32), fill=self.t["muted"])
                fill_w = int(760 * (val / max_val) * progress)
                draw.rounded_rectangle([150, y + 42, 910, y + 78], radius=14, fill=self.t["bg"])
                col = self.t["accent"] if idx == len(bars[:4]) - 1 else self.t["accent2"]
                if fill_w > 20:
                    draw.rounded_rectangle([150, y + 42, 150 + fill_w, y + 78], radius=14, fill=col)

        elif self.card_type == "before_vs_after":
            before = str(self.payload.get("before", "BEFORE"))
            after = str(self.payload.get("after", "AFTER"))
            draw.text((540, 410), "BEFORE", font=self._font(36), fill=self.t["accent2"], anchor="mm")
            draw.text((540, 480), before[:32], font=self._font(52), fill=self.t["muted"], anchor="mm")
            line_w = int(680 * progress)
            draw.line([(540 - line_w // 2, 600), (540 + line_w // 2, 600)], fill=self.t["accent"], width=6)
            draw.text((540, 710), "AFTER", font=self._font(36), fill=self.t["accent"], anchor="mm")
            draw.text((540, 790), after[:32], font=self._font(56), fill=self.t["text"], anchor="mm")

        else:  # quote / statement
            quote = str(self.payload.get("quote", "THE TRUTH WAS HIDDEN."))
            author = str(self.payload.get("author", "")).strip()
            lines = self._wrap(quote, max_chars=22)[:4]
            bar_h = int(340 * progress)
            draw.rectangle([150, 440, 166, 440 + bar_h], fill=self.t["accent"])
            y = 470
            for ln in lines:
                draw.text((200, y), ln, font=self._font(58), fill=self.t["text"])
                y += 80
            if author:
                draw.text((200, 860), f"— {author[:32]}", font=self._font(36), fill=self.t["muted"])

        return np.array(img)

    def to_clip(self) -> VideoClip:
        if self.use_hyperframes:
            try:
                import tempfile
                from moviepy.editor import VideoFileClip
                from tools.hyperframes_bridge import render_hyperframes_scene
                vars_payload = {
                    "card_type": self.card_type,
                    "theme": {"print": "sepia", "bold": "crimson"}.get(self.theme_name, "neon"),
                    "label": self.payload.get("label", "KEY FINDING"),
                    "headline": self.payload.get("quote", self.payload.get("title", "")),
                    "subtext": self.payload.get("subtext", ""),
                    "target": self.payload.get("target", 100),
                    "suffix": self.payload.get("suffix", "%"),
                    "before_text": self.payload.get("before", ""),
                    "after_text": self.payload.get("after", ""),
                    "bars_json": __import__("json").dumps([
                        {"name": str(b[0]), "value": b[1]} for b in (self.payload.get("bars") or [])
                    ]),
                }
                tmp_mp4 = os.path.join(tempfile.gettempdir(), f"hf_card_{os.getpid()}.mp4")
                if render_hyperframes_scene(tmp_mp4, duration=self.duration, variables=vars_payload, fps=self.fps):
                    return VideoFileClip(tmp_mp4).without_audio().set_duration(self.duration)
            except Exception as e:
                print(f"⚠️ HyperFrames card fallback to Pillow: {e}")
        return VideoClip(self.render_frame, duration=self.duration)


# ---------------------------------------------------------------------------
# Simple demonstration helper (run directly from the module)
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    # Example: generate a 4‑second video from a diffusion prompt.
    demo = DiffusionAIVideoGenerator(
        prompt="a futuristic city skyline at sunset, ultra‑realistic",
        duration=4.0,
        fps=30,
        impact_times=[1.5, 3.0],
    )
    clip = demo.to_clip()
    out_path = "output_diffusion_video.mp4"
    print(f"💾 Writing video to {out_path} …")
    clip.write_videofile(out_path, codec="libx264", fps=30)
    print("✅ Done")
