import ast
import io
import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import kaggle_engine


class KaggleEngineTests(unittest.TestCase):
    def test_resolve_scene_indices_defaults_and_override(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("KAGGLE_SCENE_INDICES", None)
            self.assertEqual(kaggle_engine.resolve_kaggle_scene_indices(8), (0, 3))
            self.assertEqual(kaggle_engine.resolve_kaggle_scene_indices(2), (0,))

        with mock.patch.dict(os.environ, {"KAGGLE_SCENE_INDICES": "0, 2, 6, 99, bad"}):
            self.assertEqual(kaggle_engine.resolve_kaggle_scene_indices(8), (0, 2, 6))

        with mock.patch.dict(os.environ, {"KAGGLE_SCENE_INDICES": "all"}):
            self.assertEqual(kaggle_engine.resolve_kaggle_scene_indices(8), (0, 1, 2, 3, 4, 5, 6, 7))

        with mock.patch.dict(os.environ, {"KAGGLE_SCENE_INDICES": "*"}):
            self.assertEqual(kaggle_engine.resolve_kaggle_scene_indices(4), (0, 1, 2, 3))

    def test_credential_detection_and_kgat_promotion(self):
        env_clean = {
            k: v
            for k, v in os.environ.items()
            if k not in {"KAGGLE_API_TOKEN", "KAGGLE_TOKEN", "KAGGLE_USERNAME", "KAGGLE_KEY", "ENABLE_KAGGLE_VIDEO"}
        }
        with mock.patch.dict(os.environ, env_clean, clear=True):
            with mock.patch("os.path.isfile", return_value=False):
                self.assertFalse(kaggle_engine.has_kaggle_credentials())
                self.assertFalse(kaggle_engine.is_kaggle_available())

            os.environ["KAGGLE_USERNAME"] = "sgrfacts"
            os.environ["KAGGLE_KEY"] = "KGAT_dummy_token_value"
            self.assertTrue(kaggle_engine.has_kaggle_credentials())
            self.assertEqual(os.environ.get("KAGGLE_API_TOKEN"), "KGAT_dummy_token_value")
            self.assertNotIn("KAGGLE_KEY", os.environ)

            os.environ["ENABLE_KAGGLE_VIDEO"] = "false"
            self.assertFalse(kaggle_engine.is_kaggle_available())

    def test_worker_script_syntax_and_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            kf = os.path.join(tmp, "kf.jpg")
            Image.new("RGB", (1080, 1920), color=(20, 80, 140)).save(kf)
            b64 = kaggle_engine._encode_keyframe_b64(kf, 384, 672)
            script = kaggle_engine._build_worker_script(
                [{"index": 0, "prompt": "dramatic cosmic ocean", "image_b64": b64}],
                width=384,
                height=672,
                num_frames=65,
                num_steps=42,
                guidance=3.0,
            )
        # Generated script must parse cleanly as standalone Python (no Jupyter ! magic)
        ast.parse(script)
        self.assertIn("Lightricks/LTX-Video-0.9.5", script)
        self.assertIn("PRIMARY_W, PRIMARY_H = 384, 672", script)
        self.assertIn("FALLBACK_W, FALLBACK_H = 384, 576", script)

    def test_ingest_local_kaggle_clips(self):
        with tempfile.TemporaryDirectory() as tmp:
            src_dir = os.path.join(tmp, "kaggle_clips")
            out_dir = os.path.join(tmp, "media")
            os.makedirs(src_dir)
            valid_file = os.path.join(src_dir, "kaggle_scene_3.mp4")
            tiny_file = os.path.join(src_dir, "clip_0.mp4")
            with open(valid_file, "wb") as f:
                f.write(b"0" * 60_000)
            with open(tiny_file, "wb") as f:
                f.write(b"too_small")

            copied = kaggle_engine.ingest_local_kaggle_clips((0, 3), out_dir=out_dir, clips_dir=src_dir)
            self.assertEqual(set(copied.keys()), {3})
            self.assertTrue(os.path.isfile(os.path.join(out_dir, "clip_3.mp4")))

    def test_generate_kaggle_scenes_mocked_lifecycle(self):
        with tempfile.TemporaryDirectory() as tmp:
            kf0 = os.path.join(tmp, "kf0.jpg")
            kf3 = os.path.join(tmp, "kf3.jpg")
            Image.new("RGB", (540, 960), (40, 60, 120)).save(kf0)
            Image.new("RGB", (540, 960), (120, 40, 80)).save(kf3)
            out0 = os.path.join(tmp, "media", "clip_0.mp4")
            out3 = os.path.join(tmp, "media", "clip_3.mp4")

            pushed_meta = {}
            statuses = iter(["QUEUED", "RUNNING", "COMPLETE"])

            class FakeStatus:
                def __init__(self, s):
                    self.status = types.SimpleNamespace(name=s)
                    self.failure_message = ""

            class FakeApi:
                def __init__(self):
                    self.config_values = {"username": "sgrfacts"}

                def authenticate(self):
                    return None

                def kernels_push(self, folder, timeout=None, acc=None, no_run=False):
                    with open(os.path.join(folder, "kernel-metadata.json"), encoding="utf-8") as f:
                        pushed_meta.update(json.load(f))
                    pushed_meta["acc"] = acc
                    pushed_meta["script_exists"] = os.path.isfile(os.path.join(folder, "run_kaggle_ltx.py"))

                def kernels_status(self, kernel):
                    pushed_meta["polled_kernel"] = kernel
                    return FakeStatus(next(statuses))

                def kernels_output(self, kernel, path, file_pattern=None, force=False, quiet=True):
                    for idx in (0, 3):
                        with open(os.path.join(path, f"kaggle_scene_{idx}.mp4"), "wb") as f:
                            f.write(b"MP4DATA" * 10_000)
                    return [], ""

            fake_mod = types.ModuleType("kaggle.api.kaggle_api_extended")
            fake_mod.KaggleApi = FakeApi

            specs = [
                {"index": 0, "prompt": "deep sea trench", "visual_theme": "abyssal", "keyframe_path": kf0, "out_path": out0},
                {"index": 3, "prompt": "glowing jellyfish", "visual_theme": "abyssal", "keyframe_path": kf3, "out_path": out3},
            ]
            with mock.patch.dict(os.environ, {"KAGGLE_USERNAME": "sgrfacts", "KAGGLE_KEY": "secret", "ENABLE_KAGGLE_VIDEO": "true"}):
                with mock.patch.dict(sys.modules, {"kaggle.api.kaggle_api_extended": fake_mod}):
                    with mock.patch("kaggle_engine.time.sleep", return_value=None):
                        res = kaggle_engine.generate_kaggle_scenes(specs, timeout_min=5, poll_interval=1)

            self.assertEqual(set(res.keys()), {0, 3})
            self.assertTrue(os.path.isfile(out0))
            self.assertTrue(os.path.isfile(out3))
            self.assertEqual(pushed_meta["machine_shape"], "NvidiaTeslaT4")
            self.assertEqual(pushed_meta["acc"], "NvidiaTeslaT4")
            self.assertEqual(pushed_meta["polled_kernel"], "sgrfacts/videofactory-ltx-worker")
            self.assertTrue(pushed_meta["script_exists"])

    def test_generate_kaggle_scenes_queue_fail_fast(self):
        with tempfile.TemporaryDirectory() as tmp:
            kf0 = os.path.join(tmp, "kf0.jpg")
            Image.new("RGB", (540, 960), (40, 60, 120)).save(kf0)
            out0 = os.path.join(tmp, "media", "clip_0.mp4")

            calls = {"status": 0, "output": 0}

            class FakeStatus:
                status = types.SimpleNamespace(name="QUEUED")
                failure_message = ""

            class FakeApi:
                def __init__(self):
                    self.config_values = {"username": "sgrfacts"}

                def authenticate(self):
                    return None

                def kernels_push(self, folder, timeout=None, acc=None, no_run=False):
                    return None

                def kernels_status(self, kernel):
                    calls["status"] += 1
                    return FakeStatus()

                def kernels_output(self, kernel, path, file_pattern=None, force=False, quiet=True):
                    calls["output"] += 1
                    return [], ""

            fake_mod = types.ModuleType("kaggle.api.kaggle_api_extended")
            fake_mod.KaggleApi = FakeApi

            clock = [1000.0]

            def fake_time():
                return clock[0]

            def fake_sleep(secs):
                clock[0] += 180.0  # advance 3 min per poll

            specs = [
                {"index": 0, "prompt": "forest", "visual_theme": "dark", "keyframe_path": kf0, "out_path": out0},
            ]
            with mock.patch.dict(os.environ, {"KAGGLE_USERNAME": "sgrfacts", "KAGGLE_KEY": "secret", "ENABLE_KAGGLE_VIDEO": "true"}):
                with mock.patch.dict(sys.modules, {"kaggle.api.kaggle_api_extended": fake_mod}):
                    with mock.patch("kaggle_engine.time.time", side_effect=fake_time):
                        with mock.patch("kaggle_engine.time.sleep", side_effect=fake_sleep):
                            res = kaggle_engine.generate_kaggle_scenes(
                                specs, timeout_min=25, poll_interval=20, queue_timeout_min=5
                            )

            self.assertEqual(res, {})
            self.assertEqual(calls["output"], 0)
            self.assertEqual(calls["status"], 3)  # 1000s (0m) -> 1180s (3m) -> 1360s (6m > 5m fail-fast)

    def test_generate_kaggle_scenes_running_ignores_queue_timeout(self):
        with tempfile.TemporaryDirectory() as tmp:
            kf0 = os.path.join(tmp, "kf0.jpg")
            Image.new("RGB", (540, 960), (40, 60, 120)).save(kf0)
            out0 = os.path.join(tmp, "media", "clip_0.mp4")

            statuses = iter(["QUEUED", "RUNNING", "RUNNING", "COMPLETE"])

            class FakeStatus:
                def __init__(self, s):
                    self.status = types.SimpleNamespace(name=s)
                    self.failure_message = ""

            class FakeApi:
                def __init__(self):
                    self.config_values = {"username": "sgrfacts"}

                def authenticate(self):
                    return None

                def kernels_push(self, folder, timeout=None, acc=None, no_run=False):
                    return None

                def kernels_status(self, kernel):
                    return FakeStatus(next(statuses))

                def kernels_output(self, kernel, path, file_pattern=None, force=False, quiet=True):
                    with open(os.path.join(path, "kaggle_scene_0.mp4"), "wb") as f:
                        f.write(b"MP4DATA" * 10_000)
                    return [], ""

            fake_mod = types.ModuleType("kaggle.api.kaggle_api_extended")
            fake_mod.KaggleApi = FakeApi

            clock = [1000.0]

            def fake_time():
                return clock[0]

            def fake_sleep(secs):
                clock[0] += 360.0  # advance 6 min per poll (> 5m queue_timeout, < 25m timeout)

            specs = [
                {"index": 0, "prompt": "forest", "visual_theme": "dark", "keyframe_path": kf0, "out_path": out0},
            ]
            with mock.patch.dict(os.environ, {"KAGGLE_USERNAME": "sgrfacts", "KAGGLE_KEY": "secret", "ENABLE_KAGGLE_VIDEO": "true"}):
                with mock.patch.dict(sys.modules, {"kaggle.api.kaggle_api_extended": fake_mod}):
                    with mock.patch("kaggle_engine.time.time", side_effect=fake_time):
                        with mock.patch("kaggle_engine.time.sleep", side_effect=fake_sleep):
                            res = kaggle_engine.generate_kaggle_scenes(
                                specs, timeout_min=25, poll_interval=20, queue_timeout_min=5
                            )

            self.assertEqual(set(res.keys()), {0})
            self.assertTrue(os.path.isfile(out0))

    def test_generator_kaggle_hero_clip_wiring_and_skip(self):
        class AnyObj:
            def __init__(self, *args, **kwargs):
                pass

            def __call__(self, *args, **kwargs):
                return AnyObj()

            def __getattr__(self, name):
                return AnyObj()

        class StubModule(types.ModuleType):
            __all__ = []
            __path__ = []

            def __getattr__(self, name):
                return AnyObj()

        stub_names = [
            "googleapiclient",
            "googleapiclient.discovery",
            "googleapiclient.http",
            "google",
            "google.genai",
            "google.genai.types",
            "edge_tts",
            "moviepy",
            "moviepy.editor",
            "moviepy.video",
            "moviepy.video.fx",
            "moviepy.video.fx.all",
            "moviepy.audio",
            "moviepy.audio.fx",
            "moviepy.audio.fx.all",
            "google_auth_oauthlib",
            "google_auth_oauthlib.flow",
            "google.auth",
            "google.auth.transport",
            "google.auth.transport.requests",
            "ai_render_engine",
            "cinemind_engine",
        ]
        stub_map = {}
        for name in stub_names:
            mod = StubModule(name)
            stub_map[name] = mod
            if "." in name:
                parent, child = name.rsplit(".", 1)
                setattr(stub_map[parent], child, mod)

        with mock.patch.dict(os.environ, {"GEMINI_API_KEY": "dummy", "PIXABAY_API_KEY": "dummy"}):
            with mock.patch.dict(sys.modules, stub_map):
                import importlib

                generator = importlib.import_module("generator")

        def fake_gen_kf(prompt, visual_theme, jpg_path, pol_api):
            os.makedirs(os.path.dirname(jpg_path), exist_ok=True)
            Image.new("RGB", (540, 960), (50, 90, 140)).save(jpg_path)
            return (True, "mock")

        def fake_run_kaggle(specs, timeout_min=None, poll_interval=20):
            results = {}
            for spec in specs:
                os.makedirs(os.path.dirname(spec["out_path"]), exist_ok=True)
                with open(spec["out_path"], "wb") as f:
                    f.write(b"MP4DATA" * 10_000)
                results[spec["index"]] = spec["out_path"]
            return results

        orig_cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as tmp:
            try:
                os.chdir(tmp)
                prompts = ["hook scene", "scene 1", "scene 2", "climax scene"]
                with (
                    mock.patch("kaggle_engine.ingest_local_kaggle_clips", return_value={}),
                    mock.patch("kaggle_engine.resolve_kaggle_scene_indices", return_value=(0, 3)),
                    mock.patch("kaggle_engine.is_kaggle_available", return_value=True),
                    mock.patch("kaggle_engine.generate_kaggle_scenes", side_effect=fake_run_kaggle) as run_mock,
                    mock.patch.object(generator, "_generate_ai_scene_image", side_effect=fake_gen_kf) as kf_mock,
                    mock.patch.object(generator, "_is_valid_video_file", return_value=True),
                ):
                    handled = generator._populate_kaggle_hero_clips(
                        prompts, "cinematic", "https://pol.example", skip_indices={0}
                    )

                self.assertEqual(handled, {3})
                self.assertTrue(os.path.isfile(os.path.join(tmp, "media", "clip_3.mp4")))
                self.assertEqual(kf_mock.call_count, 1)
                self.assertEqual([s["index"] for s in run_mock.call_args[0][0]], [3])

                with (
                    mock.patch("kaggle_engine.ingest_local_kaggle_clips", return_value={}),
                    mock.patch("kaggle_engine.is_kaggle_available", return_value=False),
                ):
                    fallback_handled = generator._populate_kaggle_hero_clips(prompts, "cinematic", "https://pol.example")
                self.assertEqual(fallback_handled, set())
            finally:
                os.chdir(orig_cwd)


if __name__ == "__main__":
    unittest.main()
