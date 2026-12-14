import json
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from driver_monitor.capture import Frame
from driver_monitor.config import Config, ROOT, load_config
from driver_monitor.core import Monitor, Observation
from driver_monitor.diagnostics import preflight_report
from driver_monitor.lighting import LightingGate, LightingRouter
from driver_monitor.models import read_manifest
from driver_monitor.overlay import draw_overlay
from driver_monitor.runtime import run


class LightingGateTests(unittest.TestCase):
    def test_hysteresis_requires_sustained_enter_and_exit_without_deadband_flicker(self):
        gate = LightingGate(enter_brightness=65.0, exit_brightness=80.0, confirm_seconds=1.5, max_frame_gap_seconds=0.25)
        self.assertEqual(gate.branch, "day")

        # Brief dark dip (< 1.5s) stays on day branch.
        for i in range(10):
            route = gate.update(i / 10, 50.0)
            self.assertEqual(route.branch, "day")
            self.assertFalse(route.changed)

        # Returning above enter threshold resets the pending timer.
        route = gate.update(1.0, 70.0)
        self.assertEqual(route.branch, "day")
        self.assertEqual(route.confirming_seconds, 0.0)

        # Sustained darkness for 1.5s transitions day -> night.
        for i in range(11, 26):
            route = gate.update(i / 10, 55.0)
            self.assertEqual(route.branch, "day")
            self.assertFalse(route.changed)
        route = gate.update(2.6, 55.0)
        self.assertEqual(route.branch, "night")
        self.assertTrue(route.changed)

        # Deadband (65 < b < 80) stays night without starting exit countdown.
        for i in range(27, 45):
            route = gate.update(i / 10, 72.0)
            self.assertEqual(route.branch, "night")
            self.assertFalse(route.changed)
            self.assertEqual(route.confirming_seconds, 0.0)

        # Brief bright flash (< 1.5s) or single invalid frame stays night.
        for i in range(45, 52):
            route = gate.update(i / 10, 95.0)
            self.assertEqual(route.branch, "night")
        route = gate.update(5.2, None, valid=False)
        self.assertEqual(route.branch, "night")
        self.assertFalse(route.changed)

        # Brief frame gap resets only the pending timer, not the active night branch.
        route = gate.update(5.6, 95.0)
        self.assertEqual(route.branch, "night")
        self.assertFalse(route.changed)
        self.assertEqual(route.confirming_seconds, 0.0)

        # Sustained brightness >= 80 for 1.5s transitions night -> day.
        for i in range(57, 71):
            route = gate.update(i / 10, 95.0)
            self.assertEqual(route.branch, "night")
        route = gate.update(7.1, 95.0)
        self.assertEqual(route.branch, "day")
        self.assertTrue(route.changed)

        gate.reset()
        self.assertEqual(gate.branch, "day")

    def test_invalid_gate_parameters_are_rejected(self):
        with self.assertRaises(ValueError):
            LightingGate(enter_brightness=80.0, exit_brightness=65.0)
        with self.assertRaises(ValueError):
            LightingGate(enter_brightness=0.0, exit_brightness=80.0)
        with self.assertRaises(ValueError):
            LightingGate(confirm_seconds=0.0)
        with self.assertRaises(ValueError):
            LightingGate(max_frame_gap_seconds=float("nan"))


class LightingConfigAndOverlayTests(unittest.TestCase):
    def test_legacy_and_ab_v2_fingerprints_unchanged_and_auto_night_differs(self):
        legacy_expected = {
            "configs/camera_pc.yaml": "8f1bd2490171f960bd35dac2af822d55e6a8a616a1ff4dacbde6cb603ff6c476",
            "configs/driver_monitor.yaml": "1cb4a6cc635a99a9accdc20b168f42b178bcb88bd4922390ddde2a2dccb38b16",
        }
        for rel, fp in legacy_expected.items():
            self.assertEqual(load_config(ROOT / rel).fingerprint(), fp)

        base_ab_v2 = load_config(ROOT / "configs/camera_pc_ab_v2.yaml")
        auto_night = load_config(ROOT / "configs/camera_pc_ab_v2_auto_night.yaml")
        self.assertFalse(base_ab_v2.auto_night)
        self.assertTrue(auto_night.auto_night)
        self.assertEqual(auto_night.manifest.parent.name, "eye_yawn_ab_v2_glasses")
        self.assertEqual(Path(auto_night.night_manifest).parent.name, "eye_yawn_ab_v2_night")
        self.assertNotEqual(base_ab_v2.fingerprint(), auto_night.fingerprint())

    def test_mutual_exclusion_and_unreachable_threshold_validation(self):
        with self.assertRaises(ValueError):
            Config(auto_glasses=True, auto_night=True)
        with self.assertRaises(ValueError):
            Config(auto_night=True, min_brightness=40.0, night_enter_brightness=30.0)

    def test_overlay_displays_lighting_branch_only_when_present(self):
        frame = np.zeros((240, 320, 3), np.uint8)
        obs = Observation(0.0, {"Closed": 0.1, "Open": 0.9}, {"Closed": 0.1, "Open": 0.9}, {"yawn": 0.1, "no_yawn": 0.9})
        cfg = Config()
        status = Monitor(cfg.monitor).update(obs)
        with patch("driver_monitor.overlay.cv2.putText") as put_text:
            draw_overlay(frame, SimpleNamespace(quality="usable", boxes=(), metrics={}), status, obs, cfg, elapsed=0.0, fps=30.0, latency_ms=10.0)
        texts_no_night = [c.args[1] for c in put_text.call_args_list]
        self.assertFalse(any("mode:" in t for t in texts_no_night))

        with patch("driver_monitor.overlay.cv2.putText") as put_text:
            draw_overlay(
                frame,
                SimpleNamespace(quality="usable", boxes=(), metrics={"lighting_branch": "night", "lighting_brightness": 48.0}),
                status,
                obs,
                cfg,
                elapsed=0.0,
                fps=30.0,
                latency_ms=10.0,
            )
        texts_night = [c.args[1] for c in put_text.call_args_list]
        self.assertTrue(any("mode:night(face:48)" in t for t in texts_night))


class LightingRouterIntegrationTests(unittest.TestCase):
    def test_real_onnx_router_and_preflight(self):
        config = load_config(ROOT / "configs/camera_pc_ab_v2_auto_night.yaml")
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "preflight.json"
            report = preflight_report(config, out)
            for key in ("eye", "yawn", "yunet", "night_eye", "night_yawn"):
                self.assertEqual(report["model_checks"].get(key), "checksum_ok", report["model_checks"])

        day_eye = SimpleNamespace(name="day_eye")
        day_yawn = SimpleNamespace(name="day_yawn")
        router = LightingRouter(day_eye, day_yawn, config)
        try:
            sample = np.zeros((224, 224, 3), np.uint8)
            router.warmup(sample)

            bright = SimpleNamespace(quality="usable", eye_quality="usable", crops=(sample, sample, sample), metrics={"brightness_median": 120.0})
            e, y, route = router.select(bright, 0.0)
            self.assertIs(e, day_eye)
            self.assertIs(y, day_yawn)
            self.assertEqual(route.branch, "day")

            for i in range(1, 17):
                t = i / 10
                dark = SimpleNamespace(quality="usable", eye_quality="usable", crops=(sample, sample, sample), metrics={"brightness_median": 45.0})
                e, y, route = router.select(dark, t)
            self.assertEqual(route.branch, "night")
            self.assertTrue(route.changed)
            eye_pred = e.predict(sample)
            yawn_pred = y.predict(sample)
            self.assertEqual(set(eye_pred), {"Closed", "Open"})
            self.assertEqual(set(yawn_pred), {"no_yawn", "yawn"})

            for i in range(17, 33):
                t = i / 10
                bright_back = SimpleNamespace(quality="usable", eye_quality="usable", crops=(sample, sample, sample), metrics={"brightness_median": 110.0})
                e, y, route = router.select(bright_back, t)
            self.assertEqual(route.branch, "day")
            self.assertTrue(route.changed)
            self.assertIs(e, day_eye)
            self.assertIs(y, day_yawn)
        finally:
            router.close()

    def test_rejects_mismatched_night_manifest_roi(self):
        config = load_config(ROOT / "configs/camera_pc_ab_v2_auto_night.yaml")
        with tempfile.TemporaryDirectory() as directory:
            bad_manifest = Path(directory) / "manifest.json"
            data = read_manifest(config.night_manifest)
            data["classifiers"]["eye"]["roi_mode"] = "legacy"
            bad_manifest.write_text(json.dumps(data), encoding="utf-8")
            config.night_manifest = str(bad_manifest)
            with self.assertRaises(ValueError):
                LightingRouter(SimpleNamespace(), SimpleNamespace(), config)

    def test_runtime_run_logs_and_interrupts_transition_frame(self):
        crop = np.full((64, 64, 3), 80, np.uint8)
        sequence = [(i / 10, 120.0 if i < 2 else (45.0 if i < 20 else 110.0)) for i in range(38)]
        state_idx = {"i": 0}
        records = []

        class FakeClassifier:
            def __init__(self, manifest, name, *args):
                self.branch = "night" if "night" in str(manifest) else "day"
                self.name = name

            def predict(self, _):
                return {"Closed": 0.1, "Open": 0.9} if self.name == "eye" else {"yawn": 0.1, "no_yawn": 0.9}

            def close(self):
                pass

        class FakeCapture:
            live, error = False, None

            @property
            def eof(self):
                return state_idx["i"] >= len(sequence)

            def read(self):
                if state_idx["i"] >= len(sequence):
                    return None
                idx = state_idx["i"]
                t, _ = sequence[idx]
                state_idx["i"] += 1
                return Frame(t, crop, time.monotonic(), idx)

            def close(self):
                pass

        class FakeVision:
            def observe(self, _, timestamp=None):
                idx = min(len(sequence) - 1, max(0, state_idx["i"] - 1))
                brightness = sequence[idx][1]
                return SimpleNamespace(
                    quality="usable",
                    eye_quality="usable",
                    crops=(crop, crop, crop),
                    boxes=(),
                    metrics={"brightness_median": brightness, "eye_brightness_min": brightness, "sharpness": 50.0, "eye_sharpness_min": 50.0},
                    track_changed=False,
                )

        observer = SimpleNamespace(
            start=lambda *_: None,
            record=lambda record, *_: records.append(record),
            fault=lambda *_: None,
            end=lambda *_: None,
        )

        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            source = directory / "test.avi"
            source.write_bytes(b"synthetic")
            config = load_config(
                ROOT / "configs/camera_pc_ab_v2_auto_night.yaml",
                log_dir=directory / "logs",
                headless=True,
                realtime=False,
            )
            with patch("driver_monitor.runtime.Classifier", FakeClassifier), \
                    patch("driver_monitor.lighting.Classifier", FakeClassifier), \
                    patch("driver_monitor.runtime.Vision", return_value=FakeVision()), \
                    patch("driver_monitor.runtime.Capture", return_value=FakeCapture()):
                summary = run(config, source, observer=observer)

            self.assertEqual(summary["frames"], len(sequence))
            events_path = next((directory / "logs").glob("*.jsonl"))
            events = [json.loads(line) for line in events_path.read_text(encoding="utf-8").splitlines()]
            enabled = [e for e in events if e.get("event") == "lighting_routing_enabled"]
            changed = [e for e in events if e.get("event") == "lighting_model_changed"]
            self.assertEqual(len(enabled), 1)
            self.assertEqual([e["branch"] for e in changed], ["night", "day"])

            switch_records = [r for r in records if r["observation"]["quality"] == "lighting_model_changed"]
            self.assertEqual(len(switch_records), 2)
            for rec in switch_records:
                self.assertEqual(rec["state"], "UNKNOWN")
                self.assertEqual(tuple(rec["reasons"]), ("lighting_model_changed",))
            self.assertEqual(records[-1]["state"], "NORMAL")
            self.assertEqual(records[-1]["quality_metrics"]["lighting_branch"], "day")

    def test_manual_mode_control_overrides_hysteresis_and_resumes_auto(self):
        config = load_config(ROOT / "configs/camera_pc_ab_v2_auto_night.yaml")
        day_eye, day_yawn = SimpleNamespace(name="day_eye"), SimpleNamespace(name="day_yawn")
        mode_control = SimpleNamespace(value=0)
        router = LightingRouter(day_eye, day_yawn, config, mode_control=mode_control)
        try:
            sample = np.zeros((224, 224, 3), np.uint8)
            bright = SimpleNamespace(quality="usable", eye_quality="usable", crops=(sample, sample, sample), metrics={"brightness_median": 120.0})
            e, y, route = router.select(bright, 0.0)
            self.assertEqual((route.branch, route.mode, route.changed), ("day", "auto", False))
            self.assertIs(e, day_eye)

            # Force night immediately even on a bright frame.
            mode_control.value = 2
            e, y, route = router.select(bright, 0.1)
            self.assertEqual((route.branch, route.mode, route.changed), ("night", "night", True))
            self.assertIs(e, router.night_eye)
            self.assertIs(y, router.night_yawn)

            # Force day immediately even on a dark frame.
            dark = SimpleNamespace(quality="usable", eye_quality="usable", crops=(sample, sample, sample), metrics={"brightness_median": 40.0})
            mode_control.value = 1
            e, y, route = router.select(dark, 0.2)
            self.assertEqual((route.branch, route.mode, route.changed), ("day", "day", True))
            self.assertIs(e, day_eye)
            self.assertIs(y, day_yawn)

            # Returning to auto resumes brightness hysteresis from day branch.
            mode_control.value = 0
            for i in range(3, 19):
                e, y, route = router.select(SimpleNamespace(quality="usable", eye_quality="usable", crops=(sample, sample, sample), metrics={"brightness_median": 40.0}), i / 10)
            self.assertEqual((route.branch, route.mode, route.changed), ("night", "auto", True))
        finally:
            router.close()


if __name__ == "__main__":
    unittest.main()
