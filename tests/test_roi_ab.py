"""Unit tests for opt-in Direction B ROI modes and manifest ROI guards."""
import json
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from driver_monitor.config import Config, load_config
from driver_monitor.diagnostics import preflight_report
from driver_monitor.models import read_manifest, validate_config_manifest_roi
from driver_monitor.roi_ab import eye_stable_crops, mouth_square_crop
from driver_monitor.vision import Vision, face_crops


class TestRoiAB(unittest.TestCase):
    def test_eye_stable_crops_yaw_floor_roll_and_order(self):
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        frame[80:100, 125:145] = (255, 0, 0)  # anatomical right eye -> blue
        frame[86:106, 145:165] = (0, 0, 255)  # anatomical left eye -> red
        face = np.array([100, 40, 100, 140, 135, 90, 155, 96, 145, 115, 132, 145, 158, 145, 0.99], dtype=float)
        (left_c, right_c), boxes = eye_stable_crops(frame, face, align_roll=True)
        self.assertEqual(len(boxes), 2)
        self.assertEqual(left_c.shape, right_c.shape)
        # Scale floor: 0.40 * 140 = 56; width = round(56 * 0.8) = 45, height = round(56 * 0.6) = 34
        self.assertEqual(left_c.shape, (34, 45, 3))
        self.assertGreater(left_c[:, :, 2].mean(), left_c[:, :, 0].mean())
        self.assertGreater(right_c[:, :, 0].mean(), right_c[:, :, 2].mean())

    def test_mouth_square_crop_chin_shift_and_edge_padding(self):
        frame = np.full((160, 200, 3), 80, dtype=np.uint8)
        face = np.array([60, 50, 90, 110, 85, 80, 125, 80, 105, 105, 85, 140, 125, 140, 0.99], dtype=float)
        crop, box = mouth_square_crop(frame, face)
        self.assertEqual(crop.shape[0], crop.shape[1])
        self.assertGreaterEqual(crop.shape[0], 88)
        self.assertEqual(len(box), 4)

    def test_config_fingerprint_preserves_legacy_defaults(self):
        base = Config()
        explicit = Config(eye_roi_mode="legacy", yawn_roi_mode="face")
        self.assertEqual(base.fingerprint(), explicit.fingerprint())
        ab = Config(eye_roi_mode="stable_aligned", yawn_roi_mode="mouth_square")
        self.assertNotEqual(base.fingerprint(), ab.fingerprint())
        with self.assertRaises(ValueError):
            Config(eye_roi_mode="unknown")
        with self.assertRaises(ValueError):
            Config(yawn_roi_mode="unknown")

    def test_manifest_roi_validation(self):
        base_manifest = read_manifest("models/manifest.json")
        validate_config_manifest_roi(Config(), base_manifest)
        with tempfile.TemporaryDirectory() as tmp:
            mpath = Path(tmp) / "manifest.json"
            data = json.loads(json.dumps(base_manifest))
            data["classifiers"]["eye"]["roi_mode"] = "stable_aligned"
            data["classifiers"]["yawn"]["roi_mode"] = "mouth_square"
            mpath.write_text(json.dumps(data), encoding="utf-8")
            parsed = read_manifest(mpath)
            with self.assertRaises(ValueError):
                validate_config_manifest_roi(Config(), parsed)
            validate_config_manifest_roi(
                Config(eye_roi_mode="stable_aligned", yawn_roi_mode="mouth_square"),
                parsed,
            )

    def test_face_crops_and_vision_observe_with_ab_modes(self):
        frame = np.random.default_rng(12).integers(40, 200, (480, 640, 3), dtype=np.uint8)
        face = np.array([220, 100, 180, 240, 270, 180, 350, 180, 310, 230, 275, 285, 345, 285, 0.99], dtype=float)
        cfg_leg = Config(eye_roi_mode="legacy", yawn_roi_mode="face")
        cfg_ab = Config(eye_roi_mode="stable_aligned", yawn_roi_mode="mouth_square")
        crops_leg, _ = face_crops(frame, face, cfg_leg)
        crops_ab, boxes_ab = face_crops(frame, face, cfg_ab)
        self.assertNotEqual(crops_leg[2].shape, crops_ab[2].shape)
        self.assertEqual(crops_ab[2].shape[0], crops_ab[2].shape[1])
        self.assertEqual(len(boxes_ab), 3)

        class FakeDetector:
            def detect(self, _img):
                return 1, np.array([face], dtype=float)

        vis = Vision.__new__(Vision)
        vis.config = cfg_ab
        vis.detector = FakeDetector()
        vis.previous_box = None
        from driver_monitor.eye_motion import EyeMotion
        vis.eye_motion = EyeMotion(cfg_ab)
        # Scale in Vision.observe is 320 / 640 = 0.5 -> pass scaled coords so unscaled == face
        face_small = face.copy()
        face_small[:4] *= 0.5
        face_small[4:14] *= 0.5
        face_small[1] += (320 - 240) // 2
        face_small[5:14:2] += (320 - 240) // 2
        vis.detector.detect = lambda _img: (1, np.array([face_small], dtype=float))
        res = vis.observe(frame)
        self.assertEqual(res.quality, "usable")
        self.assertEqual(res.crops[2].shape[0], res.crops[2].shape[1])
        # previous_box must track full face box, not the mouth box
        self.assertNotEqual(vis.previous_box, res.boxes[2])

    @unittest.skipUnless(Path("models/eye_yawn_ab_v2/best_eye.onnx").is_file(), "AB-V2 ONNX artifacts absent")
    def test_ab_v2_preflight_passes(self):
        cfg = load_config("configs/camera_pc_ab_v2.yaml", backend="onnx")
        with tempfile.TemporaryDirectory() as tmp:
            rep = preflight_report(cfg, Path(tmp) / "preflight.json")
        self.assertEqual(rep["model_checks"]["eye"], "checksum_ok")
        self.assertEqual(rep["model_checks"]["yawn"], "checksum_ok")
        self.assertEqual(rep["model_checks"]["yunet"], "checksum_ok")

    def test_eye_stable_crops_aligns_steep_roll_40_degrees(self):
        frame = np.full((320, 320, 3), 60, dtype=np.uint8)
        theta = np.deg2rad(40.0)
        rx, ry = 130.0, 140.0
        lx, ly = rx + 60.0 * np.cos(theta), ry + 60.0 * np.sin(theta)
        # Draw 40-deg tilted bright horizontal-in-head-frame bars across both eyes.
        for ex, ey in ((rx, ry), (lx, ly)):
            for s in np.linspace(-18.0, 18.0, 73):
                px = int(round(ex + s * np.cos(theta)))
                py = int(round(ey + s * np.sin(theta)))
                frame[py - 1:py + 2, px - 1:px + 2] = 220
        face = np.array([90, 80, 130, 150, rx, ry, lx, ly, 160, 180, 140, 210, 180, 225, 0.99], dtype=float)
        (left_c, right_c), _ = eye_stable_crops(frame, face, align_roll=True)
        for crop in (left_c, right_c):
            mid = crop.shape[0] // 2
            center_band = float(crop[mid - 2:mid + 3, 10:-10].mean())
            edge_band = float(np.concatenate([crop[:4, 10:-10], crop[-4:, 10:-10]], axis=0).mean())
            self.assertGreater(center_band - edge_band, 80.0)

    def test_mouth_square_crop_roll_aligned_and_upright_identical(self):
        rng = np.random.default_rng(7)
        upright_img = rng.integers(50, 210, (240, 240, 3), dtype=np.uint8)
        upright_face = np.array([60, 40, 120, 140, 95, 90, 145, 90, 120, 115, 100, 145, 140, 145, 0.99], dtype=float)
        c_aligned, b_aligned = mouth_square_crop(upright_img, upright_face, align_roll=True)
        c_raw, b_raw = mouth_square_crop(upright_img, upright_face, align_roll=False)
        np.testing.assert_array_equal(c_aligned, c_raw)
        self.assertEqual(b_aligned, b_raw)

        # 40-deg tilted bright line connecting mouth corners -> horizontal in aligned crop
        tilted = np.full((320, 320, 3), 55, dtype=np.uint8)
        theta = np.deg2rad(40.0)
        rx, ry = 120.0, 100.0
        lx, ly = rx + 60.0 * np.cos(theta), ry + 60.0 * np.sin(theta)
        mx1, my1 = 135.0, 155.0
        mx2, my2 = mx1 + 44.0 * np.cos(theta), my1 + 44.0 * np.sin(theta)
        for s in np.linspace(-20.0, 20.0, 81):
            px = int(round((mx1 + mx2) / 2.0 + s * np.cos(theta)))
            py = int(round((my1 + my2) / 2.0 + s * np.sin(theta)))
            tilted[py - 2:py + 3, px - 2:px + 3] = 225
        face_t = np.array([80, 60, 150, 160, rx, ry, lx, ly, 160, 145, mx1, my1, mx2, my2, 0.99], dtype=float)
        mcrop, mbox = mouth_square_crop(tilted, face_t, align_roll=True)
        self.assertEqual(mcrop.shape[0], mcrop.shape[1])
        self.assertEqual(len(mbox), 4)
        # Mouth corners sit above shifted center (0.08 * h upward in aligned crop -> top half horizontal strip)
        upper_row = int(round(mcrop.shape[0] / 2.0 - 0.08 * 160.0))
        self.assertGreater(float(mcrop[upper_row - 2:upper_row + 3, 25:-25].mean()), 150.0)

    def test_vision_adaptive_tilt_probe_and_ambiguity_guard(self):
        from driver_monitor.eye_motion import EyeMotion

        cfg = Config(eye_roi_mode="stable_aligned", yawn_roi_mode="mouth_square")
        frame = np.full((480, 640, 3), 120, dtype=np.uint8)
        # Put a non-uniform pattern on frame so sharpness >= 20
        frame[::2, ::2] = 170
        face_0_small = np.array([110, 90, 90, 120, 135, 130, 175, 130, 155, 155, 138, 182, 172, 182, 0.95], dtype=float)

        vis = Vision.__new__(Vision)
        vis.config = cfg
        vis.previous_box = None
        vis.eye_motion = EyeMotion(cfg)
        calls = []

        class FastDetector:
            def detect(self, img):
                calls.append(img.shape)
                return 1, np.array([face_0_small], dtype=float)

        vis.detector = FastDetector()
        res_fast = vis.observe(frame, timestamp=0.1)
        self.assertEqual(len(calls), 1)
        self.assertEqual(res_fast.metrics["detector_rotation_degrees"], 0)
        self.assertEqual(res_fast.quality, "usable")

        # Simulate upright 0 deg returning weak 0.84 conf while +30 deg rotation returns crisp 0.94 upright face
        calls.clear()
        vis2 = Vision.__new__(Vision)
        vis2.config = cfg
        vis2.previous_box = None
        vis2.eye_motion = EyeMotion(cfg)

        class TiltedDetector:
            def detect(self, img):
                ys, xs = np.where((img[:, :, 2] > 230) & (img[:, :, 0] < 30))
                ang = float(np.degrees(np.arctan2(160.0 - xs.mean(), 160.0 - ys.mean()))) if len(xs) else 0.0
                calls.append(round(ang))
                if abs(ang - 30.0) < 5.0:
                    f = face_0_small.copy()
                    f[-1] = 0.94
                    return 1, np.array([f], dtype=float)
                f = face_0_small.copy()
                f[-1] = 0.84
                return 1, np.array([f], dtype=float)

        marked_frame = frame.copy()
        # Red marker at (320, 120) maps to (160, 100) on 320x320 small (above center -> rotates left when angle=+30)
        cv2.circle(marked_frame, (320, 120), 6, (0, 0, 255), -1)
        vis2.detector = TiltedDetector()
        res_tilt = vis2.observe(marked_frame, timestamp=0.1)
        self.assertEqual(res_tilt.metrics["detector_rotation_degrees"], 30)
        self.assertAlmostEqual(res_tilt.metrics["eye_roll_degrees"], 30.0, delta=2.0)

        # Two upright faces must trigger ambiguous_faces in a single call
        calls.clear()
        vis3 = Vision.__new__(Vision)
        vis3.config = cfg
        vis3.previous_box = None
        vis3.eye_motion = EyeMotion(cfg)
        face_second = face_0_small.copy()
        face_second[0] = 20.0
        face_second[4:14:2] -= 90.0

        class DualDetector:
            def detect(self, _img):
                calls.append(0)
                return 2, np.array([face_0_small, face_second], dtype=float)

        vis3.detector = DualDetector()
        res_amb = vis3.observe(frame, timestamp=0.1)
        self.assertEqual(res_amb.quality, "ambiguous_faces")
        self.assertEqual(len(calls), 1)


if __name__ == "__main__":
    unittest.main()
