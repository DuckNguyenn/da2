"""Unit tests for opt-in Direction B ROI modes and manifest ROI guards."""
import json
from pathlib import Path
import tempfile
import unittest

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


if __name__ == "__main__":
    unittest.main()
