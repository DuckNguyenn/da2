"""Unit and CPU smoke tests for the isolated Direction A+B backup pipeline."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model_ab_backup.augment import augment_eye, augment_yawn
from model_ab_backup.prepare_data import (
    _yawdd_subject_id,
    deduplicate_cross_split_pixels,
    enforce_subject_disjoint,
    map_canonical_label,
)
from model_ab_backup.roi import (
    eye_stable_crops,
    face_square_crop,
    mouth_square_crop,
    prepare_rgb,
    prepare_tensor,
    square_crop_padded,
)
from model_ab_backup.train_gpu import (
    configure_unfreeze,
    fit_and_bake_temperature,
    forward_logits,
    parse_args,
    run_training,
)


class TestDirectionABPipeline(unittest.TestCase):
    def test_square_crop_padded_edge_safety(self):
        frame = np.full((120, 160, 3), 127, dtype=np.uint8)
        crop, box = square_crop_padded(frame, 5.0, 5.0, 40.0)
        self.assertEqual(crop.shape, (40, 40, 3))
        self.assertEqual(box, (0, 0, 25, 25))

    def test_mouth_and_face_square_crops(self):
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        # x, y, w, h, rx, ry, lx, ly, nx, ny, mx1, my1, mx2, my2, score
        face = np.array([100, 40, 100, 140, 130, 90, 170, 90, 150, 115, 130, 145, 170, 145, 0.99], dtype=float)
        mcrop, _ = mouth_square_crop(frame, face)
        fcrop, _ = face_square_crop(frame, face)
        self.assertEqual(mcrop.shape[0], mcrop.shape[1])
        self.assertEqual(fcrop.shape[0], fcrop.shape[1])
        self.assertGreaterEqual(mcrop.shape[0], 100)
        self.assertEqual(fcrop.shape[0], 168)  # 140 * 1.2

    def test_eye_stable_crops_yaw_floor_and_order(self):
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        # Anatomical right eye (blue) at (135, 90), anatomical left eye (red) at (155, 96) -> narrow d ~ 20.88
        frame[80:100, 125:145] = (255, 0, 0)
        frame[86:106, 145:165] = (0, 0, 255)
        face = np.array([100, 40, 100, 140, 135, 90, 155, 96, 145, 115, 132, 145, 158, 145, 0.99], dtype=float)
        (left_c, right_c), _, metrics = eye_stable_crops(frame, face, min_scale_face_h_ratio=0.40, align_roll=True)
        # Yaw floor: scale = max(20.88, 0.40 * 140 = 56.0)
        self.assertAlmostEqual(metrics["eye_scale_px"], 56.0, places=3)
        self.assertEqual(left_c.shape, right_c.shape)
        # Anatomical left eye is red channel dominant; right eye is blue channel dominant
        self.assertGreater(left_c[:, :, 2].mean(), left_c[:, :, 0].mean())
        self.assertGreater(right_c[:, :, 0].mean(), right_c[:, :, 2].mean())

    def test_prepare_rgb_and_tensor(self):
        crop = np.full((30, 45, 3), 255, dtype=np.uint8)
        rgb = prepare_rgb(crop, 224)
        self.assertEqual(rgb.shape, (224, 224, 3))
        self.assertEqual(rgb.dtype, np.uint8)
        tensor = prepare_tensor(rgb)
        self.assertEqual(tensor.shape, (1, 3, 224, 224))
        self.assertAlmostEqual(float(tensor.max()), 1.0, places=5)

    def test_augmentations_deterministic_and_non_mutating(self):
        eye = np.random.default_rng(1).integers(0, 255, (32, 48, 3), dtype=np.uint8)
        yawn = np.random.default_rng(2).integers(0, 255, (120, 120, 3), dtype=np.uint8)
        eye_orig, yawn_orig = eye.copy(), yawn.copy()
        a1 = augment_eye(eye, np.random.default_rng(99))
        a2 = augment_eye(eye, np.random.default_rng(99))
        y1 = augment_yawn(yawn, np.random.default_rng(99))
        y2 = augment_yawn(yawn, np.random.default_rng(99))
        self.assertTrue(np.array_equal(eye, eye_orig))
        self.assertTrue(np.array_equal(yawn, yawn_orig))
        self.assertTrue(np.array_equal(a1, a2))
        self.assertTrue(np.array_equal(y1, y2))
        self.assertEqual(a1.shape, eye.shape)
        self.assertEqual(y1.shape, yawn.shape)

    def test_dataset_guards(self):
        self.assertEqual(map_canonical_label("open", "eye"), "Open")
        self.assertEqual(map_canonical_label("Closed", "eye"), "Closed")
        self.assertEqual(map_canonical_label("NO_YAWN", "yawn"), "no_yawn")
        with self.assertRaises(ValueError):
            map_canonical_label("smile", "yawn")

        with self.assertRaises(ValueError):
            enforce_subject_disjoint([
                {"subject_id": _yawdd_subject_id("videos_verified_mirror\\YawDD dataset\\Mirror\\Female_mirror\\10-FemaleNoGlasses-Yawning.avi"), "split": "train"},
                {"subject_id": _yawdd_subject_id("videos_verified_mirror\\YawDD dataset\\Dash\\Female\\10-FemaleNoGlasses.avi"), "split": "test"},
            ])

        kept, dropped = deduplicate_cross_split_pixels([
            {"split": "train", "label": "yawn", "input_sha256": "abc"},
            {"split": "val", "label": "yawn", "input_sha256": "abc"},
            {"split": "test", "label": "yawn", "input_sha256": "abc"},
        ])
        self.assertEqual(dropped, 2)
        self.assertEqual(len(kept), 1)
        self.assertEqual(kept[0]["split"], "test")

    def test_unfreeze_temperature_and_cpu_smoke_train_export(self):
        ckpt = ROOT / "models/yawn_20261206/best_yawn.pt"
        if not ckpt.is_file():
            self.skipTest("Base yawn checkpoint missing")
        from ultralytics import YOLO

        loaded = YOLO(str(ckpt))
        model = loaded.model.cpu().float()
        backbone_p, head_p = configure_unfreeze(model, 6)
        self.assertTrue(all(not p.requires_grad for layer in list(model.model)[:6] for p in layer.parameters()))
        self.assertTrue(backbone_p and head_p)

        # Verify temperature baking keeps exact scaling relationship
        x = torch.randn(4, 3, 224, 224)
        with torch.inference_mode():
            raw_logits = forward_logits(model, x).numpy()
        val_logits = np.array([[4.0, -4.0]] * 6 + [[-4.0, 4.0]] * 6, dtype=np.float32)
        # Overconfident wrong sample forces T > 1.0
        val_logits[0] = np.array([-4.0, 4.0], dtype=np.float32)
        targets = [0] * 6 + [1] * 6
        info = fit_and_bake_temperature(model, val_logits, targets)
        self.assertTrue(info["applied"])
        self.assertGreaterEqual(info["temperature"], 1.0)
        with torch.inference_mode():
            baked = forward_logits(model, x).numpy()
        self.assertTrue(np.allclose(baked, raw_logits / info["temperature"], atol=1e-4))

        # Underconfident correct logits must NOT sharpen below T=1.0
        under_logits = np.array([[0.2, -0.2]] * 6 + [[-0.2, 0.2]] * 6, dtype=np.float32)
        under_info = fit_and_bake_temperature(model, under_logits, targets)
        self.assertFalse(under_info["applied"])
        self.assertGreaterEqual(under_info["temperature"], 1.0)

        # End-to-end CPU smoke training + ONNX export + parity
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            ds_dir = tmp_dir / "ds"
            out_dir = tmp_dir / "out"
            records = []
            rng = np.random.default_rng(7)
            for split, n in (("train", 8), ("val", 4), ("test", 2)):
                for i in range(n):
                    lbl = "yawn" if i % 2 else "no_yawn"
                    img = rng.integers(0 if lbl == "no_yawn" else 120, 120 if lbl == "no_yawn" else 255, (64, 64, 3), dtype=np.uint8)
                    rel = Path("crops") / split / lbl / f"s_{i}.png"
                    (ds_dir / rel).parent.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(ds_dir / rel), img)
                    records.append({"id": len(records), "file": rel.as_posix(), "split": split, "label": lbl, "domain": "smoke"})
            ds_dir.mkdir(parents=True, exist_ok=True)
            (ds_dir / "dataset.json").write_text(json.dumps({
                "schema_version": 1, "task": "yawn", "classes": ["no_yawn", "yawn"],
                "roi_mode": "mouth_square", "records": records,
            }), encoding="utf-8")

            args = parse_args([
                "--dataset", str(ds_dir), "--checkpoint", str(ckpt), "--output", str(out_dir),
                "--task", "yawn", "--unfreeze-from", "6", "--epochs", "1", "--batch-size", "4",
                "--workers", "0", "--device", "cpu", "--cpu-smoke",
            ])
            report = run_training(args)
            self.assertTrue((out_dir / "best_yawn.pt").is_file())
            self.assertTrue((out_dir / "best_yawn.onnx").is_file())
            self.assertTrue((out_dir / "manifest.json").is_file())
            self.assertTrue(report["onnx_parity"]["passed"])
            self.assertLessEqual(report["onnx_parity"]["max_abs_delta"], 1e-4)


if __name__ == "__main__":
    unittest.main()
