"""Tests for integrated 3D head pose, gaze fixation, 4-state sequence analyzer, and overlay."""
from __future__ import annotations

import unittest
from types import SimpleNamespace
import cv2
import numpy as np

from driver_monitor.behavior_state import BehaviorAnalyzer, SequenceONNXClassifier
from driver_monitor.config import Config, ROOT, load_config
from driver_monitor.core import Observation, Status
from driver_monitor.gaze_fixation import GazeFixationTracker
from driver_monitor.head_pose import HeadPoseReading, HeadPoseTracker, MODEL_POINTS_3D
from driver_monitor.overlay import draw_overlay
from driver_monitor.vision import VisionResult


def _project_face(pitch_deg: float, yaw_deg: float, roll_deg: float, width: int = 640, height: int = 480) -> np.ndarray:
    rx, ry, rz = np.radians([-pitch_deg, yaw_deg, roll_deg])
    r_x = np.array([[1, 0, 0], [0, np.cos(rx), -np.sin(rx)], [0, np.sin(rx), np.cos(rx)]])
    r_y = np.array([[np.cos(ry), 0, np.sin(ry)], [0, 1, 0], [-np.sin(ry), 0, np.cos(ry)]])
    r_z = np.array([[np.cos(rz), -np.sin(rz), 0], [np.sin(rz), np.cos(rz), 0], [0, 0, 1]])
    rvec, _ = cv2.Rodrigues(r_z @ r_y @ r_x)
    tvec = np.array([[0.0], [0.0], [500.0]], dtype=np.float64)
    k_mat = np.array([[float(width), 0.0, width / 2.0], [0.0, float(width), height / 2.0], [0.0, 0.0, 1.0]])
    pts2d, _ = cv2.projectPoints(MODEL_POINTS_3D, rvec, tvec, k_mat, np.zeros((4, 1)))
    pts = pts2d.reshape(5, 2)
    face = np.zeros(15, dtype=np.float64)
    face[:4] = [width / 2.0 - 90.0, height / 2.0 - 90.0, 180.0, 180.0]
    face[4:14] = pts.ravel()
    face[14] = 0.99
    return face


def _make_status(t: float, state: str = "NORMAL", *, alert: bool = False, reasons=(),
                 eye_closed=False, eye_closed_seconds: float = 0.0,
                 blink_detected: bool = False, yawn_prob: float = 0.05) -> Status:
    return Status(
        timestamp=t, state=state, alert=alert, reasons=tuple(reasons),
        eye_closed=eye_closed, eye_closed_seconds=eye_closed_seconds,
        blink_count=0, previous_blink_count=0, blink_baseline_ready=True,
        yawn_state="idle", yawn_count=0, yawn_probability=yawn_prob,
        blink_detected=blink_detected,
    )


class BehaviorIntegrationTests(unittest.TestCase):
    def test_config_fingerprint_unchanged_when_opt_in_disabled(self):
        base = Config()
        disabled = Config(behavior_analysis=False, behavior_alert_escalation=False)
        self.assertEqual(base.fingerprint(), disabled.fingerprint())
        enabled = Config(behavior_analysis=True)
        self.assertNotEqual(base.fingerprint(), enabled.fingerprint())
        cfg = load_config(ROOT / "configs/camera_pc_ab_v2_behavior.yaml")
        self.assertTrue(cfg.behavior_analysis)

    def test_head_pose_droop_and_mirror_suppression(self):
        tracker = HeadPoseTracker()
        # 2.0 s calibration looking forward
        for i in range(41):
            r = tracker.update(i * 0.05, _project_face(0.0, 0.0, 0.0), (480, 640, 3), True)
        self.assertTrue(r.valid and r.baseline_ready)
        self.assertEqual(r.nodding_state, "NORMAL")

        # Sustained droop -22 deg for >1.5 s triggers ALERT HEAD_DROOP
        last = None
        for i in range(41, 85):
            last = tracker.update(i * 0.05, _project_face(-22.0, 0.0, 0.0), (480, 640, 3), True)
        self.assertEqual(last.nodding_state, "ALERT")
        self.assertEqual(last.nodding_reason, "HEAD_DROOP")

        # Turning yaw > 35 deg over ~0.3s suppresses false nodding/droop alarms
        suppressed = None
        for i in range(85, 91):
            suppressed = tracker.update(i * 0.05, _project_face(-22.0, 42.0, 0.0), (480, 640, 3), True)
        self.assertEqual(suppressed.nodding_state, "NORMAL")
        self.assertEqual(suppressed.nodding_reason, "yaw_out_of_forward_zone")

    def test_gaze_fixation_microsleep_and_blink_reset(self):
        fix = GazeFixationTracker()
        static_eye = np.full((48, 64, 3), 140, dtype=np.uint8)
        cv2.circle(static_eye, (32, 24), 10, (25, 25, 25), -1)
        pose = HeadPoseReading(True, yaw_deg=1.0, pitch_deg=0.0, roll_deg=0.0)

        last = None
        for i in range(130):  # 13.0 s staring without blinks or head sway
            t = 1.0 + i * 0.1
            last = fix.update(t, pose, None, None, static_eye, static_eye, False, 0.0, blink_detected=False)
        self.assertEqual(last.state, "ALERT")
        self.assertGreaterEqual(last.risk_score, 0.80)

        # A valid bilateral blink immediately resets state back to NORMAL
        reset_res = fix.update(14.1, pose, None, None, static_eye, static_eye, False, 0.0, blink_detected=True)
        self.assertEqual(reset_res.state, "NORMAL")
        self.assertLessEqual(reset_res.risk_score, 0.35)

        # Prolonged closed eyes must return UNKNOWN (never open-eye microsleep)
        closed_res = fix.update(15.0, pose, None, None, static_eye, static_eye, True, 0.70, blink_detected=False)
        self.assertEqual(closed_res.state, "UNKNOWN")
        self.assertIn("EYES_CLOSED_NOT_MICROSLEEP", closed_res.flags)

    def test_behavior_analyzer_states_overlay_and_smoke_gru_onnx(self):
        cfg = Config(behavior_analysis=True)
        analyzer = BehaviorAnalyzer(cfg)
        frame = np.full((480, 640, 3), 130, dtype=np.uint8)
        eye_crop = np.full((48, 64, 3), 135, dtype=np.uint8)
        cv2.circle(eye_crop, (32, 24), 9, (20, 20, 20), -1)
        face = _project_face(0.0, 0.0, 0.0)
        vision = VisionResult("usable", crops=(eye_crop, eye_crop, eye_crop), boxes=((10, 10, 50, 50),), face=face)
        obs = Observation(1.0, left_eye={"Closed": 0.05, "Open": 0.95}, right_eye={"Closed": 0.05, "Open": 0.95})

        out_norm = analyzer.update(frame, vision, obs, _make_status(1.0))
        self.assertEqual(out_norm.metrics["behavior_state"], "NORMAL_BLINK")

        out_fatigue = analyzer.update(frame, vision, Observation(2.0, obs.left_eye, obs.right_eye),
                                      _make_status(2.0, state="WARNING", reasons=("frequent_yawning",), yawn_prob=0.80))
        self.assertEqual(out_fatigue.metrics["behavior_state"], "CUMULATIVE_FATIGUE")

        out_closed = analyzer.update(frame, vision, Observation(4.0, {"Closed": 0.95, "Open": 0.05}, {"Closed": 0.95, "Open": 0.05}),
                                     _make_status(4.0, state="ALERT", alert=True, reasons=("prolonged_eye_closure",),
                                                  eye_closed=True, eye_closed_seconds=1.6))
        self.assertEqual(out_closed.metrics["behavior_state"], "MICROSLEEP_CLOSED")

        out_unk = analyzer.update(frame, VisionResult("no_face"), Observation(5.0, quality="no_face"), _make_status(5.0, state="UNKNOWN"))
        self.assertEqual(out_unk.metrics["behavior_state"], "UNKNOWN")

        # Overlay renders cleanly with 4-State + Fixation Risk without Yaw/Pitch/Roll
        self.assertNotIn("yaw_deg", out_norm.metrics)
        vis_with_m = VisionResult("usable", boxes=((100, 100, 280, 280),), metrics=dict(out_norm.metrics, sharpness=80.0, eye_sharpness_min=20.0, eye_brightness_min=100.0))
        rendered = draw_overlay(frame, vis_with_m, _make_status(1.0), obs, cfg, elapsed=1.0, fps=15.0, latency_ms=20.0)
        self.assertEqual(rendered.shape, frame.shape)

        # Optional GRU ONNX runner loads cleanly from Modeling smoke artifact
        gru_path = ROOT / "Modeling/artifacts/smoke/best_gru.onnx"
        if gru_path.is_file():
            runner = SequenceONNXClassifier(gru_path, num_threads=1)
            pred = runner.predict(np.zeros((35, 16), dtype=np.float32))
            self.assertIsNotNone(pred)
            self.assertIn(pred[0], ("NORMAL_BLINK", "CUMULATIVE_FATIGUE", "MICROSLEEP_CLOSED", "MICROSLEEP_OPEN"))
            runner.close()


if __name__ == "__main__":
    unittest.main()
