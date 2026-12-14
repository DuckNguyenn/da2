"""3D head pose estimation (YuNet 5-point PnP + 1D Kalman) and nodding detection."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from statistics import median
import cv2
import numpy as np


MODEL_POINTS_3D = np.array(
    [
        [-32.0, -34.0, 32.0],
        [32.0, -34.0, 32.0],
        [0.0, 0.0, 0.0],
        [-25.0, 32.0, 26.0],
        [25.0, 32.0, 26.0],
    ],
    dtype=np.float64,
)


def wrap_angle_deg(angle_deg: float) -> float:
    wrapped = (float(angle_deg) + 180.0) % 360.0 - 180.0
    return 180.0 if wrapped == -180.0 else wrapped


@dataclass(frozen=True)
class HeadPoseReading:
    valid: bool
    reason: str = "ok"
    yaw_deg: float | None = None
    pitch_deg: float | None = None
    roll_deg: float | None = None
    yaw_vel_deg_s: float = 0.0
    pitch_vel_deg_s: float = 0.0
    roll_vel_deg_s: float = 0.0
    nodding_state: str = "UNKNOWN"
    nodding_reason: str = "unavailable"
    nodding_count: int = 0
    head_droop_seconds: float = 0.0
    baseline_ready: bool = False


class KalmanFilter1D:
    """2-state constant-velocity 1D Kalman filter over angle and angular velocity."""

    def __init__(self, q_accel: float = 2000.0, r_meas: float = 4.0, max_gap_s: float = 1.0) -> None:
        self.q_accel = float(q_accel)
        self.r_meas = float(r_meas)
        self.max_gap_s = float(max_gap_s)
        self.reset()

    def reset(self) -> None:
        self._x: np.ndarray | None = None
        self._p: np.ndarray | None = None
        self._last_t: float | None = None

    def update(self, measurement_deg: float, timestamp_s: float) -> tuple[float, float]:
        z = wrap_angle_deg(measurement_deg)
        t = float(timestamp_s)
        if not math.isfinite(z) or not math.isfinite(t):
            raise ValueError("non-finite Kalman input")
        if self._x is None or self._p is None or self._last_t is None or t <= self._last_t or (t - self._last_t) > self.max_gap_s:
            self._x = np.array([z, 0.0], dtype=np.float64)
            self._p = np.diag([25.0, 100.0]).astype(np.float64)
            self._last_t = t
            return z, 0.0

        dt = t - self._last_t
        f_mat = np.array([[1.0, dt], [0.0, 1.0]], dtype=np.float64)
        dt2 = dt * dt
        dt3 = dt2 * dt
        dt4 = dt2 * dt2
        q_mat = self.q_accel * np.array([[0.25 * dt4, 0.5 * dt3], [0.5 * dt3, dt2]], dtype=np.float64)
        x_pred = f_mat @ self._x
        x_pred[0] = wrap_angle_deg(float(x_pred[0]))
        p_pred = f_mat @ self._p @ f_mat.T + q_mat

        s_val = float(p_pred[0, 0]) + self.r_meas
        k_gain = p_pred[:, 0] / s_val
        innovation = wrap_angle_deg(z - float(x_pred[0]))
        x_upd = x_pred + k_gain * innovation
        x_upd[0] = wrap_angle_deg(float(x_upd[0]))

        h_vec = np.array([1.0, 0.0], dtype=np.float64)
        i_kh = np.eye(2, dtype=np.float64) - np.outer(k_gain, h_vec)
        p_upd = i_kh @ p_pred @ i_kh.T + np.outer(k_gain, k_gain) * self.r_meas
        self._x = x_upd
        self._p = 0.5 * (p_upd + p_upd.T)
        self._last_t = t
        return float(self._x[0]), float(self._x[1])


def solve_head_pose(landmarks_5: np.ndarray, frame_shape: tuple[int, ...],
                    prev_angles: tuple[float, float, float] | None = None) -> tuple[bool, str, float | None, float | None, float | None]:
    """Solve 3D (pitch, yaw, roll) in degrees from 5 YuNet landmarks."""
    pts = np.ascontiguousarray(landmarks_5, dtype=np.float64).reshape(5, 2)
    if not np.isfinite(pts).all():
        return False, "nonfinite_landmarks", None, None, None
    if float(np.linalg.norm(pts[1] - pts[0])) < 12.0:
        return False, "tiny_eye_distance", None, None, None
    h, w = int(frame_shape[0]), int(frame_shape[1])
    focal = float(max(w, 1))
    k_mat = np.array([[focal, 0.0, w / 2.0], [0.0, focal, h / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    dist = np.zeros((4, 1), dtype=np.float64)

    ok, rvec, tvec = cv2.solvePnP(MODEL_POINTS_3D, pts, k_mat, dist, flags=cv2.SOLVEPNP_SQPNP)
    if not ok or not (np.isfinite(rvec).all() and np.isfinite(tvec).all()) or float(tvec[2, 0]) <= 0.0:
        return False, "pnp_failed", None, None, None
    rvec, tvec = cv2.solvePnPRefineLM(
        MODEL_POINTS_3D, pts, k_mat, dist,
        np.ascontiguousarray(rvec, dtype=np.float64).reshape(3, 1),
        np.ascontiguousarray(tvec, dtype=np.float64).reshape(3, 1),
    )
    if float(tvec[2, 0]) <= 0.0 or not (np.isfinite(rvec).all() and np.isfinite(tvec).all()):
        return False, "invalid_refined_pose", None, None, None

    rot_mat, _ = cv2.Rodrigues(rvec)
    angles, _, _, _, _, _ = cv2.RQDecomp3x3(rot_mat)
    rx, ry, rz = float(angles[0]), float(angles[1]), float(angles[2])
    if abs(rx) > 90.0 and abs(rz) > 90.0:
        rx = wrap_angle_deg(rx + 180.0)
        rz = wrap_angle_deg(rz + 180.0)
        ry = wrap_angle_deg(180.0 - ry)
    if math.hypot(float(rot_mat[0, 0]), float(rot_mat[1, 0])) < 0.087:
        yaw_deg = math.copysign(90.0, float(-rot_mat[2, 0])) if abs(rot_mat[2, 0]) > 1e-9 else ry
        if prev_angles is not None:
            return True, "gimbal_lock", float(prev_angles[0]), float(yaw_deg), float(prev_angles[2])
        return True, "gimbal_lock", 0.0, float(yaw_deg), 0.0
    return True, "ok", wrap_angle_deg(-rx), wrap_angle_deg(ry), wrap_angle_deg(rz)


class HeadNoddingDetector:
    """Detect drowsy nodding cycles and sustained head droop against neutral pitch."""

    def __init__(self, calibration_s: float = 1.5, max_abs_yaw_deg: float = 35.0,
                 droop_delta_deg: float = -15.0, droop_warning_s: float = 0.8, droop_alert_s: float = 1.5,
                 nod_window_s: float = 30.0) -> None:
        self.calibration_s = calibration_s
        self.max_abs_yaw_deg = max_abs_yaw_deg
        self.droop_delta_deg = droop_delta_deg
        self.droop_warning_s = droop_warning_s
        self.droop_alert_s = droop_alert_s
        self.nod_window_s = nod_window_s
        self.reset()

    def reset(self) -> None:
        self.baseline_pitch_deg: float | None = None
        self._calib_samples: list[tuple[float, float]] = []
        self._calib_start_t: float | None = None
        self._last_t: float | None = None
        self._droop_start_t: float | None = None
        self._nod_start_t: float | None = None
        self._nod_min_delta: float = 0.0
        self._nod_events: deque[float] = deque()

    def _reset_cycles(self) -> None:
        self._droop_start_t = None
        self._nod_start_t = None
        self._nod_min_delta = 0.0

    def update(self, t: float, valid: bool, pitch_deg: float | None, yaw_deg: float | None,
               pitch_vel: float = 0.0, quality_reason: str = "ok") -> tuple[str, str, int, float, bool]:
        if self._last_t is not None and (t <= self._last_t or (t - self._last_t) > 1.0):
            self._reset_cycles()
        self._last_t = t
        while self._nod_events and self._nod_events[0] < t - self.nod_window_s:
            self._nod_events.popleft()
        if not valid or pitch_deg is None or yaw_deg is None:
            self._reset_cycles()
            return "UNKNOWN", quality_reason, len(self._nod_events), 0.0, self.baseline_pitch_deg is not None

        if self.baseline_pitch_deg is None:
            if abs(yaw_deg) <= 20.0 and abs(pitch_vel) <= 20.0:
                if self._calib_start_t is None:
                    self._calib_start_t = t
                self._calib_samples.append((t, pitch_deg))
            if self._calib_start_t is not None and (t - self._calib_start_t) >= self.calibration_s:
                self.baseline_pitch_deg = float(median(p for _, p in self._calib_samples))
                self._calib_samples.clear()
                self._calib_start_t = None
            else:
                return "CALIBRATING", "collecting_neutral_baseline", len(self._nod_events), 0.0, False

        delta = pitch_deg - self.baseline_pitch_deg
        if abs(yaw_deg) > self.max_abs_yaw_deg:
            self._reset_cycles()
            return "NORMAL", "yaw_out_of_forward_zone", len(self._nod_events), 0.0, True

        droop_dur = 0.0
        if delta <= self.droop_delta_deg:
            if self._droop_start_t is None:
                self._droop_start_t = t
            droop_dur = t - self._droop_start_t
        else:
            self._droop_start_t = None

        if self._nod_start_t is None:
            if delta <= -12.0:
                self._nod_start_t = t
                self._nod_min_delta = delta
        else:
            self._nod_min_delta = min(self._nod_min_delta, delta)
            elapsed = t - self._nod_start_t
            if elapsed > 3.0:
                self._nod_start_t = None
                self._nod_min_delta = 0.0
            elif delta >= -6.0:
                if elapsed >= 0.25 and self._nod_min_delta <= -15.0:
                    self._nod_events.append(t)
                self._nod_start_t = None
                self._nod_min_delta = 0.0

        count = len(self._nod_events)
        if droop_dur >= self.droop_alert_s:
            return "ALERT", "HEAD_DROOP", count, droop_dur, True
        if count >= 2:
            return "ALERT", "DROWSY_NODDING", count, droop_dur, True
        if droop_dur >= self.droop_warning_s:
            return "WARNING", "HEAD_DROOP_EARLY", count, droop_dur, True
        if count >= 1:
            return "WARNING", "SINGLE_HEAD_NOD", count, droop_dur, True
        return "NORMAL", "nominal", count, droop_dur, True


class HeadPoseTracker:
    """Combined 5-landmark SQPNP + Kalman smoother + nodding state tracker."""

    def __init__(self) -> None:
        self._kf_pitch = KalmanFilter1D()
        self._kf_yaw = KalmanFilter1D()
        self._kf_roll = KalmanFilter1D()
        self._prev_raw: tuple[float, float, float] | None = None
        self.nodding = HeadNoddingDetector()

    def reset(self) -> None:
        self._kf_pitch.reset()
        self._kf_yaw.reset()
        self._kf_roll.reset()
        self._prev_raw = None
        self.nodding.reset()

    def update(self, timestamp_s: float, face: np.ndarray | None, frame_shape: tuple[int, ...],
               usable: bool = True) -> HeadPoseReading:
        t = float(timestamp_s)
        if not usable or face is None or len(face) < 14:
            self._kf_pitch.reset()
            self._kf_yaw.reset()
            self._kf_roll.reset()
            self._prev_raw = None
            state, reason, cnt, droop, ready = self.nodding.update(t, False, None, None, 0.0, "unavailable")
            return HeadPoseReading(False, "unavailable", nodding_state=state, nodding_reason=reason,
                                   nodding_count=cnt, head_droop_seconds=droop, baseline_ready=ready)

        landmarks = np.asarray(face[4:14], dtype=np.float64).reshape(5, 2)
        ok, reason, raw_p, raw_y, raw_r = solve_head_pose(landmarks, frame_shape, prev_angles=self._prev_raw)
        if not ok or raw_p is None or raw_y is None or raw_r is None:
            state, n_reason, cnt, droop, ready = self.nodding.update(t, False, None, None, 0.0, reason)
            return HeadPoseReading(False, reason, nodding_state=state, nodding_reason=n_reason,
                                   nodding_count=cnt, head_droop_seconds=droop, baseline_ready=ready)

        self._prev_raw = (raw_p, raw_y, raw_r)
        pitch, p_vel = self._kf_pitch.update(raw_p, t)
        yaw, y_vel = self._kf_yaw.update(raw_y, t)
        roll, r_vel = self._kf_roll.update(raw_r, t)
        state, n_reason, cnt, droop, ready = self.nodding.update(t, True, pitch, yaw, p_vel, reason)
        return HeadPoseReading(
            valid=True, reason=reason, yaw_deg=yaw, pitch_deg=pitch, roll_deg=roll,
            yaw_vel_deg_s=y_vel, pitch_vel_deg_s=p_vel, roll_vel_deg_s=r_vel,
            nodding_state=state, nodding_reason=n_reason, nodding_count=cnt,
            head_droop_seconds=droop, baseline_ready=ready,
        )
