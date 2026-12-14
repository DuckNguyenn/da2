"""Open-eye microsleep (gaze fixation + head freeze) detector reusing shared pose & blinks."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from math import exp, expm1, hypot, isfinite, sqrt
import cv2
import numpy as np

from .head_pose import HeadPoseReading, wrap_angle_deg


@dataclass(frozen=True)
class FixationReading:
    state: str  # "UNKNOWN" | "NORMAL" | "WARNING" | "ALERT"
    risk_score: float | None = None
    s_blink: float | None = None
    s_head: float | None = None
    s_gaze: float | None = None
    no_blink_seconds: float = 0.0
    flags: tuple[str, ...] = ()
    gaze_offset_x: float = 0.0
    gaze_offset_y: float = 0.0
    gaze_dispersion: float = 0.0


@dataclass
class _WindowSample:
    t: float
    yaw: float
    pitch: float
    roll: float
    eyes_open: bool
    flow_excess: float | None
    mad_excess: float | None
    horiz_anisotropy: float | None
    saccade: bool


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(v)))


def extract_cheek_gray(frame: np.ndarray, face: np.ndarray, roi_size: tuple[int, int] = (64, 48)) -> np.ndarray | None:
    """Extract gray cheek reference patch below nose bridge to cancel camera ISO/lighting noise."""
    h, w = frame.shape[:2]
    fh = float(face[3])
    if fh <= 0:
        return None
    rx, ry, lx, ly, nx, ny = map(float, face[4:10])
    scale = max(hypot(lx - rx, ly - ry), 0.40 * fh)
    cw, ch = max(4, int(round(scale * 0.80))), max(4, int(round(scale * 0.60)))
    cx = int(round(0.5 * ((lx + rx) * 0.5 + nx)))
    cy = int(round(min(float(h - 4), 0.5 * (ny + 0.5 * (ly + ry)) + 0.16 * fh)))
    x1, y1 = max(0, cx - cw // 2), max(0, cy - ch // 2)
    x2, y2 = min(w, x1 + cw), min(h, y1 + ch)
    if x2 <= x1 or y2 <= y1:
        return None
    patch = frame[y1:y2, x1:x2]
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY) if patch.ndim == 3 else patch
    return cv2.resize(gray, roi_size, interpolation=cv2.INTER_AREA)


class EyeROIMotionAnalyzer:
    """Measure intra-ROI ocular motion after phaseCorrelate stabilization and cheek subtraction."""

    def __init__(self, roi_size: tuple[int, int] = (64, 48)) -> None:
        self.roi_size = roi_size
        self._clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
        self._hann = cv2.createHanningWindow(roi_size, cv2.CV_32F)
        w, h = roi_size
        self._ix1, self._ix2 = int(round(0.20 * w)), int(round(0.80 * w))
        self._iy1, self._iy2 = int(round(0.22 * h)), int(round(0.78 * h))
        self._mask = np.ones((h, w), dtype=np.float32)
        self._mask[int(round(0.28 * h)):int(round(0.72 * h)), int(round(0.28 * w)):int(round(0.72 * w))] = 0.05
        self.reset()

    def reset(self) -> None:
        self._prev: tuple[np.ndarray, np.ndarray, np.ndarray | None] | None = None
        self._last_t: float | None = None

    def _prep(self, img: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
        if gray.shape[:2] != (self.roi_size[1], self.roi_size[0]):
            gray = cv2.resize(gray, self.roi_size, interpolation=cv2.INTER_AREA)
        return self._clahe.apply(gray)

    def _pair(self, prev_roi: np.ndarray, curr_roi: np.ndarray) -> tuple[float, float, float, float, float, float]:
        weight = self._hann * self._mask
        (dx, dy), _ = cv2.phaseCorrelate(prev_roi.astype(np.float32) * weight, curr_roi.astype(np.float32) * weight)
        mat = np.array([[1.0, 0.0, float(np.clip(dx, -6.0, 6.0))], [0.0, 1.0, float(np.clip(dy, -6.0, 6.0))]], dtype=np.float32)
        aligned = cv2.warpAffine(prev_roi, mat, self.roi_size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        p_in = aligned[self._iy1:self._iy2, self._ix1:self._ix2]
        c_in = curr_roi[self._iy1:self._iy2, self._ix1:self._ix2]
        mad = float(np.mean(np.abs(c_in.astype(np.float32) - p_in.astype(np.float32)))) / 255.0
        flow = cv2.calcOpticalFlowFarneback(p_in, c_in, None, 0.5, 2, 9, 2, 5, 1.1, 0)
        vx = flow[..., 0] - float(np.median(flow[..., 0]))
        vy = flow[..., 1] - float(np.median(flow[..., 1]))
        rw = float(self.roi_size[0])
        mag = np.hypot(vx, vy) / rw
        arr = c_in.astype(np.float32)
        q20 = float(np.percentile(arr, 20.0))
        weights = np.clip(q20 - arr + 5.0, 0.0, None)
        w_sum = float(np.sum(weights))
        if w_sum > 1e-5:
            ys, xs = np.mgrid[0:c_in.shape[0], 0:c_in.shape[1]]
            gx = (float(np.sum(weights * xs) / w_sum) / max(1.0, c_in.shape[1] - 1)) * 2.0 - 1.0
            gy = (float(np.sum(weights * ys) / w_sum) / max(1.0, c_in.shape[0] - 1)) * 2.0 - 1.0
        else:
            gx = gy = 0.0
        return float(np.mean(mag)), float(np.mean(np.abs(vx))) / rw, float(np.mean(np.abs(vy))) / rw, mad, gx, gy

    def update(self, t: float, left_img: np.ndarray, right_img: np.ndarray,
               cheek_gray: np.ndarray | None, eyes_open: bool) -> tuple[float, float, float, float, float] | None:
        if not eyes_open:
            self.reset()
            return None
        if self._last_t is not None and (t <= self._last_t or (t - self._last_t) > 0.50):
            self.reset()
        self._last_t = t
        cl, cr = self._prep(left_img), self._prep(right_img)
        cc = self._prep(cheek_gray) if cheek_gray is not None else None
        if self._prev is None:
            self._prev = (cl, cr, cc)
            return None
        pl, pr, pc = self._prev
        ml, mr = self._pair(pl, cl), self._pair(pr, cr)
        cheek_flow = cheek_mad = 0.0
        if cc is not None and pc is not None:
            mc = self._pair(pc, cc)
            cheek_flow, cheek_mad = mc[0], mc[3]
        self._prev = (cl, cr, cc)
        flow_ex = max(0.0, 0.5 * (ml[0] + mr[0]) - 1.15 * cheek_flow)
        mad_ex = max(0.0, 0.5 * (ml[3] + mr[3]) - 1.15 * cheek_mad)
        aniso = (0.5 * (ml[1] + mr[1])) / (0.5 * (ml[2] + mr[2]) + 1e-4)
        return flow_ex, mad_ex, aniso, 0.5 * (ml[4] + mr[4]), 0.5 * (ml[5] + mr[5])


class GazeFixationTracker:
    """Sliding-window open-eye microsleep risk estimator with 5 false-positive suppression layers."""

    def __init__(self, window_seconds: float = 4.0) -> None:
        self.window_seconds = window_seconds
        self.eye_motion = EyeROIMotionAnalyzer()
        self.reset()

    def reset(self) -> None:
        self.eye_motion.reset()
        self._window: deque[_WindowSample] = deque()
        self._gaze_pts: deque[tuple[float, float, float]] = deque()
        self._blink_times: deque[float] = deque()
        self._last_t: float | None = None
        self._last_blink_t: float | None = None
        self._start_t: float | None = None
        self._ema_risk: float | None = None
        self._warn_since: float | None = None
        self._alert_since: float | None = None
        self._state = "NORMAL"
        self._sigma0, self._omega0, self._v0 = 0.65, 2.20, 0.012

    def update(self, t: float, pose: HeadPoseReading, frame: np.ndarray | None, face: np.ndarray | None,
               left_crop: np.ndarray | None, right_crop: np.ndarray | None,
               eye_closed: bool | None, eye_closed_seconds: float, blink_detected: bool) -> FixationReading:
        if not isfinite(t):
            return FixationReading("UNKNOWN")
        if self._last_t is not None and (t <= self._last_t or (t - self._last_t) > 0.75):
            self.reset()
        self._last_t = t
        if self._start_t is None:
            self._start_t = t

        if blink_detected:
            self._last_blink_t = t
            self._blink_times.append(t)
        while self._blink_times and t - self._blink_times[0] > self.window_seconds:
            self._blink_times.popleft()
        t_no_blink = t - (self._last_blink_t if self._last_blink_t is not None else self._start_t)

        if eye_closed_seconds > 0.55:
            self._warn_since = self._alert_since = None
            self.eye_motion.reset()
            return FixationReading("UNKNOWN", no_blink_seconds=t_no_blink, flags=("EYES_CLOSED_NOT_MICROSLEEP",))

        if not pose.valid or pose.yaw_deg is None or pose.pitch_deg is None or pose.roll_deg is None or left_crop is None or right_crop is None:
            return FixationReading("UNKNOWN", no_blink_seconds=t_no_blink, flags=("MISSING_OBSERVATION",))

        eyes_open = eye_closed is not True
        cheek = extract_cheek_gray(frame, face) if (frame is not None and face is not None and eyes_open) else None
        motion = self.eye_motion.update(t, left_crop, right_crop, cheek, eyes_open)
        gx = gy = 0.0
        flow_ex = mad_ex = aniso = None
        saccade = False
        if motion is not None:
            flow_ex, mad_ex, aniso, gx, gy = motion
            saccade = flow_ex >= 0.012 or mad_ex >= 0.018
            self._gaze_pts.append((t, gx, gy))
        while self._gaze_pts and t - self._gaze_pts[0][0] > 1.0:
            self._gaze_pts.popleft()
        disp = 0.0
        if len(self._gaze_pts) >= 2:
            pts = np.array([(x, y) for _, x, y in self._gaze_pts], dtype=np.float64)
            disp = float(np.sqrt(np.mean(np.sum((pts - pts.mean(axis=0)) ** 2, axis=1))))

        self._window.append(_WindowSample(t, pose.yaw_deg, pose.pitch_deg, pose.roll_deg, eyes_open, flow_ex, mad_ex, aniso, saccade))
        while self._window and t - self._window[0].t > self.window_seconds + 1e-6:
            self._window.popleft()
        span = (self._window[-1].t - self._window[0].t) if len(self._window) >= 2 else 0.0
        if span < 2.5 or len(self._window) < 12:
            return FixationReading("UNKNOWN", no_blink_seconds=t_no_blink, flags=("INSUFFICIENT_WINDOW",),
                                   gaze_offset_x=gx, gaze_offset_y=gy, gaze_dispersion=disp)

        samples = list(self._window)
        yaws = np.array([s.yaw for s in samples])
        pitches = np.array([s.pitch for s in samples])
        rolls = np.array([s.roll for s in samples])
        var_tot = 0.45 * float(np.var(yaws, ddof=1)) + 0.40 * float(np.var(pitches, ddof=1)) + 0.15 * float(np.var(rolls, ddof=1))
        speeds = [sqrt((wrap_angle_deg(b.yaw - a.yaw) / (b.t - a.t)) ** 2 +
                       (wrap_angle_deg(b.pitch - a.pitch) / (b.t - a.t)) ** 2 +
                       (wrap_angle_deg(b.roll - a.roll) / (b.t - a.t)) ** 2)
                  for a, b in zip(samples[:-1], samples[1:]) if b.t - a.t > 1e-4]
        vel_rms = float(np.sqrt(np.mean(np.square(speeds)))) if speeds else 0.0
        vel_max = float(np.max(speeds)) if speeds else 0.0
        excursion = max(float(np.ptp(yaws)), float(np.ptp(pitches)), float(np.ptp(rolls)))

        motion_samples = [s for s in samples if s.eyes_open and s.flow_excess is not None and s.mad_excess is not None]
        if len(motion_samples) < 3:
            return FixationReading("UNKNOWN", no_blink_seconds=t_no_blink, flags=("INSUFFICIENT_EYE_MOTION",),
                                   gaze_offset_x=gx, gaze_offset_y=gy, gaze_dispersion=disp)
        flow_m = float(np.mean([s.flow_excess for s in motion_samples]))
        mad_m = float(np.mean([s.mad_excess for s in motion_samples]))
        aniso_m = float(np.mean([s.horiz_anisotropy for s in motion_samples]))
        sac_rate = sum(1 for s in motion_samples if s.saccade) / max(span, 1.0)
        open_ratio = sum(1 for s in samples if s.eyes_open) / len(samples)

        blinks_w = len(self._blink_times)
        s_blink = (1.0 / (1.0 + exp(-(t_no_blink - 5.20) / 0.85))) * (exp(-1.8 * blinks_w) if blinks_w > 0 else 1.0)
        s_head = sqrt(exp(-var_tot / (self._sigma0 ** 2)) * exp(-((vel_rms / self._omega0) ** 2)))
        s_gaze = 0.45 * exp(-((flow_m / self._v0) ** 2)) + 0.35 * exp(-((mad_m / 0.018) ** 2)) + 0.20 * exp(-sac_rate / 0.35)

        flags: list[str] = []
        highway = vel_max >= 12.0 or excursion >= 4.5
        if highway:
            s_head *= 0.35
            flags.append("HIGHWAY_MICROCHECK")
        reading = sac_rate >= 0.40 and aniso_m >= 1.45
        if reading:
            flags.append("READING_PATTERN")

        open_gate = _clamp((open_ratio - 0.50) / 0.35, 0.0, 1.0)
        s_lin = 0.25 * s_blink + 0.35 * s_head + 0.40 * s_gaze
        s_syn = (max(s_blink, 1e-6) ** 0.30) * (max(s_head, 1e-6) ** 0.35) * (max(s_gaze, 1e-6) ** 0.35)
        raw_risk = _clamp(open_gate * (0.30 if reading else 1.0) * (0.25 * s_lin + 0.75 * s_syn), 0.0, 1.0)

        dt = samples[-1].t - samples[-2].t
        alpha = -expm1(-dt / 0.55) if self._ema_risk is not None else 1.0
        risk = _clamp(raw_risk if self._ema_risk is None else (self._ema_risk + alpha * (raw_risk - self._ema_risk)), 0.0, 1.0)
        self._ema_risk = risk

        if blinks_w >= 1 and raw_risk < 0.40 and not highway:
            a = 0.02
            self._sigma0 = _clamp((1.0 - a) * self._sigma0 + a * sqrt(max(var_tot, 0.15)), 0.45, 1.10)
            self._omega0 = _clamp((1.0 - a) * self._omega0 + a * max(vel_rms, 1.4), 1.60, 3.50)
            self._v0 = _clamp((1.0 - a) * self._v0 + a * max(flow_m, 0.008), 0.008, 0.020)

        if blink_detected or highway:
            self._warn_since = self._alert_since = None
            risk = self._ema_risk = min(risk, 0.35)
            self._state = "NORMAL"
        else:
            self._warn_since = (self._warn_since or t) if risk >= 0.65 else None
            self._alert_since = (self._alert_since or t) if risk >= 0.80 else None
            if self._alert_since is not None and (t - self._alert_since) >= 4.5 and t_no_blink >= 7.0:
                self._state = "ALERT"
            elif self._warn_since is not None and (t - self._warn_since) >= 2.5 and t_no_blink >= 5.0:
                self._state = "WARNING"
            else:
                self._state = "NORMAL"

        return FixationReading(
            state=self._state, risk_score=risk, s_blink=s_blink, s_head=s_head, s_gaze=s_gaze,
            no_blink_seconds=t_no_blink, flags=tuple(flags),
            gaze_offset_x=gx, gaze_offset_y=gy, gaze_dispersion=disp,
        )
