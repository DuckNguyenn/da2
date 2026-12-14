"""4-state sequence classification (normal blink, fatigue, microsleep closed/open) & GRU ONNX port."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace
from math import hypot, isfinite
from pathlib import Path
import hashlib
import numpy as np

from .core import probabilities
from .gaze_fixation import FixationReading, GazeFixationTracker
from .head_pose import HeadPoseReading, HeadPoseTracker


STATE_ID = {
    "UNKNOWN": -1,
    "NORMAL_BLINK": 0,
    "CUMULATIVE_FATIGUE": 1,
    "MICROSLEEP_CLOSED": 2,
    "MICROSLEEP_OPEN": 3,
}
ID_TO_STATE = {v: k for k, v in STATE_ID.items()}


@dataclass(frozen=True)
class BehaviorOutcome:
    metrics: dict[str, object]
    alert_reasons: tuple[str, ...] = ()
    warning_reasons: tuple[str, ...] = ()


class SequenceONNXClassifier:
    """Pure ONNX Runtime inference wrapper for trained 16-dim sequence GRU/LSTM models."""

    def __init__(self, onnx_path: str | Path, num_threads: int = 1, min_len: int = 30, seq_len: int = 60) -> None:
        import onnxruntime as ort

        path = Path(onnx_path)
        if not path.is_file():
            raise FileNotFoundError(f"Sequence ONNX model not found: {path}")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = max(1, int(num_threads))
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        self.min_len = int(min_len)
        self.seq_len = int(seq_len)

    def predict(self, seq_txf: np.ndarray) -> tuple[str, np.ndarray] | None:
        if seq_txf.shape[0] < self.min_len:
            return None
        arr = np.asarray(seq_txf[-self.seq_len:], dtype=np.float32)[None, :, :]
        logits = self.session.run([self.output_name], {self.input_name: arr})[0]
        shifted = logits - logits.max(axis=-1, keepdims=True)
        probs = np.exp(shifted)
        probs = (probs / probs.sum(axis=-1, keepdims=True))[0]
        state = ID_TO_STATE.get(int(np.argmax(probs)), "UNKNOWN")
        return state, probs

    def close(self) -> None:
        self.session = None


def _safe_closed(dist) -> float | None:
    norm = probabilities(dist, ("Closed", "Open"))
    return None if norm is None else float(norm["closed"])


def _clamp(v: float, lo: float = -1.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, float(v)))


class BehaviorAnalyzer:
    """Coordinate shared 3D head pose, gaze fixation, 16-dim buffer, and 4-state sequence classification."""

    def __init__(self, config) -> None:
        self.config = config
        self.pose = HeadPoseTracker()
        self.fixation = GazeFixationTracker()
        self.seq_runner = (
            SequenceONNXClassifier(config.sequence_model, num_threads=config.cpu_threads)
            if config.sequence_model
            else None
        )
        self.reset()

    def reset(self) -> None:
        self.pose.reset()
        self.fixation.reset()
        self._buf: deque[np.ndarray] = deque(maxlen=60)
        self._closed_hist: deque[tuple[float, bool]] = deque()
        self._yawn_hist: deque[tuple[float, bool]] = deque()
        self._prev_cycle_total = 0
        self._closed_started: float | None = None
        self._slow_blink_until: float = -1.0
        self._still_since: float | None = None

    def close(self) -> None:
        if self.seq_runner is not None:
            self.seq_runner.close()
            self.seq_runner = None

    def _classify_fsm(self, t: float, usable: bool, status, perclos: float,
                      pose: HeadPoseReading, fix: FixationReading) -> str:
        if not usable:
            return "UNKNOWN"
        if (
            status.eye_closed_seconds >= self.config.monitor.eye_closed_seconds
            or "prolonged_eye_closure" in status.reasons
            or pose.nodding_state == "ALERT"
        ):
            return "MICROSLEEP_CLOSED"
        if fix.state == "ALERT":
            return "MICROSLEEP_OPEN"
        slow_blink_active = t <= self._slow_blink_until
        if (
            status.state == "WARNING"
            or "frequent_yawning" in status.reasons
            or "increased_blinking" in status.reasons
            or slow_blink_active
            or perclos >= 0.15
            or pose.nodding_state == "WARNING"
            or fix.state == "WARNING"
        ):
            return "CUMULATIVE_FATIGUE"
        return "NORMAL_BLINK"

    def update(self, frame: np.ndarray | None, vision, observation, status) -> BehaviorOutcome:
        t = float(observation.timestamp)
        usable = (
            observation.quality == "usable"
            and observation.eye_quality == "usable"
            and vision.face is not None
            and vision.crops is not None
        )
        shape = frame.shape if frame is not None else (self.config.height, self.config.width)
        pose = self.pose.update(t, vision.face, shape, usable=vision.quality == "usable" and vision.face is not None)
        p_l = _safe_closed(observation.left_eye)
        p_r = _safe_closed(observation.right_eye)

        # Track slow blink (400-800 ms) from real eye closure intervals.
        if status.eye_closed is True:
            if self._closed_started is None:
                self._closed_started = t
        elif status.eye_closed is False:
            if self._closed_started is not None:
                dur = t - self._closed_started
                if 0.40 <= dur <= 0.80:
                    self._slow_blink_until = t + 10.0
                self._closed_started = None
        else:
            self._closed_started = None

        left_crop = vision.crops[0] if (vision.crops is not None and usable) else None
        right_crop = vision.crops[1] if (vision.crops is not None and usable) else None
        fix = self.fixation.update(
            t, pose, frame, vision.face, left_crop, right_crop,
            status.eye_closed, status.eye_closed_seconds, status.blink_detected,
        )

        # Rolling PERCLOS (5 s) and rolling yawn ratio (10 s).
        if status.eye_closed is not None:
            self._closed_hist.append((t, bool(status.eye_closed)))
        while self._closed_hist and t - self._closed_hist[0][0] > 5.0:
            self._closed_hist.popleft()
        perclos = sum(1 for _, c in self._closed_hist if c) / len(self._closed_hist) if self._closed_hist else 0.0

        yawn_prob = float(status.yawn_probability) if (status.yawn_probability is not None and isfinite(status.yawn_probability)) else 0.0
        self._yawn_hist.append((t, yawn_prob >= self.config.monitor.yawn_enter_probability))
        while self._yawn_hist and t - self._yawn_hist[0][0] > 10.0:
            self._yawn_hist.popleft()
        yawn_ratio = sum(1 for _, y in self._yawn_hist if y) / len(self._yawn_hist) if self._yawn_hist else 0.0

        if pose.valid and p_l is not None and p_r is not None:
            ang_vel = hypot(hypot(pose.yaw_vel_deg_s, pose.pitch_vel_deg_s), pose.roll_vel_deg_s)
            still = (ang_vel / 90.0) <= 0.10 and fix.gaze_dispersion <= 0.08 and status.eye_closed is not True
            if still:
                self._still_since = self._still_since if self._still_since is not None else t
                still_dur = min(1.0, (t - self._still_since) / 5.0)
            else:
                self._still_since = None
                still_dur = 0.0
            feat = np.array([
                p_l, p_r, 0.5 * (p_l + p_r), yawn_prob,
                _clamp((pose.yaw_deg or 0.0) / 45.0), _clamp((pose.pitch_deg or 0.0) / 45.0), _clamp((pose.roll_deg or 0.0) / 45.0),
                _clamp(ang_vel / 90.0, 0.0, 2.0), _clamp(pose.pitch_vel_deg_s / 90.0, -2.0, 2.0),
                _clamp(fix.gaze_offset_x), _clamp(fix.gaze_offset_y), _clamp(fix.gaze_dispersion, 0.0, 1.0),
                _clamp(status.eye_closed_seconds / 3.0, 0.0, 1.0), still_dur, perclos, yawn_ratio,
            ], dtype=np.float32)
            self._buf.append(feat)
        else:
            self._still_since = None

        fsm_state = self._classify_fsm(t, usable, status, perclos, pose, fix)
        state, source = fsm_state, "fsm"
        if self.seq_runner is not None and usable and len(self._buf) >= self.seq_runner.min_len:
            pred = self.seq_runner.predict(np.stack(self._buf, axis=0))
            if pred is not None:
                gru_state, _ = pred
                # Hard safety rules for prolonged eyes-closed or open-eye gaze fixation never get suppressed.
                state = fsm_state if fsm_state in ("MICROSLEEP_CLOSED", "MICROSLEEP_OPEN") else gru_state
                source = "gru+fsm"

        alert_reasons: list[str] = []
        warning_reasons: list[str] = []
        if pose.nodding_state == "ALERT":
            alert_reasons.append("head_droop" if pose.nodding_reason == "HEAD_DROOP" else "drowsy_nodding")
        elif pose.nodding_state == "WARNING":
            warning_reasons.append("head_nodding_warning")
        if fix.state == "ALERT":
            alert_reasons.append("gaze_fixation_microsleep")
        elif fix.state == "WARNING":
            warning_reasons.append("gaze_fixation_warning")

        metrics: dict[str, object] = {
            "behavior_state": state,
            "behavior_state_id": STATE_ID[state],
            "behavior_source": source,
            "fixation_risk": round(float(fix.risk_score), 4) if fix.risk_score is not None else None,
            "fixation_state": fix.state,
            "no_blink_seconds": round(float(fix.no_blink_seconds), 2),
            "nodding_state": pose.nodding_state,
            "nodding_count": int(pose.nodding_count),
            "rolling_perclos": round(float(perclos), 4),
        }
        return BehaviorOutcome(metrics=metrics, alert_reasons=tuple(alert_reasons), warning_reasons=tuple(warning_reasons))


def behavior_fingerprint(config) -> dict[str, object]:
    seq_sha = None
    if config.sequence_model:
        seq_path = Path(config.sequence_model)
        if seq_path.is_file():
            seq_sha = hashlib.sha256(seq_path.read_bytes()).hexdigest()
    return {"escalation": config.behavior_alert_escalation, "sequence_model_sha256": seq_sha}


def behavior_step(analyzer: BehaviorAnalyzer | None, frame, result, obs, status, escalate: bool):
    if analyzer is None:
        return status
    outcome = analyzer.update(frame, result, obs, status)
    result.metrics.update(outcome.metrics)
    if not escalate or not (outcome.alert_reasons or outcome.warning_reasons):
        return status
    extra = [r for r in (*outcome.alert_reasons, *outcome.warning_reasons) if r not in status.reasons]
    reasons = (*status.reasons, *extra)
    if outcome.alert_reasons:
        return replace(status, state="ALERT", alert=True, reasons=reasons)
    if status.state == "NORMAL":
        return replace(status, state="WARNING", alert=False, reasons=reasons)
    return replace(status, reasons=reasons) if extra else status
