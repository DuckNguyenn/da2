"""YuNet detection, image quality, driver tracking and crops from original pixels."""
from dataclasses import dataclass, field
import cv2
import numpy as np

from .models import artifact_path, read_manifest
from .eye_motion import EyeMotion
from .roi_ab import eye_stable_crops, mouth_square_crop


@dataclass
class VisionResult:
    quality: str
    crops: tuple | None = None
    boxes: tuple = ()
    metrics: dict = field(default_factory=dict)
    confidence: float | None = None
    track_changed: bool = False
    eye_quality: str = "usable"
    face: np.ndarray | None = None


def orient_frame(frame, degrees):
    if not degrees:
        return frame
    return cv2.rotate(frame, {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180,
                             270: cv2.ROTATE_90_COUNTERCLOCKWISE}[degrees])


def quality_metrics(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return {"brightness_median": float(np.median(gray)),
            "sharpness": float(cv2.Laplacian(gray, cv2.CV_64F).var()),
            "overexposed_ratio": float(np.mean(gray > 235))}


def assess_quality(metrics, config):
    """Apply the same face/eye gates to live crops or recorded quality metrics."""
    if min(metrics["brightness_median"], metrics["eye_brightness_min"]) < config.min_brightness:
        return "too_dark"
    if metrics["overexposed_ratio"] > config.max_overexposed_ratio:
        return "overexposed"
    if (metrics["sharpness"] < config.min_sharpness
            or metrics["eye_sharpness_min"] < config.min_eye_sharpness):
        return "blurry"
    return "usable"


def crop_box(frame, cx, cy, width, height):
    h, w = frame.shape[:2]
    box = (max(0, int(cx - width / 2)), max(0, int(cy - height / 2)),
           min(w, int(np.ceil(cx + width / 2))), min(h, int(np.ceil(cy + height / 2))))
    x1, y1, x2, y2 = box
    if x2 <= x1 or y2 <= y1:
        raise ValueError("crop outside frame")
    return frame[y1:y2, x1:x2].copy(), box


def _full_face_crop(frame, face, config):
    x, y, w, h = map(float, face[:4])
    return crop_box(frame, x + w / 2, y + h / 2, w * (1 + 2 * config.face_margin), h * (1 + 2 * config.face_margin))


def face_crops(frame, face, config):
    # FaceDetectorYN: 4:6 = anatomical right, 6:8 = anatomical left.
    # Observation retains the driver's anatomical left/right order.
    if config.eye_roi_mode == "stable_aligned":
        eye_crops, eye_boxes = eye_stable_crops(
            frame, face, width_ratio=config.eye_width_ratio, height_ratio=config.eye_height_ratio,
            min_eye_width=config.min_eye_width, align_roll=True,
        )
    else:
        eyes = np.asarray(face[4:8], dtype=float).reshape(2, 2)[::-1]
        d = float(np.linalg.norm(eyes[0] - eyes[1]))
        if not np.isfinite(face).all() or d * config.eye_width_ratio < config.min_eye_width:
            raise ValueError("invalid or tiny eye landmarks")
        eye_results = [crop_box(frame, *eye, d * config.eye_width_ratio, d * config.eye_height_ratio) for eye in eyes]
        if any(crop.shape[0] < 4 or crop.shape[1] < config.min_eye_width for crop, _ in eye_results):
            raise ValueError("truncated eye crop")
        eye_crops = tuple(r[0] for r in eye_results)
        eye_boxes = tuple(r[1] for r in eye_results)
    if config.yawn_roi_mode == "mouth_square":
        yawn_crop, yawn_box = mouth_square_crop(frame, face)
    else:
        yawn_crop, yawn_box = _full_face_crop(frame, face, config)
    return (*eye_crops, yawn_crop), (*eye_boxes, yawn_box)


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    area = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1])
    return intersection / max(area - intersection, 1e-9)


_TILT_ANGLES = (-45, -30, 0, 30, 45)
_TILT_INDEX = {a: i for i, a in enumerate(_TILT_ANGLES)}
_UPRIGHT_FAST_CONF = 0.91
_ANGLE_HYSTERESIS = 0.012
_TILT_RECHECK_INTERVAL = 4


class Vision:
    _det_angle = 0
    _det_probe_tick = 0

    def __init__(self, config):
        self.config = config
        spec = read_manifest(config.manifest)["detector"]
        path = artifact_path(config.manifest, spec)
        cv2.setNumThreads(config.cpu_threads)
        self.detector = cv2.FaceDetectorYN.create(str(path), "", (config.detector_size, config.detector_size),
                                                 config.detector_confidence, 0.3, 5000)
        self.previous_box = None
        self.eye_motion = EyeMotion(config)
        self._det_angle = 0
        self._det_probe_tick = 0

    def _detect_at_angle(self, small, scale, ox, oy, w, h, angle_deg):
        c = self.config
        size = c.detector_size
        if angle_deg == 0:
            inp, inv_m = small, None
        else:
            m = cv2.getRotationMatrix2D((size / 2.0, size / 2.0), angle_deg, 1.0)
            inp = cv2.warpAffine(small, m, (size, size), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))
            inv_m = cv2.invertAffineTransform(m)
        _, found = self.detector.detect(inp)
        candidates, roi_faces = [], []
        if found is not None:
            x1, y1, x2, y2 = c.driver_roi
            for face in found:
                row = face.astype(float).copy()
                if inv_m is not None:
                    pts = row[4:14].reshape(5, 2)
                    pts_h = np.hstack([pts, np.ones((5, 1), dtype=float)])
                    row[4:14] = (pts_h @ inv_m.T).reshape(10)
                    bx, by, bw, bh = row[0], row[1], row[2], row[3]
                    corners = np.array([[bx, by, 1.0], [bx + bw, by, 1.0],
                                        [bx + bw, by + bh, 1.0], [bx, by + bh, 1.0]], dtype=float)
                    orig_c = corners @ inv_m.T
                    bcx = float(orig_c[:, 0].min() + orig_c[:, 0].max()) / 2.0
                    bcy = float(orig_c[:, 1].min() + orig_c[:, 1].max()) / 2.0
                    row[0], row[1] = bcx - bw / 2.0, bcy - bh / 2.0
                row[0] = (row[0] - ox) / scale
                row[1] = (row[1] - oy) / scale
                row[2:4] /= scale
                row[4:14:2] = (row[4:14:2] - ox) / scale
                row[5:14:2] = (row[5:14:2] - oy) / scale
                cx, cy = (row[0] + row[2] / 2) / w, (row[1] + row[3] / 2) / h
                if x1 <= cx <= x2 and y1 <= cy <= y2:
                    roi_faces.append(row)
                    if min(row[2:4]) >= c.min_face_size:
                        candidates.append(row)
        return found, candidates, roi_faces

    def _detect_adaptive(self, small, scale, ox, oy, w, h, timestamp):
        stateful = timestamp is not None
        tracked = self._det_angle if stateful and self._det_angle in _TILT_INDEX else 0
        if stateful:
            self._det_probe_tick += 1
        results = {}

        def probe(ang):
            if ang not in results:
                results[ang] = self._detect_at_angle(small, scale, ox, oy, w, h, ang)
            return results[ang]

        _, cand_t, _ = probe(tracked)
        if tracked == 0 and len(cand_t) > 1:
            return 0, results[0]
        if tracked == 0 and len(cand_t) == 1 and float(cand_t[0][-1]) >= _UPRIGHT_FAST_CONF:
            return 0, results[0]
        if (stateful and tracked != 0 and len(cand_t) == 1
                and float(cand_t[0][-1]) >= _UPRIGHT_FAST_CONF
                and (self._det_probe_tick % _TILT_RECHECK_INTERVAL) != 0):
            return tracked, results[tracked]

        if tracked == 0:
            probe(-30)
            probe(30)
            best_mid = max((-30, 0, 30), key=lambda a: float(results[a][1][0][-1]) if len(results[a][1]) == 1 else -1.0)
            c_mid = float(results[best_mid][1][0][-1]) if len(results[best_mid][1]) == 1 else -1.0
            if best_mid == -30:
                probe(-45)
            elif best_mid == 30:
                probe(45)
            elif c_mid < 0.87:
                probe(-45)
                probe(45)
        else:
            idx = _TILT_INDEX[tracked]
            if idx > 0:
                probe(_TILT_ANGLES[idx - 1])
            if idx + 1 < len(_TILT_ANGLES):
                probe(_TILT_ANGLES[idx + 1])
            if not any(len(results[a][1]) == 1 for a in results):
                for a in _TILT_ANGLES:
                    probe(a)

        if 0 in results and len(results[0][1]) > 1:
            if stateful:
                self._det_angle = 0
            return 0, results[0]

        valid = [a for a, (_, cand, _) in results.items() if len(cand) == 1]
        if valid:
            best_a = max(
                valid,
                key=lambda a: float(results[a][1][0][-1])
                + (_ANGLE_HYSTERESIS if (stateful and a == tracked) else 0.0)
                - 1e-4 * abs(a),
            )
            if stateful:
                self._det_angle = best_a
            return best_a, results[best_a]

        if stateful:
            self._det_angle = 0
        fb = 0 if 0 in results else tracked
        return 0, results[fb]

    def observe(self, frame, timestamp=None):
        c = self.config
        h, w = frame.shape[:2]
        size = c.detector_size
        scale = min(size / w, size / h)
        rw, rh = round(w * scale), round(h * scale)
        ox, oy = (size - rw) // 2, (size - rh) // 2
        small = np.zeros((size, size, 3), np.uint8)
        small[oy:oy + rh, ox:ox + rw] = cv2.resize(frame, (rw, rh))
        det_angle, (found, candidates, roi_faces) = self._detect_adaptive(small, scale, ox, oy, w, h, timestamp)
        # Size is measured in original camera pixels, not the padded detector input.
        largest = max(roi_faces, key=lambda row: min(row[2:4])) if roi_faces else None
        detection_metrics = {"detected_face_count": 0 if found is None else len(found),
                             "faces_in_driver_roi": len(roi_faces),
                             "accepted_face_count": len(candidates),
                             "min_face_size_threshold": c.min_face_size,
                             "face_min_side_pixels": None if largest is None else float(min(largest[2:4])),
                             "detector_rotation_degrees": det_angle}
        if len(candidates) != 1:
            self.eye_motion.reset()
            if candidates:  # ambiguous drivers invalidate the old track
                self.previous_box = None
            quality = "ambiguous_faces" if candidates else "face_too_small" if roi_faces else "no_face"
            confidence = float(largest[-1]) if quality == "face_too_small" else None
            return VisionResult(quality, metrics=detection_metrics, confidence=confidence, eye_quality=quality)
        face = candidates[0]
        try:
            crops, boxes = face_crops(frame, face, c)
            face_crop, face_box = (_full_face_crop(frame, face, c)
                                   if c.yawn_roi_mode == "mouth_square" else (crops[2], boxes[2]))
        except ValueError:
            self.eye_motion.reset()
            return VisionResult("invalid_landmarks", metrics=detection_metrics, confidence=float(face[-1]),
                                eye_quality="invalid_landmarks")
        changed = self.previous_box is None or iou(self.previous_box, face_box) < 0.2
        self.previous_box = face_box
        metrics = {**detection_metrics, **quality_metrics(face_crop)}
        eye_metrics = [quality_metrics(crop) for crop in crops[:2]]
        metrics["eye_brightness_min"] = min(m["brightness_median"] for m in eye_metrics)
        metrics["eye_sharpness_min"] = min(m["sharpness"] for m in eye_metrics)
        metrics["face_sharpness_threshold"] = c.min_sharpness
        metrics["eye_sharpness_threshold"] = c.min_eye_sharpness
        quality = assess_quality(metrics, c)
        if quality != "usable" or changed:
            self.eye_motion.reset()
        eye_quality, motion_metrics = self.eye_motion.update(face, timestamp) if quality == "usable" else (quality, {})
        metrics.update(motion_metrics)
        metrics["eye_quality"] = eye_quality
        return VisionResult(quality, crops, boxes, metrics, float(face[-1]), changed, eye_quality, face.copy())
