"""Direction B: standalone YuNet detection, stabilized eye ROI, and square mouth/face ROI."""
from dataclasses import dataclass, field
from math import atan2, ceil, degrees, hypot
from pathlib import Path
import cv2
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_YUNET_PATH = REPO_ROOT / "models/face_detection_yunet_2023mar.onnx"


def prepare_rgb(crop, input_size=224):
    """PIL shorter-side bilinear resize + center crop matching runtime inference."""
    if crop is None or crop.size == 0 or crop.ndim != 3 or crop.shape[2] != 3 or crop.dtype != np.uint8:
        raise ValueError("classifier requires a nonempty BGR uint8 crop")
    image = Image.fromarray(crop[:, :, ::-1])
    w, h = image.size
    if w <= h:
        size = (input_size, max(input_size, int(input_size * h / w)))
    else:
        size = (max(input_size, int(input_size * w / h)), input_size)
    image = image.resize(size, Image.Resampling.BILINEAR)
    left, top = round((size[0] - input_size) / 2), round((size[1] - input_size) / 2)
    return np.array(image.crop((left, top, left + input_size, top + input_size)), dtype=np.uint8)


def prepare_tensor(rgb):
    """Convert uint8 RGB image to NCHW float32 tensor in [0, 1]."""
    data = rgb.astype(np.float32) / 255.0
    return np.ascontiguousarray(data.transpose(2, 0, 1)[None])


def square_crop_padded(frame, cx, cy, side):
    """Extract exact side x side BGR crop centered at (cx, cy) with edge replication."""
    if frame is None or frame.size == 0 or frame.ndim != 3:
        raise ValueError("frame must be a nonempty HxWx3 image")
    side_i = max(2, int(round(float(side))))
    h, w = frame.shape[:2]
    x1 = int(round(float(cx) - side_i / 2.0))
    y1 = int(round(float(cy) - side_i / 2.0))
    x2 = x1 + side_i
    y2 = y1 + side_i
    pad_left = max(0, -x1)
    pad_top = max(0, -y1)
    pad_right = max(0, x2 - w)
    pad_bottom = max(0, y2 - h)
    src = frame[max(0, y1):min(h, y2), max(0, x1):min(w, x2)]
    if src.size == 0:
        raise ValueError("crop center completely outside frame")
    if pad_left or pad_top or pad_right or pad_bottom:
        crop = cv2.copyMakeBorder(src, pad_top, pad_bottom, pad_left, pad_right, cv2.BORDER_REPLICATE)
    else:
        crop = src.copy()
    return crop, (max(0, x1), max(0, y1), min(w, x2), min(h, y2))


def rect_crop_padded(frame, cx, cy, width, height):
    """Extract width x height BGR crop centered at (cx, cy) with edge replication."""
    h, w = frame.shape[:2]
    cw = max(2, int(round(float(width))))
    ch = max(2, int(round(float(height))))
    x1 = int(round(float(cx) - cw / 2.0))
    y1 = int(round(float(cy) - ch / 2.0))
    x2, y2 = x1 + cw, y1 + ch
    src = frame[max(0, y1):min(h, y2), max(0, x1):min(w, x2)]
    if src.size == 0:
        raise ValueError("rect crop outside frame")
    pl, pt = max(0, -x1), max(0, -y1)
    pr, pb = max(0, x2 - w), max(0, y2 - h)
    crop = cv2.copyMakeBorder(src, pt, pb, pl, pr, cv2.BORDER_REPLICATE) if (pl or pt or pr or pb) else src.copy()
    return crop, (max(0, x1), max(0, y1), min(w, x2), min(h, y2))


def mouth_square_crop(frame, face, margin_scale=1.0):
    """Lower-face square ROI anchored on mouth corners and face height for jaw clearance."""
    x, y, w, h = map(float, face[:4])
    if not np.isfinite(face).all() or w <= 0 or h <= 0:
        raise ValueError("invalid face box or landmarks")
    mx1, my1, mx2, my2 = map(float, face[10:14])
    mcx, mcy = (mx1 + mx2) / 2.0, (my1 + my2) / 2.0
    mw = hypot(mx2 - mx1, my2 - my1)
    cy = mcy + 0.08 * h
    side = max(24.0, max(2.2 * mw, 0.72 * h) * float(margin_scale))
    return square_crop_padded(frame, mcx, cy, side)


def face_square_crop(frame, face, face_margin=0.10):
    """Square full-face ROI so CenterCrop never clips forehead or chin."""
    x, y, w, h = map(float, face[:4])
    if not np.isfinite(face[:4]).all() or w <= 0 or h <= 0:
        raise ValueError("invalid face box")
    side = max(24.0, max(w, h) * (1.0 + 2.0 * float(face_margin)))
    return square_crop_padded(frame, x + w / 2.0, y + h / 2.0, side)


def _rotated_eye_crop(frame, ex, ey, crop_w, crop_h, roll_deg):
    patch_side = max(crop_w, crop_h) * 1.6 + 8.0
    patch, _ = square_crop_padded(frame, ex, ey, patch_side)
    ph, pw = patch.shape[:2]
    mat = cv2.getRotationMatrix2D((pw / 2.0, ph / 2.0), roll_deg, 1.0)
    rotated = cv2.warpAffine(patch, mat, (pw, ph), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    crop, _ = rect_crop_padded(rotated, pw / 2.0, ph / 2.0, crop_w, crop_h)
    box = (max(0, int(ex - crop_w / 2.0)), max(0, int(ey - crop_h / 2.0)),
           min(frame.shape[1], int(ceil(ex + crop_w / 2.0))), min(frame.shape[0], int(ceil(ey + crop_h / 2.0))))
    return crop, box


def eye_stable_crops(frame, face, width_ratio=0.8, height_ratio=0.6,
                     min_scale_face_h_ratio=0.40, align_roll=True, min_eye_width=12):
    """Extract anatomical [left, right] eye crops with yaw scale floor and optional roll alignment."""
    x, y, w, h = map(float, face[:4])
    if not np.isfinite(face).all() or w <= 0 or h <= 0:
        raise ValueError("invalid face landmarks")
    # FaceDetectorYN: 4:6 = anatomical right eye (left in image), 6:8 = anatomical left eye.
    rx, ry, lx, ly = map(float, face[4:8])
    d = hypot(lx - rx, ly - ry)
    scale = max(d, float(min_scale_face_h_ratio) * h)
    crop_w = scale * float(width_ratio)
    crop_h = scale * float(height_ratio)
    if crop_w < min_eye_width or crop_h < 4:
        raise ValueError("eye crop too small")
    raw_roll = degrees(atan2(ly - ry, lx - rx)) if d > 1e-3 else 0.0
    roll = max(-25.0, min(25.0, raw_roll))
    eyes = [(lx, ly), (rx, ry)]  # driver anatomical left, then right
    crops, boxes = [], []
    for ex, ey in eyes:
        if align_roll and abs(roll) >= 1.0:
            crop, box = _rotated_eye_crop(frame, ex, ey, crop_w, crop_h, roll)
        else:
            crop, box = rect_crop_padded(frame, ex, ey, crop_w, crop_h)
        if crop.shape[0] < 4 or crop.shape[1] < min_eye_width:
            raise ValueError("truncated eye crop")
        crops.append(crop)
        boxes.append(box)
    metrics = {"inter_ocular_px": d, "eye_scale_px": scale, "eye_roll_deg": roll, "face_h_px": h}
    return tuple(crops), tuple(boxes), metrics


def quality_metrics(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return {
        "brightness_median": float(np.median(gray)),
        "sharpness": float(cv2.Laplacian(gray, cv2.CV_64F).var()),
        "overexposed_ratio": float(np.mean(gray > 235)),
    }


@dataclass
class VisionABResult:
    quality: str
    eye_crops: tuple | None = None
    yawn_crop: np.ndarray | None = None
    eye_boxes: tuple = ()
    yawn_box: tuple = ()
    metrics: dict = field(default_factory=dict)
    confidence: float | None = None


class StandaloneVision:
    """Self-contained YuNet detector + Direction B ROI extractor (read-only on models/face_detection_yunet_2023mar.onnx)."""

    def __init__(self, yunet_path=DEFAULT_YUNET_PATH, detector_size=320, detector_confidence=0.8,
                 driver_roi=(0.0, 0.0, 1.0, 1.0), min_face_size=60, min_eye_width=12,
                 yawn_roi_mode="mouth_square", eye_align_roll=True,
                 min_scale_face_h_ratio=0.40, select_primary_face=True, cpu_threads=2):
        if yawn_roi_mode not in ("mouth_square", "face_square"):
            raise ValueError(f"unsupported yawn_roi_mode: {yawn_roi_mode}")
        self.detector_size = int(detector_size)
        self.detector_confidence = float(detector_confidence)
        self.driver_roi = tuple(driver_roi)
        self.min_face_size = int(min_face_size)
        self.min_eye_width = int(min_eye_width)
        self.yawn_roi_mode = yawn_roi_mode
        self.eye_align_roll = bool(eye_align_roll)
        self.min_scale_face_h_ratio = float(min_scale_face_h_ratio)
        self.select_primary_face = bool(select_primary_face)
        cv2.setNumThreads(int(cpu_threads))
        self.detector = cv2.FaceDetectorYN.create(
            str(Path(yunet_path).resolve()), "",
            (self.detector_size, self.detector_size), self.detector_confidence, 0.3, 5000,
        )

    def detect_faces(self, frame):
        h, w = frame.shape[:2]
        size = self.detector_size
        scale = min(size / w, size / h)
        rw, rh = round(w * scale), round(h * scale)
        ox, oy = (size - rw) // 2, (size - rh) // 2
        small = np.zeros((size, size, 3), np.uint8)
        small[oy:oy + rh, ox:ox + rw] = cv2.resize(frame, (rw, rh))
        _, found = self.detector.detect(small)
        roi_faces, candidates = [], []
        if found is not None:
            x1, y1, x2, y2 = self.driver_roi
            for face in found:
                row = face.astype(float).copy()
                row[0] = (row[0] - ox) / scale
                row[1] = (row[1] - oy) / scale
                row[2:4] /= scale
                row[4:14:2] = (row[4:14:2] - ox) / scale
                row[5:14:2] = (row[5:14:2] - oy) / scale
                cx, cy = (row[0] + row[2] / 2.0) / w, (row[1] + row[3] / 2.0) / h
                if x1 <= cx <= x2 and y1 <= cy <= y2:
                    roi_faces.append(row)
                    if min(row[2:4]) >= self.min_face_size:
                        candidates.append(row)
        return found, roi_faces, candidates

    def observe(self, frame, min_brightness=20.0, min_sharpness=12.0, min_eye_sharpness=5.0, max_overexposed=0.65):
        found, roi_faces, candidates = self.detect_faces(frame)
        metrics = {
            "detected_face_count": 0 if found is None else len(found),
            "faces_in_driver_roi": len(roi_faces),
            "accepted_face_count": len(candidates),
        }
        if not candidates:
            quality = "face_too_small" if roi_faces else "no_face"
            return VisionABResult(quality, metrics=metrics)
        if len(candidates) > 1 and not self.select_primary_face:
            return VisionABResult("ambiguous_faces", metrics=metrics)
        face = max(candidates, key=lambda r: min(r[2:4]))
        try:
            eye_crops, eye_boxes, eye_geo = eye_stable_crops(
                frame, face, min_scale_face_h_ratio=self.min_scale_face_h_ratio,
                align_roll=self.eye_align_roll, min_eye_width=self.min_eye_width,
            )
            if self.yawn_roi_mode == "mouth_square":
                yawn_crop, yawn_box = mouth_square_crop(frame, face)
            else:
                yawn_crop, yawn_box = face_square_crop(frame, face)
        except ValueError:
            return VisionABResult("invalid_landmarks", metrics=metrics, confidence=float(face[-1]))
        metrics.update(eye_geo)
        ym = quality_metrics(yawn_crop)
        ems = [quality_metrics(c) for c in eye_crops]
        metrics.update(ym)
        metrics["eye_brightness_min"] = min(m["brightness_median"] for m in ems)
        metrics["eye_sharpness_min"] = min(m["sharpness"] for m in ems)
        if min(metrics["brightness_median"], metrics["eye_brightness_min"]) < min_brightness:
            quality = "too_dark"
        elif metrics["overexposed_ratio"] > max_overexposed:
            quality = "overexposed"
        elif metrics["sharpness"] < min_sharpness or metrics["eye_sharpness_min"] < min_eye_sharpness:
            quality = "blurry"
        else:
            quality = "usable"
        return VisionABResult(quality, eye_crops, yawn_crop, eye_boxes, yawn_box, metrics, float(face[-1]))
