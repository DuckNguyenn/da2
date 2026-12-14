"""Stabilized eye ROI and square mouth ROI matching Direction B training."""
from math import atan2, ceil, cos, degrees, hypot, radians, sin
import cv2
import numpy as np


def square_crop_padded(frame, cx, cy, side):
    """Extract an exact side x side BGR crop centered at (cx, cy) with edge replication."""
    if frame is None or frame.size == 0 or frame.ndim != 3:
        raise ValueError("frame must be a nonempty HxWx3 image")
    side_i = max(2, int(round(float(side))))
    h, w = frame.shape[:2]
    x1 = int(round(float(cx) - side_i / 2.0))
    y1 = int(round(float(cy) - side_i / 2.0))
    x2, y2 = x1 + side_i, y1 + side_i
    src = frame[max(0, y1):min(h, y2), max(0, x1):min(w, x2)]
    if src.size == 0:
        raise ValueError("crop center completely outside frame")
    pl, pt = max(0, -x1), max(0, -y1)
    pr, pb = max(0, x2 - w), max(0, y2 - h)
    crop = cv2.copyMakeBorder(src, pt, pb, pl, pr, cv2.BORDER_REPLICATE) if (pl or pt or pr or pb) else src.copy()
    return crop, (max(0, x1), max(0, y1), min(w, x2), min(h, y2))


def rect_crop_padded(frame, cx, cy, width, height):
    """Extract a width x height BGR crop centered at (cx, cy) with edge replication."""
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


def _face_roll_deg(face, max_roll=55.0):
    rx, ry, lx, ly = map(float, face[4:8])
    d = hypot(lx - rx, ly - ry)
    if d <= 1e-3:
        return 0.0
    limit = float(max_roll)
    return max(-limit, min(limit, degrees(atan2(ly - ry, lx - rx))))


def mouth_square_crop(frame, face, margin_scale=1.0, align_roll=True, max_roll=55.0):
    """Lower-face square ROI anchored on mouth corners and face height for jaw clearance."""
    x, y, w, h = map(float, face[:4])
    if not np.isfinite(face).all() or w <= 0 or h <= 0:
        raise ValueError("invalid face box or landmarks")
    mx1, my1, mx2, my2 = map(float, face[10:14])
    mcx, mcy = (mx1 + mx2) / 2.0, (my1 + my2) / 2.0
    mw = hypot(mx2 - mx1, my2 - my1)
    side = max(24.0, max(2.2 * mw, 0.72 * h) * float(margin_scale))
    roll = _face_roll_deg(face, max_roll=max_roll) if align_roll else 0.0
    if align_roll and abs(roll) >= 1.0:
        rad = radians(roll)
        cx_m = mcx - 0.08 * h * sin(rad)
        cy_m = mcy + 0.08 * h * cos(rad)
        patch_side = side * 1.5 + 8.0
        patch, _ = square_crop_padded(frame, cx_m, cy_m, patch_side)
        ph, pw = patch.shape[:2]
        mat = cv2.getRotationMatrix2D((pw / 2.0, ph / 2.0), roll, 1.0)
        rotated = cv2.warpAffine(patch, mat, (pw, ph), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        crop, _ = square_crop_padded(rotated, pw / 2.0, ph / 2.0, side)
        box = (max(0, int(cx_m - side / 2.0)), max(0, int(cy_m - side / 2.0)),
               min(frame.shape[1], int(ceil(cx_m + side / 2.0))), min(frame.shape[0], int(ceil(cy_m + side / 2.0))))
        return crop, box
    cy = mcy + 0.08 * h
    return square_crop_padded(frame, mcx, cy, side)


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
                     min_scale_face_h_ratio=0.40, align_roll=True, min_eye_width=12, max_roll=55.0):
    """Extract anatomical [left, right] eye crops with yaw scale floor and optional roll alignment."""
    x, y, w, h = map(float, face[:4])
    if not np.isfinite(face).all() or w <= 0 or h <= 0:
        raise ValueError("invalid face landmarks")
    # FaceDetectorYN: 4:6 = anatomical right eye, 6:8 = anatomical left eye.
    rx, ry, lx, ly = map(float, face[4:8])
    d = hypot(lx - rx, ly - ry)
    scale = max(d, float(min_scale_face_h_ratio) * h)
    crop_w = scale * float(width_ratio)
    crop_h = scale * float(height_ratio)
    if crop_w < min_eye_width or crop_h < 4:
        raise ValueError("eye crop too small")
    roll = _face_roll_deg(face, max_roll=max_roll)
    crops, boxes = [], []
    for ex, ey in ((lx, ly), (rx, ry)):
        if align_roll and abs(roll) >= 1.0:
            crop, box = _rotated_eye_crop(frame, ex, ey, crop_w, crop_h, roll)
        else:
            crop, box = rect_crop_padded(frame, ex, ey, crop_w, crop_h)
        if crop.shape[0] < 4 or crop.shape[1] < min_eye_width:
            raise ValueError("truncated eye crop")
        crops.append(crop)
        boxes.append(box)
    return tuple(crops), tuple(boxes)
