"""Direction A: failure-targeted training-only augmentations for eye and yawn native crops."""
import cv2
import numpy as np


def _apply_gamma(image, gamma):
    table = np.clip((np.arange(256, dtype=np.float32) / 255.0) ** gamma * 255.0, 0, 255).astype(np.uint8)
    return cv2.LUT(image, table)


def _apply_motion_blur(image, rng):
    kernel = np.zeros((3, 3), np.float32)
    if rng.random() < 0.5:
        kernel[1, :] = 1.0 / 3.0
    else:
        np.fill_diagonal(kernel, 1.0 / 3.0)
    return cv2.filter2D(image, -1, kernel, borderType=cv2.BORDER_REPLICATE)


def _downsample_upsample(image, min_low, max_low, rng):
    h, w = image.shape[:2]
    short = min(h, w)
    if short <= min_low:
        return image
    target_short = int(rng.integers(min_low, min(short, max_low) + 1))
    scale = target_short / float(short)
    if scale >= 0.98:
        return image
    nw = max(4, round(w * scale))
    nh = max(4, round(h * scale))
    small = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def _photometric_jitter(image, rng, gamma_low, gamma_high):
    if rng.random() < 0.65:
        image = _apply_gamma(image, float(rng.uniform(gamma_low, gamma_high)))
    if rng.random() < 0.5:
        alpha = float(rng.uniform(0.85, 1.15))
        beta = float(rng.uniform(-16.0, 16.0))
        image = np.clip(image.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
    return image


def augment_eye(crop, rng):
    """Simulate yaw foreshortening, landmark jitter, roll, distance blur, and lighting shifts."""
    if crop is None or crop.size == 0 or crop.ndim != 3 or crop.shape[2] != 3:
        raise ValueError("augment_eye requires nonempty HxWx3 BGR uint8 crop")
    image = crop.copy()
    h, w = image.shape[:2]

    # 1. Horizontal aspect-ratio squeeze (oblique yaw foreshortening)
    if rng.random() < 0.50 and w >= 16:
        factor = float(rng.uniform(0.65, 0.92))
        sq_w = max(8, round(w * factor))
        squeezed = cv2.resize(image, (sq_w, h), interpolation=cv2.INTER_AREA)
        pad_l = (w - sq_w) // 2
        pad_r = w - sq_w - pad_l
        image = cv2.copyMakeBorder(squeezed, 0, 0, pad_l, pad_r, cv2.BORDER_REPLICATE)

    # 2. Landmark center jitter (±12%)
    if rng.random() < 0.60:
        dx = float(rng.uniform(-0.12, 0.12) * w)
        dy = float(rng.uniform(-0.12, 0.12) * h)
        mat = np.float32([[1.0, 0.0, dx], [0.0, 1.0, dy]])
        image = cv2.warpAffine(image, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    # 3. Roll rotation (±15 deg)
    if rng.random() < 0.50:
        angle = float(rng.uniform(-15.0, 15.0))
        mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
        image = cv2.warpAffine(image, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    # 4. Distance downsample (16..32 px short side) + mild blurs
    if rng.random() < 0.45:
        image = _downsample_upsample(image, 16, 32, rng)
    if rng.random() < 0.25:
        sigma = float(rng.uniform(0.35, 0.80))
        image = cv2.GaussianBlur(image, (3, 3), sigma, borderType=cv2.BORDER_REPLICATE)
    if rng.random() < 0.15:
        image = _apply_motion_blur(image, rng)

    # 5. Photometric, grayscale, and horizontal flip
    image = _photometric_jitter(image, rng, 0.70, 1.35)
    if rng.random() < 0.15:
        image = cv2.cvtColor(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    if rng.random() < 0.50:
        image = cv2.flip(image, 1)
    return image


def augment_yawn(crop, rng):
    """Simulate distance loss, ROI framing jitter, roll, blur, and lighting shifts."""
    if crop is None or crop.size == 0 or crop.ndim != 3 or crop.shape[2] != 3:
        raise ValueError("augment_yawn requires nonempty HxWx3 BGR uint8 crop")
    image = crop.copy()
    h, w = image.shape[:2]

    # 1. Scale (0.85..1.15) & shift (±10%) + mild rotation (±10 deg)
    if rng.random() < 0.60:
        scale = float(rng.uniform(0.85, 1.15))
        angle = float(rng.uniform(-10.0, 10.0)) if rng.random() < 0.5 else 0.0
        mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, scale)
        mat[0, 2] += float(rng.uniform(-0.10, 0.10) * w)
        mat[1, 2] += float(rng.uniform(-0.10, 0.10) * h)
        image = cv2.warpAffine(image, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    # 2. Distance downsample (40..96 px short side) + mild blurs
    if rng.random() < 0.50:
        image = _downsample_upsample(image, 40, 96, rng)
    if rng.random() < 0.25:
        sigma = float(rng.uniform(0.35, 0.80))
        image = cv2.GaussianBlur(image, (3, 3), sigma, borderType=cv2.BORDER_REPLICATE)
    if rng.random() < 0.15:
        image = _apply_motion_blur(image, rng)

    # 3. Photometric & horizontal flip
    image = _photometric_jitter(image, rng, 0.75, 1.30)
    if rng.random() < 0.50:
        image = cv2.flip(image, 1)
    return image


def augment_crop(task, crop, rng):
    """Dispatch training augmentation by task name ('eye' or 'yawn')."""
    if task == "eye":
        return augment_eye(crop, rng)
    if task == "yawn":
        return augment_yawn(crop, rng)
    raise ValueError(f"unsupported task: {task}")
