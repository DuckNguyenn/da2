"""Prepare subject-disjoint Direction A+B datasets and optional Kaggle GPU zip bundles."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import re
import sys
import zipfile

import cv2
import yaml

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from model_ab_backup.roi import (
    DEFAULT_YUNET_PATH,
    REPO_ROOT,
    StandaloneVision,
    face_square_crop,
    mouth_square_crop,
    prepare_rgb,
    square_crop_padded,
)

CANONICAL_CLASSES = {
    "eye": ("Closed", "Open"),
    "yawn": ("no_yawn", "yawn"),
}
DEFAULT_CHECKPOINTS = {
    "eye": REPO_ROOT / "models/eye_yawn_win104001_v2/eye.pt",
    "yawn": REPO_ROOT / "models/yawn_20261206/best_yawn.pt",
}
SPLIT_PRIORITY = {"train": 0, "val": 1, "test": 2}


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def map_canonical_label(raw_label, task):
    """Map raw label strings via canonical class names, never by numeric index."""
    expected = CANONICAL_CLASSES[task]
    folded = str(raw_label).strip().casefold()
    for name in expected:
        if name.casefold() == folded:
            return name
    raise ValueError(f"Unknown {task} label: {raw_label!r}")


def enforce_subject_disjoint(records):
    """Verify no subject_id crosses train/val/test boundaries."""
    owners = {}
    for row in records:
        sid = row.get("subject_id")
        if not sid:
            continue
        split = row["split"]
        if sid in owners and owners[sid] != split:
            raise ValueError(f"Subject leakage across splits: {sid} in {owners[sid]} and {split}")
        owners[sid] = split


def deduplicate_cross_split_pixels(records):
    """Keep highest-priority split (test > val > train) if identical prepared pixels appear."""
    best_split = {}
    for row in records:
        key = row["input_sha256"]
        p = SPLIT_PRIORITY[row["split"]]
        if key not in best_split or p > best_split[key]:
            best_split[key] = p
    kept, seen_top = [], {}
    dropped = 0
    for row in records:
        key = row["input_sha256"]
        p = SPLIT_PRIORITY[row["split"]]
        if p < best_split[key]:
            dropped += 1
            continue
        if key in seen_top:
            if seen_top[key] != row["label"]:
                raise ValueError(f"Conflicting labels on identical pixels in {row['split']}: {key}")
            dropped += 1
            continue
        seen_top[key] = row["label"]
        kept.append(row)
    return kept, dropped


def _save_crop(output_dir, rel_path, crop, input_size=224):
    target = output_dir / rel_path
    target.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(target), crop):
        raise RuntimeError(f"Failed to write crop: {target}")
    rgb = prepare_rgb(crop, input_size=input_size)
    return sha256_file(target), sha256_bytes(rgb.tobytes()), list(crop.shape[:2])


def _iter_yolo_cls_samples(dataset_dir, task, limit_per_split=0):
    root = Path(dataset_dir)
    if not (root / "data.yaml").is_file():
        return
    names = yaml.safe_load((root / "data.yaml").read_text(encoding="utf-8"))["names"]
    for split in ("train", "val", "test"):
        img_dir = root / "images" / split
        if not img_dir.is_dir():
            continue
        count = 0
        for img_path in sorted(img_dir.iterdir()):
            if img_path.suffix.lower() not in (".jpg", ".jpeg", ".png", ".bmp", ".webp"):
                continue
            lbl_path = root / "labels" / split / f"{img_path.stem}.txt"
            if not lbl_path.is_file():
                continue
            lines = lbl_path.read_text(encoding="utf-8").splitlines()
            if not lines:
                continue
            cls_idx = int(lines[0].split()[0])
            raw_name = names[cls_idx] if isinstance(names, list) else names[cls_idx]
            yield split, img_path, map_canonical_label(raw_name, task)
            count += 1
            if limit_per_split and count >= limit_per_split:
                break


def _extract_video_frames(video_path, frame_indices):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    frames = {}
    try:
        wanted = sorted(set(frame_indices))
        pos = 0
        for target_idx in wanted:
            if target_idx > pos:
                cap.set(cv2.CAP_PROP_POS_FRAMES, target_idx)
            ok, frame = cap.read()
            if ok and frame is not None:
                frames[target_idx] = frame
            pos = target_idx + 1
    finally:
        cap.release()
    return frames


def _yawdd_subject_id(source_str):
    stem = Path(source_str.replace("\\", "/")).stem
    m = re.match(r"(\d+)-([A-Za-z]+)", stem)
    if m:
        gender = "Female" if "female" in m.group(2).casefold() else "Male"
        return f"yawdd_{gender}_{int(m.group(1))}"
    return f"yawdd_{stem}"


def _hash_bucket(key, modulo):
    return hashlib.sha256(key.encode("utf-8")).digest()[0] % modulo


def _collect_yawdd_video_crops(rows, ext_root, output_dir, vision, args, idx, domain, prefix, split_override=None):
    records = []
    by_video = defaultdict(list)
    for r in rows:
        by_video[r["source"]].append(r)
    for src, vrows in sorted(by_video.items()):
        sid = _yawdd_subject_id(src)
        # Subject 10 is reserved exclusively for Dash test to prevent Mirror->Dash leakage.
        if domain == "yawdd_mirror" and sid == "yawdd_Female_10":
            continue
        vpath = ext_root / src.replace("\\", "/")
        if not vpath.is_file():
            continue
        frames = _extract_video_frames(vpath, [int(r["frame"]) for r in vrows])
        for r in vrows:
            frame = frames.get(int(r["frame"]))
            if frame is None:
                continue
            res = vision.observe(frame)
            if res.yawn_crop is None:
                continue
            split = split_override or r["split"]
            label = map_canonical_label(r["label"], "yawn")
            rel = Path("crops") / split / label / f"{prefix}_{idx:06d}.png"
            fsha, isha, hw = _save_crop(output_dir, rel, res.yawn_crop)
            records.append({
                "id": idx, "file": rel.as_posix(), "split": split, "label": label, "domain": domain,
                "source": Path(src.replace("\\", "/")).name, "subject_id": sid,
                "action": r.get("action", "unknown"), "crop_method": args.roi_mode,
                "hw": hw, "sha256": fsha, "input_sha256": isha,
            })
            idx += 1
    return records, idx


def _sample_yawdd_train_negatives(ext_root, output_dir, vision, args, idx):
    records = []
    mirror_dir = ext_root / "videos_verified_mirror/YawDD dataset/Mirror/Female_mirror"
    if not mirror_dir.is_dir():
        return records, idx
    train_subjects = ("1", "2", "13", "14", "20")
    for sub in train_subjects:
        sid = f"yawdd_Female_{int(sub)}"
        for action, domain in (("Talking", "yawdd_talking_neg"), ("Normal", "yawdd_normal_neg")):
            matches = sorted(mirror_dir.glob(f"{sub}-*-{action}.avi"))
            if not matches:
                continue
            cap = cv2.VideoCapture(str(matches[0]))
            if not cap.isOpened():
                continue
            fidx = taken = 0
            max_frames = min(60, args.limit_per_source) if args.limit_per_source else 60
            try:
                while taken < max_frames:
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        break
                    if fidx % 15 == 0:
                        res = vision.observe(frame)
                        if res.yawn_crop is not None:
                            rel = Path("crops/train/no_yawn") / f"yneg_{idx:06d}.png"
                            fsha, isha, hw = _save_crop(output_dir, rel, res.yawn_crop)
                            records.append({
                                "id": idx, "file": rel.as_posix(), "split": "train", "label": "no_yawn",
                                "domain": domain, "source": matches[0].name, "subject_id": sid,
                                "action": action.lower(), "crop_method": args.roi_mode,
                                "hw": hw, "sha256": fsha, "input_sha256": isha,
                            })
                            idx += 1
                            taken += 1
                    fidx += 1
            finally:
                cap.release()
    return records, idx


def _collect_genki_yawn_negatives(output_dir, vision, args, idx):
    records = []
    genki_dir = REPO_ROOT / ".cache/genki/positive"
    if not genki_dir.is_dir():
        return records, idx
    files = sorted(genki_dir.glob("*.jpg"))
    cap_count = min(350, args.limit_per_source) if args.limit_per_source else 350
    if len(files) > cap_count:
        step = len(files) / cap_count
        files = [files[int(i * step)] for i in range(cap_count)]
    for img_path in files:
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        _, _, candidates = vision.detect_faces(img)
        if not candidates:
            continue
        face = max(candidates, key=lambda r: min(r[2:4]))
        try:
            crop, _ = (mouth_square_crop(img, face) if args.roi_mode == "mouth_square"
                       else face_square_crop(img, face))
        except ValueError:
            continue
        sid = f"genki_{img_path.stem}"
        split = "val" if _hash_bucket(sid, 5) == 0 else "train"
        rel = Path("crops") / split / "no_yawn" / f"genki_{idx:06d}.png"
        fsha, isha, hw = _save_crop(output_dir, rel, crop)
        records.append({
            "id": idx, "file": rel.as_posix(), "split": split, "label": "no_yawn",
            "domain": "genki_smile_neg", "source": img_path.name, "subject_id": sid,
            "action": "smile", "crop_method": args.roi_mode,
            "hw": hw, "sha256": fsha, "input_sha256": isha,
        })
        idx += 1
    return records, idx


def _collect_da2_yawn_distance(output_dir, vision, args, idx):
    records = []
    csv_path = REPO_ROOT / "data_collection/yawn_distance/annotations.csv"
    vid_dir = REPO_ROOT / "data_collection/yawn_distance/videos"
    if not csv_path.is_file() or not vid_dir.is_dir():
        return records, idx
    by_clip = defaultdict(list)
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if row.get("split", "").strip() == "train" and row.get("reviewed", "").strip().lower() == "true":
                by_clip[row["clip_id"].strip()].append(row)
    for clip_id, rows in sorted(by_clip.items()):
        vpath = vid_dir / clip_id
        tpath = vpath.with_suffix(".timestamps.json")
        if not vpath.is_file() or not tpath.is_file():
            continue
        timestamps = json.loads(tpath.read_text(encoding="utf-8")).get("timestamps_seconds", [])
        intervals = [(float(r["start"]), float(r["end"]), map_canonical_label(r["label"], "yawn"),
                      r.get("subject_id", "da2_p01").strip(), r.get("action", "unknown").strip()) for r in rows]
        cap = cv2.VideoCapture(str(vpath))
        if not cap.isOpened():
            continue
        fidx = taken = 0
        try:
            while fidx < len(timestamps):
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                if fidx % 6 == 0:
                    t = float(timestamps[fidx])
                    matched = [iv for iv in intervals if iv[0] <= t <= iv[1]]
                    if len(matched) == 1:
                        _, _, label, sid, action = matched[0]
                        res = vision.observe(frame)
                        if res.yawn_crop is not None:
                            rel = Path("crops/train") / label / f"da2cam_{idx:06d}.png"
                            fsha, isha, hw = _save_crop(output_dir, rel, res.yawn_crop)
                            records.append({
                                "id": idx, "file": rel.as_posix(), "split": "train", "label": label,
                                "domain": "da2_camera", "source": clip_id, "subject_id": f"da2_{sid}",
                                "action": action, "crop_method": args.roi_mode,
                                "hw": hw, "sha256": fsha, "input_sha256": isha,
                            })
                            idx += 1
                            taken += 1
                            if args.limit_per_source and taken >= args.limit_per_source:
                                break
                fidx += 1
        finally:
            cap.release()
    return records, idx


def _prepare_yawn(args, output_dir, vision):
    records, idx = [], 0
    legacy_dir = REPO_ROOT / "kaggle_output/data/yawn_dataset"
    for split, img_path, label in _iter_yolo_cls_samples(legacy_dir, "yawn", args.limit_per_source):
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        crop_method, crop = "face_square_pad", None
        if args.roi_mode == "mouth_square":
            _, _, candidates = vision.detect_faces(img)
            if candidates:
                face = max(candidates, key=lambda r: min(r[2:4]))
                try:
                    crop, _ = mouth_square_crop(img, face)
                    crop_method = "yunet_mouth_square"
                except ValueError:
                    crop = None
        if crop is None:
            h, w = img.shape[:2]
            crop, _ = square_crop_padded(img, w / 2.0, h / 2.0, max(h, w))
        rel = Path("crops") / split / label / f"legacy_{idx:06d}.png"
        fsha, isha, hw = _save_crop(output_dir, rel, crop)
        records.append({
            "id": idx, "file": rel.as_posix(), "split": split, "label": label, "domain": "static",
            "source": "legacy_yawn_dataset", "subject_id": None, "crop_method": crop_method,
            "hw": hw, "sha256": fsha, "input_sha256": isha,
        })
        idx += 1

    ext_root = REPO_ROOT / ".cache/yawn_external_research"
    for fname, domain, prefix, split_ovr in (
        ("yawdd_reviewed_pilot_labels.json", "yawdd_mirror", "mirror", None),
        ("dash_evaluation.json", "yawdd_dash", "dash", "test"),
    ):
        jpath = ext_root / fname
        if not jpath.is_file():
            continue
        raw = json.loads(jpath.read_text(encoding="utf-8"))
        rows = raw if isinstance(raw, list) else raw.get("frames", [])
        if args.limit_per_source:
            rows = rows[:args.limit_per_source]
        part, idx = _collect_yawdd_video_crops(rows, ext_root, output_dir, vision, args, idx, domain, prefix, split_ovr)
        records.extend(part)

    part, idx = _sample_yawdd_train_negatives(ext_root, output_dir, vision, args, idx)
    records.extend(part)
    part, idx = _collect_genki_yawn_negatives(output_dir, vision, args, idx)
    records.extend(part)
    part, idx = _collect_da2_yawn_distance(output_dir, vision, args, idx)
    records.extend(part)

    if args.extra_talking_clip:
        cap = cv2.VideoCapture(str(Path(args.extra_talking_clip)))
        if cap.isOpened():
            fidx = taken = 0
            try:
                while True:
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        break
                    if fidx % 6 == 0:
                        res = vision.observe(frame)
                        if res.quality == "usable" and res.yawn_crop is not None:
                            rel = Path("crops/train/no_yawn") / f"talk_{idx:06d}.png"
                            fsha, isha, hw = _save_crop(output_dir, rel, res.yawn_crop)
                            records.append({
                                "id": idx, "file": rel.as_posix(), "split": "train", "label": "no_yawn",
                                "domain": "talking_hard_neg", "source": Path(args.extra_talking_clip).name,
                                "subject_id": "extra_talking_clip", "crop_method": args.roi_mode,
                                "hw": hw, "sha256": fsha, "input_sha256": isha,
                            })
                            idx += 1
                            taken += 1
                            if args.limit_per_source and taken >= args.limit_per_source:
                                break
                    fidx += 1
            finally:
                cap.release()
    return records


def _cew_family_id(name):
    m = re.search(r"closed_eye_(\d+)", name, re.IGNORECASE)
    return m.group(1) if m else Path(name).stem


def _collect_eye_review_records(rows, output_dir, vision, idx, *, split_override=None, domain, prefix, subject_prefix=None):
    records = []
    for r in rows:
        img = cv2.imread(str(REPO_ROOT / r["path"]))
        if img is None:
            continue
        res = vision.observe(img)
        split = split_override or r["split"]
        if split not in ("train", "val", "test"):
            continue
        fam = str(r.get("photo_family") or "").strip()
        sid = f"{subject_prefix}_{fam}" if (subject_prefix and fam) else None
        for eye_i, raw_lbl in enumerate(r.get("eye_labels", [])):
            if raw_lbl == "Unknown":
                continue
            label = map_canonical_label(raw_lbl, "eye")
            if res.eye_crops is not None:
                crop = res.eye_crops[eye_i]
                method = "eye_stable_aligned"
            else:
                x1, y1, x2, y2 = map(int, r["eye_boxes"][eye_i])
                crop = img[max(0, y1):y2, max(0, x1):x2].copy()
                method = "fallback_box"
            if crop is None or crop.size == 0:
                continue
            rel = Path("crops") / split / label / f"{prefix}_{idx:06d}.png"
            fsha, isha, hw = _save_crop(output_dir, rel, crop)
            records.append({
                "id": idx, "file": rel.as_posix(), "split": split, "label": label,
                "domain": domain, "source": r.get("source", prefix), "subject_id": sid,
                "crop_method": method, "hw": hw, "sha256": fsha, "input_sha256": isha,
            })
            idx += 1
    return records, idx


def _prepare_eye(args, output_dir, vision):
    records = []
    idx = 0
    # 1. Legacy eye dataset (data.yaml has [Open, Closed] -> must map by class name!)
    legacy_dir = REPO_ROOT / "kaggle_output/data/eye_dataset"
    for split, img_path, label in _iter_yolo_cls_samples(legacy_dir, "eye", args.limit_per_source):
        crop = cv2.imread(str(img_path))
        if crop is None:
            continue
        rel = Path("crops") / split / label / f"legacy_{idx:06d}.png"
        fsha, isha, hw = _save_crop(output_dir, rel, crop)
        records.append({
            "id": idx, "file": rel.as_posix(), "split": split, "label": label,
            "domain": "static", "source": "legacy_eye_dataset", "subject_id": None,
            "crop_method": "native_eye_crop", "hw": hw, "sha256": fsha, "input_sha256": isha,
        })
        idx += 1

    # 2. Reviewed ROI labels v2 (re-cropped with Direction B stabilized eye ROI)
    roi_json = REPO_ROOT / "data_reviews/eye_roi_labels_v2.json"
    if roi_json.is_file():
        rows = json.loads(roi_json.read_text(encoding="utf-8")).get("records", [])
        if args.limit_per_source:
            rows = rows[:args.limit_per_source]
        part, idx = _collect_eye_review_records(rows, output_dir, vision, idx, domain="roi", prefix="roi")
        records.extend(part)

    # 3. CEW real blur labels -> strictly held out in test, reserving photo families from CEW train/val
    blur_families = set()
    cew_blur_json = REPO_ROOT / "data_reviews/cew_real_blur_labels.json"
    if cew_blur_json.is_file():
        brows = json.loads(cew_blur_json.read_text(encoding="utf-8")).get("records", [])
        for r in brows:
            blur_families.add(str(r.get("photo_family") or _cew_family_id(r["path"])))
        if args.limit_per_source:
            brows = brows[:args.limit_per_source]
        part, idx = _collect_eye_review_records(
            brows, output_dir, vision, idx, split_override="test",
            domain="cew_blur", prefix="cewblur", subject_prefix="cew",
        )
        records.extend(part)

    # 4. CEW high-res Closed-eye faces (excluding blur families)
    cew_dir = REPO_ROOT / ".cache/cew/faces/dataset_B_FacialImages_highResolution"
    if cew_dir.is_dir():
        cew_files = sorted(p for p in cew_dir.iterdir()
                           if p.suffix.lower() in (".jpg", ".jpeg", ".png")
                           and _cew_family_id(p.name) not in blur_families)
        cap_cew = min(400, args.limit_per_source) if args.limit_per_source else 400
        if len(cew_files) > cap_cew:
            step = len(cew_files) / cap_cew
            cew_files = [cew_files[int(i * step)] for i in range(cap_cew)]
        for img_path in cew_files:
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            res = vision.observe(img)
            if res.eye_crops is None:
                continue
            sid = f"cew_{_cew_family_id(img_path.name)}"
            bucket = _hash_bucket(sid, 8)
            split = "test" if bucket == 0 else "val" if bucket == 1 else "train"
            for crop in res.eye_crops:
                rel = Path("crops") / split / "Closed" / f"cew_{idx:06d}.png"
                fsha, isha, hw = _save_crop(output_dir, rel, crop)
                records.append({
                    "id": idx, "file": rel.as_posix(), "split": split, "label": "Closed",
                    "domain": "cew", "source": img_path.name, "subject_id": sid,
                    "crop_method": "eye_stable_aligned" if args.eye_align_roll else "eye_stable",
                    "hw": hw, "sha256": fsha, "input_sha256": isha,
                })
                idx += 1

    # 5. Reviewed upward-gaze eye labels (same-subject session; tagged separately)
    up_dir = REPO_ROOT / ".cache/eye_up_dec02"
    up_vid = REPO_ROOT / ".cache/eye_upward/20261202T041900_182320Z_eye.avi"
    if (up_dir / "labels.json").is_file() and up_vid.is_file():
        urows = [r for r in json.loads((up_dir / "labels.json").read_text(encoding="utf-8-sig"))
                 if r.get("label") in ("Open", "Closed") and r.get("split") in ("train", "val", "test")]
        if args.limit_per_source:
            urows = urows[:args.limit_per_source]
        frames = _extract_video_frames(up_vid, [int(r["frame"]) for r in urows])
        frame_obs = {}
        for fnum, frame in frames.items():
            frame_obs[fnum] = vision.observe(frame)
        for r in urows:
            res = frame_obs.get(int(r["frame"]))
            if res is not None and res.eye_crops is not None:
                crop = res.eye_crops[int(r["eye"])]
                method = "eye_stable_aligned" if args.eye_align_roll else "eye_stable"
            else:
                crop = cv2.imread(str(up_dir / r["file"]))
                method = "fallback_roi"
            if crop is None or crop.size == 0:
                continue
            split = r["split"]
            label = map_canonical_label(r["label"], "eye")
            rel = Path("crops") / split / label / f"up_{idx:06d}.png"
            fsha, isha, hw = _save_crop(output_dir, rel, crop)
            records.append({
                "id": idx, "file": rel.as_posix(), "split": split, "label": label,
                "domain": "upward_session", "source": up_vid.name, "subject_id": None,
                "same_subject_session": True, "crop_method": method,
                "hw": hw, "sha256": fsha, "input_sha256": isha,
            })
            idx += 1

    # 6. Reviewed camera blur labels -> strictly held out in test
    cam_blur_json = REPO_ROOT / "data_reviews/camera_eye_blur_labels.json"
    if cam_blur_json.is_file():
        crows = json.loads(cam_blur_json.read_text(encoding="utf-8")).get("records", [])
        if args.limit_per_source:
            crows = crows[:args.limit_per_source]
        part, idx = _collect_eye_review_records(
            crows, output_dir, vision, idx, split_override="test",
            domain="camera_blur", prefix="camblur",
        )
        records.extend(part)

    # 7. Optional WIN104001 CSV (same-subject/session; disabled by default)
    if args.include_win_csv:
        csv_path = Path(args.include_win_csv).resolve()
        with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                crop_path = (csv_path.parent / r["file"]).resolve()
                crop = cv2.imread(str(crop_path))
                if crop is None:
                    continue
                split = r["split"].strip()
                label = map_canonical_label(r["label"], "eye")
                rel = Path("crops") / split / label / f"win_{idx:06d}.png"
                fsha, isha, hw = _save_crop(output_dir, rel, crop)
                records.append({
                    "id": idx, "file": rel.as_posix(), "split": split, "label": label,
                    "domain": "win_session", "source": "win104001_csv",
                    "subject_id": "win104001_same_subject", "same_subject_session": True,
                    "crop_method": "existing_roi", "hw": hw, "sha256": fsha, "input_sha256": isha,
                })
                idx += 1
    return records


def build_kaggle_bundle(dataset_dir, task, checkpoint_path, bundle_path):
    """Package dataset.json, crops, checkpoint, and standalone scripts for Kaggle GPU."""
    dataset_dir = Path(dataset_dir).resolve()
    checkpoint_path = Path(checkpoint_path).resolve()
    bundle_path = Path(bundle_path).resolve()
    bundle_path.parent.mkdir(parents=True, exist_ok=True)
    ab_dir = Path(__file__).resolve().parent
    with zipfile.ZipFile(bundle_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(dataset_dir / "dataset.json", "dataset/dataset.json")
        for crop_file in sorted((dataset_dir / "crops").rglob("*.png")):
            zf.write(crop_file, f"dataset/{crop_file.relative_to(dataset_dir).as_posix()}")
        zf.write(checkpoint_path, f"checkpoints/{checkpoint_path.name}")
        for py in ("__init__.py", "roi.py", "augment.py", "train_gpu.py"):
            zf.write(ab_dir / py, f"model_ab_backup/{py}")
        cmd = (
            f"python model_ab_backup/train_gpu.py --dataset dataset "
            f"--checkpoint checkpoints/{checkpoint_path.name} "
            f"--output output_{task} --task {task} --unfreeze-from 6\n"
        )
        zf.writestr("RUN_ON_KAGGLE.txt", cmd)
    return bundle_path


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", required=True, choices=("yawn", "eye"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--roi-mode", default="mouth_square", choices=("mouth_square", "face_square"))
    p.add_argument("--eye-align-roll", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--yunet-path", type=Path, default=DEFAULT_YUNET_PATH)
    p.add_argument("--limit-per-source", type=int, default=0)
    p.add_argument("--extra-talking-clip", type=Path, default=None)
    p.add_argument("--include-win-csv", type=Path, default=None)
    p.add_argument("--build-kaggle-bundle", type=Path, default=None)
    p.add_argument("--checkpoint", type=Path, default=None)
    args = p.parse_args(argv)

    output_dir = args.output.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    vision = StandaloneVision(
        yunet_path=args.yunet_path,
        yawn_roi_mode=args.roi_mode,
        eye_align_roll=args.eye_align_roll,
        min_face_size=40,
        select_primary_face=True,
    )
    records = _prepare_yawn(args, output_dir, vision) if args.task == "yawn" else _prepare_eye(args, output_dir, vision)
    enforce_subject_disjoint(records)
    records, dropped = deduplicate_cross_split_pixels(records)
    summary = dict(Counter(f"{r['split']}/{r['label']}/{r['domain']}" for r in records))
    payload = {
        "schema_version": 1,
        "task": args.task,
        "classes": list(CANONICAL_CLASSES[args.task]),
        "roi_mode": args.roi_mode if args.task == "yawn" else ("eye_stable_aligned" if args.eye_align_roll else "eye_stable"),
        "dropped_duplicate_pixels": dropped,
        "counts": summary,
        "total_records": len(records),
        "records": records,
    }
    (output_dir / "dataset.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"total_records": len(records), "dropped": dropped, "counts": summary}, ensure_ascii=False, indent=2))
    if args.build_kaggle_bundle:
        ckpt = args.checkpoint or DEFAULT_CHECKPOINTS[args.task]
        zip_path = build_kaggle_bundle(output_dir, args.task, ckpt, args.build_kaggle_bundle)
        print(f"Bundle written: {zip_path}")


if __name__ == "__main__":
    main()
