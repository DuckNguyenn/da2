"""Inspect FL3D glasses subjects and build subject-disjoint RGB eye-glasses datasets."""
import argparse
from collections import Counter
import json
from pathlib import Path
import random
import shutil
import sys

import cv2
import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from driver_monitor.eyewear import EyewearModel
from model_ab_backup.prepare_data import (
    CANONICAL_CLASSES,
    _save_crop,
    build_kaggle_bundle,
    deduplicate_cross_split_pixels,
    enforce_subject_disjoint,
)
from model_ab_backup.roi import DEFAULT_YUNET_PATH, REPO_ROOT, StandaloneVision

FL3D_DIR = REPO_ROOT / ".cache/external_glasses/fl3d/classification_frames"
DEFAULT_EYEWEAR = REPO_ROOT / "models/eyewear_selector/manifest.json"
DEFAULT_BASE_DATASET = REPO_ROOT / "model_ab_backup/workspace/datasets_v2/eye/dataset.json"
DEFAULT_CHECKPOINT = REPO_ROOT / "models/eye_yawn_ab_v2/best_eye.pt"


def _even_indices(n, k):
    if n <= 0 or k <= 0:
        return []
    if n <= k:
        return list(range(n))
    return sorted({int(round(i * (n - 1) / (k - 1))) for i in range(k)})


def _frame_sort_key(name):
    digits = "".join(ch for ch in name if ch.isdigit())
    return (int(digits) if digits else -1, name)


def _detect_with_fallback(vision, img):
    res = vision.observe(img, min_brightness=0.0, min_sharpness=0.0, min_eye_sharpness=0.0, max_overexposed=1.0)
    if res.quality == "usable" and res.eye_crops is not None:
        return res, False
    h, w = img.shape[:2]
    pad_y, pad_x = max(16, h // 4), max(16, w // 4)
    padded = cv2.copyMakeBorder(img, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_REPLICATE)
    res_p = vision.observe(padded, min_brightness=0.0, min_sharpness=0.0, min_eye_sharpness=0.0, max_overexposed=1.0)
    if res_p.quality == "usable" and res_p.eye_crops is not None:
        return res_p, True
    return res, False


def _render_contact_sheet(tiles, out_path, cols=6, tile_w=260, tile_h=300):
    if not tiles:
        return
    rows = (len(tiles) + cols - 1) // cols
    canvas = np.full((rows * tile_h, cols * tile_w, 3), 24, dtype=np.uint8)
    for idx, (img, line1, line2) in enumerate(tiles):
        r, c = divmod(idx, cols)
        y0, x0 = r * tile_h, c * tile_w
        h, w = img.shape[:2]
        scale = min((tile_w - 12) / w, (tile_h - 46) / h)
        rw, rh = max(1, int(w * scale)), max(1, int(h * scale))
        resized = cv2.resize(img, (rw, rh), interpolation=cv2.INTER_AREA)
        dx, dy = x0 + (tile_w - rw) // 2, y0 + 6
        canvas[dy:dy + rh, dx:dx + rw] = resized
        cv2.putText(canvas, line1, (x0 + 6, y0 + tile_h - 22), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (235, 235, 235), 1, cv2.LINE_AA)
        cv2.putText(canvas, line2, (x0 + 6, y0 + tile_h - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (160, 230, 160), 1, cv2.LINE_AA)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas)


def _render_eye_spotcheck(records, dataset_dir, out_path, per_class=16, seed=42):
    rng = random.Random(seed)
    tiles = []
    for label in ("Closed", "Open"):
        subset = [r for r in records if r.get("domain") == "fl3d_glasses" and r["label"] == label]
        by_split = {s: [r for r in subset if r["split"] == s] for s in ("train", "val", "test")}
        chosen = []
        per_split = max(1, per_class // 3)
        for s in ("train", "val", "test"):
            pool = by_split[s]
            chosen.extend(rng.sample(pool, min(per_split, len(pool))))
        remaining = [r for r in subset if r not in chosen]
        need = max(0, per_class - len(chosen))
        if need and remaining:
            chosen.extend(rng.sample(remaining, min(need, len(remaining))))
        for r in chosen[:per_class]:
            crop = cv2.imread(str(dataset_dir / r["file"]))
            if crop is not None:
                tiles.append((crop, f"{label} | {r['split']}", str(r.get("subject_id", ""))))
    if tiles:
        _render_contact_sheet(tiles, out_path, cols=8, tile_w=170, tile_h=150)


def cmd_inspect(args):
    vdirs = sorted([d for d in args.fl3d_dir.iterdir() if d.is_dir() and (d / "annotations_final.json").is_file()])
    vision = StandaloneVision(yunet_path=args.yunet_path, min_face_size=40, select_primary_face=True)
    eyewear = EyewearModel(args.eyewear_manifest)
    rows, total_raw, total_pad, total_checked = [], 0, 0, 0
    try:
        for vd in vdirs:
            ann = json.loads((vd / "annotations_final.json").read_text(encoding="utf-8"))
            counts = Counter(v.get("driver_state", "other") for v in ann.values())
            keys = sorted(ann.keys(), key=_frame_sort_key)
            am_keys = [k for k in keys if ann[k].get("driver_state") in ("alert", "microsleep")]
            probe_keys = [am_keys[i] for i in _even_indices(len(am_keys), 8)] if am_keys else [keys[i] for i in _even_indices(len(keys), 8)]
            g_scores, best_img, best_score = [], None, -1.0
            raw_hits = pad_hits = 0
            for k in probe_keys:
                img = cv2.imread(str(vd / k))
                if img is None:
                    continue
                total_checked += 1
                res_raw = vision.observe(img, min_brightness=0.0, min_sharpness=0.0, min_eye_sharpness=0.0, max_overexposed=1.0)
                if res_raw.quality == "usable":
                    raw_hits += 1
                    total_raw += 1
                    total_pad += 1
                    pad_hits += 1
                else:
                    res_fb, used_pad = _detect_with_fallback(vision, img)
                    if used_pad and res_fb.quality == "usable":
                        pad_hits += 1
                        total_pad += 1
                gp = eyewear.predict(img)
                g_scores.append(gp)
                if best_img is None or (ann[k].get("driver_state") == "alert" and gp >= best_score):
                    best_img, best_score = img, gp
            mean_g = float(np.mean(g_scores)) if g_scores else 0.0
            max_g = float(np.max(g_scores)) if g_scores else 0.0
            rows.append({
                "video": vd.name, "alert": counts.get("alert", 0), "microsleep": counts.get("microsleep", 0),
                "yawning": counts.get("yawning", 0), "mean_g": mean_g, "max_g": max_g,
                "raw_det": f"{raw_hits}/{len(probe_keys)}", "fb_det": f"{pad_hits}/{len(probe_keys)}",
                "img": best_img,
            })
    finally:
        eyewear.close()

    rows.sort(key=lambda r: (-r["mean_g"], r["video"]))
    print(f"Inspected {len(rows)} videos ({total_checked} frames): raw YuNet={total_raw}/{total_checked}, with_pad_fb={total_pad}/{total_checked}")
    print(f"{'VIDEO':16s} | {'MEAN_G':6s} | {'MAX_G':6s} | {'ALERT':5s} | {'SLEEP':5s} | {'YAWN':5s} | {'RAW':5s} | {'PAD_FB':6s}")
    for r in rows:
        print(f"{r['video']:16s} | {r['mean_g']:6.3f} | {r['max_g']:6.3f} | {r['alert']:5d} | {r['microsleep']:5d} | {r['yawning']:5d} | {r['raw_det']:5s} | {r['fb_det']:6s}")
    tiles = [
        (r["img"], f"{r['video']} | g={r['mean_g']:.2f}", f"A={r['alert']} M={r['microsleep']} Y={r['yawning']}")
        for r in rows if r["img"] is not None
    ]
    _render_contact_sheet(tiles, args.contact_sheet)
    print(f"Contact sheet written: {args.contact_sheet}")


def cmd_build(args):
    split_cfg = json.loads(args.split_json.read_text(encoding="utf-8"))
    base_data = json.loads(args.base_dataset.read_text(encoding="utf-8"))
    base_dir = args.base_dataset.parent
    out_dir = args.output.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    records = []
    for r in base_data["records"]:
        rec = dict(r)
        src = base_dir / r["file"]
        dst = out_dir / r["file"]
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        rec["id"] = len(records)
        records.append(rec)

    vision = StandaloneVision(yunet_path=args.yunet_path, eye_align_roll=True, min_face_size=40, select_primary_face=True)
    fl3d_stats = Counter()
    for item in split_cfg["videos"]:
        vid = item["video"]
        split = item["split"]
        subject_id = item["subject_id"]
        vd = args.fl3d_dir / vid
        ann = json.loads((vd / "annotations_final.json").read_text(encoding="utf-8"))
        valid_by_label = {}
        for state, label in (("alert", "Open"), ("microsleep", "Closed")):
            state_keys = sorted([k for k, v in ann.items() if v.get("driver_state") == state], key=_frame_sort_key)
            cand_keys = [state_keys[i] for i in _even_indices(len(state_keys), min(len(state_keys), args.frames_per_class * 4))]
            valid_frames = []
            for k in cand_keys:
                img = cv2.imread(str(vd / k))
                if img is None:
                    fl3d_stats["unread"] += 1
                    continue
                res, used_pad = _detect_with_fallback(vision, img)
                if res.quality != "usable" or res.eye_crops is None or any(min(c.shape[:2]) < 16 for c in res.eye_crops):
                    fl3d_stats["det_skip"] += 1
                    continue
                valid_frames.append((k, res.eye_crops, used_pad))
            valid_by_label[label] = valid_frames

        target_n = min(args.frames_per_class, len(valid_by_label["Open"]), len(valid_by_label["Closed"]))
        for label in ("Open", "Closed"):
            pool = valid_by_label[label]
            chosen = [pool[i] for i in _even_indices(len(pool), target_n)]
            for k, eye_crops, used_pad in chosen:
                fl3d_stats["det_pad" if used_pad else "det_raw"] += 1
                stem = Path(k).stem
                for side_tag, crop in zip(("L", "R"), eye_crops):
                    rel = Path("crops") / split / label / f"fl3dg_{vid}_{stem}_{side_tag}.png"
                    fsha, isha, hw = _save_crop(out_dir, rel, crop)
                    records.append({
                        "id": len(records),
                        "file": rel.as_posix(),
                        "split": split,
                        "label": label,
                        "domain": "fl3d_glasses",
                        "source": "fl3d_nitymed",
                        "subject_id": subject_id,
                        "has_glasses": True,
                        "video_id": vid,
                        "crop_method": "eye_stable_aligned",
                        "hw": hw,
                        "sha256": fsha,
                        "input_sha256": isha,
                    })
                    fl3d_stats[f"kept_{split}_{label}"] += 1

    enforce_subject_disjoint(records)
    records, dropped = deduplicate_cross_split_pixels(records)
    for i, r in enumerate(records):
        r["id"] = i
    summary = dict(Counter(f"{r['split']}/{r['label']}/{r['domain']}" for r in records))
    payload = {
        "schema_version": 1,
        "task": "eye",
        "classes": list(CANONICAL_CLASSES["eye"]),
        "roi_mode": "eye_stable_aligned",
        "dropped_duplicate_pixels": dropped,
        "counts": summary,
        "total_records": len(records),
        "records": records,
    }
    (out_dir / "dataset.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    _render_eye_spotcheck(records, out_dir, args.spotcheck)
    print(json.dumps({"total_records": len(records), "dropped": dropped, "fl3d_stats": dict(fl3d_stats), "counts": summary}, indent=2, ensure_ascii=False))
    if args.build_kaggle_bundle:
        zip_path = build_kaggle_bundle(out_dir, "eye", args.checkpoint, args.build_kaggle_bundle)
        print(f"Bundle written: {zip_path}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    pi = sub.add_parser("inspect")
    pi.add_argument("--fl3d-dir", type=Path, default=FL3D_DIR)
    pi.add_argument("--yunet-path", type=Path, default=DEFAULT_YUNET_PATH)
    pi.add_argument("--eyewear-manifest", type=Path, default=DEFAULT_EYEWEAR)
    pi.add_argument("--contact-sheet", type=Path, default=REPO_ROOT / ".cache/external_glasses/fl3d_contact_sheet.jpg")

    pb = sub.add_parser("build")
    pb.add_argument("--fl3d-dir", type=Path, default=FL3D_DIR)
    pb.add_argument("--split-json", type=Path, default=REPO_ROOT / ".cache/external_glasses/fl3d_glasses_split.json")
    pb.add_argument("--base-dataset", type=Path, default=DEFAULT_BASE_DATASET)
    pb.add_argument("--output", type=Path, default=REPO_ROOT / "model_ab_backup/workspace/datasets_eye_glasses_v1")
    pb.add_argument("--yunet-path", type=Path, default=DEFAULT_YUNET_PATH)
    pb.add_argument("--frames-per-class", type=int, default=80)
    pb.add_argument("--spotcheck", type=Path, default=REPO_ROOT / ".cache/external_glasses/fl3d_eye_crops_spotcheck.jpg")
    pb.add_argument("--build-kaggle-bundle", type=Path, default=None)
    pb.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)

    args = p.parse_args(argv)
    cmd_inspect(args) if args.cmd == "inspect" else cmd_build(args)


if __name__ == "__main__":
    main()
