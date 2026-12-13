"""Standalone ONNX video/camera replay evaluator using Direction B ROI and Monitor."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import onnxruntime as ort

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from driver_monitor.core import Monitor, MonitorConfig, Observation
from model_ab_backup.roi import DEFAULT_YUNET_PATH, StandaloneVision, prepare_rgb, prepare_tensor

DEFAULT_EYE_ONNX = Path(__file__).resolve().parents[1] / "models/eye_yawn_win104001_v2/eye.onnx"
DEFAULT_YAWN_ONNX = Path(__file__).resolve().parents[1] / "models/yawn_20261206/best_yawn.onnx"


class OnnxBinaryClassifier:
    def __init__(self, onnx_path, classes, threads=2):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        self.classes = list(classes)
        self.sess = ort.InferenceSession(str(Path(onnx_path).resolve()), opts, providers=["CPUExecutionProvider"])
        self.input_name = self.sess.get_inputs()[0].name

    def predict(self, crop):
        rgb = prepare_rgb(crop, 224)
        out = self.sess.run(None, {self.input_name: prepare_tensor(rgb)})[0]
        vals = np.asarray(out, dtype=np.float64).reshape(-1)
        if np.any(vals < -0.001) or abs(vals.sum() - 1.0) > 0.02:
            vals = np.exp(vals - vals.max())
        vals = np.maximum(vals, 0.0)
        vals /= vals.sum()
        return dict(zip(self.classes, map(float, vals)))


def run_demo(args):
    vision = StandaloneVision(
        yunet_path=args.yunet_path,
        yawn_roi_mode=args.yawn_roi_mode,
        eye_align_roll=args.eye_align_roll,
        min_face_size=args.min_face_size,
        select_primary_face=True,
    )
    eye_clf = OnnxBinaryClassifier(args.eye_onnx, ("Closed", "Open"), threads=args.threads)
    yawn_clf = OnnxBinaryClassifier(args.yawn_onnx, ("no_yawn", "yawn"), threads=args.threads)
    cfg = MonitorConfig(
        eye_event_open_seconds=0.1,
        yawn_smoothing_seconds=0.2,
        yawn_enter_probability=0.65,
        yawn_exit_probability=0.35,
        yawn_enter_seconds=1.5,
        yawn_exit_seconds=0.5,
        yawn_strong_probability=0.75,
        yawn_strong_seconds=1.4,
    )
    monitor = Monitor(cfg)
    src = int(args.source) if str(args.source).isdigit() else str(args.source)
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open source: {args.source}")
    fps_meta = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if fps_meta <= 1.0 or fps_meta > 120.0:
        fps_meta = 30.0

    quality_counts, state_counts = Counter(), Counter()
    yawn_entries, blink_times, alert_entries, latencies = [], [], [], []
    prev_yawn_count = 0
    prev_alert = False
    idx = 0
    last_t = None
    try:
        while True:
            if args.max_frames and idx >= args.max_frames:
                break
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            t0 = time.perf_counter()
            t = (cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0) / 1000.0
            if last_t is not None and t <= last_t:
                t = last_t + 1.0 / fps_meta
            last_t = t
            res = vision.observe(frame)
            left = right = mouth = None
            if res.quality == "usable":
                left = eye_clf.predict(res.eye_crops[0])
                right = eye_clf.predict(res.eye_crops[1])
                mouth = yawn_clf.predict(res.yawn_crop)
            status = monitor.update(Observation(t, left, right, mouth, res.quality, 0.0, False, res.quality))
            latencies.append((time.perf_counter() - t0) * 1000.0)
            quality_counts[res.quality] += 1
            state_counts[status.state] += 1
            if status.yawn_count > prev_yawn_count:
                yawn_entries.append(round(t, 3))
            if status.blink_detected:
                blink_times.append(round(t, 3))
            if status.alert and not prev_alert:
                alert_entries.append({"t": round(t, 3), "reasons": list(status.reasons)})
            prev_yawn_count = status.yawn_count
            prev_alert = status.alert
            if args.display:
                vis = frame.copy()
                for x1, y1, x2, y2 in res.eye_boxes:
                    cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
                if len(res.yawn_box) == 4:
                    x1, y1, x2, y2 = res.yawn_box
                    cv2.rectangle(vis, (x1, y1), (x2, y2), (255, 180, 0), 2)
                p_y = 0.0 if status.yawn_probability is None else status.yawn_probability
                cv2.putText(vis, f"{status.state} | yawn={p_y:.2f} cnt={len(yawn_entries)} blk={len(blink_times)}",
                            (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                cv2.imshow("Direction A+B Demo", vis)
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
            idx += 1
    finally:
        cap.release()
        if args.display:
            cv2.destroyAllWindows()

    summary = {
        "source": str(args.source),
        "yawn_roi_mode": args.yawn_roi_mode,
        "eye_align_roll": args.eye_align_roll,
        "frames": idx,
        "quality_counts": dict(quality_counts),
        "state_counts": dict(state_counts),
        "yawn_events": len(yawn_entries),
        "yawn_entry_timestamps": yawn_entries,
        "blink_events": len(blink_times),
        "blink_timestamps": blink_times,
        "alert_entries": alert_entries,
        "latency_p95_ms": float(np.percentile(latencies, 95)) if latencies else None,
    }
    if args.output_json:
        Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output_json).write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", required=True)
    p.add_argument("--eye-onnx", type=Path, default=DEFAULT_EYE_ONNX)
    p.add_argument("--yawn-onnx", type=Path, default=DEFAULT_YAWN_ONNX)
    p.add_argument("--yunet-path", type=Path, default=DEFAULT_YUNET_PATH)
    p.add_argument("--yawn-roi-mode", default="mouth_square", choices=("mouth_square", "face_square"))
    p.add_argument("--eye-align-roll", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--min-face-size", type=int, default=40)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--max-frames", type=int, default=0)
    p.add_argument("--display", action="store_true")
    p.add_argument("--output-json", type=Path, default=None)
    run_demo(p.parse_args(argv))


if __name__ == "__main__":
    main()
