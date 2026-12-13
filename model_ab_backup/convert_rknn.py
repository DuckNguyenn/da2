"""Standalone RKNN FP16 converter and simulator parity check for RK3576 (Linux x86_64)."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import sys

import cv2
import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from model_ab_backup.roi import prepare_rgb, prepare_tensor


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def convert_onnx_to_rknn(onnx_path, output_rknn, probe_dir=None, target_platform="rk3576"):
    if platform.system() != "Linux":
        raise RuntimeError("RKNN-Toolkit2 conversion requires Linux x86_64 (e.g. Kaggle/WSL2/Docker)")
    from rknn.api import RKNN
    import onnxruntime as ort

    onnx_path = Path(onnx_path).resolve()
    output_rknn = Path(output_rknn).resolve()
    output_rknn.parent.mkdir(parents=True, exist_ok=True)
    toolkit_ver = importlib.metadata.version("rknn-toolkit2")

    rknn = RKNN(verbose=False)
    sim_report = {"graph_simulator": False, "samples": 0, "label_matches": 0, "max_abs_delta": None}
    try:
        rknn.config(target_platform=target_platform, mean_values=[[0.0, 0.0, 0.0]], std_values=[[255.0, 255.0, 255.0]])
        if rknn.load_onnx(model=str(onnx_path)) != 0:
            raise RuntimeError(f"RKNN load_onnx failed: {onnx_path}")
        if rknn.build(do_quantization=False) != 0:
            raise RuntimeError(f"RKNN build failed: {onnx_path}")
        if rknn.export_rknn(str(output_rknn)) != 0:
            raise RuntimeError(f"RKNN export_rknn failed: {output_rknn}")

        if probe_dir is not None and Path(probe_dir).is_dir():
            if rknn.init_runtime() != 0:
                raise RuntimeError("RKNN simulator init_runtime failed")
            sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
            input_name = sess.get_inputs()[0].name
            images = sorted(p for p in Path(probe_dir).rglob("*") if p.suffix.lower() in (".png", ".jpg", ".jpeg"))[:32]
            deltas = []
            matches = 0
            for img_path in images:
                crop = cv2.imread(str(img_path))
                if crop is None:
                    continue
                rgb = prepare_rgb(crop, 224)
                ox_p = sess.run(None, {input_name: prepare_tensor(rgb)})[0][0]
                rk_out = rknn.inference(inputs=[rgb[None]], data_format=["nhwc"])
                rk_p = np.asarray(rk_out[0], dtype=np.float64).reshape(-1)
                if np.any(rk_p < -0.001) or abs(rk_p.sum() - 1.0) > 0.02:
                    rk_p = np.exp(rk_p - rk_p.max())
                    rk_p /= rk_p.sum()
                deltas.append(float(np.max(np.abs(ox_p - rk_p))))
                if int(np.argmax(ox_p)) == int(np.argmax(rk_p)):
                    matches += 1
            sim_report = {
                "graph_simulator": True,
                "samples": len(deltas),
                "label_matches": matches,
                "max_abs_delta": max(deltas) if deltas else None,
            }
    finally:
        rknn.release()

    report = {
        "onnx_file": onnx_path.name,
        "onnx_sha256": sha256_file(onnx_path),
        "rknn_file": output_rknn.name,
        "rknn_sha256": sha256_file(output_rknn),
        "target_platform": target_platform,
        "toolkit_version": toolkit_ver,
        "quantization": "none_fp16",
        "simulator": sim_report,
        "npu_inference_tested": False,
        "physical_board_tested": False,
    }
    report_path = output_rknn.with_suffix(".rknn_report.json")
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--onnx", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--probe-dir", type=Path, default=None)
    p.add_argument("--target-platform", default="rk3576")
    args = p.parse_args(argv)
    convert_onnx_to_rknn(args.onnx, args.output, args.probe_dir, args.target_platform)


if __name__ == "__main__":
    main()
