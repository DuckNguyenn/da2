"""Create a portable software bundle; require actual RKNN artifacts for NPU mode."""
import argparse
import copy
import json
from pathlib import Path
import sys
import zipfile
from dataclasses import asdict
import yaml
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from driver_monitor.config import ROOT, load_config
from driver_monitor.models import artifact_path, read_manifest

parser = argparse.ArgumentParser()
parser.add_argument("--backend", choices=("onnx", "rknn"), default="onnx")
parser.add_argument("--manifest", help="override the model manifest selected by --config")
parser.add_argument("--config", default=str(ROOT / "configs/driver_monitor.yaml"), help="preserve this profile's crop and temporal thresholds")
parser.add_argument("--output", default=str(ROOT / "dist/driver-monitor-rock4d.zip"))
args = parser.parse_args()
source_config_path = Path(args.config).resolve()
source_config = load_config(source_config_path, manifest=args.manifest, backend=args.backend)
if source_config.auto_glasses:
    raise SystemExit("Automatic glasses assets are not included by this packager; package the base profile first")
manifest_path = source_config.manifest
manifest = copy.deepcopy(read_manifest(manifest_path))
manifest_origin = manifest_path.relative_to(ROOT).as_posix() if manifest_path.is_relative_to(ROOT) else manifest_path.name
detector = manifest["detector"]
detector_name = Path(detector["file"]).name
artifacts = [(artifact_path(manifest_path, detector), "models/" + detector_name)]
detector["file"] = detector_name


def _collect_classifier_artifacts(target_manifest, target_manifest_path, dest_prefix):
    orig = read_manifest(target_manifest_path)
    for name, spec in target_manifest["classifiers"].items():
        if args.backend not in spec["artifacts"]:
            raise SystemExit(f"{name}: {args.backend} artifact missing; convert first")
        selected = spec["artifacts"][args.backend]
        packaged = name + Path(selected["file"]).suffix
        artifacts.append((artifact_path(target_manifest_path, selected), dest_prefix + packaged))
        spec["artifacts"] = {args.backend: {**selected, "file": packaged}}
        if args.backend == "rknn":
            reference = orig["classifiers"][name]["artifacts"]["onnx"]
            artifacts.append((artifact_path(target_manifest_path, reference), dest_prefix + name + ".onnx"))
            spec["artifacts"]["onnx"] = {**reference, "file": name + ".onnx"}


_collect_classifier_artifacts(manifest, manifest_path, "models/")
night_manifest_path = Path(source_config.night_manifest) if source_config.auto_night else None
night_manifest = copy.deepcopy(read_manifest(night_manifest_path)) if source_config.auto_night else None
if night_manifest is not None:
    _collect_classifier_artifacts(night_manifest, night_manifest_path, "models/night/")
    night_manifest["detector"]["file"] = "../" + detector_name
    if night_manifest.get("npu_conversion"):
        night_manifest["npu_conversion"]["report"] = "../../reports/rknn_night_simulator_smoke.json"
path = Path(args.output).resolve()
path.parent.mkdir(parents=True, exist_ok=True)
web = ROOT / "frontend/web/dist"
if not (web / "index.html").exists():
    raise SystemExit("Build the dashboard with npm run build:web before packaging")
with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as bundle:
    # Only templates/protocols from data_collection; never package personal clips or crops.
    for folder in ("driver_monitor", "scripts", "radxa_rock4d/systemd"):
        for file in (ROOT / folder).rglob("*"):
            if file.is_file() and "__pycache__" not in file.parts:
                bundle.write(file, file.relative_to(ROOT).as_posix())
    # Ship only the ESP-IDF source, excluding machine-specific build output.
    firmware = ROOT / "esp32_buzzer_idf"
    for name in ("CMakeLists.txt", "sdkconfig.defaults", "README.md", "main/CMakeLists.txt",
                 "main/main.c", "main/board_config.h", "main/buzzer_protocol.c", "main/buzzer_protocol.h"):
        bundle.write(firmware / name, f"esp32_buzzer_idf/{name}")

    # Earlier board bundles expose these two Arduino reference files at this location.
    legacy = ROOT / "Luu_tru/esp32_buzzer"
    bundle.write(legacy / "esp32_buzzer.ino", "esp32_buzzer/esp32_buzzer.ino")
    guide = (legacy / "README.md").read_text(encoding="utf-8").replace("](../../", "](../")
    bundle.writestr("esp32_buzzer/README.md", guide)
    for file in web.rglob("*"):
        if file.is_file():
            bundle.write(file, file.relative_to(ROOT).as_posix())
    # Keep entry points used by older setup instructions in the deployment ZIP.
    for guide in ("README_DRIVER_MONITOR.md", "DEPLOY_RADXA.md", "DASHBOARD.md", "CAMERA_LAPTOP_RADXA.md"):
        rel = f"docs/guides/{guide}"
        bundle.write(ROOT / rel, rel)
        bundle.writestr(guide, f"[{guide}]({rel})\n")
    for dependency in ("runtime.txt", "dashboard.txt", "dashboard.lock.txt"):
        rel = f"requirements/{dependency}"
        bundle.write(ROOT / rel, rel)
        bundle.writestr(f"requirements-{dependency}", f"-r {rel}\n")
    for name in ("HUONG_DAN_CHAY_CHUONG_TRINH.md", "models/yunet.source.json", "models/yunet.LICENSE", "models/README.md",
                 "data_collection/README.md", "data_collection/annotations.template.csv", "tools/probe_camera.py", "tools/record_camera.py", "tools/test_esp32.py", "tools/stream_camera.py",
                 "radxa_rock4d/rknn_conversion/requirements-host.txt", "reports/BAO_CAO_GIAM_SAT_BUON_NGU_HOAN_THIEN.pdf", "reports/software_verification.json"):
        file = ROOT / name
        bundle.write(file, name)
    config = asdict(source_config)
    config.update(manifest="../models/manifest.json", log_dir="../logs", backend=args.backend,
                  headless=True, serial_port=None, realtime=False, max_frames=0)
    for key in ("auto_glasses", "eyewear_manifest", "glasses_eye_manifest"):
        config.pop(key)
    if source_config.auto_night:
        config["night_manifest"] = "../models/night/manifest.json"
    else:
        for key in ("auto_night", "night_manifest", "night_enter_brightness", "night_exit_brightness", "night_confirm_seconds"):
            config.pop(key)
    portable_config = yaml.safe_dump(config, sort_keys=False, allow_unicode=True)
    bundle.writestr("configs/driver_monitor.yaml", portable_config)
    bundle.writestr("configs/camera_pc.yaml", portable_config)
    portable_manifest = copy.deepcopy(manifest)
    if portable_manifest.get("npu_conversion"):
        portable_manifest["npu_conversion"]["report"] = "../reports/rknn_simulator_smoke.json"
    bundle.writestr("models/manifest.json", json.dumps(portable_manifest, indent=2))
    if night_manifest is not None:
        bundle.writestr("models/night/manifest.json", json.dumps(night_manifest, indent=2))
    for file, destination in artifacts:
        bundle.write(file, destination)
    bundle.writestr("BUNDLE_STATUS.json", json.dumps({"backend": args.backend, "board_tested": False, "source_manifest": manifest_origin, "dashboard_web_built": True,
                   "source_config": source_config_path.relative_to(ROOT).as_posix() if source_config_path.is_relative_to(ROOT) else source_config_path.name,
                   "config_sha256": source_config.fingerprint(), "automatic_glasses_included": False,
                   "automatic_night_included": bool(source_config.auto_night),
                   "note": "Software bundle. Preflight and hardware acceptance are still required."}, indent=2))
    conversion = manifest.get("npu_conversion")
    if args.backend == "rknn" and conversion:
        report_dir = (manifest_path.parent / conversion["report"]).resolve().parent
        bundle.write(ROOT / "tools/check_rknn_board.py", "tools/check_rknn_board.py")
        bundle.write(manifest_path.parent / "npu_probes.npz", "models/npu_probes.npz")
        bundle.write(report_dir / "conversion.json", "reports/rknn_conversion.json")
        bundle.write(report_dir / "simulator.json", "reports/rknn_simulator_smoke.json")
        bundle.write(report_dir / "README.md", "NPU_README.md")
    else:
        for report in ("rknn_conversion.json", "rknn_simulator_smoke.json"):
            source = ROOT / "reports" / report
            if source.exists():
                bundle.write(source, "reports/" + report)
    if args.backend == "rknn" and night_manifest is not None and night_manifest.get("npu_conversion"):
        n_rep_dir = (night_manifest_path.parent / read_manifest(night_manifest_path)["npu_conversion"]["report"]).resolve().parent
        bundle.write(night_manifest_path.parent / "npu_probes.npz", "models/night/npu_probes.npz")
        bundle.write(n_rep_dir / "conversion.json", "reports/rknn_night_conversion.json")
        bundle.write(n_rep_dir / "simulator.json", "reports/rknn_night_simulator_smoke.json")
    for name in ("reports/dashboard_verification/latest.json", "reports/dashboard_verification/web-browser.json"):
        if (ROOT / name).exists():
            bundle.write(ROOT / name, name)
    bundle.writestr("BUNDLE_README.txt", "Portable software/model package for ROCK 4D.\nStart with DEPLOY_RADXA.md and BUNDLE_STATUS.json.\nPhysical board, camera, buzzer and accuracy acceptance remain pending.\nDetailed PC logs, videos, original checkpoints and datasets referenced by documents remain in the original workspace and are not included in this package.\n")
print(path)
