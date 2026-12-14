"""Validate relocation, checksums and CPU inference from the actual delivery ZIP."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from driver_monitor.config import ROOT
from driver_monitor.models import sha256

parser = argparse.ArgumentParser()
parser.add_argument("--bundle", default=str(ROOT / "dist/driver-monitor-rock4d.zip"))
args = parser.parse_args()
archive = Path(args.bundle).resolve()
with tempfile.TemporaryDirectory(prefix="bundle_check_", dir=ROOT / "reports") as temporary:
    root = Path(temporary).resolve()
    if not root.is_relative_to(ROOT / "reports"):
        raise RuntimeError("bundle check directory outside workspace")
    with zipfile.ZipFile(archive) as bundle:
        names = bundle.namelist()
        for name in names:
            if not (root / name).resolve().is_relative_to(root):
                raise ValueError("unsafe ZIP member")
            if ".venv" in name or "__pycache__" in name or name.endswith((".avi", ".mp4")):
                raise ValueError("unexpected environment/cache/video in delivery")
        if bundle.testzip() is not None:
            raise ValueError("corrupt ZIP member")
        bundle.extractall(root)
    manifest_path = root / "models/manifest.json"
    manifest = json.loads(manifest_path.read_text())
    status = json.loads((root / "BUNDLE_STATUS.json").read_text())
    from driver_monitor.config import load_config
    delivered_config = load_config(root / "configs/driver_monitor.yaml")
    dashboard_config = load_config(root / "configs/camera_pc.yaml")
    configuration_preserved = None
    if status.get("config_sha256"):
        configuration_preserved = delivered_config.fingerprint() == dashboard_config.fingerprint() == status["config_sha256"]
        if not configuration_preserved:
            raise ValueError("Portable model/config fingerprint differs from selected source profile")
    artifacts = [manifest["detector"]] + [artifact for s in manifest["classifiers"].values() for artifact in s["artifacts"].values()]
    for artifact in artifacts:
        path = (manifest_path.parent / artifact["file"]).resolve()
        if not path.is_relative_to(root) or sha256(path) != artifact["sha256"]:
            raise ValueError("model path/checksum is not portable")
    smoke = None
    if all("onnx" in spec["artifacts"] for spec in manifest["classifiers"].values()):
        code = "from driver_monitor.config import Config; from driver_monitor.models import Classifier; import numpy as np,json; c=Config(); models=[Classifier(c.manifest,n,'onnx') for n in ('eye','yawn')]; print(json.dumps([m.predict(np.zeros((224,224,3),np.uint8)) for m in models])); [m.close() for m in models]"
        result = subprocess.run([sys.executable, "-c", code], cwd=root, capture_output=True, text=True)
        if result.returncode:
            raise RuntimeError(result.stderr)
        smoke = json.loads(result.stdout)
        if not all(abs(sum(row.values()) - 1) < .0001 for row in smoke):
            raise ValueError("invalid CPU inference probabilities")
    night_smoke = None
    if delivered_config.auto_night:
        night_manifest_path = Path(delivered_config.night_manifest).resolve()
        if not night_manifest_path.is_relative_to(root) or not night_manifest_path.is_file():
            raise ValueError("night manifest path missing or not portable")
        night_manifest = json.loads(night_manifest_path.read_text(encoding="utf-8"))
        night_artifacts = [night_manifest["detector"]] + [a for s in night_manifest["classifiers"].values() for a in s["artifacts"].values()]
        for artifact in night_artifacts:
            npath = (night_manifest_path.parent / artifact["file"]).resolve()
            if not npath.is_relative_to(root) or sha256(npath) != artifact["sha256"]:
                raise ValueError("night model path/checksum is not portable")
        if all("onnx" in spec["artifacts"] for spec in night_manifest["classifiers"].values()):
            code = "from driver_monitor.config import load_config; from driver_monitor.models import Classifier; import numpy as np,json; c=load_config('configs/driver_monitor.yaml'); models=[Classifier(c.night_manifest,n,'onnx') for n in ('eye','yawn')]; print(json.dumps([m.predict(np.zeros((224,224,3),np.uint8)) for m in models])); [m.close() for m in models]"
            result = subprocess.run([sys.executable, "-c", code], cwd=root, capture_output=True, text=True)
            if result.returncode:
                raise RuntimeError(result.stderr)
            night_smoke = json.loads(result.stdout)
            if not all(abs(sum(row.values()) - 1) < .0001 for row in night_smoke):
                raise ValueError("invalid night CPU inference probabilities")
    web_smoke = None
    if status.get("dashboard_web_built"):
        code = '''import json,queue,re
from types import SimpleNamespace
from pathlib import Path
from fastapi.testclient import TestClient
from driver_monitor.config import Config
from driver_monitor.dashboard_server import LiveHub,create_app
c=Config(); app=create_app(c.log_dir,'bundle-verification-code',LiveHub(queue.Queue(),queue.Queue(),SimpleNamespace(value=0)))
with TestClient(app) as client:
    page=client.get('/'); assert page.status_code==200 and '<div id="root">' in page.text
    assets=re.findall(r'(?:src|href)="(/assets/[^" ]+)"',page.text)
    assert assets and all(client.get(asset).status_code==200 for asset in assets)
    assert client.get('/api/v1/status').status_code==401
    response=client.get('/api/v1/status',headers={'Authorization':'Bearer bundle-verification-code'})
    assert response.status_code==200 and response.json() is None
    print(json.dumps({'static_assets':len(assets),'authenticated_api':True,'new_session_empty':True}))
'''
        checked = subprocess.run([sys.executable, "-c", code], cwd=root, capture_output=True, text=True)
        if checked.returncode:
            raise RuntimeError(checked.stderr)
        web_smoke = json.loads(checked.stdout)
    report = {"bundle": str(archive.relative_to(ROOT)), "sha256": sha256(archive), "bytes": archive.stat().st_size,
              "files": len(names), "backend": status["backend"], "relocation_checksums_passed": True,
              "source_configuration_preserved": configuration_preserved,
              "onnx_smoke": smoke, "night_onnx_smoke": night_smoke, "dashboard_smoke": web_smoke,
              "npu_inference_tested": False, "physical_board_tested": False}
    output = ROOT / "reports" / f"bundle_verification_{status['backend']}.json"
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
