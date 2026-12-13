"""Direction A: partial/full backbone fine-tuning, label smoothing, temp calibration, ONNX export."""
import argparse
from collections import Counter
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import sys

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from model_ab_backup.augment import augment_crop
from model_ab_backup.roi import prepare_rgb, prepare_tensor

CANONICAL_CLASSES = {"eye": ("Closed", "Open"), "yawn": ("no_yawn", "yawn")}
CONFIDENCE_GATES = {"eye": 0.80, "yawn": 0.65}


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def forward_logits(model, x):
    """Run YOLOv8n-cls trunk and Classify head returning raw logits."""
    for layer in list(model.model)[:-1]:
        x = layer(x)
    head = model.model[-1]
    return head.linear(head.drop(head.pool(head.conv(x)).flatten(1)))


def configure_unfreeze(model, unfreeze_from):
    """Freeze layers [0..unfreeze_from-1], unfreeze [unfreeze_from..9], return (backbone_params, head_params)."""
    layers = list(model.model)
    if not 0 <= unfreeze_from < len(layers):
        raise ValueError(f"unfreeze_from must be in [0, {len(layers) - 1}]")
    for p in model.parameters():
        p.requires_grad = False
    for layer in layers[unfreeze_from:]:
        for p in layer.parameters():
            p.requires_grad = True
    head_params = [p for p in layers[-1].parameters() if p.requires_grad]
    backbone_params = [p for layer in layers[unfreeze_from:-1] for p in layer.parameters() if p.requires_grad]
    return backbone_params, head_params


def set_train_mode(model, unfreeze_from, freeze_bn_below=True):
    """Keep frozen BatchNorm running stats fixed while allowing unfrozen layers to train."""
    layers = list(model.model)
    for i, layer in enumerate(layers):
        if i < unfreeze_from and freeze_bn_below:
            layer.eval()
        elif i >= unfreeze_from:
            layer.train()
        else:
            layer.train()


def _metrics_from_probs(truth_idx, probs, logits, classes, gate):
    n = len(truth_idx)
    if n == 0:
        return {"samples": 0}
    preds = np.argmax(probs, axis=1)
    cm = [[0, 0], [0, 0]]
    for t, p in zip(truth_idx, preds):
        cm[int(t)][int(p)] += 1
    per_class = {}
    for i, name in enumerate(classes):
        tp = cm[i][i]
        fp = cm[1 - i][i]
        fn = cm[i][1 - i]
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
        per_class[name] = {"precision": prec, "recall": rec, "f1": f1, "support": tp + fn}
    macro_f1 = (per_class[classes[0]]["f1"] + per_class[classes[1]]["f1"]) / 2.0
    acc = (cm[0][0] + cm[1][1]) / n
    pos_targets = np.asarray(truth_idx, dtype=np.float64)
    brier = float(np.mean((probs[:, 1] - pos_targets) ** 2))
    nll = float(torch.nn.functional.cross_entropy(
        torch.from_numpy(logits).float(), torch.tensor(truth_idx, dtype=torch.long)
    ).item())
    gated_ok = gated_total = 0
    for t, p in zip(truth_idx, probs):
        if float(np.max(p)) >= gate:
            gated_total += 1
            if int(np.argmax(p)) == int(t):
                gated_ok += 1
    return {
        "samples": n, "accuracy": acc, "macro_f1": macro_f1, "brier_score": brier, "nll": nll,
        "confusion_matrix": cm, "per_class": per_class,
        "gated": {"threshold": gate, "coverage": gated_total / n,
                  "accuracy": (gated_ok / gated_total) if gated_total else None, "correct_over_total": gated_ok / n},
    }


def predict_dataset(model, rows, dataset_dir, device, batch_size=64):
    """Run inference on a list of records and return (probs, logits)."""
    model.eval()
    probs_out, logits_out = [], []
    with torch.inference_mode():
        for start in range(0, len(rows), batch_size):
            batch = rows[start:start + batch_size]
            xs = [prepare_tensor(prepare_rgb(cv2.imread(str(dataset_dir / r["file"])), 224)) for r in batch]
            x = torch.from_numpy(np.concatenate(xs)).to(device)
            lg = forward_logits(model, x).float()
            pr = torch.softmax(lg, dim=1)
            logits_out.append(lg.cpu().numpy())
            probs_out.append(pr.cpu().numpy())
    if not logits_out:
        return np.zeros((0, 2), np.float32), np.zeros((0, 2), np.float32)
    return np.concatenate(probs_out, axis=0), np.concatenate(logits_out, axis=0)


def evaluate_split(model, rows, dataset_dir, task, device, batch_size=64):
    classes = CANONICAL_CLASSES[task]
    gate = CONFIDENCE_GATES[task]
    probs, logits = predict_dataset(model, rows, dataset_dir, device, batch_size)
    truth = [classes.index(r["label"]) for r in rows]
    overall = _metrics_from_probs(truth, probs, logits, classes, gate)
    by_domain = {}
    for dom in sorted({r.get("domain", "unknown") for r in rows}):
        idxs = [i for i, r in enumerate(rows) if r.get("domain", "unknown") == dom]
        by_domain[dom] = _metrics_from_probs([truth[i] for i in idxs], probs[idxs], logits[idxs], classes, gate)
    overall["by_domain"] = by_domain
    return overall, probs, logits


def fit_and_bake_temperature(model, val_logits, val_targets):
    """Fit scalar T in [1.0, 5.0] on val logits; bake into head.linear if NLL improves."""
    if len(val_logits) < 10:
        return {"applied": False, "temperature": 1.0, "reason": "too_few_val_samples"}
    lg = torch.from_numpy(val_logits).float()
    y = torch.tensor(val_targets, dtype=torch.long)
    raw_nll = float(torch.nn.functional.cross_entropy(lg, y).item())
    log_t = torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=50)

    def closure():
        opt.zero_grad()
        temp = torch.clamp(torch.exp(log_t), 1.0, 5.0)
        loss = torch.nn.functional.cross_entropy(lg / temp, y)
        loss.backward()
        return loss

    opt.step(closure)
    temp = float(torch.clamp(torch.exp(log_t.detach()), 1.0, 5.0).item())
    cal_nll = float(torch.nn.functional.cross_entropy(lg / temp, y).item())
    if cal_nll >= raw_nll - 1e-6 or temp <= 1.0 + 1e-4:
        return {"applied": False, "temperature": 1.0, "raw_nll": raw_nll, "calibrated_nll": cal_nll}
    head = model.model[-1]
    with torch.no_grad():
        head.linear.weight.data.div_(temp)
        if head.linear.bias is not None:
            head.linear.bias.data.div_(temp)
    return {"applied": True, "temperature": temp, "raw_nll": raw_nll, "calibrated_nll": cal_nll}


class CropDataset(Dataset):
    def __init__(self, rows, dataset_dir, task, seed=42):
        self.rows = rows
        self.dataset_dir = Path(dataset_dir)
        self.task = task
        self.classes = CANONICAL_CLASSES[task]
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows[idx]
        crop = cv2.imread(str(self.dataset_dir / row["file"]))
        aug = augment_crop(self.task, crop, self.rng)
        rgb = prepare_rgb(aug, 224)
        return torch.from_numpy(prepare_tensor(rgb)[0]), self.classes.index(row["label"])


def _seed_worker(_):
    info = torch.utils.data.get_worker_info()
    info.dataset.rng = np.random.default_rng(torch.initial_seed() % (2 ** 32))


def export_onnx_and_parity(pt_path, onnx_path, val_rows, dataset_dir):
    import inspect
    import onnx
    import onnxruntime as ort
    from ultralytics import YOLO

    loaded = YOLO(str(pt_path))
    model = loaded.model.cpu().float().eval()
    model.model[-1].export = True
    export_kwargs = {"input_names": ["images"], "output_names": ["probabilities"], "opset_version": 12}
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False
    torch.onnx.export(model, torch.zeros(1, 3, 224, 224), str(onnx_path), **export_kwargs)
    model.model[-1].export = False
    graph = onnx.load(str(onnx_path))
    onnx.checker.check_model(graph)
    if graph.ir_version > 10:
        raise RuntimeError(f"ONNX IR version {graph.ir_version} > 10 unsupported")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), opts, providers=["CPUExecutionProvider"])
    step = max(1, len(val_rows) // 32)
    sample_rows = val_rows[::step][:32]
    deltas = []
    with torch.inference_mode():
        for r in sample_rows:
            x = prepare_tensor(prepare_rgb(cv2.imread(str(dataset_dir / r["file"])), 224))
            pt_p = torch.softmax(forward_logits(model, torch.from_numpy(x)), dim=1).numpy()
            ox_p = sess.run(None, {"images": x})[0]
            deltas.append(float(np.max(np.abs(pt_p - ox_p))))
    max_delta = max(deltas) if deltas else 0.0
    if max_delta > 1e-4:
        raise RuntimeError(f"PyTorch/ONNX parity failed: max_delta={max_delta}")
    return {"samples": len(deltas), "max_abs_delta": max_delta, "ir_version": int(graph.ir_version), "passed": True}


def _build_training_setup(model, train_rows, dataset_dir, args, use_cuda):
    backbone_params, head_params = configure_unfreeze(model, args.unfreeze_from)
    groups = [{"params": head_params, "lr": args.head_lr}]
    if backbone_params:
        groups.append({"params": backbone_params, "lr": args.backbone_lr})
    optimizer = torch.optim.AdamW(groups, weight_decay=args.weight_decay)
    warmup = min(2, max(1, args.epochs // 5))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda e: (e + 1) / warmup if e < warmup else 0.05 + 0.475 * (1.0 + math.cos(math.pi * (e - warmup) / max(1, args.epochs - warmup))),
    )
    counts = Counter((r.get("domain", "static"), r["label"]) for r in train_rows)
    weights = [1.0 / max(1, counts[(r.get("domain", "static"), r["label"])]) for r in train_rows]
    sampler = WeightedRandomSampler(weights, len(train_rows) if args.cpu_smoke else min(len(train_rows), args.max_train_samples),
                                    replacement=True, generator=torch.Generator().manual_seed(args.seed))
    loader = DataLoader(CropDataset(train_rows, dataset_dir, args.task, args.seed),
                        batch_size=args.batch_size, sampler=sampler, num_workers=args.workers,
                        worker_init_fn=_seed_worker if args.workers > 0 else None, pin_memory=use_cuda)
    return optimizer, scheduler, loader


def run_training(args):
    os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(args.output) / ".yolo_cfg"))
    from ultralytics import YOLO

    dataset_dir, output_dir = Path(args.dataset).resolve(), Path(args.output).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    data = json.loads((dataset_dir / "dataset.json").read_text(encoding="utf-8"))
    if data["task"] != args.task:
        raise ValueError(f"Dataset task {data['task']} != --task {args.task}")
    classes = CANONICAL_CLASSES[args.task]
    train_rows = [r for r in data["records"] if r["split"] == "train"]
    val_rows = [r for r in data["records"] if r["split"] == "val"]
    test_rows = [r for r in data["records"] if r["split"] == "test"]
    if not train_rows or not val_rows:
        raise ValueError("Dataset requires non-empty train and val splits")

    use_cuda = (args.device == "cuda") or (args.device == "auto" and torch.cuda.is_available())
    if not use_cuda and not args.cpu_smoke:
        raise RuntimeError("CUDA GPU required; pass --cpu-smoke only for CPU smoke/parity checks")
    device = torch.device("cuda:0" if use_cuda else "cpu")
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    if use_cuda:
        torch.cuda.manual_seed_all(args.seed)

    loaded = YOLO(str(Path(args.checkpoint).resolve()))
    if [loaded.names[i] for i in range(2)] != list(classes):
        raise ValueError(f"Checkpoint names {loaded.names} != {classes}")
    model = loaded.model.float().to(device)
    baseline_val, _, _ = evaluate_split(model, val_rows, dataset_dir, args.task, device, args.batch_size)
    baseline_test = evaluate_split(model, test_rows, dataset_dir, args.task, device, args.batch_size)[0] if test_rows else None
    optimizer, scheduler, loader = _build_training_setup(model, train_rows, dataset_dir, args, use_cuda)
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)
    criterion = torch.nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)

    best_score, best_state, best_epoch, stale, history = -float("inf"), None, 0, 0, []
    for epoch in range(1, args.epochs + 1):
        set_train_mode(model, args.unfreeze_from, args.freeze_bn_below_unfreeze)
        total_loss = samples = 0
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_cuda):
                loss = criterion(forward_logits(model, x), y)
            scaler.scale(loss).backward(); scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer); scaler.update()
            total_loss += float(loss.detach()) * len(y); samples += len(y)
        scheduler.step()
        val_m, _, _ = evaluate_split(model, val_rows, dataset_dir, args.task, device, args.batch_size)
        dom_f1s = [d["macro_f1"] for d in val_m.get("by_domain", {}).values() if d.get("samples", 0) > 0]
        mean_dom_f1 = sum(dom_f1s) / len(dom_f1s) if dom_f1s else val_m["macro_f1"]
        score = 0.5 * (val_m["macro_f1"] + mean_dom_f1) - 0.1 * val_m["brier_score"]
        entry = {"epoch": epoch, "loss": total_loss / max(1, samples), "val_macro_f1": val_m["macro_f1"],
                 "val_acc": val_m["accuracy"], "val_brier": val_m["brier_score"], "score": score}
        history.append(entry); print(json.dumps(entry), flush=True)
        if score > best_score:
            best_score, best_epoch, stale = score, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
        if stale >= args.patience:
            break

    model.cpu().float().load_state_dict(best_state); model.eval()
    _, val_logits = predict_dataset(model, val_rows, dataset_dir, torch.device("cpu"), args.batch_size)
    temp_info = fit_and_bake_temperature(model, val_logits, [classes.index(r["label"]) for r in val_rows]) if args.calibrate_temperature else {"applied": False, "temperature": 1.0}
    calibrated_val, _, _ = evaluate_split(model, val_rows, dataset_dir, args.task, torch.device("cpu"), args.batch_size)
    candidate_test = evaluate_split(model, test_rows, dataset_dir, args.task, torch.device("cpu"), args.batch_size)[0] if test_rows else None
    pt_path, onnx_path = output_dir / f"best_{args.task}.pt", output_dir / f"best_{args.task}.onnx"
    loaded.model = model; loaded.ckpt.update(train_metrics={}, train_results={}, epoch=best_epoch); loaded.save(pt_path)
    parity = export_onnx_and_parity(pt_path, onnx_path, val_rows, dataset_dir)
    report = {
        "task": args.task, "roi_mode": data.get("roi_mode"), "is_cpu_smoke": bool(args.cpu_smoke and not use_cuda),
        "unfreeze_from": args.unfreeze_from, "best_epoch": best_epoch, "temperature_calibration": temp_info,
        "baseline_val": baseline_val, "candidate_val": calibrated_val,
        "baseline_test": baseline_test, "candidate_test": candidate_test,
        "onnx_parity": parity, "history": history,
    }
    (output_dir / "training_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    manifest = {
        "schema_version": 1, "task": args.task, "classes": list(classes), "roi_mode": data.get("roi_mode"),
        "input_size": 224, "preprocessing": {"color": "RGB", "mean": [0.0, 0.0, 0.0], "std": [1.0, 1.0, 1.0]},
        "artifacts": {"torch": {"file": pt_path.name, "sha256": sha256_file(pt_path)},
                      "onnx": {"file": onnx_path.name, "sha256": sha256_file(onnx_path)}},
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--task", required=True, choices=("yawn", "eye"))
    p.add_argument("--unfreeze-from", type=int, default=6)
    p.add_argument("--epochs", type=int, default=35)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--backbone-lr", type=float, default=5e-5)
    p.add_argument("--head-lr", type=float, default=5e-4)
    p.add_argument("--weight-decay", type=float, default=1e-3)
    p.add_argument("--label-smoothing", type=float, default=0.05)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--freeze-bn-below-unfreeze", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--calibrate-temperature", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"))
    p.add_argument("--cpu-smoke", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--max-train-samples", type=int, default=4000)
    return p.parse_args(argv)


if __name__ == "__main__":
    run_training(parse_args())
