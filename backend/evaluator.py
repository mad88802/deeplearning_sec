"""Task 6: Held-Out Test Set Evaluation and Cross-Platform Comparison Engine."""

from __future__ import annotations

import json
import time
import tracemalloc
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from backend.dataset_manager import load_processed_arrays
from backend.models import MODEL_REGISTRY, build_model, count_parameters
from backend.trainer import SAVED_MODELS_DIR


def evaluate_all_models() -> Dict[str, Any]:
    """Evaluate all saved (platform x model) checkpoints on their held-out test sets."""
    results: List[Dict[str, Any]] = []
    missing: List[str] = []

    for platform in ("linux", "pi"):
        arrays, _ = load_processed_arrays(platform)
        X_test = arrays["X_test"]
        y_test = arrays["y_test"]
        X_tensor = torch.from_numpy(X_test)

        for model_type in ("mlp", "cnn1d", "attention"):
            key = f"{platform}_{model_type}"
            ckpt_path = SAVED_MODELS_DIR / f"{key}.pt"
            if not ckpt_path.exists():
                missing.append(key)
                continue

            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            in_features = int(ckpt["in_features"])
            hparams = ckpt["hparams"]
            model = build_model(model_type, in_features, hparams)
            model.load_state_dict(ckpt["state_dict"])
            model.eval()

            # Measure disk size (KB)
            disk_size_kb = round(ckpt_path.stat().st_size / 1024.0, 2)

            # Measure memory usage during inference via tracemalloc + parameter bytes
            param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
            buffer_bytes = sum(b.numel() * b.element_size() for b in model.buffers())

            tracemalloc.start()
            with torch.no_grad():
                logits = model(X_tensor)
                probs = torch.sigmoid(logits).numpy()
            _, peak_bytes = tracemalloc.get_traced_memory()
            tracemalloc.stop()

            inference_mem_kb = round((peak_bytes + param_bytes + buffer_bytes) / 1024.0, 2)

            # Single-sample latency benchmark (average over 200 samples after warmup)
            single_sample = X_tensor[:1]
            with torch.no_grad():
                for _ in range(15):
                    _ = model(single_sample)
            n_bench = min(250, len(X_tensor))
            t0 = time.perf_counter()
            with torch.no_grad():
                for i in range(n_bench):
                    _ = model(X_tensor[i : i + 1])
            t1 = time.perf_counter()
            latency_ms = round(((t1 - t0) / max(n_bench, 1)) * 1000.0, 4)

            preds = (probs >= 0.5).astype(np.int64)
            acc = float(accuracy_score(y_test, preds))
            prec = float(precision_score(y_test, preds, zero_division=0))
            rec = float(recall_score(y_test, preds, zero_division=0))
            f1 = float(f1_score(y_test, preds, zero_division=0))
            try:
                auc = float(roc_auc_score(y_test, probs))
                fpr, tpr, _ = roc_curve(y_test, probs)
                # Downsample ROC curve to ~30 points for lightweight charting
                step = max(1, len(fpr) // 30)
                roc_pts = [
                    {"fpr": round(float(fpr[i]), 4), "tpr": round(float(tpr[i]), 4)}
                    for i in range(0, len(fpr), step)
                ]
                if roc_pts[-1]["fpr"] != 1.0 or roc_pts[-1]["tpr"] != 1.0:
                    roc_pts.append({"fpr": 1.0, "tpr": 1.0})
            except ValueError:
                auc = 0.0
                roc_pts = []

            cm = confusion_matrix(y_test, preds, labels=[0, 1])
            tn, fp, fn, tp = [int(v) for v in cm.ravel()]

            results.append(
                {
                    "key": key,
                    "platform": platform,
                    "platform_label": "Linux Server" if platform == "linux" else "Raspberry Pi",
                    "model_type": model_type,
                    "model_name": MODEL_REGISTRY[model_type]["short_name"],
                    "in_features": in_features,
                    "num_params": count_parameters(model),
                    "accuracy": round(acc * 100.0, 2),
                    "precision": round(prec * 100.0, 2),
                    "recall": round(rec * 100.0, 2),
                    "f1_score": round(f1 * 100.0, 2),
                    "roc_auc": round(auc * 100.0, 2),
                    "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
                    "inference_ms": latency_ms,
                    "disk_size_kb": disk_size_kb,
                    "memory_kb": inference_mem_kb,
                    "roc_curve": roc_pts,
                    "test_samples": int(len(y_test)),
                }
            )

    analysis = _generate_comparative_analysis(results, missing)
    payload = {
        "results": results,
        "missing": missing,
        "analysis": analysis,
    }
    with open(SAVED_MODELS_DIR / "evaluation_report.json", "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    return payload


def _generate_comparative_analysis(results: List[Dict[str, Any]], missing: List[str]) -> Dict[str, Any]:
    """Produce structured bullet-point insights for Linux vs Raspberry Pi winners & trade-offs."""
    if not results:
        return {
            "linux_winner": None,
            "pi_winner": None,
            "bullets": [
                "No trained model checkpoints found yet. Run Task 5 training for all 6 models first."
            ],
        }

    linux_models = [r for r in results if r["platform"] == "linux"]
    pi_models = [r for r in results if r["platform"] == "pi"]

    def _pick_best(cands: List[Dict[str, Any]], balance_speed: bool = False) -> Dict[str, Any] | None:
        if not cands:
            return None
        if not balance_speed:
            return max(cands, key=lambda r: (r["f1_score"], r["roc_auc"], -r["inference_ms"]))
        # On Raspberry Pi, reward high F1 while penalizing high latency and memory
        return max(
            cands,
            key=lambda r: r["f1_score"] - 1.5 * r["inference_ms"] - 0.002 * r["memory_kb"],
        )

    linux_best = _pick_best(linux_models, balance_speed=False)
    pi_best = _pick_best(pi_models, balance_speed=True)

    bullets: List[str] = []
    if linux_best:
        bullets.append(
            f"Best on Linux Server: {linux_best['model_name']} achieved {linux_best['f1_score']}% F1-score "
            f"and {linux_best['roc_auc']}% ROC-AUC at {linux_best['inference_ms']} ms/sample using {linux_best['in_features']} rich bidirectional/IAT features."
        )
    if pi_best:
        bullets.append(
            f"Best on Raspberry Pi: {pi_best['model_name']} delivered {pi_best['f1_score']}% F1-score "
            f"with only {pi_best['inference_ms']} ms/sample latency and {pi_best['disk_size_kb']} KB disk footprint on {pi_best['in_features']} lightweight O(1) features."
        )

    fastest = min(results, key=lambda r: r["inference_ms"])
    most_accurate = max(results, key=lambda r: (r["f1_score"], r["accuracy"]))
    smallest = min(results, key=lambda r: r["disk_size_kb"])

    bullets.append(
        f"Speed vs Accuracy Trade-off: {fastest['platform_label']} {fastest['model_name']} is the fastest "
        f"({fastest['inference_ms']} ms/sample), whereas {most_accurate['platform_label']} {most_accurate['model_name']} "
        f"leads in detection quality ({most_accurate['f1_score']}% F1 / {most_accurate['roc_auc']}% ROC-AUC)."
    )

    attn_models = [r for r in results if r["model_type"] == "attention"]
    mlp_models = [r for r in results if r["model_type"] == "mlp"]
    if attn_models and mlp_models:
        avg_attn_ms = round(sum(r["inference_ms"] for r in attn_models) / len(attn_models), 3)
        avg_mlp_ms = round(sum(r["inference_ms"] for r in mlp_models) / len(mlp_models), 3)
        bullets.append(
            f"Self-Attention vs MLP Overhead: Transformer Self-Attention averages {avg_attn_ms} ms/sample "
            f"due to O(F^2) pairwise attention over feature tokens compared to {avg_mlp_ms} ms/sample for MLP—justified on Linux Server, heavier on ARM edge CPUs."
        )

    if linux_models and pi_models:
        avg_lin_f1 = round(sum(r["f1_score"] for r in linux_models) / len(linux_models), 2)
        avg_pi_f1 = round(sum(r["f1_score"] for r in pi_models) / len(pi_models), 2)
        bullets.append(
            f"Platform Feature Budget Impact: Linux Server models average {avg_lin_f1}% F1 vs {avg_pi_f1}% F1 on Raspberry Pi, "
            f"quantifying the cost of dropping IAT dispersion and backward length variance on constrained edge hardware."
        )

    bullets.append(
        f"Footprint Summary: Smallest checkpoint is {smallest['platform_label']} {smallest['model_name']} at "
        f"{smallest['disk_size_kb']} KB, making it well suited for edge SD-card storage and tight RAM budgets."
    )

    if missing:
        bullets.append(f"Pending models not yet trained: {', '.join(missing)}.")

    return {
        "linux_winner": linux_best,
        "pi_winner": pi_best,
        "bullets": bullets,
    }


def load_cached_evaluation() -> Dict[str, Any]:
    """Return cached evaluation report if available, else evaluate now."""
    report_path = SAVED_MODELS_DIR / "evaluation_report.json"
    if report_path.exists():
        try:
            return json.loads(report_path.read_text(encoding="utf-8"))
        except Exception:
            pass
    return evaluate_all_models()
