"""Task 5: PyTorch Training, Hyperparameter Tuning, and Checkpointing Engine."""

from __future__ import annotations

import io
import json
import os
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from backend.dataset_manager import load_processed_arrays
from backend.models import MODEL_REGISTRY, build_model, count_parameters

BASE_DIR = Path(__file__).resolve().parent.parent
SAVED_MODELS_DIR = BASE_DIR / "saved_models"
SAVED_MODELS_DIR.mkdir(parents=True, exist_ok=True)


def _default_tuning_grid(model_type: str) -> List[Dict[str, Any]]:
    """Return compact, fast hyperparameter candidates for Task 5 tuning."""
    if model_type == "mlp":
        return [
            {"hidden_dim": 64, "dropout": 0.20, "lr": 1.5e-3, "weight_decay": 1e-4},
            {"hidden_dim": 128, "dropout": 0.25, "lr": 1e-3, "weight_decay": 1e-4},
        ]
    if model_type == "cnn1d":
        return [
            {"hidden_dim": 32, "dropout": 0.15, "lr": 1.5e-3, "weight_decay": 1e-4},
            {"hidden_dim": 64, "dropout": 0.20, "lr": 1e-3, "weight_decay": 1e-4},
        ]
    # Self-Attention Transformer
    return [
        {"hidden_dim": 24, "dropout": 0.10, "lr": 2e-3, "weight_decay": 1e-4, "nhead": 4, "num_layers": 1},
        {"hidden_dim": 32, "dropout": 0.15, "lr": 1.5e-3, "weight_decay": 1e-4, "nhead": 4, "num_layers": 1},
    ]


class TrainingManager:
    """Manages training and hyperparameter tuning across all 6 (platform x model) pairs."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._running = False
        self._stop_requested = False
        self._thread: Optional[threading.Thread] = None

        self.progress: Dict[str, Any] = {
            "running": False,
            "current_job": None,
            "completed_jobs": 0,
            "total_jobs": 0,
            "last_error": None,
        }
        # Keyed by f"{platform}_{model_type}"
        self.results: Dict[str, Dict[str, Any]] = {}
        self._load_existing_summaries()

    def _load_existing_summaries(self) -> None:
        for summary_file in SAVED_MODELS_DIR.glob("*_summary.json"):
            try:
                data = json.loads(summary_file.read_text(encoding="utf-8"))
                key = f"{data['platform']}_{data['model_type']}"
                self.results[key] = data
            except Exception:
                pass

    def _run_single_trial(
        self,
        platform: str,
        model_type: str,
        arrays: Dict[str, np.ndarray],
        pos_weight_val: float,
        hparams: Dict[str, Any],
        epochs: int,
        batch_size: int,
        trial_idx: int,
        total_trials: int,
        is_tuning_probe: bool = False,
    ) -> Dict[str, Any]:
        torch.manual_seed(42 + trial_idx)
        device = torch.device("cpu")
        X_train_np = arrays["X_train"]
        y_train_np = arrays["y_train"].astype(np.float32)
        if is_tuning_probe and len(X_train_np) > 2000:
            rng = np.random.default_rng(42 + trial_idx)
            sub_idx = rng.choice(len(X_train_np), size=2000, replace=False)
            X_train_np = X_train_np[sub_idx]
            y_train_np = y_train_np[sub_idx]

        X_train = torch.from_numpy(X_train_np)
        y_train = torch.from_numpy(y_train_np)
        X_val = torch.from_numpy(arrays["X_val"])
        y_val = torch.from_numpy(arrays["y_val"].astype(np.float32))

        in_features = X_train.shape[1]
        model = build_model(model_type, in_features, hparams).to(device)
        pos_weight = torch.tensor([pos_weight_val], dtype=torch.float32, device=device)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=float(hparams.get("lr", 1e-3)),
            weight_decay=float(hparams.get("weight_decay", 1e-4)),
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))

        train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(TensorDataset(X_val, y_val), batch_size=batch_size * 2, shuffle=False)

        history: Dict[str, List[float]] = {
            "epoch": [],
            "train_loss": [],
            "val_loss": [],
            "train_acc": [],
            "val_acc": [],
        }

        best_val_loss = float("inf")
        best_val_acc = 0.0
        best_state = None
        key = f"{platform}_{model_type}"

        for ep in range(1, epochs + 1):
            if self._stop_requested:
                break

            model.train()
            tr_loss_sum = 0.0
            tr_correct = 0
            tr_total = 0
            for xb, yb in train_loader:
                optimizer.zero_grad(set_to_none=True)
                logits = model(xb)
                loss = criterion(logits, yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                optimizer.step()

                tr_loss_sum += float(loss.item()) * len(yb)
                preds = (torch.sigmoid(logits) >= 0.5).float()
                tr_correct += int((preds == yb).sum().item())
                tr_total += len(yb)

            scheduler.step()

            model.eval()
            val_loss_sum = 0.0
            val_correct = 0
            val_total = 0
            with torch.no_grad():
                for xb, yb in val_loader:
                    logits = model(xb)
                    loss = criterion(logits, yb)
                    val_loss_sum += float(loss.item()) * len(yb)
                    preds = (torch.sigmoid(logits) >= 0.5).float()
                    val_correct += int((preds == yb).sum().item())
                    val_total += len(yb)

            tr_loss = tr_loss_sum / max(tr_total, 1)
            val_loss = val_loss_sum / max(val_total, 1)
            tr_acc = tr_correct / max(tr_total, 1)
            val_acc = val_correct / max(val_total, 1)

            history["epoch"].append(ep)
            history["train_loss"].append(round(tr_loss, 5))
            history["val_loss"].append(round(val_loss, 5))
            history["train_acc"].append(round(tr_acc, 5))
            history["val_acc"].append(round(val_acc, 5))

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_val_acc = val_acc
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

            if not is_tuning_probe:
                with self._lock:
                    self.progress["current_job"] = (
                        f"{platform.upper()} | {MODEL_REGISTRY[model_type]['short_name']} "
                        f"| Epoch {ep}/{epochs} (val_acc={val_acc*100:.2f}%)"
                    )
                    # Publish live partial curves
                    self.results[key] = {
                        "platform": platform,
                        "model_type": model_type,
                        "display_name": MODEL_REGISTRY[model_type]["display_name"],
                        "short_name": MODEL_REGISTRY[model_type]["short_name"],
                        "in_features": int(in_features),
                        "num_params": count_parameters(model),
                        "best_hparams": hparams,
                        "best_val_loss": round(best_val_loss, 5),
                        "best_val_acc": round(best_val_acc, 5),
                        "history": history,
                        "tuning_trials": [],
                        "status": "training",
                    }

        return {
            "in_features": int(in_features),
            "num_params": count_parameters(model),
            "hparams": hparams,
            "best_val_loss": round(best_val_loss, 5),
            "best_val_acc": round(best_val_acc, 5),
            "history": history,
            "best_state": best_state,
            "trial_info": {
                "trial": trial_idx + 1,
                "total_trials": total_trials,
                "hparams": hparams,
                "best_val_loss": round(best_val_loss, 5),
                "best_val_acc": round(best_val_acc, 5),
            },
        }

    def _train_job(
        self,
        platform: str,
        model_type: str,
        epochs: int,
        batch_size: int,
        enable_tuning: bool,
        custom_hparams: Optional[Dict[str, Any]] = None,
    ) -> None:
        arrays, meta = load_processed_arrays(platform)
        pos_weight_val = float(meta.get("pos_weight", 1.0))
        key = f"{platform}_{model_type}"

        tuning_trials: List[Dict[str, Any]] = []
        if enable_tuning:
            grid = _default_tuning_grid(model_type)
            probe_epochs = 2
            best_hparams = grid[0]
            best_score = -1.0
            for idx, cand in enumerate(grid):
                if self._stop_requested:
                    break
                with self._lock:
                    self.progress["current_job"] = (
                        f"Tuning {platform.upper()} {MODEL_REGISTRY[model_type]['short_name']} "
                        f"trial {idx + 1}/{len(grid)}"
                    )
                res = self._run_single_trial(
                    platform,
                    model_type,
                    arrays,
                    pos_weight_val,
                    cand,
                    epochs=probe_epochs,
                    batch_size=batch_size,
                    trial_idx=idx,
                    total_trials=len(grid),
                    is_tuning_probe=True,
                )
                tuning_trials.append(res["trial_info"])
                score = res["best_val_acc"] - 0.1 * res["best_val_loss"]
                if score > best_score:
                    best_score = score
                    best_hparams = cand
        else:
            best_hparams = custom_hparams or _default_tuning_grid(model_type)[1]

        t0 = time.perf_counter()
        final_res = self._run_single_trial(
            platform,
            model_type,
            arrays,
            pos_weight_val,
            best_hparams,
            epochs=epochs,
            batch_size=batch_size,
            trial_idx=0,
            total_trials=1,
            is_tuning_probe=False,
        )
        train_seconds = round(time.perf_counter() - t0, 2)

        ckpt_path = SAVED_MODELS_DIR / f"{key}.pt"
        tmp_ckpt = SAVED_MODELS_DIR / f"{key}.pt.tmp"
        buf = io.BytesIO()
        torch.save(
            {
                "platform": platform,
                "model_type": model_type,
                "in_features": final_res["in_features"],
                "hparams": best_hparams,
                "state_dict": final_res["best_state"],
                "best_val_loss": final_res["best_val_loss"],
                "best_val_acc": final_res["best_val_acc"],
                "features": meta["features"],
            },
            buf,
        )
        tmp_ckpt.write_bytes(buf.getvalue())
        os.replace(tmp_ckpt, ckpt_path)

        summary = {
            "platform": platform,
            "model_type": model_type,
            "display_name": MODEL_REGISTRY[model_type]["display_name"],
            "short_name": MODEL_REGISTRY[model_type]["short_name"],
            "in_features": final_res["in_features"],
            "num_params": final_res["num_params"],
            "best_hparams": best_hparams,
            "best_val_loss": final_res["best_val_loss"],
            "best_val_acc": final_res["best_val_acc"],
            "train_seconds": train_seconds,
            "history": final_res["history"],
            "tuning_trials": tuning_trials,
            "checkpoint_path": str(ckpt_path),
            "status": "trained",
        }
        with open(SAVED_MODELS_DIR / f"{key}_summary.json", "w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2)

        with self._lock:
            self.results[key] = summary

    def start_training(
        self,
        platforms: List[str],
        models: List[str],
        epochs: int = 12,
        batch_size: int = 256,
        enable_tuning: bool = True,
        custom_hparams: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        with self._lock:
            if self._running:
                return self.get_status()
            jobs = [(p, m) for p in platforms for m in models]
            self._stop_requested = False
            self._running = True
            self.progress = {
                "running": True,
                "current_job": "Initializing Task 5 PyTorch training...",
                "completed_jobs": 0,
                "total_jobs": len(jobs),
                "last_error": None,
            }
            for p, m in jobs:
                key = f"{p}_{m}"
                self.results[key] = {
                    "platform": p,
                    "model_type": m,
                    "display_name": MODEL_REGISTRY[m]["display_name"],
                    "short_name": MODEL_REGISTRY[m]["short_name"],
                    "in_features": 0,
                    "num_params": 0,
                    "best_hparams": {},
                    "best_val_loss": 0.0,
                    "best_val_acc": 0.0,
                    "history": {"epoch": [], "train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []},
                    "tuning_trials": [],
                    "status": "queued",
                }

            def _runner() -> None:
                try:
                    torch.set_num_threads(2)
                    for idx, (p, m) in enumerate(jobs):
                        if self._stop_requested:
                            break
                        self._train_job(p, m, epochs, batch_size, enable_tuning, custom_hparams)
                        with self._lock:
                            self.progress["completed_jobs"] = idx + 1
                except Exception as exc:
                    with self._lock:
                        self.progress["last_error"] = str(exc)
                finally:
                    with self._lock:
                        self._running = False
                        self.progress["running"] = False
                        self.progress["current_job"] = (
                            "Stopped" if self._stop_requested else "All selected models trained"
                        )

            self._thread = threading.Thread(target=_runner, daemon=True)
            self._thread.start()
        return self.get_status()

    def stop_training(self) -> Dict[str, Any]:
        self._stop_requested = True
        return self.get_status()

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "progress": dict(self.progress),
                "models": dict(self.results),
                "architectures": {
                    k: {
                        "display_name": v["display_name"],
                        "short_name": v["short_name"],
                        "description": v["description"],
                    }
                    for k, v in MODEL_REGISTRY.items()
                },
            }


TRAINER = TrainingManager()
