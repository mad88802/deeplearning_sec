"""Dataset loader, realistic CIC-IDS2017 benchmark generator, and Task 4 preprocessor."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler, StandardScaler

from backend.feature_catalog import (
    FEATURE_CATALOG,
    FEATURE_MAP,
    LINUX_FEATURES,
    PI_FEATURES,
    TASK1_SUMMARY,
)

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"

RAW_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

ALL_COLUMNS = [f["name"] for f in FEATURE_CATALOG]
FEATURE_COLUMNS = [c for c in ALL_COLUMNS if c != "Label"]


class DatasetState:
    """In-memory holder for the active raw dataset and preprocessed platform splits."""

    def __init__(self) -> None:
        self.df: Optional[pd.DataFrame] = None
        self.source_name: str = "Not loaded"
        self.source_mode: str = "none"
        self.preprocessed: Dict[str, Dict[str, Any]] = {}


STATE = DatasetState()


def generate_benchmark_cicids2017(n_rows: int = 12000, seed: int = 42) -> pd.DataFrame:
    """Generate a realistic 79-column CIC-IDS2017-compatible dataset for offline/demo runs.

    Produces distinct, realistic network flow signatures across BENIGN and 6 attack families,
    including realistic artifacts (NaNs, Infinity values in Flow Bytes/s, duplicate column
    Fwd Header Length.1, and zero-variance Bulk columns) so Task 1 and Task 4 execute faithfully.
    """
    rng = np.random.default_rng(seed)

    profiles = [
        ("BENIGN", 0.68),
        ("DoS Hulk", 0.11),
        ("PortScan", 0.08),
        ("DDoS", 0.06),
        ("FTP-Patator", 0.03),
        ("SSH-Patator", 0.02),
        ("Bot", 0.02),
    ]
    labels_list: List[str] = []
    counts: List[int] = []
    remaining = n_rows
    for idx, (lbl, ratio) in enumerate(profiles):
        cnt = remaining if idx == len(profiles) - 1 else int(round(n_rows * ratio))
        remaining -= cnt
        counts.append(cnt)
        labels_list.extend([lbl] * cnt)

    # Pre-allocate dict with zeros for all 78 numeric features
    data: Dict[str, np.ndarray] = {
        col: np.zeros(n_rows, dtype=np.float64) for col in FEATURE_COLUMNS
    }
    labels = np.array(labels_list, dtype=object)

    # Shuffle order at the end; fill per profile slice
    start = 0
    for lbl, cnt in zip([p[0] for p in profiles], counts):
        s = slice(start, start + cnt)
        start += cnt

        if lbl == "BENIGN":
            dports = rng.choice([80, 443, 53, 22, 8080, 3306], size=cnt, p=[0.25, 0.42, 0.18, 0.05, 0.06, 0.04])
            dur = rng.lognormal(mean=10.5, sigma=2.1, size=cnt).clip(50, 120_000_000)
            fwd_pkts = rng.integers(2, 32, size=cnt)
            bwd_pkts = rng.integers(1, 30, size=cnt)
            fwd_mean = rng.normal(180, 95, size=cnt).clip(40, 1200)
            fwd_std = rng.uniform(15, 220, size=cnt)
            bwd_mean = rng.normal(420, 260, size=cnt).clip(40, 1460)
            bwd_std = rng.uniform(25, 380, size=cnt)
            syn = rng.choice([0, 1, 2], size=cnt, p=[0.35, 0.55, 0.10])
            fin = rng.choice([0, 1, 2], size=cnt, p=[0.40, 0.35, 0.25])
            rst = rng.choice([0, 1], size=cnt, p=[0.90, 0.10])
            psh = rng.integers(0, 8, size=cnt)
            ack = (fwd_pkts + bwd_pkts - syn).clip(0, None)
            win_fwd = rng.choice([29200, 64240, 8192, 65535], size=cnt)
            win_bwd = rng.choice([29200, 64240, 28960, 8192], size=cnt)
        elif lbl == "DoS Hulk":
            dports = rng.choice([80, 443], size=cnt, p=[0.85, 0.15])
            dur = rng.lognormal(mean=12.8, sigma=1.1, size=cnt).clip(10_000, 90_000_000)
            fwd_pkts = rng.integers(6, 22, size=cnt)
            bwd_pkts = rng.integers(2, 10, size=cnt)
            fwd_mean = rng.normal(310, 45, size=cnt).clip(60, 700)
            fwd_std = rng.uniform(80, 190, size=cnt)
            bwd_mean = rng.normal(920, 180, size=cnt).clip(120, 1500)
            bwd_std = rng.uniform(220, 520, size=cnt)
            syn = np.ones(cnt, dtype=int)
            fin = rng.choice([0, 1], size=cnt, p=[0.2, 0.8])
            rst = rng.choice([0, 1], size=cnt, p=[0.7, 0.3])
            psh = rng.integers(1, 5, size=cnt)
            ack = (fwd_pkts + bwd_pkts - 1).clip(1, None)
            win_fwd = rng.choice([29200, 14600, 512], size=cnt)
            win_bwd = rng.choice([28960, 237, 0], size=cnt)
        elif lbl == "PortScan":
            dports = rng.integers(1, 65535, size=cnt)
            dur = rng.integers(15, 2500, size=cnt).astype(float)
            fwd_pkts = rng.choice([1, 2], size=cnt, p=[0.85, 0.15])
            bwd_pkts = rng.choice([0, 1], size=cnt, p=[0.25, 0.75])
            fwd_mean = rng.choice([40.0, 44.0, 54.0, 60.0], size=cnt)
            fwd_std = np.zeros(cnt)
            bwd_mean = np.where(bwd_pkts > 0, 40.0, 0.0)
            bwd_std = np.zeros(cnt)
            syn = np.ones(cnt, dtype=int)
            fin = np.zeros(cnt, dtype=int)
            rst = bwd_pkts.copy()
            psh = np.zeros(cnt, dtype=int)
            ack = bwd_pkts.copy()
            win_fwd = rng.choice([1024, 2048, 4096], size=cnt)
            win_bwd = np.where(bwd_pkts > 0, 0, -1)
        elif lbl == "DDoS":
            dports = np.full(cnt, 80, dtype=int)
            dur = rng.lognormal(mean=11.0, sigma=0.9, size=cnt).clip(500, 30_000_000)
            fwd_pkts = rng.integers(4, 15, size=cnt)
            bwd_pkts = rng.integers(0, 6, size=cnt)
            fwd_mean = rng.normal(52, 12, size=cnt).clip(40, 120)
            fwd_std = rng.uniform(0, 18, size=cnt)
            bwd_mean = np.where(bwd_pkts > 0, rng.normal(780, 220, size=cnt).clip(60, 1500), 0.0)
            bwd_std = np.where(bwd_pkts > 1, rng.uniform(50, 340, size=cnt), 0.0)
            syn = rng.integers(1, 3, size=cnt)
            fin = rng.choice([0, 1], size=cnt, p=[0.5, 0.5])
            rst = rng.choice([0, 1], size=cnt, p=[0.8, 0.2])
            psh = rng.integers(0, 3, size=cnt)
            ack = (fwd_pkts + bwd_pkts).clip(1, None)
            win_fwd = rng.choice([8192, 256, 512], size=cnt)
            win_bwd = np.where(bwd_pkts > 0, 29200, -1)
        elif lbl in ("FTP-Patator", "SSH-Patator"):
            dports = np.full(cnt, 21 if lbl == "FTP-Patator" else 22, dtype=int)
            dur = rng.lognormal(mean=13.5, sigma=0.8, size=cnt).clip(100_000, 25_000_000)
            fwd_pkts = rng.integers(8, 28, size=cnt)
            bwd_pkts = rng.integers(8, 26, size=cnt)
            fwd_mean = rng.normal(95, 22, size=cnt).clip(52, 220)
            fwd_std = rng.uniform(25, 65, size=cnt)
            bwd_mean = rng.normal(135, 35, size=cnt).clip(52, 320)
            bwd_std = rng.uniform(35, 95, size=cnt)
            syn = np.ones(cnt, dtype=int)
            fin = rng.choice([1, 2], size=cnt)
            rst = rng.choice([0, 1], size=cnt, p=[0.85, 0.15])
            psh = rng.integers(4, 14, size=cnt)
            ack = (fwd_pkts + bwd_pkts - 1).clip(1, None)
            win_fwd = rng.choice([29200, 64240], size=cnt)
            win_bwd = rng.choice([28960, 227], size=cnt)
        else:  # Bot
            dports = rng.choice([8080, 443, 6667], size=cnt, p=[0.7, 0.2, 0.1])
            dur = rng.lognormal(mean=11.8, sigma=0.7, size=cnt).clip(5000, 15_000_000)
            fwd_pkts = rng.integers(3, 10, size=cnt)
            bwd_pkts = rng.integers(2, 8, size=cnt)
            fwd_mean = rng.normal(110, 18, size=cnt).clip(54, 240)
            fwd_std = rng.uniform(10, 45, size=cnt)
            bwd_mean = rng.normal(90, 25, size=cnt).clip(54, 220)
            bwd_std = rng.uniform(8, 40, size=cnt)
            syn = np.ones(cnt, dtype=int)
            fin = rng.choice([1, 2], size=cnt)
            rst = np.zeros(cnt, dtype=int)
            psh = rng.integers(2, 6, size=cnt)
            ack = (fwd_pkts + bwd_pkts - 1).clip(1, None)
            win_fwd = np.full(cnt, 8192, dtype=int)
            win_bwd = np.full(cnt, 29200, dtype=int)

        dur_s = np.maximum(dur / 1_000_000.0, 1e-6)
        total_pkts = fwd_pkts + bwd_pkts
        fwd_len_tot = np.round(fwd_pkts * fwd_mean)
        bwd_len_tot = np.round(bwd_pkts * bwd_mean)
        fwd_max = np.round(fwd_mean + fwd_std * rng.uniform(0.8, 1.8, size=cnt)).clip(40, 1500)
        fwd_min = np.round(np.maximum(40.0, fwd_mean - fwd_std * rng.uniform(0.5, 1.2))).clip(40, fwd_max)
        bwd_max = np.where(bwd_pkts > 0, np.round(bwd_mean + bwd_std * rng.uniform(0.8, 1.8, size=cnt)).clip(40, 1500), 0)
        bwd_min = np.where(bwd_pkts > 0, np.round(np.maximum(40.0, bwd_mean - bwd_std * rng.uniform(0.5, 1.2))).clip(40, bwd_max), 0)

        min_pkt = np.where(bwd_pkts > 0, np.minimum(fwd_min, bwd_min), fwd_min)
        max_pkt = np.maximum(fwd_max, bwd_max)
        mean_pkt = (fwd_len_tot + bwd_len_tot) / np.maximum(total_pkts, 1)
        std_pkt = (fwd_std + bwd_std) * 0.65

        iat_mean = dur / np.maximum(total_pkts - 1, 1)
        iat_std = iat_mean * rng.uniform(0.15, 1.3, size=cnt)
        iat_max = iat_mean + iat_std * rng.uniform(0.8, 2.2, size=cnt)
        iat_min = np.maximum(1.0, iat_mean * rng.uniform(0.01, 0.25, size=cnt))

        fwd_hdr = fwd_pkts * rng.choice([20, 32, 40], size=cnt, p=[0.4, 0.5, 0.1])
        bwd_hdr = bwd_pkts * rng.choice([20, 32], size=cnt, p=[0.45, 0.55])

        data["Destination Port"][s] = dports
        data["Flow Duration"][s] = np.round(dur)
        data["Total Fwd Packets"][s] = fwd_pkts
        data["Total Backward Packets"][s] = bwd_pkts
        data["Total Length of Fwd Packets"][s] = fwd_len_tot
        data["Total Length of Bwd Packets"][s] = bwd_len_tot
        data["Fwd Packet Length Max"][s] = fwd_max
        data["Fwd Packet Length Min"][s] = fwd_min
        data["Fwd Packet Length Mean"][s] = np.round(fwd_mean, 4)
        data["Fwd Packet Length Std"][s] = np.round(fwd_std, 4)
        data["Bwd Packet Length Max"][s] = bwd_max
        data["Bwd Packet Length Min"][s] = bwd_min
        data["Bwd Packet Length Mean"][s] = np.round(bwd_mean, 4)
        data["Bwd Packet Length Std"][s] = np.round(bwd_std, 4)
        data["Flow Bytes/s"][s] = np.round((fwd_len_tot + bwd_len_tot) / dur_s, 4)
        data["Flow Packets/s"][s] = np.round(total_pkts / dur_s, 4)
        data["Flow IAT Mean"][s] = np.round(iat_mean, 4)
        data["Flow IAT Std"][s] = np.round(iat_std, 4)
        data["Flow IAT Max"][s] = np.round(iat_max)
        data["Flow IAT Min"][s] = np.round(iat_min)
        data["Fwd IAT Total"][s] = np.round(dur * rng.uniform(0.75, 1.0, size=cnt))
        data["Fwd IAT Mean"][s] = np.round(data["Fwd IAT Total"][s] / np.maximum(fwd_pkts - 1, 1), 4)
        data["Fwd IAT Std"][s] = np.round(iat_std * 0.9, 4)
        data["Fwd IAT Max"][s] = np.round(iat_max * 0.95)
        data["Fwd IAT Min"][s] = np.round(iat_min)
        data["Bwd IAT Total"][s] = np.where(bwd_pkts > 1, np.round(dur * 0.8), 0)
        data["Bwd IAT Mean"][s] = np.where(bwd_pkts > 1, np.round(data["Bwd IAT Total"][s] / np.maximum(bwd_pkts - 1, 1), 4), 0.0)
        data["Bwd IAT Std"][s] = np.where(bwd_pkts > 2, np.round(iat_std * 0.85, 4), 0.0)
        data["Bwd IAT Max"][s] = np.where(bwd_pkts > 1, np.round(iat_max * 0.9), 0)
        data["Bwd IAT Min"][s] = np.where(bwd_pkts > 1, np.round(iat_min), 0)
        data["Fwd PSH Flags"][s] = np.minimum(psh, fwd_pkts)
        data["Fwd URG Flags"][s] = np.where(lbl == "PortScan", rng.choice([0, 1], size=cnt, p=[0.95, 0.05]), 0)
        data["Fwd Header Length"][s] = fwd_hdr
        data["Bwd Header Length"][s] = bwd_hdr
        data["Fwd Packets/s"][s] = np.round(fwd_pkts / dur_s, 4)
        data["Bwd Packets/s"][s] = np.round(bwd_pkts / dur_s, 4)
        data["Min Packet Length"][s] = min_pkt
        data["Max Packet Length"][s] = max_pkt
        data["Packet Length Mean"][s] = np.round(mean_pkt, 4)
        data["Packet Length Std"][s] = np.round(std_pkt, 4)
        data["Packet Length Variance"][s] = np.round(std_pkt ** 2, 4)
        data["FIN Flag Count"][s] = fin
        data["SYN Flag Count"][s] = syn
        data["RST Flag Count"][s] = rst
        data["PSH Flag Count"][s] = psh
        data["ACK Flag Count"][s] = ack
        data["URG Flag Count"][s] = data["Fwd URG Flags"][s]
        data["Down/Up Ratio"][s] = np.round(bwd_pkts / np.maximum(fwd_pkts, 1), 4)
        data["Average Packet Size"][s] = np.round(mean_pkt, 4)
        data["Avg Fwd Segment Size"][s] = data["Fwd Packet Length Mean"][s]
        data["Avg Bwd Segment Size"][s] = data["Bwd Packet Length Mean"][s]
        data["Fwd Header Length.1"][s] = fwd_hdr  # Exact duplicate artifact in Kaggle CSV
        data["Subflow Fwd Packets"][s] = fwd_pkts
        data["Subflow Fwd Bytes"][s] = fwd_len_tot
        data["Subflow Bwd Packets"][s] = bwd_pkts
        data["Subflow Bwd Bytes"][s] = bwd_len_tot
        data["Init_Win_bytes_forward"][s] = win_fwd
        data["Init_Win_bytes_backward"][s] = win_bwd
        data["act_data_pkt_fwd"][s] = np.maximum(0, fwd_pkts - syn - fin)
        data["min_seg_size_forward"][s] = np.where(lbl in ("PortScan", "DDoS"), 20, 32)
        data["Active Mean"][s] = np.round(dur * 0.25, 2)
        data["Active Std"][s] = np.round(dur * 0.05, 2)
        data["Active Max"][s] = np.round(dur * 0.35)
        data["Active Min"][s] = np.round(dur * 0.10)
        data["Idle Mean"][s] = np.where(dur > 5_000_000, np.round(dur * 0.55, 2), 0.0)
        data["Idle Std"][s] = np.where(dur > 5_000_000, np.round(dur * 0.12, 2), 0.0)
        data["Idle Max"][s] = np.where(dur > 5_000_000, np.round(dur * 0.70), 0)
        data["Idle Min"][s] = np.where(dur > 5_000_000, np.round(dur * 0.35), 0)

    df = pd.DataFrame(data)
    df["Label"] = labels

    # Inject small realistic CIC-IDS2017 dirty-data artifacts (~0.4% Inf / NaN in Flow Bytes/s & Flow Packets/s)
    dirty_idx = rng.choice(n_rows, size=max(12, n_rows // 300), replace=False)
    half = len(dirty_idx) // 2
    df.loc[dirty_idx[:half], "Flow Bytes/s"] = np.inf
    df.loc[dirty_idx[:half], "Flow Packets/s"] = np.inf
    df.loc[dirty_idx[half:], "Flow Bytes/s"] = np.nan

    # Shuffle rows reproducibly
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return df


def load_csv_files(file_paths: List[Path], max_rows: Optional[int] = 100_000) -> pd.DataFrame:
    """Load one or more Kaggle CIC-IDS2017 CSV files, stripping column whitespace."""
    frames: List[pd.DataFrame] = []
    per_file_cap = max(2000, (max_rows or 100_000) // max(len(file_paths), 1))
    for path in file_paths:
        df_part = pd.read_csv(path, nrows=per_file_cap, low_memory=False)
        df_part.columns = [str(c).strip() for c in df_part.columns]
        # Handle duplicate column naming if pandas suffixed it differently
        if "Fwd Header Length.1" not in df_part.columns and list(df_part.columns).count("Fwd Header Length") > 1:
            cols = list(df_part.columns)
            seen = set()
            new_cols = []
            for c in cols:
                if c in seen:
                    new_cols.append(f"{c}.1")
                else:
                    seen.add(c)
                    new_cols.append(c)
            df_part.columns = new_cols
        frames.append(df_part)
    combined = pd.concat(frames, ignore_index=True)
    if max_rows and len(combined) > max_rows:
        combined = combined.sample(n=max_rows, random_state=42).reset_index(drop=True)
    return combined


def ensure_dataset_loaded() -> pd.DataFrame:
    """Ensure a dataset is active: load from data/raw/*.csv if available, else benchmark generator."""
    if STATE.df is not None:
        return STATE.df

    raw_csvs = sorted(RAW_DIR.glob("*.csv"))
    if raw_csvs:
        STATE.df = load_csv_files(raw_csvs)
        STATE.source_name = ", ".join(p.name for p in raw_csvs[:3]) + (
            f" (+{len(raw_csvs) - 3} more)" if len(raw_csvs) > 3 else ""
        )
        STATE.source_mode = "kaggle_csv"
    else:
        STATE.df = generate_benchmark_cicids2017(n_rows=12000, seed=42)
        STATE.source_name = "CIC-IDS2017 Realistic Benchmark (12,000 flows)"
        STATE.source_mode = "synthetic_benchmark"
    return STATE.df


def get_task1_payload() -> Dict[str, Any]:
    """Compute Task 1 dataset exploration overview, live feature stats, and class counts."""
    df = ensure_dataset_loaded()
    label_col = "Label" if "Label" in df.columns else df.columns[-1]

    raw_counts = df[label_col].astype(str).str.strip().value_counts()
    class_distribution = [
        {"label": str(k), "count": int(v), "pct": round(float(v) / len(df) * 100.0, 2)}
        for k, v in raw_counts.items()
    ]

    benign_cnt = int((df[label_col].astype(str).str.strip().str.upper() == "BENIGN").sum())
    attack_cnt = int(len(df) - benign_cnt)

    features_info: List[Dict[str, Any]] = []
    for entry in FEATURE_CATALOG:
        name = entry["name"]
        item = dict(entry)
        if name in df.columns:
            series = df[name]
            if name == label_col:
                item["stats"] = {
                    "present": True,
                    "pandas_dtype": str(series.dtype),
                    "null_count": int(series.isna().sum()),
                    "inf_count": 0,
                    "unique_count": int(series.nunique()),
                    "min": None,
                    "max": None,
                    "mean": None,
                    "std": None,
                }
            else:
                num = pd.to_numeric(series, errors="coerce")
                inf_mask = np.isinf(num.to_numpy(dtype=np.float64, na_value=np.nan))
                finite = num.replace([np.inf, -np.inf], np.nan).dropna()
                item["stats"] = {
                    "present": True,
                    "pandas_dtype": str(series.dtype),
                    "null_count": int(series.isna().sum()),
                    "inf_count": int(inf_mask.sum()),
                    "zero_pct": round(float((finite == 0).mean() * 100.0), 1) if len(finite) else 0.0,
                    "min": round(float(finite.min()), 3) if len(finite) else None,
                    "max": round(float(finite.max()), 3) if len(finite) else None,
                    "mean": round(float(finite.mean()), 3) if len(finite) else None,
                    "std": round(float(finite.std()), 3) if len(finite) else None,
                }
        else:
            item["stats"] = {"present": False}
        features_info.append(item)

    preview_cols = [
        "Destination Port",
        "Flow Duration",
        "Total Fwd Packets",
        "Total Backward Packets",
        "Packet Length Mean",
        "SYN Flag Count",
        "Flow Bytes/s",
        "Label",
    ]
    available_preview = [c for c in preview_cols if c in df.columns]
    preview_rows = (
        df[available_preview]
        .head(12)
        .replace([np.inf, -np.inf], "Infinity")
        .fillna("NaN")
        .to_dict(orient="records")
    )

    return {
        "source_name": STATE.source_name,
        "source_mode": STATE.source_mode,
        "shape": {"rows": int(df.shape[0]), "cols": int(df.shape[1])},
        "binary_balance": {"benign": benign_cnt, "attack": attack_cnt},
        "class_distribution": class_distribution,
        "summary": TASK1_SUMMARY,
        "features": features_info,
        "preview_columns": available_preview,
        "preview_rows": preview_rows,
        "counts": {
            "total_features": len(FEATURE_CATALOG),
            "linux_computable": len(LINUX_FEATURES),
            "pi_computable": len(PI_FEATURES),
        },
    }


def _preprocess_single_platform(
    df: pd.DataFrame,
    platform: str,
    feature_list: List[str],
    scaler_type: str = "standard",
    imbalance_strategy: str = "class_weight",
    test_size: float = 0.15,
    val_size: float = 0.15,
) -> Dict[str, Any]:
    """Clean, encode, split, scale, and persist one platform-specific dataset."""
    available_feats = [f for f in feature_list if f in df.columns]
    missing_feats = [f for f in feature_list if f not in df.columns]
    label_col = "Label" if "Label" in df.columns else df.columns[-1]

    sub = df[available_feats].copy()
    raw_labels = df[label_col].astype(str).str.strip()
    y_binary = (raw_labels.str.upper() != "BENIGN").astype(np.int64).to_numpy()

    steps_log: List[Dict[str, Any]] = []
    steps_log.append(
        {
            "step": "1. Platform Feature Selection",
            "detail": f"Selected {len(available_feats)} {platform.upper()}-computable features out of 78 raw features"
            + (f" ({len(missing_feats)} missing in CSV)." if missing_feats else "."),
        }
    )

    # Convert to numeric & clean infinities
    for col in available_feats:
        sub[col] = pd.to_numeric(sub[col], errors="coerce")

    inf_total = int(np.isinf(sub.to_numpy(dtype=np.float64)).sum())
    nan_before = int(sub.isna().sum().sum())
    sub.replace([np.inf, -np.inf], np.nan, inplace=True)

    # Drop rows where > 50% of features are NaN
    row_thresh = max(1, len(available_feats) // 2)
    valid_mask = sub.notna().sum(axis=1) >= row_thresh
    dropped_rows = int((~valid_mask).sum())
    sub = sub.loc[valid_mask].reset_index(drop=True)
    y_binary = y_binary[valid_mask.to_numpy()]

    # Median-impute remaining NaNs (fit medians later on train or column-wise safely)
    steps_log.append(
        {
            "step": "2. Infinity & Missing Value Cleaning",
            "detail": f"Detected {inf_total} +/-Infinity values and {nan_before} NaNs; converted Inf->NaN, dropped {dropped_rows} sparse rows, and median-imputed remaining gaps using training-fold medians.",
        }
    )

    # Remove zero-variance columns if any
    nunique = sub.nunique(dropna=True)
    zero_var_cols = [c for c in available_feats if nunique.get(c, 0) <= 1]
    kept_feats = [c for c in available_feats if c not in zero_var_cols]
    if zero_var_cols:
        sub.drop(columns=zero_var_cols, inplace=True)
    steps_log.append(
        {
            "step": "3. Constant / Redundant Column Removal",
            "detail": f"Dropped {len(zero_var_cols)} zero-variance columns ({', '.join(zero_var_cols) if zero_var_cols else 'none'}); kept {len(kept_feats)} active features.",
        }
    )

    # Stratified Train / Val / Test split BEFORE fitting imputer & scaler (prevents leakage)
    X_raw = sub[kept_feats].to_numpy(dtype=np.float32)
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X_raw, y_binary, test_size=test_size, random_state=42, stratify=y_binary
    )
    rel_val_size = val_size / (1.0 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val, test_size=rel_val_size, random_state=42, stratify=y_train_val
    )

    # Compute train-only medians for imputation
    train_medians = np.nanmedian(X_train, axis=0)
    train_medians = np.where(np.isnan(train_medians), 0.0, train_medians)
    for arr in (X_train, X_val, X_test):
        nan_mask = np.isnan(arr)
        if nan_mask.any():
            col_indices = np.where(nan_mask)[1]
            arr[nan_mask] = train_medians[col_indices]

    # Normalization
    scaler = RobustScaler() if scaler_type == "robust" else StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train).astype(np.float32)
    X_val_scaled = scaler.transform(X_val).astype(np.float32)
    X_test_scaled = scaler.transform(X_test).astype(np.float32)

    # Clip extreme scaled outliers at [-15, 15] for numerical stability in Self-Attention / CNN
    X_train_scaled = np.clip(X_train_scaled, -15.0, 15.0)
    X_val_scaled = np.clip(X_val_scaled, -15.0, 15.0)
    X_test_scaled = np.clip(X_test_scaled, -15.0, 15.0)

    steps_log.append(
        {
            "step": "4. Stratified Split & Normalization",
            "detail": f"Stratified 70/15/15 split -> Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}. Fit {scaler.__class__.__name__} strictly on Train split and clipped extreme z-scores to [-15, 15].",
        }
    )

    # Imbalance handling
    n_neg = int((y_train == 0).sum())
    n_pos = int((y_train == 1).sum())
    pos_weight = float(n_neg / max(n_pos, 1))

    if imbalance_strategy == "oversample_minority" and n_pos > 0 and n_neg > n_pos:
        rng = np.random.default_rng(42)
        pos_idx = np.where(y_train == 1)[0]
        neg_idx = np.where(y_train == 0)[0]
        extra = rng.choice(pos_idx, size=n_neg - n_pos, replace=True)
        bal_idx = np.concatenate([neg_idx, pos_idx, extra])
        rng.shuffle(bal_idx)
        X_train_final = X_train_scaled[bal_idx]
        y_train_final = y_train[bal_idx]
        eff_pos_weight = 1.0
        imb_desc = f"Randomly oversampled Attack class in Train split from {n_pos} to {n_neg} (50/50 balance); pos_weight=1.0."
    else:
        X_train_final = X_train_scaled
        y_train_final = y_train
        eff_pos_weight = round(pos_weight, 4)
        imb_desc = f"Applied inverse-frequency class weighting (pos_weight={eff_pos_weight:.3f}) in BCEWithLogitsLoss without duplicating validation/test samples."

    steps_log.append(
        {
            "step": "5. Label Encoding & Imbalance Handling",
            "detail": f"Encoded BENIGN->0, Attack->1. {imb_desc}",
        }
    )

    # Save processed arrays and scaler metadata
    npz_path = PROCESSED_DIR / f"{platform}_dataset.npz"
    np.savez_compressed(
        npz_path,
        X_train=X_train_final,
        y_train=y_train_final,
        X_val=X_val_scaled,
        y_val=y_val,
        X_test=X_test_scaled,
        y_test=y_test,
    )

    scaler_meta = {
        "platform": platform,
        "features": kept_feats,
        "scaler_type": scaler_type,
        "imbalance_strategy": imbalance_strategy,
        "pos_weight": eff_pos_weight,
        "medians": train_medians.tolist(),
        "center": (scaler.center_.tolist() if hasattr(scaler, "center_") else scaler.mean_.tolist()),
        "scale": scaler.scale_.tolist(),
    }
    with open(PROCESSED_DIR / f"{platform}_meta.json", "w", encoding="utf-8") as fh:
        json.dump(scaler_meta, fh, indent=2)

    sample_preview = pd.DataFrame(X_train_final[:6, :min(6, len(kept_feats))], columns=kept_feats[:min(6, len(kept_feats))])
    sample_preview["y_binary"] = y_train_final[:6]

    report = {
        "platform": platform,
        "feature_count": len(kept_feats),
        "features": kept_feats,
        "splits": {
            "train": int(len(X_train_final)),
            "val": int(len(X_val_scaled)),
            "test": int(len(X_test_scaled)),
        },
        "class_balance_train": {
            "benign_0": int((y_train_final == 0).sum()),
            "attack_1": int((y_train_final == 1).sum()),
            "pos_weight": eff_pos_weight,
        },
        "cleaning_stats": {
            "inf_replaced": inf_total,
            "nan_detected": nan_before,
            "rows_dropped": dropped_rows,
            "zero_var_dropped": zero_var_cols,
        },
        "steps": steps_log,
        "preview_columns": list(sample_preview.columns),
        "preview_rows": sample_preview.round(4).to_dict(orient="records"),
        "artifact_path": str(npz_path),
    }

    STATE.preprocessed[platform] = report
    return report


def prepare_platform_datasets(
    scaler_type: str = "standard",
    imbalance_strategy: str = "class_weight",
) -> Dict[str, Any]:
    """Run Task 4 preprocessing for both Linux Server and Raspberry Pi sub-datasets."""
    df = ensure_dataset_loaded()
    linux_report = _preprocess_single_platform(
        df,
        platform="linux",
        feature_list=LINUX_FEATURES,
        scaler_type=scaler_type,
        imbalance_strategy=imbalance_strategy,
    )
    pi_report = _preprocess_single_platform(
        df,
        platform="pi",
        feature_list=PI_FEATURES,
        scaler_type=scaler_type,
        imbalance_strategy=imbalance_strategy,
    )
    return {
        "source_name": STATE.source_name,
        "scaler_type": scaler_type,
        "imbalance_strategy": imbalance_strategy,
        "linux": linux_report,
        "pi": pi_report,
    }


def load_processed_arrays(platform: str) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """Load preprocessed splits and metadata from disk (running Task 4 automatically if absent)."""
    npz_path = PROCESSED_DIR / f"{platform}_dataset.npz"
    meta_path = PROCESSED_DIR / f"{platform}_meta.json"
    if not npz_path.exists() or not meta_path.exists():
        prepare_platform_datasets()
    arrays = dict(np.load(npz_path))
    with open(meta_path, "r", encoding="utf-8") as fh:
        meta = json.load(fh)
    return arrays, meta
