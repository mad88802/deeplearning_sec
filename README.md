# NetGuard AI — Real-Time Intrusion Detection (Scapy + PyTorch)

Interactive dark-mode **Flask + Vanilla JS** web application implementing **Tasks 1 through 6** of the Real-Time Intrusion Detection assignment (Tasks 7 and 8 excluded).

## Features Covered

- **Task 1 — Dataset Exploration & Feature Understanding**: Complete 79-column CIC-IDS2017 schema, data types, attack justifications, packet/flow vs derived breakdown, live class distribution chart, and Kaggle CSV upload (with built-in 12,000-flow benchmark generator fallback).
- **Task 2 — Scapy-Computable Feature Selection**: Linux Server (46 features) vs Raspberry Pi (20 O(1) features) feasibility matrix with hardware/privilege justifications and live Scapy packet validation tests.
- **Task 3 — Real-Time Scapy Extractor**: Standalone & web-controlled Scapy flow extractor (`backend/scapy_extractor.py`) with Linux/Raspberry Pi auto-detection, live sniff or Scapy packet-craft replay, and real-time CSV logging (`data/captured/`).
- **Task 4 — Platform-Specific Datasets**: Automated cleaning (`Inf` -> `NaN`, train-only median imputation, duplicate/constant removal), stratified 70/15/15 split, Standard/Robust normalization, and imbalance handling.
- **Task 5 — PyTorch Model Training & Tuning**: Trains and tunes **MLP**, **1D-CNN**, and **Self-Attention (Transformer Encoder)** on both Linux Server and Raspberry Pi datasets (6 models total) with live Train/Val Loss & Accuracy curves.
- **Task 6 — Model Evaluation & Comparison**: Benchmarks all 6 saved checkpoints on held-out test sets (Accuracy, Precision, Recall, F1-score, ROC-AUC, Confusion Matrices, single-sample latency, disk size, inference memory) and generates comparative trade-off analysis.

## Quick Start

```bash
pip install -r requirements.txt
python app.py
```

Open `http://127.0.0.1:5000` in your browser.

To use the original Kaggle CIC-IDS2017 dataset (`chethuhn/network-intrusion-dataset`), place any `.csv` files into `data/raw/` or upload one directly in the **Task 1** tab.
