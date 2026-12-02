"""Flask Application for Real-Time Intrusion Detection (Tasks 1–6)."""

from __future__ import annotations

from pathlib import Path

from flask import Flask, jsonify, render_template, request, send_file
from werkzeug.utils import secure_filename

from backend.dataset_manager import (
    RAW_DIR,
    STATE,
    ensure_dataset_loaded,
    generate_benchmark_cicids2017,
    get_task1_payload,
    load_csv_files,
    prepare_platform_datasets,
)
from backend.evaluator import evaluate_all_models, load_cached_evaluation
from backend.feature_catalog import (
    FEATURE_CATALOG,
    LINUX_FEATURES,
    PI_FEATURES,
    TASK2_JUSTIFICATION,
)
from backend.scapy_extractor import (
    CAPTURED_DIR,
    EXTRACTOR,
    detect_hardware_platform,
    run_validation_snippet_demo,
)
from backend.trainer import TRAINER

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 512 * 1024 * 1024  # 512 MB upload limit
app.config["TEMPLATES_AUTO_RELOAD"] = True
app.config["SEND_FILE_MAX_AGE_DEFAULT"] = 0


@app.after_request
def _disable_cache(response):
    response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    response.headers["Pragma"] = "no-cache"
    return response


@app.route("/")
def index() -> str:
    return render_template("index.html")


@app.route("/api/overview", methods=["GET"])
def api_overview():
    df = ensure_dataset_loaded()
    t5 = TRAINER.get_status()
    t3 = EXTRACTOR.status()
    trained_count = sum(1 for m in t5["models"].values() if m.get("status") == "trained")
    return jsonify(
        {
            "dataset": {
                "source_name": STATE.source_name,
                "source_mode": STATE.source_mode,
                "rows": int(df.shape[0]),
                "cols": int(df.shape[1]),
            },
            "features": {
                "total": len(FEATURE_CATALOG),
                "linux": len(LINUX_FEATURES),
                "pi": len(PI_FEATURES),
            },
            "scapy": {
                "running": t3["running"],
                "flows_logged": t3["flows_logged"],
                "hardware": t3["hardware"]["display_label"],
            },
            "models": {
                "trained": trained_count,
                "total": 6,
                "training_running": t5["progress"]["running"],
            },
        }
    )


# ---------------------------------------------------------------------------
# Task 1: Dataset Exploration & Feature Understanding
# ---------------------------------------------------------------------------
@app.route("/api/task1", methods=["GET"])
def api_task1():
    return jsonify(get_task1_payload())


@app.route("/api/dataset/upload", methods=["POST"])
def api_dataset_upload():
    if "file" not in request.files:
        return jsonify({"ok": False, "error": "No file field provided"}), 400
    f = request.files["file"]
    if not f.filename:
        return jsonify({"ok": False, "error": "Empty filename"}), 400
    filename = secure_filename(f.filename)
    if not filename.lower().endswith(".csv"):
        return jsonify({"ok": False, "error": "Please upload a .csv file from CIC-IDS2017"}), 400

    save_path = RAW_DIR / filename
    f.save(save_path)
    STATE.df = load_csv_files([save_path], max_rows=80_000)
    STATE.source_name = filename
    STATE.source_mode = "kaggle_csv_upload"
    STATE.preprocessed.clear()
    return jsonify({"ok": True, "payload": get_task1_payload()})


@app.route("/api/dataset/regenerate", methods=["POST"])
def api_dataset_regenerate():
    body = request.get_json(silent=True) or {}
    n_rows = int(body.get("n_rows", 12000))
    n_rows = max(2000, min(50000, n_rows))
    seed = int(body.get("seed", 42))
    STATE.df = generate_benchmark_cicids2017(n_rows=n_rows, seed=seed)
    STATE.source_name = f"CIC-IDS2017 Realistic Benchmark ({n_rows:,} flows)"
    STATE.source_mode = "synthetic_benchmark"
    STATE.preprocessed.clear()
    return jsonify({"ok": True, "payload": get_task1_payload()})


# ---------------------------------------------------------------------------
# Task 2: Identify Scapy-Computable Features
# ---------------------------------------------------------------------------
@app.route("/api/task2", methods=["GET"])
def api_task2():
    rows = [
        {
            "name": f["name"],
            "dtype": f["dtype"],
            "group": f["group"],
            "origin": f["origin"],
            "linux_computable": f["linux_computable"],
            "pi_computable": f["pi_computable"],
            "reason": f["feasibility_reason"],
            "validation_snippet": f["validation_snippet"],
        }
        for f in FEATURE_CATALOG
        if f["name"] != "Label"
    ]
    return jsonify(
        {
            "counts": {
                "total_features": len(rows),
                "linux_yes": len(LINUX_FEATURES),
                "pi_yes": len(PI_FEATURES),
                "excluded_both": sum(1 for r in rows if not r["linux_computable"] and not r["pi_computable"]),
            },
            "justifications": TASK2_JUSTIFICATION,
            "table": rows,
        }
    )


@app.route("/api/task2/validate", methods=["POST"])
def api_task2_validate():
    body = request.get_json(silent=True) or {}
    feature_name = body.get("feature", "")
    return jsonify(run_validation_snippet_demo(feature_name))


# ---------------------------------------------------------------------------
# Task 3: Real-Time Scapy Extractor
# ---------------------------------------------------------------------------
@app.route("/api/task3/status", methods=["GET"])
def api_task3_status():
    return jsonify(EXTRACTOR.status())


@app.route("/api/task3/start", methods=["POST"])
def api_task3_start():
    body = request.get_json(silent=True) or {}
    target_platform = body.get("platform")
    if target_platform == "auto":
        target_platform = detect_hardware_platform()["detected_platform"]
    mode = body.get("mode", "scapy_replay")
    iface = body.get("iface") or None
    return jsonify(EXTRACTOR.start(target_platform=target_platform, mode=mode, iface=iface))


@app.route("/api/task3/stop", methods=["POST"])
def api_task3_stop():
    return jsonify(EXTRACTOR.stop())


@app.route("/api/task3/clear", methods=["POST"])
def api_task3_clear():
    return jsonify(EXTRACTOR.clear_logs())


@app.route("/api/task3/download", methods=["GET"])
def api_task3_download():
    target_platform = request.args.get("platform", EXTRACTOR.platform)
    csv_path = CAPTURED_DIR / f"flows_{target_platform}.csv"
    if not csv_path.exists():
        return jsonify({"ok": False, "error": "No captured CSV exists yet. Start the extractor first."}), 404
    return send_file(csv_path, as_attachment=True, download_name=csv_path.name)


# ---------------------------------------------------------------------------
# Task 4: Prepare Platform-Specific Datasets
# ---------------------------------------------------------------------------
@app.route("/api/task4", methods=["GET"])
def api_task4():
    if "linux" not in STATE.preprocessed or "pi" not in STATE.preprocessed:
        return jsonify(prepare_platform_datasets())
    return jsonify(
        {
            "source_name": STATE.source_name,
            "linux": STATE.preprocessed["linux"],
            "pi": STATE.preprocessed["pi"],
        }
    )


@app.route("/api/task4/prepare", methods=["POST"])
def api_task4_prepare():
    body = request.get_json(silent=True) or {}
    scaler_type = body.get("scaler_type", "standard")
    imbalance_strategy = body.get("imbalance_strategy", "class_weight")
    return jsonify(
        prepare_platform_datasets(
            scaler_type=scaler_type,
            imbalance_strategy=imbalance_strategy,
        )
    )


# ---------------------------------------------------------------------------
# Task 5: Train and Optimize PyTorch Models
# ---------------------------------------------------------------------------
@app.route("/api/task5/status", methods=["GET"])
def api_task5_status():
    return jsonify(TRAINER.get_status())


@app.route("/api/task5/train", methods=["POST"])
def api_task5_train():
    body = request.get_json(silent=True) or {}
    platforms = body.get("platforms", ["linux", "pi"])
    models = body.get("models", ["mlp", "cnn1d", "attention"])
    epochs = max(2, min(40, int(body.get("epochs", 10))))
    batch_size = max(32, min(1024, int(body.get("batch_size", 256))))
    enable_tuning = bool(body.get("enable_tuning", True))
    custom_hparams = body.get("custom_hparams")
    return jsonify(
        TRAINER.start_training(
            platforms=platforms,
            models=models,
            epochs=epochs,
            batch_size=batch_size,
            enable_tuning=enable_tuning,
            custom_hparams=custom_hparams,
        )
    )


@app.route("/api/task5/stop", methods=["POST"])
def api_task5_stop():
    return jsonify(TRAINER.stop_training())


# ---------------------------------------------------------------------------
# Task 6: Model Evaluation and Comparison
# ---------------------------------------------------------------------------
@app.route("/api/task6", methods=["GET"])
def api_task6():
    return jsonify(load_cached_evaluation())


@app.route("/api/task6/evaluate", methods=["POST"])
def api_task6_evaluate():
    return jsonify(evaluate_all_models())


if __name__ == "__main__":
    ensure_dataset_loaded()
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=True)
