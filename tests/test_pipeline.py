"""End-to-end verification test suite for Tasks 1–6."""

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import app
from backend.dataset_manager import prepare_platform_datasets
from backend.evaluator import evaluate_all_models
from backend.feature_catalog import FEATURE_CATALOG, LINUX_FEATURES, PI_FEATURES
from backend.scapy_extractor import EXTRACTOR, run_validation_snippet_demo
from backend.trainer import TRAINER


def main() -> None:
    print("Catalog count:", len(FEATURE_CATALOG), "Linux:", len(LINUX_FEATURES), "Pi:", len(PI_FEATURES))
    assert len(FEATURE_CATALOG) == 79, f"Expected 79, got {len(FEATURE_CATALOG)}"

    client = app.test_client()
    assert client.get("/").status_code == 200
    assert client.get("/api/overview").status_code == 200

    t1 = client.get("/api/task1").get_json()
    print("Task 1 shape:", t1["shape"], "classes:", len(t1["class_distribution"]))
    assert t1["shape"]["cols"] == 79

    t2 = client.get("/api/task2").get_json()
    print("Task 2 counts:", t2["counts"])
    v = run_validation_snippet_demo("SYN Flag Count")
    print("Task 2 validation test:", v["extracted_value"])
    assert v["ok"]

    EXTRACTOR.start(target_platform="pi", mode="scapy_replay")
    time.sleep(2.2)
    st3 = EXTRACTOR.stop()
    print("Task 3 extractor:", st3["packets_seen"], "pkts,", st3["flows_logged"], "flows, csv_rows:", st3["csv_rows"])
    assert st3["flows_logged"] >= 1
    EXTRACTOR.clear_logs()

    t4 = prepare_platform_datasets()
    print("Task 4 linux splits:", t4["linux"]["splits"], "pi splits:", t4["pi"]["splits"])

    TRAINER.start_training(
        platforms=["linux", "pi"],
        models=["mlp", "cnn1d", "attention"],
        epochs=5,
        batch_size=256,
        enable_tuning=True,
    )
    while TRAINER.get_status()["progress"]["running"]:
        time.sleep(0.5)
    t5 = TRAINER.get_status()
    print("Task 5 error:", t5["progress"]["last_error"], "trained:", len(t5["models"]))
    assert t5["progress"]["last_error"] is None
    assert len(t5["models"]) == 6

    t6 = evaluate_all_models()
    print("Task 6 evaluated:", len(t6["results"]), "missing:", t6["missing"])
    for r in t6["results"]:
        print(
            f"  {r['platform']:5s} {r['model_name']:14s} acc={r['accuracy']}% "
            f"f1={r['f1_score']}% auc={r['roc_auc']}% lat={r['inference_ms']}ms "
            f"disk={r['disk_size_kb']}KB mem={r['memory_kb']}KB"
        )
    assert len(t6["results"]) == 6
    print("ALL TESTS PASSED")


if __name__ == "__main__":
    main()
