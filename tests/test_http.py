"""WSGI HTTP route & static asset verification for Tasks 1–6."""

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import app


def main() -> None:
    client = app.test_client()

    get_routes = [
        "/",
        "/static/css/style.css",
        "/static/js/bg.js",
        "/static/js/api.js",
        "/static/js/charts.js",
        "/static/js/app.js",
        "/api/overview",
        "/api/task1",
        "/api/task2",
        "/api/task3/status",
        "/api/task4",
        "/api/task5/status",
        "/api/task6",
    ]
    for route in get_routes:
        resp = client.get(route)
        print(f"GET {route:25s} -> {resp.status_code} ({len(resp.data)} bytes)")
        assert resp.status_code == 200, f"{route} returned {resp.status_code}"
        assert len(resp.data) > 0

    # Verify interactive POST endpoints
    r_val = client.post("/api/task2/validate", json={"feature": "Destination Port"})
    assert r_val.status_code == 200 and r_val.get_json()["ok"]

    r_start = client.post("/api/task3/start", json={"platform": "linux", "mode": "scapy_replay"})
    assert r_start.status_code == 200
    time.sleep(1.5)
    r_stop = client.post("/api/task3/stop")
    assert r_stop.status_code == 200
    assert r_stop.get_json()["flows_logged"] >= 1

    r_dl = client.get("/api/task3/download?platform=linux")
    assert r_dl.status_code == 200 and b"Destination Port" in r_dl.data
    r_dl.close()

    r_clr = client.post("/api/task3/clear")
    assert r_clr.status_code == 200

    r_prep = client.post(
        "/api/task4/prepare",
        json={"scaler_type": "robust", "imbalance_strategy": "class_weight"},
    )
    assert r_prep.status_code == 200
    prep_data = r_prep.get_json()
    assert prep_data["linux"]["feature_count"] == 46
    assert prep_data["pi"]["feature_count"] == 20

    # Restore default StandardScaler processed artifacts to match saved checkpoints
    client.post(
        "/api/task4/prepare",
        json={"scaler_type": "standard", "imbalance_strategy": "class_weight"},
    )

    r_eval = client.get("/api/task6")
    assert r_eval.status_code == 200
    eval_data = r_eval.get_json()
    assert len(eval_data["results"]) == 6
    print("ALL HTTP ROUTES AND INTERACTIVE ENDPOINTS PASSED")


if __name__ == "__main__":
    main()
