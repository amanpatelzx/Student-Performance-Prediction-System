"""pytest integration tests for the FastAPI Student Performance Prediction backend."""

from __future__ import annotations

import io
import sys
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from src.main import app  # noqa: E402


@pytest.fixture(scope="module")
def client() -> TestClient:
    with TestClient(app) as test_client:
        yield test_client


def test_health_endpoint(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert set(data["loaded_modes"]) == {"early", "midterm"}
    assert "early" in data["selected_models"]
    assert "midterm" in data["selected_models"]


def test_metadata_endpoint(client: TestClient) -> None:
    response = client.get("/api/metadata")
    assert response.status_code == 200
    data = response.json()
    assert "modes" in data and "early" in data["modes"] and "midterm" in data["modes"]
    assert "features" in data and "defaults" in data
    assert "high_risk" in data["sample_profiles"]
    assert "strong_performer" in data["sample_profiles"]
    assert "G1" not in data["modes"]["early"]["features"]
    assert "G2" not in data["modes"]["early"]["features"]
    assert "G1" in data["modes"]["midterm"]["features"]
    assert "G2" in data["modes"]["midterm"]["features"]


def test_metrics_endpoint(client: TestClient) -> None:
    response = client.get("/api/metrics")
    assert response.status_code == 200
    data = response.json()
    assert data["dataset_summary"]["rows_after_dedup"] > 0
    for mode in ("early", "midterm"):
        mode_data = data["modes"][mode]
        assert mode_data["best_model"] in mode_data["models"]
        assert 0.0 <= mode_data["best_metrics"]["f1"] <= 1.0
        assert 0.0 < mode_data["best_metrics"]["roc_auc"] <= 1.0
        assert len(mode_data["global_feature_importances"]) > 0
    assert "leakage_comparison" in data


def test_predict_early_valid(client: TestClient) -> None:
    metadata = client.get("/api/metadata").json()
    student = dict(metadata["sample_profiles"]["high_risk"]["student"])
    student.pop("G1", None)
    student.pop("G2", None)

    response = client.post("/api/predict", json={"mode": "early", "student": student})
    assert response.status_code == 200
    data = response.json()
    assert data["mode"] == "early"
    assert data["prediction"] in {"At-Risk", "Pass"}
    assert 0.0 <= data["risk_probability"] <= 1.0
    assert data["confidence_level"] in {"Low", "Moderate", "High"}
    assert len(data["top_factors"]) == 6
    assert 2 <= len(data["recommendations"]) <= 4
    assert all(f["direction"] in {"increases_risk", "reduces_risk"} for f in data["top_factors"])


def test_predict_midterm_valid(client: TestClient) -> None:
    metadata = client.get("/api/metadata").json()
    high_risk = metadata["sample_profiles"]["high_risk"]["student"]
    strong = metadata["sample_profiles"]["strong_performer"]["student"]

    resp_high = client.post("/api/predict", json={"mode": "midterm", "student": high_risk})
    resp_strong = client.post("/api/predict", json={"mode": "midterm", "student": strong})

    assert resp_high.status_code == 200
    assert resp_strong.status_code == 200

    high_data = resp_high.json()
    strong_data = resp_strong.json()
    assert high_data["prediction"] == "At-Risk"
    assert strong_data["prediction"] == "Pass"
    assert high_data["risk_probability"] > strong_data["risk_probability"]
    assert len(high_data["top_factors"]) == 6
    assert len(strong_data["recommendations"]) >= 2


def test_predict_invalid_payload_returns_422(client: TestClient) -> None:
    # Out-of-range studytime and invalid G1
    response = client.post(
        "/api/predict",
        json={
            "mode": "midterm",
            "student": {"studytime": 99, "absences": -3, "G1": 25},
        },
    )
    assert response.status_code == 422

    # Invalid categorical value caught by schema.json check
    bad_cat = client.post(
        "/api/predict",
        json={
            "mode": "early",
            "student": {"school": "NONEXISTENT_SCHOOL", "studytime": 2},
        },
    )
    assert bad_cat.status_code == 422


def test_batch_predict_valid_csv(client: TestClient) -> None:
    metadata = client.get("/api/metadata").json()
    rows = [
        {"student_id": "S-001", **metadata["sample_profiles"]["high_risk"]["student"]},
        {"student_id": "S-002", **metadata["sample_profiles"]["strong_performer"]["student"]},
        {"student_id": "S-003", "studytime": 2, "failures": 1, "absences": 8},
    ]
    buf = io.StringIO()
    pd.DataFrame(rows).to_csv(buf, index=False)
    csv_bytes = buf.getvalue().encode("utf-8")

    response = client.post(
        "/api/predict/batch?mode=early",
        files={"file": ("students.csv", csv_bytes, "text/csv")},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["mode"] == "early"
    assert data["total"] == 3
    assert data["at_risk_count"] + data["pass_count"] == 3
    assert len(data["results"]) == 3
    # Sorted descending by risk_probability
    probs = [r["risk_probability"] for r in data["results"]]
    assert probs == sorted(probs, reverse=True)


def test_batch_predict_rejects_non_csv(client: TestClient) -> None:
    response = client.post(
        "/api/predict/batch?mode=early",
        files={"file": ("notes.txt", b"not a csv file", "text/plain")},
    )
    assert response.status_code == 400
    assert "csv" in response.json()["detail"].lower()


def test_batch_predict_rejects_missing_required_columns(client: TestClient) -> None:
    csv_bytes = b"student_id,age,sex\nS-1,17,F\n"
    response = client.post(
        "/api/predict/batch?mode=midterm",
        files={"file": ("incomplete.csv", csv_bytes, "text/csv")},
    )
    assert response.status_code == 400
    assert "missing required" in response.json()["detail"].lower()
