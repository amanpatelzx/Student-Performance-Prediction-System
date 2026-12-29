"""pytest integration tests for the FastAPI + MongoDB + JWT backend."""

from __future__ import annotations

import io
import sys
import uuid
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from src.db import (  # noqa: E402
    get_batch_runs_collection,
    get_predictions_collection,
    get_users_collection,
)
from src.main import app  # noqa: E402


@pytest.fixture(scope="module")
def client() -> TestClient:
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture(scope="module")
def auth_context(client: TestClient) -> dict:
    """Create a temporary MongoDB test user, return auth headers, and clean up afterwards."""
    email = f"pytest_{uuid.uuid4().hex[:10]}@example.com"
    password = "TestPassword123!"
    resp = client.post(
        "/api/auth/register",
        json={"name": "Test Reviewer", "email": email, "password": password},
    )
    assert resp.status_code == 201, resp.text
    data = resp.json()
    token = data["access_token"]
    user_id = data["user"]["id"]
    ctx = {
        "email": email,
        "password": password,
        "user_id": user_id,
        "headers": {"Authorization": f"Bearer {token}"},
    }
    yield ctx

    # Clean up test documents so local MongoDB stays tidy
    get_predictions_collection().delete_many({"user_id": user_id})
    get_batch_runs_collection().delete_many({"user_id": user_id})
    get_users_collection().delete_many({"email": email})


def test_health_endpoint(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert set(data["loaded_modes"]) == {"early", "midterm"}
    assert "early" in data["selected_models"]
    assert "midterm" in data["selected_models"]
    assert data["database"]["connected"] is True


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


def test_auth_flow_and_protection(client: TestClient, auth_context: dict) -> None:
    # Unauthenticated request rejected with 401
    unauth = client.post("/api/predict", json={"mode": "early", "student": {}})
    assert unauth.status_code == 401

    # Duplicate email rejected with 409
    dup = client.post(
        "/api/auth/register",
        json={
            "name": "Duplicate User",
            "email": auth_context["email"],
            "password": "AnotherPassword123!",
        },
    )
    assert dup.status_code == 409

    # Wrong password rejected with 401
    bad_login = client.post(
        "/api/auth/login",
        json={"email": auth_context["email"], "password": "wrong-password"},
    )
    assert bad_login.status_code == 401

    # Valid login returns token and /api/auth/me works
    good_login = client.post(
        "/api/auth/login",
        json={"email": auth_context["email"], "password": auth_context["password"]},
    )
    assert good_login.status_code == 200
    assert good_login.json()["access_token"]

    me = client.get("/api/auth/me", headers=auth_context["headers"])
    assert me.status_code == 200
    assert me.json()["email"] == auth_context["email"]


def test_predict_early_valid_and_saved_to_history(
    client: TestClient, auth_context: dict
) -> None:
    metadata = client.get("/api/metadata").json()
    student = dict(metadata["sample_profiles"]["high_risk"]["student"])
    student.pop("G1", None)
    student.pop("G2", None)

    response = client.post(
        "/api/predict",
        json={"mode": "early", "student": student},
        headers=auth_context["headers"],
    )
    assert response.status_code == 200
    data = response.json()
    assert data["mode"] == "early"
    assert data["record_id"] is not None
    assert data["prediction"] in {"At-Risk", "Pass"}
    assert 0.0 <= data["risk_probability"] <= 1.0
    assert data["confidence_level"] in {"Low", "Moderate", "High"}
    assert len(data["top_factors"]) == 6
    assert 2 <= len(data["recommendations"]) <= 4
    assert all(f["direction"] in {"increases_risk", "reduces_risk"} for f in data["top_factors"])

    # Verify persisted in MongoDB history and can be deleted
    hist = client.get("/api/history/predictions", headers=auth_context["headers"])
    assert hist.status_code == 200
    ids = [item["id"] for item in hist.json()["items"]]
    assert data["record_id"] in ids

    delete_resp = client.delete(
        f"/api/history/predictions/{data['record_id']}",
        headers=auth_context["headers"],
    )
    assert delete_resp.status_code == 200
    assert delete_resp.json()["deleted"] is True


def test_predict_midterm_valid(client: TestClient, auth_context: dict) -> None:
    metadata = client.get("/api/metadata").json()
    high_risk = metadata["sample_profiles"]["high_risk"]["student"]
    strong = metadata["sample_profiles"]["strong_performer"]["student"]

    resp_high = client.post(
        "/api/predict",
        json={"mode": "midterm", "student": high_risk},
        headers=auth_context["headers"],
    )
    resp_strong = client.post(
        "/api/predict",
        json={"mode": "midterm", "student": strong},
        headers=auth_context["headers"],
    )

    assert resp_high.status_code == 200
    assert resp_strong.status_code == 200

    high_data = resp_high.json()
    strong_data = resp_strong.json()
    assert high_data["prediction"] == "At-Risk"
    assert strong_data["prediction"] == "Pass"
    assert high_data["risk_probability"] > strong_data["risk_probability"]
    assert len(high_data["top_factors"]) == 6
    assert len(strong_data["recommendations"]) >= 2


def test_predict_invalid_payload_returns_422(client: TestClient, auth_context: dict) -> None:
    response = client.post(
        "/api/predict",
        json={
            "mode": "midterm",
            "student": {"studytime": 99, "absences": -3, "G1": 25},
        },
        headers=auth_context["headers"],
    )
    assert response.status_code == 422

    bad_cat = client.post(
        "/api/predict",
        json={
            "mode": "early",
            "student": {"school": "NONEXISTENT_SCHOOL", "studytime": 2},
        },
        headers=auth_context["headers"],
    )
    assert bad_cat.status_code == 422


def test_batch_predict_valid_csv_and_history(client: TestClient, auth_context: dict) -> None:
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
        headers=auth_context["headers"],
    )
    assert response.status_code == 200
    data = response.json()
    assert data["mode"] == "early"
    assert data["record_id"] is not None
    assert data["total"] == 3
    assert data["at_risk_count"] + data["pass_count"] == 3
    assert len(data["results"]) == 3
    probs = [r["risk_probability"] for r in data["results"]]
    assert probs == sorted(probs, reverse=True)

    batch_hist = client.get("/api/history/batches", headers=auth_context["headers"])
    assert batch_hist.status_code == 200
    assert any(item["id"] == data["record_id"] for item in batch_hist.json()["items"])


def test_batch_predict_rejects_non_csv(client: TestClient, auth_context: dict) -> None:
    response = client.post(
        "/api/predict/batch?mode=early",
        files={"file": ("notes.txt", b"not a csv file", "text/plain")},
        headers=auth_context["headers"],
    )
    assert response.status_code == 400
    assert "csv" in response.json()["detail"].lower()


def test_batch_predict_rejects_missing_required_columns(
    client: TestClient, auth_context: dict
) -> None:
    csv_bytes = b"student_id,age,sex\nS-1,17,F\n"
    response = client.post(
        "/api/predict/batch?mode=midterm",
        files={"file": ("incomplete.csv", csv_bytes, "text/csv")},
        headers=auth_context["headers"],
    )
    assert response.status_code == 400
    assert "missing required" in response.json()["detail"].lower()
