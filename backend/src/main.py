"""FastAPI backend for the AI-Driven Student Performance Prediction System."""

from __future__ import annotations

import io
import json
import platform
import sys
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np
import pandas as pd
import shap
import sklearn
import xgboost
from bson import ObjectId
from fastapi import Depends, FastAPI, File, HTTPException, Query, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from pymongo.errors import DuplicateKeyError

try:
    from .auth import (
        create_access_token,
        get_current_user,
        hash_password,
        serialize_user,
        verify_password,
    )
    from .db import (
        check_db_health,
        get_batch_runs_collection,
        get_predictions_collection,
        get_users_collection,
        init_db,
    )
    from .explain import explain_prediction
    from .schemas import (
        AuthResponse,
        BatchHistoryItem,
        BatchHistoryResponse,
        BatchPredictResponse,
        BatchStudentResult,
        HealthResponse,
        LoginRequest,
        PredictionHistoryItem,
        PredictionHistoryResponse,
        PredictionMode,
        PredictRequest,
        PredictResponse,
        RegisterRequest,
        UserPublic,
    )
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from src.auth import (
        create_access_token,
        get_current_user,
        hash_password,
        serialize_user,
        verify_password,
    )
    from src.db import (
        check_db_health,
        get_batch_runs_collection,
        get_predictions_collection,
        get_users_collection,
        init_db,
    )
    from src.explain import explain_prediction
    from src.schemas import (
        AuthResponse,
        BatchHistoryItem,
        BatchHistoryResponse,
        BatchPredictResponse,
        BatchStudentResult,
        HealthResponse,
        LoginRequest,
        PredictionHistoryItem,
        PredictionHistoryResponse,
        PredictionMode,
        PredictRequest,
        PredictResponse,
        RegisterRequest,
        UserPublic,
    )

BACKEND_DIR = Path(__file__).resolve().parents[1]
ARTIFACTS_DIR = BACKEND_DIR / "artifacts"
MAX_BATCH_FILE_BYTES = 5 * 1024 * 1024  # 5 MB
MAX_BATCH_ROWS = 5000

REQUIRED_BATCH_COLS: dict[str, list[str]] = {
    "early": ["studytime", "failures", "absences"],
    "midterm": ["G1", "G2", "studytime", "failures", "absences"],
}

# In-memory app state loaded during lifespan startup
STATE: dict[str, Any] = {
    "models": {},
    "metrics": {},
    "schema": {},
}


def load_artifacts() -> None:
    """Load trained joblib pipelines and metadata JSON artifacts from disk."""
    metrics_path = ARTIFACTS_DIR / "metrics.json"
    schema_path = ARTIFACTS_DIR / "schema.json"
    early_path = ARTIFACTS_DIR / "model_early.joblib"
    midterm_path = ARTIFACTS_DIR / "model_midterm.joblib"

    missing = [p for p in (metrics_path, schema_path, early_path, midterm_path) if not p.exists()]
    if missing:
        missing_str = ", ".join(str(p) for p in missing)
        raise RuntimeError(
            f"Missing model artifacts: {missing_str}. Run 'python -m src.train' in backend/ first."
        )

    STATE["metrics"] = json.loads(metrics_path.read_text(encoding="utf-8"))
    STATE["schema"] = json.loads(schema_path.read_text(encoding="utf-8"))
    STATE["models"] = {
        "early": joblib.load(early_path),
        "midterm": joblib.load(midterm_path),
    }


def _ensure_artifacts_loaded() -> None:
    if not STATE["models"] or not STATE["schema"] or not STATE["metrics"]:
        load_artifacts()


def _compute_confidence(risk_probability: float) -> Literal["Low", "Moderate", "High"]:
    distance = abs(risk_probability - 0.5)
    if distance >= 0.30:
        return "High"
    if distance >= 0.15:
        return "Moderate"
    return "Low"


def _build_feature_labels_and_values(
    schema: dict[str, Any],
) -> tuple[dict[str, str], dict[str, dict[str, str]]]:
    features = schema.get("features", {})
    labels = {name: meta.get("label", name) for name, meta in features.items()}
    value_labels = {name: meta.get("value_labels", {}) for name, meta in features.items()}
    return labels, value_labels


def _prepare_single_row(
    raw_student: dict[str, Any],
    mode: PredictionMode,
    schema: dict[str, Any],
) -> tuple[pd.DataFrame, list[str]]:
    """Validate values against schema.json and fill omitted fields with training defaults."""
    mode_features: list[str] = schema["modes"][mode]["features"]
    feature_defs: dict[str, dict[str, Any]] = schema["features"]
    defaults: dict[str, Any] = schema["defaults"]

    row: dict[str, Any] = {}
    warnings: list[str] = []
    errors: list[str] = []

    for feat in mode_features:
        fdef = feature_defs[feat]
        val = raw_student.get(feat)
        if val is None:
            row[feat] = defaults[feat]
            if feat in REQUIRED_BATCH_COLS[mode]:
                warnings.append(f"'{feat}' was omitted; defaulted to training value ({defaults[feat]}).")
            continue

        if fdef["type"] == "numeric":
            try:
                num_val = float(val)
            except (TypeError, ValueError):
                errors.append(f"Field '{feat}' must be numeric.")
                continue
            min_v, max_v = float(fdef["min"]), float(fdef["max"])
            if num_val < min_v or num_val > max_v:
                errors.append(
                    f"Field '{feat}' ({num_val}) is outside allowed range [{min_v:g}, {max_v:g}]."
                )
                continue
            row[feat] = int(num_val) if float(num_val).is_integer() else num_val
        else:
            str_val = str(val).strip()
            allowed = fdef.get("options", [])
            if str_val not in allowed:
                errors.append(
                    f"Field '{feat}' has invalid value '{str_val}'. Allowed: {allowed}."
                )
                continue
            row[feat] = str_val

    if errors:
        raise HTTPException(status_code=422, detail=errors)

    return pd.DataFrame([row], columns=mode_features), warnings


@asynccontextmanager
async def lifespan(_app: FastAPI):
    load_artifacts()
    db_status = init_db()
    if db_status["connected"]:
        print(f"MongoDB connected: database='{db_status['database']}'")
    else:
        print(
            f"WARNING: MongoDB unavailable at startup ({db_status['error']}). "
            "Auth and history routes will fail until MongoDB is reachable."
        )
    yield


app = FastAPI(
    title="AI-Driven Student Performance Prediction API",
    description=(
        "Predicts whether a student is At-Risk (G3 < 10) or Pass (G3 >= 10) using dual "
        "leakage-aware ML pipelines, JWT authentication, and MongoDB prediction history."
    ),
    version="1.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:4173",
        "http://127.0.0.1:4173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# System & Public Metadata
# ---------------------------------------------------------------------------


@app.get("/health", response_model=HealthResponse, tags=["System"])
def health_check() -> HealthResponse:
    """Return service status, loaded prediction modes, MongoDB health, and versions."""
    _ensure_artifacts_loaded()
    selected_models = {
        mode: meta["best_model"] for mode, meta in STATE["metrics"].get("modes", {}).items()
    }
    return HealthResponse(
        status="ok",
        loaded_modes=sorted(STATE["models"].keys()),
        selected_models=selected_models,
        database=check_db_health(),
        versions={
            "python": platform.python_version(),
            "scikit_learn": sklearn.__version__,
            "xgboost": xgboost.__version__,
            "shap": shap.__version__,
            "model_trained_at": STATE["metrics"].get("generated_at"),
        },
    )


@app.get("/api/metadata", tags=["Metadata"])
def get_metadata() -> dict[str, Any]:
    """Return feature schema, bounds/defaults, labels, and realistic sample profiles."""
    _ensure_artifacts_loaded()
    return STATE["schema"]


@app.get("/api/metrics", tags=["Metadata"])
def get_metrics() -> dict[str, Any]:
    """Return real evaluation metrics, confusion matrices, and leakage comparison."""
    _ensure_artifacts_loaded()
    return STATE["metrics"]


# ---------------------------------------------------------------------------
# Authentication (MongoDB + scrypt + JWT)
# ---------------------------------------------------------------------------


@app.post(
    "/api/auth/register",
    response_model=AuthResponse,
    status_code=status.HTTP_201_CREATED,
    tags=["Auth"],
)
def register_user(payload: RegisterRequest) -> AuthResponse:
    """Create a new user account in MongoDB and return a JWT access token."""
    users = get_users_collection()
    now = datetime.now(timezone.utc)
    doc = {
        "name": payload.name,
        "email": payload.email,
        "password_hash": hash_password(payload.password),
        "created_at": now,
    }
    try:
        result = users.insert_one(doc)
    except DuplicateKeyError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An account with this email already exists.",
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Unable to reach MongoDB to create account.",
        ) from exc

    doc["_id"] = result.inserted_id
    public_user = serialize_user(doc)
    token = create_access_token(public_user["id"], public_user["email"], public_user["name"])
    return AuthResponse(access_token=token, user=UserPublic(**public_user))


@app.post("/api/auth/login", response_model=AuthResponse, tags=["Auth"])
def login_user(payload: LoginRequest) -> AuthResponse:
    """Verify credentials against MongoDB and issue a JWT access token."""
    try:
        user_doc = get_users_collection().find_one({"email": payload.email})
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Unable to reach MongoDB to verify credentials.",
        ) from exc

    if not user_doc or not verify_password(payload.password, user_doc.get("password_hash", "")):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password.",
        )

    public_user = serialize_user(user_doc)
    token = create_access_token(public_user["id"], public_user["email"], public_user["name"])
    return AuthResponse(access_token=token, user=UserPublic(**public_user))


@app.get("/api/auth/me", response_model=UserPublic, tags=["Auth"])
def get_me(current_user: dict[str, Any] = Depends(get_current_user)) -> UserPublic:
    """Return the currently authenticated user profile."""
    return UserPublic(**current_user)


# ---------------------------------------------------------------------------
# Predictions (Protected + Persisted to MongoDB)
# ---------------------------------------------------------------------------


@app.post("/api/predict", response_model=PredictResponse, tags=["Prediction"])
def predict_single(
    payload: PredictRequest,
    current_user: dict[str, Any] = Depends(get_current_user),
) -> PredictResponse:
    """Predict risk for a single student, explain factors, and save to MongoDB history."""
    _ensure_artifacts_loaded()
    mode: PredictionMode = payload.mode
    if mode not in STATE["models"]:
        raise HTTPException(status_code=400, detail=f"Unsupported mode '{mode}'.")

    schema = STATE["schema"]
    metrics = STATE["metrics"]
    pipeline = STATE["models"][mode]
    mode_features: list[str] = schema["modes"][mode]["features"]
    model_used: str = metrics["modes"][mode]["best_model"]

    raw_student = payload.student.model_dump()
    input_df, warnings = _prepare_single_row(raw_student, mode, schema)

    risk_prob = float(pipeline.predict_proba(input_df)[0, 1])
    risk_prob = max(0.0, min(1.0, risk_prob))
    prediction: Literal["At-Risk", "Pass"] = "At-Risk" if risk_prob >= 0.5 else "Pass"
    confidence = _compute_confidence(risk_prob)

    feature_labels, value_labels = _build_feature_labels_and_values(schema)
    explanation = explain_prediction(
        pipeline=pipeline,
        input_df=input_df,
        raw_features=mode_features,
        prediction=prediction,
        feature_labels=feature_labels,
        value_labels=value_labels,
        top_k=6,
    )

    record_id: str | None = None
    try:
        saved = get_predictions_collection().insert_one(
            {
                "user_id": current_user["id"],
                "mode": mode,
                "prediction": prediction,
                "risk_probability": round(risk_prob, 4),
                "confidence_level": confidence,
                "model_used": model_used,
                "explainer_method": explanation["explainer_method"],
                "top_factors": explanation["top_factors"],
                "recommendations": explanation["recommendations"],
                "input_snapshot": input_df.iloc[0].to_dict(),
                "created_at": datetime.now(timezone.utc),
            }
        )
        record_id = str(saved.inserted_id)
    except Exception:
        warnings.append("Prediction completed, but could not be saved to MongoDB history.")

    return PredictResponse(
        record_id=record_id,
        mode=mode,
        prediction=prediction,
        risk_probability=round(risk_prob, 4),
        confidence_level=confidence,
        model_used=model_used,
        explainer_method=explanation["explainer_method"],
        top_factors=explanation["top_factors"],
        recommendations=explanation["recommendations"],
        warnings=warnings,
    )


@app.post("/api/predict/batch", response_model=BatchPredictResponse, tags=["Prediction"])
async def predict_batch(
    file: UploadFile = File(...),
    mode: PredictionMode = Query(default="early", description="Prediction mode: 'early' or 'midterm'."),
    current_user: dict[str, Any] = Depends(get_current_user),
) -> BatchPredictResponse:
    """Screen a CSV file of students and store the run summary in MongoDB."""
    _ensure_artifacts_loaded()

    filename = (file.filename or "").strip()
    if not filename.lower().endswith(".csv"):
        raise HTTPException(
            status_code=400,
            detail="Invalid file type. Please upload a .csv file.",
        )

    content_type = (file.content_type or "").lower()
    disallowed_prefixes = ("image/", "video/", "audio/", "application/pdf", "application/zip")
    if content_type.startswith(disallowed_prefixes):
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported content type '{content_type}'. Please upload a CSV file.",
        )

    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded CSV file is empty.")
    if len(raw_bytes) > MAX_BATCH_FILE_BYTES:
        raise HTTPException(
            status_code=400,
            detail=f"CSV file exceeds maximum allowed size of {MAX_BATCH_FILE_BYTES // (1024 * 1024)} MB.",
        )

    try:
        decoded = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise HTTPException(
            status_code=400,
            detail="CSV file must be UTF-8 encoded text.",
        ) from exc

    try:
        df = pd.read_csv(io.StringIO(decoded))
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Could not parse CSV file: {exc}",
        ) from exc

    if df.empty or len(df.columns) == 0:
        raise HTTPException(status_code=400, detail="CSV file contains no data rows.")
    if len(df) > MAX_BATCH_ROWS:
        raise HTTPException(
            status_code=400,
            detail=f"CSV has {len(df)} rows; maximum supported batch size is {MAX_BATCH_ROWS}.",
        )

    df.columns = [str(col).strip() for col in df.columns]

    schema = STATE["schema"]
    metrics = STATE["metrics"]
    pipeline = STATE["models"][mode]
    mode_features: list[str] = schema["modes"][mode]["features"]
    feature_defs: dict[str, dict[str, Any]] = schema["features"]
    defaults: dict[str, Any] = schema["defaults"]
    model_used: str = metrics["modes"][mode]["best_model"]

    missing_required = [col for col in REQUIRED_BATCH_COLS[mode] if col not in df.columns]
    if missing_required:
        raise HTTPException(
            status_code=400,
            detail=(
                f"CSV is missing required column(s) for '{mode}' mode: "
                f"{', '.join(missing_required)}."
            ),
        )

    warnings: list[str] = []
    missing_optional = [col for col in mode_features if col not in df.columns]
    if missing_optional:
        preview = ", ".join(missing_optional[:8])
        suffix = f" (+{len(missing_optional) - 8} more)" if len(missing_optional) > 8 else ""
        warnings.append(
            f"Filled {len(missing_optional)} missing optional column(s) with training defaults: "
            f"{preview}{suffix}."
        )

    clean_data: dict[str, Any] = {}
    for feat in mode_features:
        fdef = feature_defs[feat]
        default_val = defaults[feat]
        if feat not in df.columns:
            clean_data[feat] = [default_val] * len(df)
            continue

        col_series = df[feat]
        if fdef["type"] == "numeric":
            numeric_series = pd.to_numeric(col_series, errors="coerce")
            invalid_count = int(numeric_series.isna().sum())
            if invalid_count > 0:
                warnings.append(
                    f"Column '{feat}' had {invalid_count} missing/non-numeric value(s); "
                    f"filled with default ({default_val})."
                )
            numeric_series = numeric_series.fillna(default_val)
            min_v, max_v = float(fdef["min"]), float(fdef["max"])
            clipped_series = numeric_series.clip(lower=min_v, upper=max_v)
            clipped_count = int((clipped_series != numeric_series).sum())
            if clipped_count > 0:
                warnings.append(
                    f"Column '{feat}' had {clipped_count} out-of-range value(s); "
                    f"clipped to [{min_v:g}, {max_v:g}]."
                )
            clean_data[feat] = clipped_series
        else:
            str_series = col_series.fillna(default_val).astype(str).str.strip()
            str_series = str_series.replace("", str(default_val))
            clean_data[feat] = str_series

    model_df = pd.DataFrame(clean_data, columns=mode_features)
    probs = np.clip(pipeline.predict_proba(model_df)[:, 1], 0.0, 1.0)

    id_col = next((c for c in ("student_id", "id", "name", "StudentID") if c in df.columns), None)
    feature_labels, value_labels = _build_feature_labels_and_values(schema)

    results: list[BatchStudentResult] = []
    at_risk_count = 0

    for idx in range(len(model_df)):
        prob = float(probs[idx])
        pred: Literal["At-Risk", "Pass"] = "At-Risk" if prob >= 0.5 else "Pass"
        if pred == "At-Risk":
            at_risk_count += 1

        student_id = (
            str(df.iloc[idx][id_col]).strip()
            if id_col and pd.notna(df.iloc[idx][id_col]) and str(df.iloc[idx][id_col]).strip()
            else f"Student {idx + 1}"
        )

        row_df = model_df.iloc[[idx]]
        explanation = explain_prediction(
            pipeline=pipeline,
            input_df=row_df,
            raw_features=mode_features,
            prediction=pred,
            feature_labels=feature_labels,
            value_labels=value_labels,
            top_k=4,
        )
        risk_labels = [
            f["label"]
            for f in explanation["top_factors"]
            if f["direction"] == "increases_risk"
        ][:3]

        results.append(
            BatchStudentResult(
                row_index=idx + 1,
                student_id=student_id,
                prediction=pred,
                risk_probability=round(prob, 4),
                confidence_level=_compute_confidence(prob),
                key_risk_factors=risk_labels,
            )
        )

    results.sort(key=lambda r: r.risk_probability, reverse=True)

    record_id: str | None = None
    try:
        flagged = [r.student_id for r in results if r.prediction == "At-Risk"][:5]
        saved = get_batch_runs_collection().insert_one(
            {
                "user_id": current_user["id"],
                "filename": filename,
                "mode": mode,
                "model_used": model_used,
                "total": len(results),
                "at_risk_count": at_risk_count,
                "pass_count": len(results) - at_risk_count,
                "top_flagged_ids": flagged,
                "created_at": datetime.now(timezone.utc),
            }
        )
        record_id = str(saved.inserted_id)
    except Exception:
        warnings.append("Batch screening completed, but summary could not be saved to MongoDB.")

    return BatchPredictResponse(
        record_id=record_id,
        mode=mode,
        model_used=model_used,
        total=len(results),
        at_risk_count=at_risk_count,
        pass_count=len(results) - at_risk_count,
        warnings=warnings,
        results=results,
    )


# ---------------------------------------------------------------------------
# History Endpoints (Protected, Per-User MongoDB Storage)
# ---------------------------------------------------------------------------


@app.get(
    "/api/history/predictions",
    response_model=PredictionHistoryResponse,
    tags=["History"],
)
def list_prediction_history(
    current_user: dict[str, Any] = Depends(get_current_user),
) -> PredictionHistoryResponse:
    """Return the authenticated user's most recent single-student predictions."""
    col = get_predictions_collection()
    docs = list(col.find({"user_id": current_user["id"]}).sort("created_at", -1).limit(50))
    items = [
        PredictionHistoryItem(
            id=str(doc["_id"]),
            mode=doc["mode"],
            prediction=doc["prediction"],
            risk_probability=doc["risk_probability"],
            confidence_level=doc["confidence_level"],
            model_used=doc["model_used"],
            top_factors=doc.get("top_factors", []),
            recommendations=doc.get("recommendations", []),
            created_at=doc["created_at"].isoformat()
            if isinstance(doc.get("created_at"), datetime)
            else str(doc.get("created_at", "")),
        )
        for doc in docs
    ]
    return PredictionHistoryResponse(items=items, total=len(items))


@app.delete("/api/history/predictions/{record_id}", tags=["History"])
def delete_prediction_history(
    record_id: str,
    current_user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    """Delete a saved prediction owned by the authenticated user."""
    try:
        object_id = ObjectId(record_id)
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Invalid record ID.") from exc

    result = get_predictions_collection().delete_one(
        {"_id": object_id, "user_id": current_user["id"]}
    )
    if result.deleted_count == 0:
        raise HTTPException(status_code=404, detail="Prediction record not found.")
    return {"deleted": True, "id": record_id}


@app.get("/api/history/batches", response_model=BatchHistoryResponse, tags=["History"])
def list_batch_history(
    current_user: dict[str, Any] = Depends(get_current_user),
) -> BatchHistoryResponse:
    """Return the authenticated user's most recent batch screening runs."""
    col = get_batch_runs_collection()
    docs = list(col.find({"user_id": current_user["id"]}).sort("created_at", -1).limit(30))
    items = [
        BatchHistoryItem(
            id=str(doc["_id"]),
            filename=doc.get("filename", "upload.csv"),
            mode=doc["mode"],
            model_used=doc["model_used"],
            total=doc["total"],
            at_risk_count=doc["at_risk_count"],
            pass_count=doc["pass_count"],
            top_flagged_ids=doc.get("top_flagged_ids", []),
            created_at=doc["created_at"].isoformat()
            if isinstance(doc.get("created_at"), datetime)
            else str(doc.get("created_at", "")),
        )
        for doc in docs
    ]
    return BatchHistoryResponse(items=items, total=len(items))
