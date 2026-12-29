"""Pydantic v2 request and response schemas for the Student Performance Prediction API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

PredictionMode = Literal["early", "midterm"]


class RegisterRequest(BaseModel):
    """Request payload for POST /api/auth/register."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(..., min_length=2, max_length=80)
    email: str = Field(..., min_length=5, max_length=160)
    password: str = Field(..., min_length=6, max_length=128)

    @field_validator("name")
    @classmethod
    def strip_name(cls, value: str) -> str:
        cleaned = value.strip()
        if len(cleaned) < 2:
            raise ValueError("Name must be at least 2 characters.")
        return cleaned

    @field_validator("email")
    @classmethod
    def normalize_email(cls, value: str) -> str:
        cleaned = value.strip().lower()
        if "@" not in cleaned or "." not in cleaned.split("@")[-1]:
            raise ValueError("Please provide a valid email address.")
        return cleaned


class LoginRequest(BaseModel):
    """Request payload for POST /api/auth/login."""

    model_config = ConfigDict(extra="forbid")

    email: str = Field(..., min_length=5, max_length=160)
    password: str = Field(..., min_length=1, max_length=128)

    @field_validator("email")
    @classmethod
    def normalize_email(cls, value: str) -> str:
        return value.strip().lower()


class UserPublic(BaseModel):
    """Public user representation returned by auth endpoints."""

    id: str
    name: str
    email: str
    created_at: str | None = None


class AuthResponse(BaseModel):
    """Response payload for login/register endpoints."""

    access_token: str
    token_type: Literal["bearer"] = "bearer"
    user: UserPublic


class StudentInput(BaseModel):
    """Student attributes matching UCI Student Performance dataset (id=320).

    Optional fields are filled with training-set medians/modes from schema.json.
    Final validation against dataset-derived bounds and allowed categories is also
    enforced in the API layer.
    """

    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    school: str | None = None
    sex: str | None = None
    age: int | None = Field(default=None, ge=15, le=22)
    address: str | None = None
    famsize: str | None = None
    Pstatus: str | None = None
    Medu: int | None = Field(default=None, ge=0, le=4)
    Fedu: int | None = Field(default=None, ge=0, le=4)
    Mjob: str | None = None
    Fjob: str | None = None
    reason: str | None = None
    guardian: str | None = None
    traveltime: int | None = Field(default=None, ge=1, le=4)
    studytime: int | None = Field(default=None, ge=1, le=4)
    failures: int | None = Field(default=None, ge=0, le=3)
    schoolsup: str | None = None
    famsup: str | None = None
    paid: str | None = None
    activities: str | None = None
    nursery: str | None = None
    higher: str | None = None
    internet: str | None = None
    romantic: str | None = None
    famrel: int | None = Field(default=None, ge=1, le=5)
    freetime: int | None = Field(default=None, ge=1, le=5)
    goout: int | None = Field(default=None, ge=1, le=5)
    Dalc: int | None = Field(default=None, ge=1, le=5)
    Walc: int | None = Field(default=None, ge=1, le=5)
    health: int | None = Field(default=None, ge=1, le=5)
    absences: int | None = Field(default=None, ge=0, le=93)
    G1: float | None = Field(default=None, ge=0, le=20)
    G2: float | None = Field(default=None, ge=0, le=20)

    @field_validator("G1", "G2")
    @classmethod
    def check_finite_grade(cls, value: float | None) -> float | None:
        if value is not None and (value != value):
            raise ValueError("Grade must be a valid number between 0 and 20.")
        return value


class PredictRequest(BaseModel):
    """Request payload for POST /api/predict."""

    model_config = ConfigDict(extra="forbid")

    mode: PredictionMode = "early"
    student: StudentInput


class FactorImpact(BaseModel):
    """Single feature contribution toward or away from At-Risk prediction."""

    feature: str
    label: str
    value: str
    impact: float
    direction: Literal["increases_risk", "reduces_risk"]


class PredictResponse(BaseModel):
    """Response payload for POST /api/predict."""

    record_id: str | None = None
    mode: PredictionMode
    prediction: Literal["At-Risk", "Pass"]
    risk_probability: float = Field(..., ge=0.0, le=1.0)
    confidence_level: Literal["Low", "Moderate", "High"]
    model_used: str
    explainer_method: str
    top_factors: list[FactorImpact]
    recommendations: list[str]
    warnings: list[str] = Field(default_factory=list)


class BatchStudentResult(BaseModel):
    """Per-row batch screening result."""

    row_index: int
    student_id: str
    prediction: Literal["At-Risk", "Pass"]
    risk_probability: float = Field(..., ge=0.0, le=1.0)
    confidence_level: Literal["Low", "Moderate", "High"]
    key_risk_factors: list[str]


class BatchPredictResponse(BaseModel):
    """Response payload for POST /api/predict/batch."""

    record_id: str | None = None
    mode: PredictionMode
    model_used: str
    total: int
    at_risk_count: int
    pass_count: int
    warnings: list[str] = Field(default_factory=list)
    results: list[BatchStudentResult]


class PredictionHistoryItem(BaseModel):
    """Saved single-student prediction stored in MongoDB."""

    id: str
    mode: PredictionMode
    prediction: Literal["At-Risk", "Pass"]
    risk_probability: float
    confidence_level: Literal["Low", "Moderate", "High"]
    model_used: str
    top_factors: list[FactorImpact]
    recommendations: list[str]
    created_at: str


class PredictionHistoryResponse(BaseModel):
    items: list[PredictionHistoryItem]
    total: int


class BatchHistoryItem(BaseModel):
    """Saved batch CSV screening summary stored in MongoDB."""

    id: str
    filename: str
    mode: PredictionMode
    model_used: str
    total: int
    at_risk_count: int
    pass_count: int
    top_flagged_ids: list[str]
    created_at: str


class BatchHistoryResponse(BaseModel):
    items: list[BatchHistoryItem]
    total: int


class HealthResponse(BaseModel):
    """Response payload for GET /health."""

    status: str
    loaded_modes: list[str]
    selected_models: dict[str, str]
    database: dict[str, Any]
    versions: dict[str, Any]
