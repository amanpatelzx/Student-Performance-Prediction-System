"""Local prediction explainability and deterministic study-intervention mapping."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import shap
import xgboost
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

try:
    from .train import FEATURE_LABELS, VALUE_LABELS, map_encoded_to_parent
except ImportError:
    from src.train import FEATURE_LABELS, VALUE_LABELS, map_encoded_to_parent


def _format_value(feature: str, raw_value: Any, value_labels: dict[str, dict[str, str]]) -> str:
    """Format a raw student feature value into a concise human-readable string."""
    if raw_value is None or (isinstance(raw_value, float) and np.isnan(raw_value)):
        return "N/A"
    if feature in ("G1", "G2"):
        return f"{int(round(float(raw_value)))}/20"
    key = str(int(raw_value)) if isinstance(raw_value, float) and raw_value.is_integer() else str(raw_value)
    if feature in value_labels and key in value_labels[feature]:
        return value_labels[feature][key]
    return key


def _extract_class1_contributions(
    classifier: Any,
    transformed: np.ndarray,
    feature_names: list[str],
) -> tuple[np.ndarray, str]:
    """Compute per-encoded-feature contributions toward positive class (at_risk = 1)."""
    # 1. Linear model: exact centered log-odds contribution relative to training mean
    if isinstance(classifier, LogisticRegression) or hasattr(classifier, "coef_"):
        coefs = np.asarray(classifier.coef_).ravel()
        contribs = transformed[0].ravel() * coefs
        return contribs.astype(float), "linear_coef_log_odds"

    # 2. XGBoost: try SHAP TreeExplainer first, fall back to native pred_contribs=True
    if isinstance(classifier, XGBClassifier):
        try:
            explainer = shap.TreeExplainer(classifier)
            shap_vals = explainer.shap_values(transformed)
            arr = np.asarray(shap_vals)
            if arr.ndim == 3:
                # (n_samples, n_features, n_classes)
                return arr[0, :, 1].astype(float), "shap_tree_explainer"
            if arr.ndim == 2:
                return arr[0].astype(float), "shap_tree_explainer"
            return arr.ravel().astype(float), "shap_tree_explainer"
        except Exception as exc:
            # Compatibility fallback for xgboost >= 3.0 / older shap base_score parsing
            booster = classifier.get_booster()
            dmatrix = xgboost.DMatrix(transformed, feature_names=feature_names)
            raw_contribs = booster.predict(dmatrix, pred_contribs=True)
            # Exclude the trailing bias (expected value) column
            contribs = np.asarray(raw_contribs)[0, :-1]
            return contribs.astype(float), f"xgboost_pred_contribs (shap fallback: {type(exc).__name__})"

    # 3. Tree ensembles (e.g., RandomForestClassifier): SHAP TreeExplainer
    explainer = shap.TreeExplainer(classifier)
    shap_vals = explainer.shap_values(transformed)
    if isinstance(shap_vals, list):
        # Classic SHAP format: [class_0_array, class_1_array]
        return np.asarray(shap_vals[1])[0].astype(float), "shap_tree_explainer"
    arr = np.asarray(shap_vals)
    if arr.ndim == 3:
        # Newer SHAP format: (n_samples, n_features, n_classes)
        return arr[0, :, 1].astype(float), "shap_tree_explainer"
    if arr.ndim == 2:
        return arr[0].astype(float), "shap_tree_explainer"
    return arr.ravel().astype(float), "shap_tree_explainer"


# Deterministic intervention rules keyed by raw feature name.
# Triggered for factors actively pushing the student's prediction toward At-Risk.
INTERVENTION_RULES: dict[str, dict[str, str]] = {
    "G2": {
        "condition": "low_grade",
        "tip": "Prioritize targeted midterm recovery on weak topics from Period 2 (G2), paired with weekly graded check-ins before finals.",
    },
    "G1": {
        "condition": "low_grade",
        "tip": "Review foundational concepts missed in Period 1 (G1) using past exam problems and a short concept-map recap.",
    },
    "failures": {
        "condition": "any",
        "tip": "Assign structured academic tutoring and an early milestone plan to address gaps from past class failures.",
    },
    "absences": {
        "condition": "any",
        "tip": "Schedule an attendance check-in to identify barriers to class participation and share catch-up notes for missed sessions.",
    },
    "studytime": {
        "condition": "any",
        "tip": "Build a realistic weekly study schedule targeting at least 5–6 focused hours broken into short active-recall blocks.",
    },
    "higher": {
        "condition": "any",
        "tip": "Offer a brief goal-setting/advising conversation connecting current coursework to future career or higher-education options.",
    },
    "schoolsup": {
        "condition": "any",
        "tip": "Coordinate with the student's existing school support tutor to focus extra-help sessions on high-weight exam skills.",
    },
    "goout": {
        "condition": "any",
        "tip": "Help the student balance social activities with fixed weeknight study windows before major assignments and tests.",
    },
    "Dalc": {
        "condition": "any",
        "tip": "Provide confidential student-wellness guidance and connect the student with campus counseling or mentoring resources if needed.",
    },
    "Walc": {
        "condition": "any",
        "tip": "Encourage healthier weekend routines and confidential wellness support to protect focus and sleep during the week.",
    },
    "internet": {
        "condition": "any",
        "tip": "Share offline study packets and reserve access to school computer labs or library Wi-Fi for completing digital coursework.",
    },
    "paid": {
        "condition": "any",
        "tip": "Direct the student to free peer-led study groups or teacher office hours to reinforce core subject mastery.",
    },
    "Medu": {
        "condition": "any",
        "tip": "Provide structured homework checklists and clear rubrics so the student has actionable guidance independent of home academic background.",
    },
    "Fedu": {
        "condition": "any",
        "tip": "Offer faculty-led advising and clear weekly study guides to support independent learning outside the classroom.",
    },
    "traveltime": {
        "condition": "any",
        "tip": "Suggest compact review routines during transit or designated on-campus study blocks right after school to reduce fatigue.",
    },
    "school": {
        "condition": "any",
        "tip": "Pair the student with a school-specific academic mentor familiar with available support programs and exam expectations.",
    },
    "famrel": {
        "condition": "any",
        "tip": "Offer quiet on-campus study spaces and regular advisor check-ins to give the student a stable academic environment.",
    },
    "health": {
        "condition": "any",
        "tip": "Check whether health challenges are affecting coursework and consider flexible deadlines or student-health accommodations.",
    },
    "romantic": {
        "condition": "any",
        "tip": "Coach time-management habits that keep study blocks protected alongside personal commitments.",
    },
    "age": {
        "condition": "any",
        "tip": "Provide tailored academic advising focused on pacing, credit recovery options, and clear graduation milestones.",
    },
    "reason": {
        "condition": "any",
        "tip": "Re-engage student motivation with project-based tasks tied to personal interests and practical course applications.",
    },
    "freetime": {
        "condition": "any",
        "tip": "Use light weekly planning templates to convert unscheduled after-school hours into structured practice and rest.",
    },
}

DEFAULT_STRONG_TIPS = [
    "Maintain the current study routine and attendance consistency leading into final exams.",
    "Use short spaced-repetition reviews and practice papers to convert strong habits into a top final grade.",
    "Consider joining a peer-mentoring group—explaining key concepts reinforces long-term mastery.",
]


def generate_recommendations(
    top_factors: list[dict[str, Any]],
    prediction: str,
) -> list[str]:
    """Return 2 to 4 concrete, deterministic recommendations tailored to top risk drivers."""
    recommendations: list[str] = []
    seen: set[str] = set()

    for factor in top_factors:
        if factor["direction"] != "increases_risk":
            continue
        feat = factor["feature"]
        rule = INTERVENTION_RULES.get(feat)
        if rule and rule["tip"] not in seen:
            recommendations.append(rule["tip"])
            seen.add(rule["tip"])
        if len(recommendations) >= 4:
            break

    if prediction == "At-Risk" and len(recommendations) < 2:
        fallback_risk_tips = [
            "Schedule a 15-minute 1:1 check-in with the course instructor to build a focused two-week catch-up plan.",
            "Track weekly homework completion and attendance closely until the next assessment checkpoint.",
        ]
        for tip in fallback_risk_tips:
            if tip not in seen:
                recommendations.append(tip)
                seen.add(tip)
            if len(recommendations) >= 3:
                break
    elif prediction == "Pass" and len(recommendations) < 2:
        for tip in DEFAULT_STRONG_TIPS:
            if tip not in seen:
                recommendations.append(tip)
                seen.add(tip)
            if len(recommendations) >= 2:
                break

    return recommendations[:4]


def explain_prediction(
    pipeline: Pipeline,
    input_df: pd.DataFrame,
    raw_features: list[str],
    prediction: str,
    feature_labels: dict[str, str] | None = None,
    value_labels: dict[str, dict[str, str]] | None = None,
    top_k: int = 6,
) -> dict[str, Any]:
    """Compute local factor impacts aggregated to original raw features and return tips."""
    labels = feature_labels or FEATURE_LABELS
    vlabels = value_labels or VALUE_LABELS

    preprocessor: ColumnTransformer = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]

    ordered_df = input_df[raw_features]
    transformed = preprocessor.transform(ordered_df)
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()
    transformed = np.asarray(transformed, dtype=float)
    encoded_names = list(preprocessor.get_feature_names_out())

    contribs, method = _extract_class1_contributions(classifier, transformed, encoded_names)

    # Aggregate one-hot contributions back to the parent raw feature
    aggregated: dict[str, float] = {}
    for enc_name, val in zip(encoded_names, contribs):
        parent = map_encoded_to_parent(enc_name, raw_features)
        aggregated[parent] = aggregated.get(parent, 0.0) + float(val)

    sorted_features = sorted(
        aggregated.items(), key=lambda kv: abs(kv[1]), reverse=True
    )[:top_k]

    row = ordered_df.iloc[0]
    top_factors: list[dict[str, Any]] = []
    for feat, impact in sorted_features:
        raw_val = row[feat]
        direction = "increases_risk" if impact >= 0 else "reduces_risk"
        top_factors.append(
            {
                "feature": feat,
                "label": labels.get(feat, feat),
                "value": _format_value(feat, raw_val, vlabels),
                "impact": round(float(impact), 4),
                "direction": direction,
            }
        )

    recommendations = generate_recommendations(top_factors, prediction=prediction)

    return {
        "explainer_method": method,
        "top_factors": top_factors,
        "recommendations": recommendations,
    }
