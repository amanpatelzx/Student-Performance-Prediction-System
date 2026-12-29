"""Train and compare leakage-aware student risk prediction pipelines."""

from __future__ import annotations

import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap
import sklearn
import xgboost
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

try:
    from .data_loader import BINARY_TARGET_COL, TARGET_COL, prepare_dataset, print_summary
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from src.data_loader import BINARY_TARGET_COL, TARGET_COL, prepare_dataset, print_summary

BACKEND_DIR = Path(__file__).resolve().parents[1]
ARTIFACTS_DIR = BACKEND_DIR / "artifacts"

RANDOM_STATE = 42
TEST_SIZE = 0.2
N_CV_FOLDS = 5

MODE_CONFIG: dict[str, dict[str, Any]] = {
    "early": {
        "display_name": "Early Warning (No Prior Grades)",
        "description": (
            "Excludes G1, G2, and G3 to predict risk purely from study habits, absences, "
            "past failures, and student/family context before midterms."
        ),
        "excluded_cols": ["G1", "G2", "G3", BINARY_TARGET_COL],
        "artifact_file": "model_early.joblib",
    },
    "midterm": {
        "display_name": "Mid-Semester (With G1 & G2)",
        "description": (
            "Includes prior period grades G1 and G2 (still excluding target G3) to show "
            "how progressive grade tracking improves prediction accuracy."
        ),
        "excluded_cols": ["G3", BINARY_TARGET_COL],
        "artifact_file": "model_midterm.joblib",
    },
}

CORE_FEATURES_EARLY = [
    "studytime",
    "failures",
    "absences",
    "goout",
    "higher",
    "schoolsup",
    "internet",
    "paid",
    "Medu",
    "Fedu",
]
CORE_FEATURES_MIDTERM = ["G1", "G2"] + CORE_FEATURES_EARLY

FEATURE_LABELS: dict[str, str] = {
    "school": "School",
    "sex": "Gender",
    "age": "Age",
    "address": "Home Address Type",
    "famsize": "Family Size",
    "Pstatus": "Parents' Cohabitation",
    "Medu": "Mother's Education",
    "Fedu": "Father's Education",
    "Mjob": "Mother's Job",
    "Fjob": "Father's Job",
    "reason": "Reason for Choosing School",
    "guardian": "Primary Guardian",
    "traveltime": "Home-to-School Travel Time",
    "studytime": "Weekly Study Time",
    "failures": "Past Class Failures",
    "schoolsup": "School Educational Support",
    "famsup": "Family Educational Support",
    "paid": "Extra Paid Tutoring",
    "activities": "Extracurricular Activities",
    "nursery": "Attended Nursery School",
    "higher": "Plans for Higher Education",
    "internet": "Home Internet Access",
    "romantic": "In a Romantic Relationship",
    "famrel": "Family Relationship Quality",
    "freetime": "Free Time After School",
    "goout": "Going Out With Friends",
    "Dalc": "Workday Alcohol Consumption",
    "Walc": "Weekend Alcohol Consumption",
    "health": "Current Health Status",
    "absences": "School Absences",
    "G1": "Period 1 Grade (G1)",
    "G2": "Period 2 Grade (G2)",
}

FEATURE_DESCRIPTIONS: dict[str, str] = {
    "studytime": "1: <2 hrs, 2: 2–5 hrs, 3: 5–10 hrs, 4: >10 hrs per week",
    "failures": "Number of past class failures (0–3; 3 means 3 or more)",
    "absences": "Total school absences during the term",
    "goout": "Frequency of going out with friends (1 = very low, 5 = very high)",
    "higher": "Whether the student wants to pursue higher education",
    "schoolsup": "Receives extra educational support from school",
    "internet": "Has reliable internet access at home",
    "paid": "Takes extra paid classes within the course subject",
    "Medu": "0: none, 1: primary, 2: 5th–9th, 3: secondary, 4: higher",
    "Fedu": "0: none, 1: primary, 2: 5th–9th, 3: secondary, 4: higher",
    "traveltime": "1: <15 min, 2: 15–30 min, 3: 30–60 min, 4: >1 hr",
    "famrel": "Quality of family relationships (1 = very bad, 5 = excellent)",
    "freetime": "Free time after school (1 = very low, 5 = very high)",
    "Dalc": "Workday alcohol consumption (1 = very low, 5 = very high)",
    "Walc": "Weekend alcohol consumption (1 = very low, 5 = very high)",
    "health": "Current health status (1 = very bad, 5 = very good)",
    "G1": "First period grade out of 20",
    "G2": "Second period grade out of 20",
}

VALUE_LABELS: dict[str, dict[str, str]] = {
    "school": {"GP": "Gabriel Pereira (GP)", "MS": "Mousinho da Silveira (MS)"},
    "sex": {"F": "Female", "M": "Male"},
    "address": {"U": "Urban", "R": "Rural"},
    "famsize": {"LE3": "3 or fewer", "GT3": "More than 3"},
    "Pstatus": {"T": "Living together", "A": "Living apart"},
    "Medu": {
        "0": "None (0)",
        "1": "Primary (1)",
        "2": "5th–9th grade (2)",
        "3": "Secondary (3)",
        "4": "Higher ed (4)",
    },
    "Fedu": {
        "0": "None (0)",
        "1": "Primary (1)",
        "2": "5th–9th grade (2)",
        "3": "Secondary (3)",
        "4": "Higher ed (4)",
    },
    "traveltime": {
        "1": "<15 min (1)",
        "2": "15–30 min (2)",
        "3": "30–60 min (3)",
        "4": ">1 hour (4)",
    },
    "studytime": {
        "1": "<2 hrs/wk (1)",
        "2": "2–5 hrs/wk (2)",
        "3": "5–10 hrs/wk (3)",
        "4": ">10 hrs/wk (4)",
    },
    "schoolsup": {"yes": "Yes", "no": "No"},
    "famsup": {"yes": "Yes", "no": "No"},
    "paid": {"yes": "Yes", "no": "No"},
    "activities": {"yes": "Yes", "no": "No"},
    "nursery": {"yes": "Yes", "no": "No"},
    "higher": {"yes": "Yes", "no": "No"},
    "internet": {"yes": "Yes", "no": "No"},
    "romantic": {"yes": "Yes", "no": "No"},
    "famrel": {"1": "Very bad (1)", "2": "Low (2)", "3": "Moderate (3)", "4": "Good (4)", "5": "Excellent (5)"},
    "freetime": {"1": "Very low (1)", "2": "Low (2)", "3": "Moderate (3)", "4": "High (4)", "5": "Very high (5)"},
    "goout": {"1": "Very low (1)", "2": "Low (2)", "3": "Moderate (3)", "4": "High (4)", "5": "Very high (5)"},
    "Dalc": {"1": "Very low (1)", "2": "Low (2)", "3": "Moderate (3)", "4": "High (4)", "5": "Very high (5)"},
    "Walc": {"1": "Very low (1)", "2": "Low (2)", "3": "Moderate (3)", "4": "High (4)", "5": "Very high (5)"},
    "health": {"1": "Very bad (1)", "2": "Poor (2)", "3": "Fair (3)", "4": "Good (4)", "5": "Very good (5)"},
    "Mjob": {
        "teacher": "Teacher",
        "health": "Health care",
        "services": "Civil services",
        "at_home": "At home",
        "other": "Other",
    },
    "Fjob": {
        "teacher": "Teacher",
        "health": "Health care",
        "services": "Civil services",
        "at_home": "At home",
        "other": "Other",
    },
    "reason": {
        "home": "Close to home",
        "reputation": "School reputation",
        "course": "Course preference",
        "other": "Other",
    },
    "guardian": {"mother": "Mother", "father": "Father", "other": "Other"},
}


def build_preprocessor(numeric_cols: list[str], categorical_cols: list[str]) -> ColumnTransformer:
    """Create a scikit-learn ColumnTransformer with imputers, scaling, and one-hot encoding."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_cols),
            ("cat", categorical_pipeline, categorical_cols),
        ],
        remainder="drop",
    )


def map_encoded_to_parent(encoded_name: str, raw_features: list[str]) -> str:
    """Map ColumnTransformer output feature names back to their parent raw feature."""
    clean = encoded_name
    for prefix in ("num__", "cat__"):
        if clean.startswith(prefix):
            clean = clean[len(prefix) :]
            break

    if clean in raw_features:
        return clean

    # Match longest raw feature prefix followed by "_" (for one-hot encoded categoricals)
    matches = [feat for feat in raw_features if clean.startswith(f"{feat}_")]
    if matches:
        return max(matches, key=len)
    return clean


def compute_global_importances(
    pipeline: Pipeline, raw_features: list[str], top_n: int = 12
) -> list[dict[str, Any]]:
    """Aggregate global feature importance across one-hot encoded columns."""
    preprocessor: ColumnTransformer = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]
    encoded_names = list(preprocessor.get_feature_names_out())

    if hasattr(classifier, "coef_"):
        raw_scores = np.abs(np.asarray(classifier.coef_).ravel())
        method = "normalized_abs_coef"
    elif hasattr(classifier, "feature_importances_"):
        raw_scores = np.asarray(classifier.feature_importances_).ravel()
        method = "tree_feature_importance"
    else:
        return []

    aggregated: dict[str, float] = {}
    for enc_name, score in zip(encoded_names, raw_scores):
        parent = map_encoded_to_parent(enc_name, raw_features)
        aggregated[parent] = aggregated.get(parent, 0.0) + float(score)

    total = sum(aggregated.values()) or 1.0
    sorted_items = sorted(aggregated.items(), key=lambda kv: kv[1], reverse=True)[:top_n]

    return [
        {
            "feature": feat,
            "label": FEATURE_LABELS.get(feat, feat),
            "importance": round(val / total, 4),
            "method": method,
        }
        for feat, val in sorted_items
    ]


def evaluate_holdout(pipeline: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> dict[str, Any]:
    """Compute holdout evaluation metrics for positive class at_risk = 1."""
    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

    return {
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
        "confusion_matrix": {
            "matrix": [[int(v) for v in row] for row in cm.tolist()],
            "tn": int(cm[0, 0]),
            "fp": int(cm[0, 1]),
            "fn": int(cm[1, 0]),
            "tp": int(cm[1, 1]),
        },
    }


def train_mode(
    mode: str,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> tuple[Pipeline, dict[str, Any], list[str]]:
    """Train, cross-validate, compare, and select the best model for one mode."""
    cfg = MODE_CONFIG[mode]
    feature_cols = [c for c in train_df.columns if c not in cfg["excluded_cols"]]

    X_train = train_df[feature_cols].copy()
    y_train = train_df[BINARY_TARGET_COL].copy()
    X_test = test_df[feature_cols].copy()
    y_test = test_df[BINARY_TARGET_COL].copy()

    numeric_cols = list(X_train.select_dtypes(include=["number"]).columns)
    categorical_cols = [c for c in feature_cols if c not in numeric_cols]

    n_pos = int((y_train == 1).sum())
    n_neg = int((y_train == 0).sum())
    scale_pos_weight = round(float(n_neg / n_pos), 4) if n_pos > 0 else 1.0

    cv = StratifiedKFold(n_splits=N_CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    print(
        f"\n--- Training mode: {mode} ({len(feature_cols)} features: "
        f"{len(numeric_cols)} numeric, {len(categorical_cols)} categorical) ---"
    )
    print(
        f"Train class counts -> At-Risk (1): {n_pos}, Pass (0): {n_neg} | "
        f"Imbalance handling: class_weight='balanced' (LR/RF), scale_pos_weight={scale_pos_weight} (XGB)"
    )

    fitted_models: dict[str, Pipeline] = {}
    model_results: dict[str, dict[str, Any]] = {}

    # 1. Logistic Regression (baseline)
    lr_pipe = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(numeric_cols, categorical_cols)),
            (
                "classifier",
                LogisticRegression(
                    class_weight="balanced",
                    C=1.0,
                    max_iter=1000,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )
    lr_cv = cross_validate(
        lr_pipe, X_train, y_train, cv=cv, scoring=["f1", "roc_auc"], n_jobs=-1
    )
    lr_pipe.fit(X_train, y_train)
    lr_holdout = evaluate_holdout(lr_pipe, X_test, y_test)
    fitted_models["Logistic Regression"] = lr_pipe
    model_results["Logistic Regression"] = {
        **lr_holdout,
        "cv_f1_mean": round(float(lr_cv["test_f1"].mean()), 4),
        "cv_f1_std": round(float(lr_cv["test_f1"].std()), 4),
        "cv_roc_auc_mean": round(float(lr_cv["test_roc_auc"].mean()), 4),
        "cv_roc_auc_std": round(float(lr_cv["test_roc_auc"].std()), 4),
        "best_params": {"C": 1.0, "class_weight": "balanced"},
    }

    # 2. Random Forest (light GridSearchCV on train split only)
    rf_pipe = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(numeric_cols, categorical_cols)),
            (
                "classifier",
                RandomForestClassifier(
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    rf_grid = GridSearchCV(
        estimator=rf_pipe,
        param_grid={
            "classifier__n_estimators": [200],
            "classifier__max_depth": [4, 6, 10],
            "classifier__min_samples_leaf": [2, 5],
        },
        cv=cv,
        scoring="f1",
        refit=True,
        n_jobs=-1,
    )
    rf_grid.fit(X_train, y_train)
    rf_best: Pipeline = rf_grid.best_estimator_
    rf_cv_auc = cross_validate(
        rf_best, X_train, y_train, cv=cv, scoring=["f1", "roc_auc"], n_jobs=-1
    )
    rf_holdout = evaluate_holdout(rf_best, X_test, y_test)
    fitted_models["Random Forest"] = rf_best
    model_results["Random Forest"] = {
        **rf_holdout,
        "cv_f1_mean": round(float(rf_grid.best_score_), 4),
        "cv_f1_std": round(float(rf_cv_auc["test_f1"].std()), 4),
        "cv_roc_auc_mean": round(float(rf_cv_auc["test_roc_auc"].mean()), 4),
        "cv_roc_auc_std": round(float(rf_cv_auc["test_roc_auc"].std()), 4),
        "best_params": {
            k.replace("classifier__", ""): v for k, v in rf_grid.best_params_.items()
        },
    }

    # 3. XGBoost (regularized for small tabular dataset)
    xgb_pipe = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(numeric_cols, categorical_cols)),
            (
                "classifier",
                XGBClassifier(
                    scale_pos_weight=scale_pos_weight,
                    subsample=0.85,
                    colsample_bytree=0.85,
                    eval_metric="logloss",
                    random_state=RANDOM_STATE,
                    n_jobs=1,
                ),
            ),
        ]
    )
    xgb_grid = GridSearchCV(
        estimator=xgb_pipe,
        param_grid={
            "classifier__n_estimators": [100, 150],
            "classifier__max_depth": [2, 3],
            "classifier__learning_rate": [0.05, 0.1],
            "classifier__min_child_weight": [2, 5],
            "classifier__reg_lambda": [2.0, 5.0],
        },
        cv=cv,
        scoring="f1",
        refit=True,
        n_jobs=-1,
    )
    xgb_grid.fit(X_train, y_train)
    xgb_best: Pipeline = xgb_grid.best_estimator_
    xgb_cv_auc = cross_validate(
        xgb_best, X_train, y_train, cv=cv, scoring=["f1", "roc_auc"], n_jobs=-1
    )
    xgb_holdout = evaluate_holdout(xgb_best, X_test, y_test)
    fitted_models["XGBoost"] = xgb_best
    model_results["XGBoost"] = {
        **xgb_holdout,
        "cv_f1_mean": round(float(xgb_grid.best_score_), 4),
        "cv_f1_std": round(float(xgb_cv_auc["test_f1"].std()), 4),
        "cv_roc_auc_mean": round(float(xgb_cv_auc["test_roc_auc"].mean()), 4),
        "cv_roc_auc_std": round(float(xgb_cv_auc["test_roc_auc"].std()), 4),
        "best_params": {
            k.replace("classifier__", ""): v for k, v in xgb_grid.best_params_.items()
        },
    }

    # Select best model by holdout F1 (tie-break by holdout ROC-AUC)
    best_model_name = max(
        model_results.keys(),
        key=lambda name: (model_results[name]["f1"], model_results[name]["roc_auc"]),
    )
    best_pipeline = fitted_models[best_model_name]

    for name, res in model_results.items():
        marker = " *BEST*" if name == best_model_name else ""
        print(
            f"  {name:20s} | CV F1: {res['cv_f1_mean']:.4f} | "
            f"Holdout -> Acc: {res['accuracy']:.4f}, P: {res['precision']:.4f}, "
            f"R: {res['recall']:.4f}, F1: {res['f1']:.4f}, AUC: {res['roc_auc']:.4f}{marker}"
        )

    global_importances = compute_global_importances(best_pipeline, feature_cols, top_n=12)

    mode_metrics = {
        "display_name": cfg["display_name"],
        "description": cfg["description"],
        "num_features": len(feature_cols),
        "features": feature_cols,
        "numeric_features": numeric_cols,
        "categorical_features": categorical_cols,
        "excluded_columns": [c for c in cfg["excluded_cols"] if c != BINARY_TARGET_COL],
        "scale_pos_weight": scale_pos_weight,
        "best_model": best_model_name,
        "best_metrics": model_results[best_model_name],
        "models": model_results,
        "global_feature_importances": global_importances,
        "artifact_file": cfg["artifact_file"],
    }

    return best_pipeline, mode_metrics, feature_cols


def _clean_profile_row(row: pd.Series, all_feature_cols: list[str]) -> dict[str, Any]:
    """Convert a pandas row into a JSON-safe student profile dictionary."""
    profile: dict[str, Any] = {}
    for col in all_feature_cols:
        val = row[col]
        if pd.isna(val):
            profile[col] = None
        elif isinstance(val, (np.integer, int)):
            profile[col] = int(val)
        elif isinstance(val, (np.floating, float)):
            profile[col] = int(val) if float(val).is_integer() else round(float(val), 2)
        else:
            profile[col] = str(val)
    return profile


def build_schema(
    df: pd.DataFrame,
    train_df: pd.DataFrame,
    early_pipeline: Pipeline,
    midterm_pipeline: Pipeline,
    early_features: list[str],
    midterm_features: list[str],
) -> dict[str, Any]:
    """Build schema.json with bounds, defaults, labels, categories, and realistic sample profiles."""
    feature_defs: dict[str, dict[str, Any]] = {}
    defaults: dict[str, Any] = {}

    for col in midterm_features:
        series = train_df[col]
        full_series = df[col]
        is_num = pd.api.types.is_numeric_dtype(series)

        if is_num:
            col_min = int(full_series.min()) if pd.api.types.is_integer_dtype(full_series) else float(full_series.min())
            col_max = int(full_series.max()) if pd.api.types.is_integer_dtype(full_series) else float(full_series.max())
            # Ensure standard 0-20 bounds for grades G1/G2
            if col in ("G1", "G2"):
                col_min, col_max = 0, 20
            median_val = float(series.median())
            default_val: int | float = int(round(median_val))
            defaults[col] = default_val
            feature_defs[col] = {
                "name": col,
                "label": FEATURE_LABELS.get(col, col),
                "description": FEATURE_DESCRIPTIONS.get(col, ""),
                "type": "numeric",
                "min": col_min,
                "max": col_max,
                "step": 1,
                "default": default_val,
                "value_labels": VALUE_LABELS.get(col, {}),
                "modes": ["midterm"] if col in ("G1", "G2") else ["early", "midterm"],
                "group": "core" if col in CORE_FEATURES_MIDTERM else "optional",
            }
        else:
            mode_val = str(series.mode().iloc[0])
            options = sorted(str(v) for v in full_series.dropna().unique().tolist())
            defaults[col] = mode_val
            feature_defs[col] = {
                "name": col,
                "label": FEATURE_LABELS.get(col, col),
                "description": FEATURE_DESCRIPTIONS.get(col, ""),
                "type": "categorical",
                "options": options,
                "default": mode_val,
                "value_labels": VALUE_LABELS.get(col, {}),
                "modes": ["early", "midterm"],
                "group": "core" if col in CORE_FEATURES_MIDTERM else "optional",
            }

    # Select realistic high-risk and strong-performer sample profiles from the training set
    early_probs = early_pipeline.predict_proba(train_df[early_features])[:, 1]
    midterm_probs = midterm_pipeline.predict_proba(train_df[midterm_features])[:, 1]
    combined = 0.5 * early_probs + 0.5 * midterm_probs

    at_risk_mask = (train_df[BINARY_TARGET_COL] == 1).to_numpy()
    pass_mask = (train_df[BINARY_TARGET_COL] == 0).to_numpy()

    at_risk_indices = np.where(at_risk_mask)[0]
    pass_indices = np.where(pass_mask)[0]

    # Pick clear, realistic examples (85th percentile among at-risk, 10th percentile among pass)
    high_risk_pos = at_risk_indices[np.argsort(combined[at_risk_indices])[int(0.85 * (len(at_risk_indices) - 1))]]
    strong_pos = pass_indices[np.argsort(combined[pass_indices])[int(0.10 * (len(pass_indices) - 1))]]

    high_risk_profile = _clean_profile_row(train_df.iloc[high_risk_pos], midterm_features)
    strong_profile = _clean_profile_row(train_df.iloc[strong_pos], midterm_features)

    return {
        "target_column": TARGET_COL,
        "pass_threshold": 10,
        "positive_class_label": "At-Risk",
        "negative_class_label": "Pass",
        "modes": {
            "early": {
                "label": MODE_CONFIG["early"]["display_name"],
                "features": early_features,
                "core_features": CORE_FEATURES_EARLY,
                "optional_features": [f for f in early_features if f not in CORE_FEATURES_EARLY],
            },
            "midterm": {
                "label": MODE_CONFIG["midterm"]["display_name"],
                "features": midterm_features,
                "core_features": CORE_FEATURES_MIDTERM,
                "optional_features": [f for f in midterm_features if f not in CORE_FEATURES_MIDTERM],
            },
        },
        "defaults": defaults,
        "features": feature_defs,
        "sample_profiles": {
            "high_risk": {
                "label": "High Risk Example",
                "description": (
                    "Representative anonymized training-set student with elevated risk indicators "
                    "and lower prior period grades."
                ),
                "student": high_risk_profile,
            },
            "strong_performer": {
                "label": "Strong Performer Example",
                "description": (
                    "Representative anonymized training-set student with consistent study habits, "
                    "zero past failures, and strong prior grades."
                ),
                "student": strong_profile,
            },
        },
    }


def main() -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    df, dataset_summary = prepare_dataset(force_refresh=False)
    print_summary(dataset_summary)

    # Single shared stratified 80/20 split for apples-to-apples mode comparison
    train_df, test_df = train_test_split(
        df,
        test_size=TEST_SIZE,
        stratify=df[BINARY_TARGET_COL],
        random_state=RANDOM_STATE,
    )
    print(
        f"\nStratified split: train={len(train_df)} rows "
        f"(At-Risk: {int(train_df[BINARY_TARGET_COL].sum())}, Pass: {int((train_df[BINARY_TARGET_COL] == 0).sum())}) | "
        f"test={len(test_df)} rows "
        f"(At-Risk: {int(test_df[BINARY_TARGET_COL].sum())}, Pass: {int((test_df[BINARY_TARGET_COL] == 0).sum())})"
    )

    early_pipe, early_metrics, early_features = train_mode("early", train_df, test_df)
    midterm_pipe, midterm_metrics, midterm_features = train_mode("midterm", train_df, test_df)

    # Persist fitted pipelines
    early_path = ARTIFACTS_DIR / MODE_CONFIG["early"]["artifact_file"]
    midterm_path = ARTIFACTS_DIR / MODE_CONFIG["midterm"]["artifact_file"]
    joblib.dump(early_pipe, early_path)
    joblib.dump(midterm_pipe, midterm_path)

    # Compute leakage contrast summary between early and midterm
    f1_delta = round(midterm_metrics["best_metrics"]["f1"] - early_metrics["best_metrics"]["f1"], 4)
    auc_delta = round(
        midterm_metrics["best_metrics"]["roc_auc"] - early_metrics["best_metrics"]["roc_auc"], 4
    )

    metrics_payload: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "selection_rule": "Highest holdout F1 score (at_risk = 1); ties broken by holdout ROC-AUC.",
        "split_strategy": f"Stratified 80/20 train/test split (random_state={RANDOM_STATE}); {N_CV_FOLDS}-fold Stratified CV on train split only.",
        "imbalance_strategy": (
            "class_weight='balanced' for Logistic Regression & Random Forest; "
            "scale_pos_weight = n_negative / n_positive for XGBoost."
        ),
        "positive_class_definition": "at_risk = 1 when final grade G3 < 10 (out of 20); 0 = Pass (G3 >= 10).",
        "versions": {
            "python": platform.python_version(),
            "scikit_learn": sklearn.__version__,
            "xgboost": xgboost.__version__,
            "shap": shap.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
        },
        "dataset_summary": {
            **dataset_summary,
            "train_rows": int(len(train_df)),
            "test_rows": int(len(test_df)),
            "train_at_risk_count": int(train_df[BINARY_TARGET_COL].sum()),
            "train_pass_count": int((train_df[BINARY_TARGET_COL] == 0).sum()),
            "test_at_risk_count": int(test_df[BINARY_TARGET_COL].sum()),
            "test_pass_count": int((test_df[BINARY_TARGET_COL] == 0).sum()),
        },
        "modes": {
            "early": early_metrics,
            "midterm": midterm_metrics,
        },
        "leakage_comparison": {
            "early_best_model": early_metrics["best_model"],
            "early_f1": early_metrics["best_metrics"]["f1"],
            "early_roc_auc": early_metrics["best_metrics"]["roc_auc"],
            "midterm_best_model": midterm_metrics["best_model"],
            "midterm_f1": midterm_metrics["best_metrics"]["f1"],
            "midterm_roc_auc": midterm_metrics["best_metrics"]["roc_auc"],
            "f1_gain_with_prior_grades": f1_delta,
            "roc_auc_gain_with_prior_grades": auc_delta,
            "explanation": (
                "Including prior period grades (G1 and G2) dramatically boosts prediction metrics "
                "because grades accumulate over the term and strongly correlate with G3. "
                "For true early intervention before midterm exams, Mode 'early' excludes G1 and G2 "
                "to prevent target-trend leakage and rely solely on actionable behavioral and context signals."
            ),
        },
    }

    schema_payload = build_schema(
        df=df,
        train_df=train_df,
        early_pipeline=early_pipe,
        midterm_pipeline=midterm_pipe,
        early_features=early_features,
        midterm_features=midterm_features,
    )

    metrics_path = ARTIFACTS_DIR / "metrics.json"
    schema_path = ARTIFACTS_DIR / "schema.json"
    metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    schema_path.write_text(json.dumps(schema_payload, indent=2), encoding="utf-8")

    print("\nSaved artifacts:")
    print(f"  - {early_path}")
    print(f"  - {midterm_path}")
    print(f"  - {metrics_path}")
    print(f"  - {schema_path}")
    print(
        f"\nLeakage insight -> F1 gain with G1 & G2: {f1_delta:+.4f} | "
        f"ROC-AUC gain: {auc_delta:+.4f}"
    )


if __name__ == "__main__":
    main()
