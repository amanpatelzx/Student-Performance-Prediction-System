"""Fetch, cache, validate, and summarize the UCI Student Performance dataset (id=320)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pandas as pd
from ucimlrepo import fetch_ucirepo

BACKEND_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BACKEND_DIR / "data"
DATA_PATH = DATA_DIR / "student_performance.csv"

TARGET_COL = "G3"
PASS_THRESHOLD = 10
BINARY_TARGET_COL = "at_risk"


def fetch_and_cache_dataset(force_refresh: bool = False) -> pd.DataFrame:
    """Load dataset from local CSV cache or fetch from UCI repository (id=320)."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    if DATA_PATH.exists() and not force_refresh:
        df = pd.read_csv(DATA_PATH)
        source = f"local cache ({DATA_PATH})"
    else:
        print("Fetching UCI Student Performance dataset (id=320)...")
        dataset = fetch_ucirepo(id=320)
        features = dataset.data.features.copy()
        targets = dataset.data.targets.copy()

        # Combine without duplicating any overlapping column names
        overlap = [col for col in targets.columns if col in features.columns]
        if overlap:
            targets = targets.drop(columns=overlap)

        df = pd.concat([features, targets], axis=1)
        df.to_csv(DATA_PATH, index=False)
        source = f"UCI repository id=320 (cached to {DATA_PATH})"

    print(f"Loaded dataset from {source}")
    return df


def prepare_dataset(force_refresh: bool = False) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load, clean, validate G3, and create the binary target at_risk = (G3 < 10)."""
    raw_df = fetch_and_cache_dataset(force_refresh=force_refresh)
    raw_row_count = int(len(raw_df))

    missing_per_col = raw_df.isna().sum()
    total_missing = int(missing_per_col.sum())

    duplicates_removed = int(raw_df.duplicated().sum())
    df = raw_df.drop_duplicates().reset_index(drop=True)

    if TARGET_COL not in df.columns:
        raise ValueError(
            f"Expected target column '{TARGET_COL}' not found. "
            f"Available columns: {list(df.columns)}"
        )

    df[TARGET_COL] = pd.to_numeric(df[TARGET_COL], errors="raise")
    min_g3 = float(df[TARGET_COL].min())
    max_g3 = float(df[TARGET_COL].max())
    if min_g3 < 0 or max_g3 > 20:
        raise ValueError(f"Target '{TARGET_COL}' out of expected [0, 20] range: [{min_g3}, {max_g3}]")

    df[BINARY_TARGET_COL] = (df[TARGET_COL] < PASS_THRESHOLD).astype(int)

    at_risk_count = int((df[BINARY_TARGET_COL] == 1).sum())
    pass_count = int((df[BINARY_TARGET_COL] == 0).sum())
    total_rows = int(len(df))
    at_risk_rate = round(at_risk_count / total_rows, 4) if total_rows else 0.0

    summary: dict[str, Any] = {
        "dataset_name": "UCI Student Performance (Portuguese Secondary School)",
        "uci_id": 320,
        "raw_rows": raw_row_count,
        "rows_after_dedup": total_rows,
        "duplicates_removed": duplicates_removed,
        "num_columns": int(len(raw_df.columns)),
        "columns": list(raw_df.columns),
        "total_missing_values": total_missing,
        "missing_by_column": {
            col: int(cnt) for col, cnt in missing_per_col.items() if int(cnt) > 0
        },
        "target_column": TARGET_COL,
        "target_rule": f"at_risk = 1 if G3 < {PASS_THRESHOLD} else 0 (Pass)",
        "g3_min": min_g3,
        "g3_max": max_g3,
        "g3_mean": round(float(df[TARGET_COL].mean()), 2),
        "class_distribution": {
            "at_risk_count": at_risk_count,
            "pass_count": pass_count,
            "at_risk_rate": at_risk_rate,
            "pass_rate": round(1.0 - at_risk_rate, 4),
        },
    }

    return df, summary


def print_summary(summary: dict[str, Any]) -> None:
    """Print readable dataset audit summary."""
    print("\n=== Dataset Summary ===")
    print(f"Name: {summary['dataset_name']} (UCI ID {summary['uci_id']})")
    print(
        f"Rows: {summary['rows_after_dedup']} "
        f"(raw: {summary['raw_rows']}, duplicates removed: {summary['duplicates_removed']})"
    )
    print(f"Columns ({summary['num_columns']}): {', '.join(summary['columns'])}")
    print(f"Total missing values: {summary['total_missing_values']}")
    if summary["missing_by_column"]:
        print(f"Missing by column: {summary['missing_by_column']}")
    dist = summary["class_distribution"]
    print(
        f"G3 range: [{summary['g3_min']}, {summary['g3_max']}], mean: {summary['g3_mean']}"
    )
    print(
        f"Target rule: {summary['target_rule']}\n"
        f"Class balance -> At-Risk (1): {dist['at_risk_count']} ({dist['at_risk_rate']:.1%}) | "
        f"Pass (0): {dist['pass_count']} ({dist['pass_rate']:.1%})"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fetch and audit UCI Student Performance dataset.")
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Re-download from UCI even if local cache CSV exists.",
    )
    args = parser.parse_args()
    _, audit = prepare_dataset(force_refresh=args.refresh)
    print_summary(audit)
