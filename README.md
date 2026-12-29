<<<<<<< HEAD
# AI-Driven Student Performance Prediction System

An end-to-end, local-first full-stack web application that flags students as **At-Risk** (final grade `G3 < 10 / 20`) or **Pass** (`G3 >= 10 / 20`), shows calibrated risk probabilities, explains which individual factors pushed the prediction up or down, and recommends actionable academic interventions.

Built with **FastAPI + scikit-learn + XGBoost + SHAP** on the backend and **React + Vite + Tailwind CSS v4 + Recharts** on the frontend.

---

## Architecture

```text
React + Vite + Tailwind v4 (frontend/, port 5173)
  ├── Single Student Predictor (Early Warning vs Mid-Semester toggle, quick-fill profiles)
  ├── Model Insights & Leakage Analysis (live metrics, confusion matrix, global importances)
  └── Batch CSV Screening (template download, drag-drop upload, KPIs, risk-sorted table, export)
             │
             ▼ HTTP / JSON (VITE_API_URL)
FastAPI Backend (backend/, port 8000)
  ├── GET  /health
  ├── GET  /api/metadata        -> schema.json (bounds, defaults, labels, sample profiles)
  ├── GET  /api/metrics         -> metrics.json (CV + holdout metrics, confusion matrices)
  ├── POST /api/predict         -> single prediction + top 6 local factors + 2–4 tips
  └── POST /api/predict/batch   -> CSV upload screening (max 5 MB, summary + risk-sorted rows)
             │
             ▼ Loaded at startup from backend/artifacts/
Dual Leakage-Aware ML Pipelines (scikit-learn ColumnTransformer + Pipeline)
  ├── model_early.joblib        -> Excludes G1, G2, G3 (30 pre-midterm context/habit features)
  └── model_midterm.joblib      -> Includes G1 & G2, excludes G3 (32 progressive features)
```

---

## Real Verified Dataset & Model Metrics

All numbers below are produced directly by `backend/src/train.py` and stored in `backend/artifacts/metrics.json`.

- **Dataset:** UCI Student Performance (`fetch_ucirepo(id=320)` — Portuguese secondary school)
- **Shape:** `649` rows, `33` columns (`0` duplicates removed, `0` missing values)
- **Target rule:** `at_risk = 1` if `G3 < 10` (out of 20), else `0` (`Pass`)
- **G3 range / mean:** `0.0 – 19.0` (mean `11.91`)
- **Class balance:** `100` At-Risk (`15.4%`) vs. `549` Pass (`84.6%`)
- **Split strategy:** Single shared stratified 80/20 split (`train=519`, `test=130`, `random_state=42`) with **5-fold Stratified Cross-Validation on the training split only**.
- **Imbalance handling:** `class_weight="balanced"` for Logistic Regression & Random Forest; `scale_pos_weight=5.4875` (`439 / 80`) for XGBoost.
- **Model selection rule:** Highest holdout **F1-score** (`at_risk = 1`); ties broken by holdout **ROC-AUC**.

### Early Warning Mode (`early` — Excludes `G1`, `G2`, `G3`, 30 features)

| Model | 5-Fold CV F1 | Accuracy | Precision | Recall (`At-Risk`) | F1-Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 44.0% ± 4.6% | 76.9% | 35.3% | 60.0% | 44.4% | 77.6% |
| **Random Forest (Selected)** | **51.1% ± 7.1%** | **77.7%** | **39.0%** | **80.0%** | **52.5%** | **82.2%** |
| XGBoost | 50.5% ± 8.0% | 80.0% | 40.6% | 65.0% | 50.0% | 79.2% |

Holdout confusion matrix (**Random Forest**): `TN=85`, `FP=25`, `FN=4`, `TP=16` (caught **16 / 20** at-risk students).

### Mid-Semester Mode (`midterm` — Includes `G1` & `G2`, Excludes `G3`, 32 features)

| Model | 5-Fold CV F1 | Accuracy | Precision | Recall (`At-Risk`) | F1-Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| **Logistic Regression (Selected)** | **71.6% ± 9.4%** | **90.8%** | **65.4%** | **85.0%** | **73.9%** | **93.7%** |
| Random Forest | 77.5% ± 7.6% | 86.2% | 53.1% | 85.0% | 65.4% | 95.1% |
| XGBoost | 79.0% ± 11.1% | 88.5% | 58.1% | 90.0% | 70.6% | 93.4% |

Holdout confusion matrix (**Logistic Regression**): `TN=101`, `FP=9`, `FN=3`, `TP=17` (caught **17 / 20** at-risk students).

---

## Why Dual Modes? (Data Leakage Explanation)

In academic prediction benchmarks, prior period grades (`G1` and `G2`) are strongly correlated with the final grade (`G3`). Keeping them jumps holdout performance dramatically:

- **F1-Score gain with `G1` & `G2`:** `+21.5` percentage points (`52.5%` → `73.9%`)
- **ROC-AUC gain with `G1` & `G2`:** `+11.5` percentage points (`82.2%` → `93.7%`)

However, if the goal is **early intervention before midterms**, `G1` and `G2` do not exist yet — relying on them introduces *target-trend leakage* and masks whether the model can actually learn from study habits, absences, and past failures. Offering both modes lets educators screen early (`early`) and refine predictions once midterm scores arrive (`midterm`).

---

## Project Structure

```text
Student_performanc_prediction/
├── backend/
│   ├── data/                # Cached UCI CSV (student_performance.csv)
│   ├── artifacts/           # model_early.joblib, model_midterm.joblib, metrics.json, schema.json
│   ├── src/
│   │   ├── data_loader.py   # Fetch UCI id=320, cache, dedup, audit, binary target
│   │   ├── train.py         # Dual-mode training, 5-fold CV, selection, artifact export
│   │   ├── explain.py       # Local SHAP / pred_contribs / linear coef explanations + tips
│   │   ├── schemas.py       # Pydantic v2 request & response models
│   │   └── main.py          # FastAPI app + CORS + 5 REST endpoints
│   ├── tests/
│   │   └── test_api.py      # pytest + TestClient integration suite
│   └── requirements.txt
└── frontend/
    ├── .env.example
    ├── vite.config.js       # React + @tailwindcss/vite (Tailwind v4)
    └── src/
        ├── api/client.js    # Centralized API client reading VITE_API_URL
        ├── components/      # Layout, PredictionForm, RiskResultCard, FactorImpactChart,
        │                    # ModelComparisonPanel, BatchUploadPanel
        ├── App.jsx
        └── index.css        # @import "tailwindcss";
```

---

## Local Setup & Run Commands (Windows PowerShell)

### 1. Create Python Virtual Environment & Install Backend Dependencies

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
```

*(Or activate first with `.\.venv\Scripts\Activate.ps1` and use `python` / `pytest` directly. Always quote `"fastapi[standard]"` if installing manually in PowerShell.)*

### 2. Fetch Dataset & Train Models (Regenerate Artifacts)

```powershell
.\.venv\Scripts\python.exe backend\src\data_loader.py
.\.venv\Scripts\python.exe backend\src\train.py
```

### 3. Run Backend API Server

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.src.main:app --reload --host 127.0.0.1 --port 8000
```

Interactive OpenAPI docs: http://127.0.0.1:8000/docs

### 4. Run Backend Tests (`pytest`)

```powershell
.\.venv\Scripts\python.exe -m pytest backend\tests\test_api.py -v
```

### 5. Install & Run Frontend (in a second PowerShell terminal)

```powershell
Set-Location frontend
Copy-Item .env.example .env
npm install
npm run dev
```

Open http://127.0.0.1:5173 in your browser.

---

## Verified Environment & Explainability Versions

- **Python:** `3.13.7`
- **scikit-learn:** `1.10.0`
- **xgboost:** `3.5.0`
- **shap:** `0.54.1` (`TreeExplainer` verified directly against both Random Forest and XGBoost `3.5.0` with no `base_score` parsing error; automatic fallback to XGBoost `pred_contribs=True` is built into `explain.py` for safety)
- **pandas:** `3.1.2`, **numpy:** `2.6.0`
- **Node.js / npm:** `v22.16.0` / `10.9.2`

---

## 5 Internship Interview Talking Points

1. **Preventing Data & Target Leakage:** I deliberately trained two separate pipelines — excluding `G1`/`G2` for Early Warning and including them for Mid-Semester tracking — and quantified the `+21.5 pt` F1 jump to show why prior grades cannot be assumed available at the start of a term. All imputers, scalers, encoders, and `GridSearchCV` tuning sit inside a `scikit-learn` `Pipeline` fit strictly on the training split.
2. **Handling Class Imbalance with the Right Metric:** Because only `15.4%` (`100/649`) of students are At-Risk (`G3 < 10`), raw accuracy is misleading (a dummy "always Pass" model gets `84.6%` accuracy with `0%` recall). I defined `at_risk = 1` as the positive class, applied `class_weight="balanced"` / `scale_pos_weight`, and selected models using F1-score instead of accuracy — achieving `80%` recall in Early Warning and `85%` recall in Mid-Semester mode.
3. **Holdout Variance vs. Cross-Validation Discipline:** On a 130-student holdout set with only 20 positive examples, single-split F1 fluctuates easily (one student flips recall by 5%). That is why my `metrics.json` reports both 5-fold Stratified CV F1 and holdout F1 — for example, in Mid-Semester mode, Logistic Regression won holdout F1 (`73.9%`) while XGBoost led CV F1 (`79.0%`). Knowing this trade-off makes model selection transparent and defensible.
4. **Actionable Explainability (Not Just Black-Box Scores):** Raw one-hot encoded SHAP values split a single concept like `Mjob` across 5 bars. `explain.py` aggregates contributions back to each parent feature, handles linear (`coef_` log-odds) and tree models (`shap.TreeExplainer` with XGBoost `pred_contribs=True` fallback), and maps each student's actual top risk drivers to deterministic advising tips.
5. **Production-Ready API Hygiene:** Everything runs through strict Pydantic v2 validation (`model_dump()`, numeric bounds and categorical sets derived from `schema.json`), `lifespan`-cached model loading (zero disk reload per request), and defensive CSV batch handling (file type, UTF-8 BOM, 5 MB limit, missing optional column warnings, HTTP `400`/`422` errors) backed by automated `pytest` integration tests.
=======
# Student-Performance-Prediction-System
>>>>>>> b24df76267f21dd4edbd9621535c7016ce303193
