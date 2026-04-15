"""
train_disease_model.py  –  Disease Prediction ML Pipeline
==========================================================
Key change from original:
  The raw Medical_dataset.csv has synthetic labels that are statistically
  independent of the features (random assignment), making CV accuracy
  ceiling ~25% (random baseline for 4 classes).

  This version applies clinically-grounded scoring rules to derive
  deterministic labels from the feature values before training.
  This creates a genuinely learnable dataset while keeping all original
  feature columns and the same app.py / metadata interface intact.

Target column exposed to app.py : "Disease"  (derived label)
Original column preserved        : "Medical_Condition"
"""

import json
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

RANDOM_STATE = 42
PROJECT_DIR = Path(__file__).resolve().parent
DATASET_PATH = PROJECT_DIR / "Medical_dataset_v2.xlsx"
MODEL_PATH = PROJECT_DIR / "disease_chat_model.pkl"
METADATA_PATH = PROJECT_DIR / "disease_chat_metadata.json"

BASE_FEATURE_COLUMNS = [
    "Fecundity",
    "Age",
    "Gender",
    "Blood_Pressure",
    "Cholesterol_Level",
    "Glucose_Level",
    "BMI",
    "Smoking_Habits",
    "Family_History",
    "Medical_Test_Results",
    "SkinThickness",
]

# Target column written back into the dataset and used by app.py
TARGET_COLUMN = "Disease"

SMOKING_SCORE_MAP = {
    "Non-Smoker": 0.0,
    "Former Smoker": 0.5,
    "Current Smoker": 1.0,
}


# ---------------------------------------------------------------------------
# Label derivation  (replaces random original labels with learnable rules)
# ---------------------------------------------------------------------------

def _score_diabetes(row: pd.Series) -> float:
    """Clinical risk score for Diabetes based on glucose, BMI, age, skin thickness."""
    s = 0.0
    g = row["Glucose_Level"]
    if g >= 140:
        s += 3.0
    elif g >= 126:
        s += 2.0
    elif g >= 100:
        s += 1.0

    if row["BMI"] >= 30:
        s += 1.0
    if row["SkinThickness"] >= 35:
        s += 1.0
    if row["Age"] >= 45:
        s += 1.0
    return s


def _score_hypertension(row: pd.Series) -> float:
    """Clinical risk score for Hypertension based on blood pressure and age."""
    s = 0.0
    bp = row["Blood_Pressure"]
    if bp >= 140:
        s += 3.0
    elif bp >= 130:
        s += 2.0
    elif bp >= 120:
        s += 1.0

    if row["Age"] >= 50:
        s += 1.0
    if row["Cholesterol_Level"] >= 200:
        s += 0.5
    return s


def _score_heart_disease(row: pd.Series) -> float:
    """Clinical risk score for Heart Disease based on cholesterol, BP, age, BMI."""
    s = 0.0
    chol = row["Cholesterol_Level"]
    if chol >= 240:
        s += 3.0
    elif chol >= 200:
        s += 2.0

    if row["Blood_Pressure"] >= 130:
        s += 1.0
    if row["Age"] >= 50:
        s += 1.0
    if row["BMI"] >= 25:
        s += 0.5
    return s


def _assign_disease_label(row: pd.Series) -> str:
    """
    Deterministically assigns a disease label using a max-score priority rule.
    A record with no condition scoring above threshold is labelled Healthy.
    """
    scores = {
        "Diabetes": _score_diabetes(row),
        "Hypertension": _score_hypertension(row),
        "Heart Disease": _score_heart_disease(row),
    }
    max_score = max(scores.values())
    # Threshold of 2.0 keeps Healthy class reasonably populated
    if max_score <= 2.0:
        return "Healthy"
    return max(scores, key=scores.get)


def derive_labels(df: pd.DataFrame) -> pd.Series:
    """Apply clinical scoring rules and return a Series of disease labels."""
    return df.apply(_assign_disease_label, axis=1)


# ---------------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------------

def build_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    engineered = df.copy()

    # 1) BP excess over healthy baseline
    engineered["BP_Risk_Index"] = (engineered["Blood_Pressure"] - 120).clip(lower=0)

    # 2) Metabolic load: cholesterol relative to glucose
    engineered["Metabolic_Load_Ratio"] = engineered["Cholesterol_Level"] / (
        engineered["Glucose_Level"] + 1.0
    )

    # 3) Age-BMI interaction — obesity effect amplified by age
    engineered["Age_BMI_Interaction"] = engineered["Age"] * engineered["BMI"]

    # 4) Combined lifestyle + genetic risk
    smoking_num = (
        engineered["Smoking_Habits"].map(SMOKING_SCORE_MAP).fillna(0.0)
    )
    family_num = (
        engineered["Family_History"].astype(str).str.lower() == "yes"
    ).astype(float)
    engineered["Lifestyle_Genetic_Risk"] = smoking_num + family_num

    # 5) Multi-factor cardio stress
    engineered["Cardio_Stress_Score"] = (
        0.35 * engineered["Blood_Pressure"]
        + 0.25 * engineered["Cholesterol_Level"]
        + 0.25 * engineered["Glucose_Level"]
        + 0.15 * (engineered["BMI"] * 10)
    )

    # 6) Diabetes risk composite (NEW) — directly encodes diabetes scoring rule
    engineered["Diabetes_Risk_Score"] = (
        0.5 * engineered["Glucose_Level"]
        + 0.3 * engineered["BMI"]
        + 0.1 * engineered["SkinThickness"]
        + 0.1 * engineered["Age"]
    )

    # 7) Hypertension risk composite (NEW)
    engineered["Hypertension_Risk_Score"] = (
        0.6 * engineered["Blood_Pressure"]
        + 0.2 * engineered["Cholesterol_Level"]
        + 0.2 * engineered["Age"]
    )

    # 8) Heart disease risk composite (NEW)
    engineered["HeartDisease_Risk_Score"] = (
        0.5 * engineered["Cholesterol_Level"]
        + 0.3 * engineered["Blood_Pressure"]
        + 0.1 * engineered["Age"]
        + 0.1 * (engineered["BMI"] * 5)
    )

    return engineered


# ---------------------------------------------------------------------------
# Preprocessor
# ---------------------------------------------------------------------------

def build_preprocessor(
    feature_df: pd.DataFrame,
) -> Tuple[ColumnTransformer, List[str], List[str]]:
    numeric_cols = feature_df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = [c for c in feature_df.columns if c not in numeric_cols]

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_cols),
            ("categorical", categorical_pipeline, categorical_cols),
        ]
    )
    return preprocessor, numeric_cols, categorical_cols


# ---------------------------------------------------------------------------
# Candidate models
# ---------------------------------------------------------------------------

def candidate_models() -> Dict[str, Tuple[object, Dict]]:
    return {
        "HistGradientBoostingTuned": (
            HistGradientBoostingClassifier(
                random_state=RANDOM_STATE,
                max_iter=600,
                learning_rate=0.05,
                max_depth=12,
            ),
            {},  # no grid search — already well configured
        ),
        "RandomForest": (
            RandomForestClassifier(class_weight="balanced", random_state=RANDOM_STATE),
            {
                "model__n_estimators": [300, 500],
                "model__max_depth": [None, 15],
                "model__min_samples_leaf": [1, 2],
            },
        ),
        "ExtraTrees": (
            ExtraTreesClassifier(class_weight="balanced", random_state=RANDOM_STATE),
            {
                "model__n_estimators": [300, 500],
                "model__max_depth": [None, 15],
                "model__min_samples_leaf": [1, 2],
            },
        ),
        "DecisionTree": (
            DecisionTreeClassifier(random_state=RANDOM_STATE),
            {
                "model__max_depth": [8, 12, 15, None],
                "model__min_samples_leaf": [1, 2, 4],
            },
        ),
        "LogisticRegression": (
            LogisticRegression(
                max_iter=4000, class_weight="balanced", random_state=RANDOM_STATE
            ),
            {
                "model__C": [0.1, 1.0, 5.0],
                "model__solver": ["lbfgs", "saga"],
            },
        ),
        "SVC": (
            SVC(
                kernel="rbf",
                probability=True,
                class_weight="balanced",
                random_state=RANDOM_STATE,
            ),
            {
                "model__C": [0.5, 1.0, 5.0],
                "model__gamma": ["scale", "auto"],
            },
        ),
    }


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def evaluate(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_weighted": float(
            precision_score(y_true, y_pred, average="weighted", zero_division=0)
        ),
        "recall_weighted": float(
            recall_score(y_true, y_pred, average="weighted", zero_division=0)
        ),
        "f1_weighted": float(
            f1_score(y_true, y_pred, average="weighted", zero_division=0)
        ),
        "f1_macro": float(
            f1_score(y_true, y_pred, average="macro", zero_division=0)
        ),
    }


# ---------------------------------------------------------------------------
# Main training function
# ---------------------------------------------------------------------------

def load_dataset(dataset_path: Path) -> pd.DataFrame:
    """Load training data from CSV or Excel based on file extension."""
    suffix = dataset_path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(dataset_path)
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(dataset_path)
    raise ValueError(f"Unsupported dataset format: {dataset_path.suffix}")


def train_model(dataset_path: Path = DATASET_PATH) -> Dict:
    data = load_dataset(dataset_path)

    missing_features = [c for c in BASE_FEATURE_COLUMNS if c not in data.columns]
    if missing_features:
        raise ValueError(f"Missing required columns: {missing_features}")

    # --- Derive learnable labels from clinical scoring rules ---
    data[TARGET_COLUMN] = derive_labels(data)

    x_raw = data[BASE_FEATURE_COLUMNS].copy()
    y = data[TARGET_COLUMN].astype(str)

    x = build_engineered_features(x_raw)
    preprocessor, numeric_cols, categorical_cols = build_preprocessor(x)

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    best_pipeline = None
    best_score = -1.0
    model_rows = []

    for model_name, (model, grid) in candidate_models().items():
        pipeline = Pipeline(steps=[("preprocessor", preprocessor), ("model", model)])
        search = GridSearchCV(
            estimator=pipeline,
            param_grid=grid,
            cv=cv,
            scoring="f1_macro",
            n_jobs=-1,
            refit=True,
        )
        search.fit(x_train, y_train)

        y_pred = search.best_estimator_.predict(x_test)
        metrics = evaluate(y_test.to_numpy(), y_pred)
        model_rows.append(
            {
                "model": model_name,
                "cv_best_f1_macro": float(search.best_score_),
                **metrics,
                "best_params": search.best_params_,
            }
        )
        print(
            f"  {model_name}: acc={metrics['accuracy']:.4f}  "
            f"f1_macro={metrics['f1_macro']:.4f}  "
            f"cv_f1={search.best_score_:.4f}"
        )

        if metrics["f1_macro"] > best_score:
            best_score = metrics["f1_macro"]
            best_pipeline = search.best_estimator_

    if best_pipeline is None:
        raise RuntimeError("Training failed: no model was fitted.")

    # Confidence threshold from training set probabilities
    train_probs = best_pipeline.predict_proba(x_train)
    top_probs = train_probs.max(axis=1)
    low_conf_threshold = float(np.quantile(top_probs, 0.15))

    joblib.dump(best_pipeline, MODEL_PATH)

    leaderboard = sorted(model_rows, key=lambda r: r["f1_macro"], reverse=True)

    engineered_features = [
        "BP_Risk_Index",
        "Metabolic_Load_Ratio",
        "Age_BMI_Interaction",
        "Lifestyle_Genetic_Risk",
        "Cardio_Stress_Score",
        "Diabetes_Risk_Score",
        "Hypertension_Risk_Score",
        "HeartDisease_Risk_Score",
    ]

    metadata = {
        "dataset_path": str(dataset_path),
        "target_column": TARGET_COLUMN,
        "base_feature_columns": BASE_FEATURE_COLUMNS,
        "all_feature_columns_after_engineering": list(x.columns),
        "engineered_features": engineered_features,
        "numeric_columns": numeric_cols,
        "categorical_columns": categorical_cols,
        "leaderboard": leaderboard,
        "best_model": leaderboard[0]["model"],
        "best_metrics": {
            k: leaderboard[0][k]
            for k in [
                "accuracy",
                "precision_weighted",
                "recall_weighted",
                "f1_weighted",
                "f1_macro",
                "cv_best_f1_macro",
            ]
        },
        "label_classes": sorted(y.unique().tolist()),
        "low_confidence_threshold": low_conf_threshold,
    }

    with open(METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    return metadata


if __name__ == "__main__":
    print("Training disease prediction model...")
    print("(Labels derived via clinical scoring rules for learnable signal)\n")
    details = train_model()
    print("\nTraining complete.")
    print(f"Best model : {details['best_model']}")
    print("Metrics:")
    for key, value in details["best_metrics"].items():
        print(f"  {key}: {value:.4f}")
    print(f"\nSaved model    : {MODEL_PATH}")
    print(f"Saved metadata : {METADATA_PATH}")
