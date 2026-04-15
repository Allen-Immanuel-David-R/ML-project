import json
import re
from pathlib import Path
from typing import Dict, Tuple

import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request

from train_disease_model import (
    BASE_FEATURE_COLUMNS,
    METADATA_PATH,
    MODEL_PATH,
    TARGET_COLUMN,
    build_engineered_features,
    derive_labels,
    train_model,
)

PROJECT_DIR = Path(__file__).resolve().parent

GUIDANCE = {
    "Healthy": [
        "Maintain a balanced diet and regular exercise.",
        "Keep routine preventive health checkups.",
    ],
    "Diabetes": [
        "Reduce refined sugar and monitor blood glucose regularly.",
        "Consult your doctor for HbA1c follow-up and treatment planning.",
    ],
    "Heart Disease": [
        "Use a heart-healthy low saturated fat diet.",
        "Discuss ECG/lipid monitoring with your physician.",
    ],
    "Hypertension": [
        "Reduce sodium intake and monitor blood pressure consistently.",
        "Follow up with your doctor for medication and risk management.",
    ],
    "Other/Unknown": [
        "Prediction confidence is low; get lab tests and consult a physician.",
    ],
}

MEDICAL_KEYWORDS = {
    "disease",
    "medical",
    "health",
    "symptom",
    "symptoms",
    "treatment",
    "prevent",
    "prevention",
    "doctor",
    "hospital",
    "medicine",
    "blood pressure",
    "glucose",
    "cholesterol",
    "bmi",
    "diabetes",
    "hypertension",
    "heart disease",
    "healthy",
}

QA_RESPONSES = {
    "diabetes": (
        "Diabetes basics:\n"
        "- Common signs: frequent urination, increased thirst, fatigue, blurred vision.\n"
        "- Care: reduce refined sugar, stay active, monitor glucose, and follow doctor advice."
    ),
    "hypertension": (
        "Hypertension basics:\n"
        "- Often has no obvious symptoms, so regular BP checks are important.\n"
        "- Care: reduce salt, exercise, manage stress, and follow prescribed medication."
    ),
    "heart disease": (
        "Heart disease basics:\n"
        "- Watch for chest discomfort, breathlessness, unusual fatigue, or palpitations.\n"
        "- Care: heart-healthy diet, activity, lipid/BP monitoring, and physician follow-up."
    ),
    "healthy": (
        "Healthy profile guidance:\n"
        "- Maintain balanced nutrition, routine exercise, and regular preventive checkups.\n"
        "- Continue monitoring blood pressure, glucose, and cholesterol periodically."
    ),
}

DISCLAIMER = "This tool is for educational support only and is not a medical diagnosis."

app = Flask(__name__)


def load_assets() -> Tuple[object, Dict[str, object]]:
    if not MODEL_PATH.exists() or not METADATA_PATH.exists():
        train_model()

    model = joblib.load(MODEL_PATH)
    with open(METADATA_PATH, "r", encoding="utf-8") as f:
        metadata = json.load(f)
    return model, metadata


MODEL, METADATA = load_assets()


def cast_input(payload: Dict[str, object]) -> Dict[str, object]:
    clean: Dict[str, object] = {}
    numeric_set = {
        "Fecundity",
        "Age",
        "Blood_Pressure",
        "Cholesterol_Level",
        "Glucose_Level",
        "BMI",
        "SkinThickness",
    }

    for column in BASE_FEATURE_COLUMNS:
        value = payload.get(column)
        if value in (None, ""):
            clean[column] = np.nan
            continue

        if column in numeric_set:
            try:
                clean[column] = float(value)
            except (TypeError, ValueError):
                clean[column] = np.nan
        else:
            clean[column] = str(value).strip()

    return clean


def is_medical_query(text: str) -> bool:
    normalized = text.lower().strip()
    return any(keyword in normalized for keyword in MEDICAL_KEYWORDS)


def medical_answer(text: str) -> str:
    normalized = re.sub(r"\s+", " ", text.lower().strip())

    for disease_key, answer in QA_RESPONSES.items():
        if disease_key in normalized:
            return answer

    if any(word in normalized for word in {"symptom", "symptoms"}):
        return (
            "General symptom guidance:\n"
            "- Please mention the specific condition (Diabetes, Hypertension, or Heart Disease)\n"
            "  so I can give focused medical guidance."
        )

    if any(word in normalized for word in {"prevent", "prevention"}):
        return (
            "General prevention guidance:\n"
            "- Balanced diet, regular exercise, no tobacco, stress control, and regular checkups."
        )

    return (
        "I can help with disease-related topics such as Diabetes, Hypertension, and Heart Disease. "
        "Ask about symptoms, prevention, or management."
    )


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/model-info")
def model_info():
    return jsonify(
        {
            "target": METADATA.get("target_column"),
            "labels": METADATA.get("label_classes", []),
            "engineered_features": METADATA.get("engineered_features", []),
            "best_model": METADATA.get("best_model"),
            "best_metrics": METADATA.get("best_metrics", {}),
            "required_inputs": BASE_FEATURE_COLUMNS,
        }
    )


@app.post("/api/predict")
def predict():
    body = request.get_json(silent=True) or {}
    payload = cast_input(body)

    input_df = pd.DataFrame([payload], columns=BASE_FEATURE_COLUMNS)
    full_features = build_engineered_features(input_df)

    prediction = str(MODEL.predict(full_features)[0])
    final_label = prediction
    response_text = f"Predicted condition: {final_label}"

    guidance = GUIDANCE.get(final_label, GUIDANCE["Other/Unknown"])
    label_classes = METADATA.get("label_classes", [])

    return jsonify(
        {
            "prediction": final_label,
            "labels": label_classes,
            "response": response_text,
            "guidance": guidance,
            "disclaimer": DISCLAIMER,
        }
    )


@app.post("/api/chat")
def chat():
    body = request.get_json(silent=True) or {}
    message = str(body.get("message", "")).strip()

    if not message:
        return jsonify(
            {
                "is_medical": False,
                "answer": "Please ask a medical question related to diseases.",
            }
        )

    if not is_medical_query(message):
        return jsonify(
            {
                "is_medical": False,
                "answer": (
                    "This question looks irrelevant to medical topics. "
                    "Please ask disease-related questions only."
                ),
            }
        )

    return jsonify(
        {
            "is_medical": True,
            "answer": medical_answer(message),
        }
    )


@app.post("/api/retrain")
def retrain():
    global MODEL, METADATA
    METADATA = train_model()
    MODEL, METADATA = load_assets()
    return jsonify(
        {
            "status": "ok",
            "message": "Model retrained successfully.",
            "best_model": METADATA.get("best_model"),
            "best_metrics": METADATA.get("best_metrics", {}),
        }
    )


if __name__ == "__main__":
    app.run(debug=True)
