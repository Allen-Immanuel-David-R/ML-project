# MedAssist — Disease Prediction Chatbot

A chat-style web app that predicts medical conditions (Healthy, Diabetes, Heart Disease, Hypertension) from patient inputs using a trained ML pipeline.

> **Disclaimer:** For educational purposes only. Not a substitute for medical advice.

---

## Project Structure

```
MedAssist/
├── app.py                      # Flask backend
├── train_disease_model.py      # Training pipeline
├── signal_check.py             # Model signal verification
├── Medical_dataset.csv         # Dataset (add before training)
├── disease_chat_model.pkl      # Saved model (auto-generated)
├── disease_chat_metadata.json  # Metrics & leaderboard (auto-generated)
├── requirements.txt
├── templates/index.html        # Chat frontend
└── static/                     # CSS + JS
```

---

## Setup & Launch

**1. Clone**
```bash
git clone https://github.com/YOUR_USERNAME/medassist.git
cd medassist
```

**2. Install dependencies**
```bash
pip install -r requirements.txt
```

**3. Add dataset**

Place `Medical_dataset.csv` in the project root. Required columns: `Age`, `Gender`, `Blood_Pressure`, `Cholesterol_Level`, `Glucose_Level`, `BMI`, `Smoking_Habits`, `Family_History`, `Medical_Test_Results`, `SkinThickness`, `Fecundity`, `Medical_Condition`.

> A ready-to-use synthetic dataset (`Medical_dataset_v2.xlsx`, ~94.5% accuracy) is included. Convert it first:
> ```python
> import pandas as pd
> pd.read_excel("Medical_dataset_v2.xlsx", sheet_name="Medical_Dataset").to_csv("Medical_dataset.csv", index=False)
> ```

**4. Train the model**
```bash
python train_disease_model.py
```

**5. Run the app**
```bash
python app.py
```

Open `http://127.0.0.1:5000` in your browser.

---

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/api/model-info` | Model name, labels, metrics |
| POST | `/api/predict` | Returns prediction + guidance |
| POST | `/api/retrain` | Retrains model, returns new metrics |

---

## Dependencies

```
flask==2.3.3  scikit-learn==1.3.0  pandas==2.0.3
numpy==1.24.3  joblib==1.3.1  xgboost==2.0.0
```

---

## License

MIT
