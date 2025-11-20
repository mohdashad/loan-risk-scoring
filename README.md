# Loan Risk Scoring API

End-to-end demo project for loan risk scoring using:

- **FastAPI** for the REST API
- **RandomForestClassifier** (scikit-learn) for risk prediction
- **SHAP** for explainability
- **Render** for deployment (no Docker required)

## Project Structure

- `app/` – API + ML inference
  - `main.py` – FastAPI entrypoint (`app.main:app`)
  - `modules/` – input models, feature engineering, preprocessing, scoring
  - `model/model.pkl` – trained RandomForest model
- `training/` – synthetic data generation + training scripts
- `tests/` – basic unit tests
- `render.yaml` – Render deployment config
- `requirements.txt` – Python dependencies

## Setup (local)

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Train the model

```bash
python training/train_model.py
```

This creates `app/model/model.pkl`.

## Run the API locally

```bash
uvicorn app.main:app --reload
```

Open `http://127.0.0.1:8000/docs` for Swagger UI.

## Example Request

You can call `GET /example` to see a sample payload, or use it directly:

```bash
curl -X POST "http://127.0.0.1:8000/score" \
  -H "Content-Type: application/json" \
  -d @example.json
```

## Deploy to Render

1. Push this project to GitHub.
2. On Render, create a **New Web Service** from your repo.
3. Use:
   - **Environment**: `Python`
   - **Build command**: `pip install -r requirements.txt`
   - **Start command**: `uvicorn app.main:app --host 0.0.0.0 --port $PORT`
4. Save and deploy.
