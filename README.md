# Titanic Survival Prediction Pipeline

A complete ML pipeline for predicting Titanic passenger survival with feature engineering, model training, FastAPI serving, and SQLite prediction logging.

## Features

- **Custom Scikit-Learn Transformer** (`TitanicFeatureExtractor`) — Feature engineering with zero data leakage
- **ColumnTransformer Pipeline** — Numeric (median impute + scaling) + Categorical (mode impute + OneHot)
- **FastAPI Service** — `/predict`, `/predictions`, `/health` endpoints with auto-docs
- **SQLite Logging** — Every prediction logged with timestamp, input, prediction, probability
- **CLI** — Train and evaluate via `python -m src.main`
- **Comprehensive Tests** — Unit, integration, and API tests with pytest

## Project Structure

```
practice/
├── data/h.csv                    # Titanic dataset
├── src/
│   ├── preprocessing/preprocess.py   # Core pipeline (TitanicFeatureExtractor, ColumnTransformer)
│   ├── train.py                      # Training script
│   ├── evaluate.py                   # Evaluation script
│   └── main.py                       # CLI entry point
├── app/
│   ├── db.py                         # SQLite helpers (init_db, log_prediction, get_recent_predictions)
│   └── api.py                        # FastAPI app with lifespan model loading
├── tests/test_api_and_pipeline.py    # Pytest suite
├── notebook.ipynb                    # EDA notebook
├── requirements.txt
├── pyproject.toml
└── .gitignore
```

## Quick Start

### 1. Install Dependencies

```bash
uv sync
# or: uv pip install -r requirements.txt
```

### 2. Train Model

```bash
uv run python -m src.main train
# Output: models/model.joblib
```

### 3. Evaluate Model

```bash
uv run python -m src.main evaluate
```

### 4. Run Tests

```bash
uv run pytest tests/test_api_and_pipeline.py -v
```

### 5. Start API Server

```bash
uv run uvicorn app.api:app --reload --host 0.0.0.0 --port 8000
```

Open in browser:
- **Swagger UI**: http://127.0.0.1:8000/docs
- **Health**: http://127.0.0.1:8000/health
- **Predictions Log**: http://127.0.0.1:8000/predictions

## API Usage

### Predict Survival

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "Pclass": 1,
    "Name": "Cumings, Mrs. John Bradley (Florence Briggs Thayer)",
    "Sex": "female",
    "Age": 38,
    "SibSp": 1,
    "Parch": 0,
    "Ticket": "PC 17599",
    "Fare": 71.2833,
    "Cabin": "C85",
    "Embarked": "C"
  }'
```

Response:
```json
{
  "prediction": 1,
  "probability": 0.92,
  "survived": true
}
```

### Get Recent Predictions

```bash
curl http://127.0.0.1:8000/predictions?limit=10
```

## Feature Engineering (No Data Leakage)

| Feature | Description |
|---------|-------------|
| **Title** | Extracted from `Name` (regex `([A-Za-z]+)\.`), mapped: `Mme→Mrs`, `Mlle/Ms→Miss`, rare (<10 count in train) → `Rare` |
| **AgeGroup** | Binned: Child (0-12), Teen (12-18), Adult (18-60), Senior (60+) |
| **FarePerPerson** | `Fare / TicketGroupSize` (TicketGroupSize from `Ticket` value_counts, fallback: `SibSp + Parch + 1`) |

**Leakage Prevention**: `TitanicFeatureExtractor.fit()` learns frequent titles only on training data; `transform()` applies stored mapping to test/inference data.

## Configuration

Environment variables:

| Variable | Default | Description |
|----------|---------|-------------|
| `MODEL_PATH` | `models/model.joblib` | Path to trained model bundle |
| `DB_PATH` | `predictions.db` | SQLite database path |

## Model Performance

| Metric | Value |
|--------|-------|
| Test Accuracy | ~0.79 |
| Test F1 Score | ~0.72 |
| CV Accuracy (5-fold) | ~0.80 ± 0.03 |

## Development

### Run Notebook

```bash
uv run jupyter notebook notebook.ipynb
```

### Add New Tests

Edit `tests/test_api_and_pipeline.py` — uses temp DB via `monkeypatch` for isolation.

## License

MIT