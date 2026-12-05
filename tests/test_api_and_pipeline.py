import os
import sqlite3
import tempfile
import pytest
import pandas as pd
import numpy as np
from fastapi.testclient import TestClient
from sklearn.ensemble import RandomForestClassifier

from src.preprocessing.preprocess import (
    TitanicFeatureExtractor,
    get_column_transformer,
    build_pipeline,
    load_and_clean_data
)
from app.db import init_db, log_prediction, get_recent_predictions
from app.api import app


# ==========================================
# 1. Preprocessing Edge Cases & Unit Tests
# ==========================================

def test_title_mapping_and_rare_titles():
    # Construct a dummy dataset with various titles
    df_train = pd.DataFrame({
        "Name": [
            "Braund, Mr. Owen", "Allen, Mr. William", "Smith, Mr. John", "Doe, Mr. Jane",
            "Taylor, Mr. Bob", "Brown, Mr. Charlie", "Wilson, Mr. David", "Evans, Mr. Frank",
            "Thomas, Mr. George", "Roberts, Mr. Harry",  # 10 Mr -> count = 10
            "Cumings, Mrs. Florence", "Futrelle, Mrs. Lily", "Mme. Marie",  # Mme -> Mrs
            "Heikkinen, Miss. Laina", "Mlle. Marguerite", "Ms. Anna",  # Mlle/Ms -> Miss
            "Uruchurtu, Don. Manuel", "Rothes, Countess. Lucy"  # Rare titles (< 10)
        ],
        "Age": [22] * 18,
        "Fare": [10.0] * 18,
        "Ticket": [f"T{i}" for i in range(18)]
    })

    extractor = TitanicFeatureExtractor()
    extractor.fit(df_train)

    # Check that frequent titles learned only titles with count >= 10
    assert "Mr" in extractor.frequent_titles_
    assert "Don" not in extractor.frequent_titles_
    assert "Countess" not in extractor.frequent_titles_

    df_trans = extractor.transform(df_train)
    assert set(df_trans["Title"].unique()).issubset({"Mr", "Mrs", "Miss", "Rare"})

    # Test transform on unseen/rare title
    df_unseen = pd.DataFrame({
        "Name": ["Jonkheer. Jan", "Mme. Rose"],
        "Age": [40, 30],
        "Fare": [20.0, 50.0],
        "Ticket": ["A1", "A2"]
    })
    df_unseen_trans = extractor.transform(df_unseen)
    assert df_unseen_trans.loc[0, "Title"] == "Rare"
    # Mme -> Mrs, but Mrs count < 10 in train, so it's "Rare"
    assert df_unseen_trans.loc[1, "Title"] == "Rare"


def test_age_group_binning():
    df = pd.DataFrame({
        "Age": [5, 15, 30, 70, np.nan],
        "Fare": [10, 10, 10, 10, 10]
    })
    extractor = TitanicFeatureExtractor()
    extractor.fit(df)
    trans = extractor.transform(df)

    expected = ["Child", "Teen", "Adult", "Senior", np.nan]
    for exp, val in zip(expected, trans["AgeGroup"].tolist()):
        if pd.isna(exp):
            assert pd.isna(val)
        else:
            assert val == exp


def test_fare_per_person():
    df = pd.DataFrame({
        "Fare": [100.0, 50.0, np.nan],
        "Ticket": ["TICK1", "TICK1", "TICK2"]
    })
    extractor = TitanicFeatureExtractor()
    extractor.fit(df)
    trans = extractor.transform(df)

    # TICK1 appears 2 times, so FarePerPerson for row 0 is 100 / 2 = 50.0
    assert trans.loc[0, "FarePerPerson"] == 50.0
    assert trans.loc[1, "FarePerPerson"] == 25.0
    assert pd.isna(trans.loc[2, "FarePerPerson"])


def test_column_transformer_and_full_pipeline():
    X = pd.DataFrame({
        "Pclass": [1, 3, 2, 3],
        "Name": ["Braund, Mr. Owen", "Cumings, Mrs. Florence", "Heikkinen, Miss. Laina", "Uruchurtu, Don. Manuel"],
        "Sex": ["male", "female", "female", "male"],
        "Age": [22.0, np.nan, 26.0, 50.0],
        "SibSp": [1, 0, 0, 0],
        "Parch": [0, 0, 0, 0],
        "Ticket": ["A/5 21171", "PC 17599", "STON/O2", "113803"],
        "Fare": [7.25, 71.28, np.nan, 8.05],
        "Cabin": [None, "C85", None, None],
        "Embarked": ["S", "C", "S", None]
    })
    y = pd.Series([0, 1, 1, 0])

    pipeline = build_pipeline(RandomForestClassifier(n_estimators=10, random_state=42))
    pipeline.fit(X, y)

    preds = pipeline.predict(X)
    assert len(preds) == 4
    assert set(preds).issubset({0, 1})


# ==========================================
# 2. SQLite Helpers & Database Tests
# ==========================================

def test_sqlite_db_helpers():
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as tmp:
        db_path = tmp.name

    try:
        init_db(db_path)
        assert os.path.exists(db_path)

        input_data = {"Pclass": 1, "Sex": "female", "Age": 29.0}
        row_id = log_prediction(input_data=input_data, prediction=1, probability=0.92, db_path=db_path)
        assert row_id == 1

        records = get_recent_predictions(limit=10, db_path=db_path)
        assert len(records) == 1
        assert records[0]["id"] == 1
        assert records[0]["prediction"] == 1
        assert records[0]["probability"] == 0.92
        assert records[0]["input_data"]["Sex"] == "female"
    finally:
        if os.path.exists(db_path):
            os.remove(db_path)


# ==========================================
# 3. FastAPI Endpoints & SQLite Logging Tests
# ==========================================

def test_fastapi_endpoints(monkeypatch):
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as tmp_db:
        db_path = tmp_db.name

    monkeypatch.setenv("DB_PATH", db_path)
    init_db(db_path)

    # Train a dummy pipeline and set it on app.state.model
    X_dummy = pd.DataFrame({
        "Pclass": [3, 1],
        "Name": ["Braund, Mr. Owen", "Cumings, Mrs. Florence"],
        "Sex": ["male", "female"],
        "Age": [22.0, 38.0],
        "SibSp": [1, 1],
        "Parch": [0, 0],
        "Ticket": ["A1", "A2"],
        "Fare": [7.25, 71.28],
        "Cabin": [None, "C85"],
        "Embarked": ["S", "C"]
    })
    y_dummy = pd.Series([0, 1])

    pipeline = build_pipeline(RandomForestClassifier(n_estimators=10, random_state=42))
    pipeline.fit(X_dummy, y_dummy)

    client = TestClient(app)
    app.state.model = pipeline

    try:
        # Test /health
        res_health = client.get("/health")
        assert res_health.status_code == 200
        data_health = res_health.json()
        assert data_health["status"] == "ok"
        assert data_health["model_loaded"] is True

        # Test /predict
        payload = {
            "Pclass": 1,
            "Name": "Cumings, Mrs. John Bradley",
            "Sex": "female",
            "Age": 38.0,
            "SibSp": 1,
            "Parch": 0,
            "Ticket": "PC 17599",
            "Fare": 71.28,
            "Cabin": "C85",
            "Embarked": "C"
        }
        res_predict = client.post("/predict", json=payload)
        assert res_predict.status_code == 200
        data_pred = res_predict.json()
        assert "prediction" in data_pred
        assert "probability" in data_pred
        assert "survived" in data_pred

        # Test /predictions retrieval
        res_history = client.get("/predictions?limit=10")
        assert res_history.status_code == 200
        data_hist = res_history.json()
        assert data_hist["count"] >= 1
        assert len(data_hist["predictions"]) >= 1
        logged_item = data_hist["predictions"][0]
        assert logged_item["input_data"]["Sex"] == "female"
        assert logged_item["prediction"] == data_pred["prediction"]

    finally:
        if os.path.exists(db_path):
            os.remove(db_path)
