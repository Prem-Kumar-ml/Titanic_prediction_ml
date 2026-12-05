import os
import json
import sqlite3
from datetime import datetime, timezone
from typing import List, Dict, Any, Optional

DEFAULT_DB_PATH = "predictions.db"


def get_db_path(db_path: Optional[str] = None) -> str:
    if db_path is not None:
        return db_path
    return os.environ.get("DB_PATH", DEFAULT_DB_PATH)


def init_db(db_path: Optional[str] = None) -> None:
    path = get_db_path(db_path)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True) if os.path.dirname(path) else None

    conn = sqlite3.connect(path)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            input_data TEXT NOT NULL,
            prediction INTEGER NOT NULL,
            probability REAL
        )
    """)
    conn.commit()
    conn.close()


def log_prediction(
    input_data: Dict[str, Any],
    prediction: int,
    probability: Optional[float] = None,
    db_path: Optional[str] = None
) -> int:
    path = get_db_path(db_path)
    conn = sqlite3.connect(path)
    cursor = conn.cursor()

    timestamp = datetime.now(timezone.utc).isoformat()
    input_data_json = json.dumps(input_data)

    cursor.execute("""
        INSERT INTO predictions (timestamp, input_data, prediction, probability)
        VALUES (?, ?, ?, ?)
    """, (timestamp, input_data_json, int(prediction), float(probability) if probability is not None else None))

    conn.commit()
    row_id = cursor.lastrowid
    conn.close()
    return row_id


def get_recent_predictions(limit: int = 10, db_path: Optional[str] = None) -> List[Dict[str, Any]]:
    path = get_db_path(db_path)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()

    cursor.execute("""
        SELECT id, timestamp, input_data, prediction, probability
        FROM predictions
        ORDER BY id DESC
        LIMIT ?
    """, (limit,))

    rows = cursor.fetchall()
    conn.close()

    results = []
    for row in rows:
        results.append({
            "id": row["id"],
            "timestamp": row["timestamp"],
            "input_data": json.loads(row["input_data"]) if row["input_data"] else {},
            "prediction": row["prediction"],
            "probability": row["probability"]
        })
    return results
