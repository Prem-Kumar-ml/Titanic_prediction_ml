import os
import joblib
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, classification_report
from src.preprocessing.preprocess import load_and_clean_data


def evaluate_model(model_path: str = "models/model.joblib", data_path: str = "data/h.csv"):
    """
    Evaluates saved model on dataset.
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found at {model_path}. Please train model first.")

    pipeline = joblib.load(model_path)
    X, y = load_and_clean_data(data_path)

    y_pred = pipeline.predict(X)
    y_prob = pipeline.predict_proba(X)[:, 1] if hasattr(pipeline, "predict_proba") else None

    acc = accuracy_score(y, y_pred)
    prec = precision_score(y, y_pred)
    rec = recall_score(y, y_pred)
    f1 = f1_score(y, y_pred)
    auc = roc_auc_score(y, y_prob) if y_prob is not None else None

    print(f"=== Model Evaluation Report ({data_path}) ===")
    print(f"Accuracy:  {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall:    {rec:.4f}")
    print(f"F1 Score:  {f1:.4f}")
    if auc is not None:
        print(f"ROC AUC:   {auc:.4f}")
    print("\nClassification Report:\n", classification_report(y, y_pred))

    return {
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1_score": f1,
        "roc_auc": auc
    }


if __name__ == "__main__":
    evaluate_model()
