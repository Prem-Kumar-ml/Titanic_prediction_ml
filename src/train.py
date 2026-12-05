import os
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, classification_report
from src.preprocessing.preprocess import load_and_clean_data, build_pipeline


def train_model(data_path: str = "data/h.csv", model_output_path: str = "models/model.joblib"):
    """
    Trains the Titanic prediction pipeline and saves the model bundle.
    """
    print(f"Loading data from {data_path}...")
    X, y = load_and_clean_data(data_path)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print("Building pipeline...")
    pipeline = build_pipeline()

    print("Fitting model...")
    pipeline.fit(X_train, y_train)

    print("Evaluating on test set...")
    y_pred = pipeline.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    print(f"Test Accuracy: {acc:.4f}")
    print(f"Test F1 Score: {f1:.4f}")
    print("\nClassification Report:\n", classification_report(y_test, y_pred))

    os.makedirs(os.path.dirname(os.path.abspath(model_output_path)), exist_ok=True)
    joblib.dump(pipeline, model_output_path)
    print(f"Model successfully saved to {model_output_path}")

    return pipeline, {"accuracy": acc, "f1_score": f1}


if __name__ == "__main__":
    train_model()
