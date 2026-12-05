import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline


class TitanicFeatureExtractor(BaseEstimator, TransformerMixin):
    """
    Custom Scikit-Learn Transformer for Titanic feature engineering.
    Prevents data leakage by determining frequent titles on train set during fit().
    """
    def __init__(self):
        self.frequent_titles_ = None

    def fit(self, X, y=None):
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X)

        if "Name" in X.columns:
            titles = X["Name"].astype(str).str.extract(r" ([A-Za-z]+)\.", expand=False)
            titles = titles.replace({"Mme": "Mrs", "Mlle": "Miss", "Ms": "Miss"})
            counts = titles.value_counts()
            self.frequent_titles_ = set(counts[counts >= 10].index)
        else:
            self.frequent_titles_ = {"Mr", "Mrs", "Miss", "Master"}
        return self

    def transform(self, X):
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X)
        X_out = X.copy()

        # 1. Title mapping
        if "Name" in X_out.columns:
            titles = X_out["Name"].astype(str).str.extract(r" ([A-Za-z]+)\.", expand=False)
            titles = titles.replace({"Mme": "Mrs", "Mlle": "Miss", "Ms": "Miss"})
            if self.frequent_titles_ is not None:
                titles = titles.apply(lambda t: t if t in self.frequent_titles_ else "Rare")
            else:
                titles = titles.fillna("Rare")
            X_out["Title"] = titles
        else:
            if "Title" not in X_out.columns:
                X_out["Title"] = "Rare"

        # 2. AgeGroup
        if "Age" in X_out.columns:
            age_series = pd.to_numeric(X_out["Age"], errors="coerce")
            X_out["AgeGroup"] = pd.cut(
                age_series,
                bins=[0, 12, 18, 60, 100],
                labels=["Child", "Teen", "Adult", "Senior"]
            ).astype(str).replace("nan", np.nan)
        else:
            X_out["AgeGroup"] = np.nan

        # 3. FarePerPerson
        if "Fare" in X_out.columns:
            fare_series = pd.to_numeric(X_out["Fare"], errors="coerce")
            if "Ticket" in X_out.columns:
                ticket_counts = X_out["Ticket"].map(X_out["Ticket"].value_counts()).fillna(1)
            elif "SibSp" in X_out.columns and "Parch" in X_out.columns:
                sibsp = pd.to_numeric(X_out["SibSp"], errors="coerce").fillna(0)
                parch = pd.to_numeric(X_out["Parch"], errors="coerce").fillna(0)
                ticket_counts = sibsp + parch + 1
            else:
                ticket_counts = 1
            # Avoid division by zero
            if hasattr(ticket_counts, 'replace'):
                ticket_counts = ticket_counts.replace(0, 1)
            elif ticket_counts == 0:
                ticket_counts = 1
            X_out["FarePerPerson"] = fare_series / ticket_counts
        else:
            X_out["FarePerPerson"] = np.nan

        return X_out


def get_column_transformer():
    """
    Builds and returns ColumnTransformer for numeric and categorical features.
    """
    num_features = ["Pclass", "Age", "SibSp", "Parch", "Fare", "FarePerPerson"]
    cat_features = ["Sex", "Embarked", "Title", "AgeGroup"]

    num_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    cat_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", num_pipeline, num_features),
            ("cat", cat_pipeline, cat_features)
        ]
    )
    return preprocessor


def build_pipeline(model=None):
    """
    Builds full Scikit-Learn Pipeline combining feature engineering, preprocessing, and classifier.
    """
    if model is None:
        from sklearn.ensemble import RandomForestClassifier
        model = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)

    pipeline = Pipeline([
        ("feature_engineering", TitanicFeatureExtractor()),
        ("preprocessor", get_column_transformer()),
        ("classifier", model)
    ])
    return pipeline


def load_and_clean_data(file_path: str):
    """
    Loads data from file_path, drops duplicates, splits into features X and target y.
    """
    df = pd.read_csv(file_path)
    df = df.drop_duplicates().reset_index(drop=True)
    
    if "Survived" in df.columns:
        X = df.drop(columns=["Survived"])
        y = df["Survived"]
        return X, y
    return df, None
