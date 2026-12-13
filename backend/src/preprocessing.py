
import joblib
import pandas as pd

from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BACKEND_DIR / "models"
FEATURE_DIR = BACKEND_DIR / "data" / "processed" / "features"

# Feature definitions
FEATURES = {
    "RFM": [
        "Recency",
        "Frequency",
        "Monetary"
    ],

    "Reduced": [
        "Recency",
        "Frequency",
        "Monetary",
        "Average_Purchase_Interval",
        "Purchase_Consistency",
        "Product_Diversity",
        "Average_Items_Per_Order"
    ]
}


def load_customer_data(dataset: str):

    if dataset not in FEATURES:
        raise ValueError("Dataset must be RFM or Reduced.")

    filename = (
        "rfm_features.csv"
        if dataset == "RFM"
        else "reduced_customer_features.csv"
    )

    df = pd.read_csv(FEATURE_DIR / filename)

    return df


def load_preprocessing_pipeline(dataset: str):

    filename = (
        "rfm_preprocessing_pipeline.pkl"
        if dataset == "RFM"
        else "reduced_preprocessing_pipeline.pkl"
    )

    return joblib.load(MODEL_DIR / filename)


def prepare_customer_data(dataset: str):

    df = load_customer_data(dataset)

    features = FEATURES[dataset]

    pipeline = load_preprocessing_pipeline(dataset)

    X = df[features].copy()

    X_scaled = pipeline.transform(X)

    return df, X_scaled
