
import joblib
import pandas as pd

from pathlib import Path
from sklearn.cluster import KMeans

from src.preprocessing import (
    prepare_customer_data,
    MODEL_DIR
)

PCA_MODELS = {
    "RFM": "rfm_pca_visualization.pkl",
    "Reduced": "reduced_pca_visualization.pkl"
}


def perform_segmentation(dataset: str, k: int):

    if dataset not in PCA_MODELS:
        raise ValueError("Dataset must be RFM or Reduced.")

    if not 2 <= k <= 10:
        raise ValueError("K must be between 2 and 10.")

    df, X_scaled = prepare_customer_data(dataset)

    # Fit K-Means using selected K
    model = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    labels = model.fit_predict(X_scaled)

    # Load saved PCA model for visualisation
    pca = joblib.load(
        MODEL_DIR / PCA_MODELS[dataset]
    )

    coordinates = pca.transform(X_scaled)

    results = pd.DataFrame({
        "CustomerID": df["CustomerID"],
        "PC1": coordinates[:, 0],
        "PC2": coordinates[:, 1],
        "Cluster": labels
    })

    return results, model, X_scaled
