
import pandas as pd

from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score
)


def evaluate_clusters(X, labels):

    return {
        "silhouette_score": float(
            silhouette_score(X, labels)
        ),
        "davies_bouldin_score": float(
            davies_bouldin_score(X, labels)
        ),
        "calinski_harabasz_score": float(
            calinski_harabasz_score(X, labels)
        )
    }


def generate_cluster_profile(df, labels, features):

    profile_data = df[features].copy()

    profile_data["Cluster"] = labels

    profile = profile_data.groupby("Cluster").agg(
        ["mean", "median", "count"]
    )

    return profile


def generate_cluster_distribution(labels):

    distribution = pd.Series(labels).value_counts().sort_index()

    result = pd.DataFrame({
        "customers": distribution,
        "percentage": distribution / len(labels) * 100
    })

    result.index.name = "cluster"

    return result
