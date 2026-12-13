
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Dict

from src.preprocessing import FEATURES, load_customer_data
from src.segmentation import perform_segmentation
from src.evaluation import (
    evaluate_clusters,
    generate_cluster_profile,
    generate_cluster_distribution
)


app = FastAPI(
    title="Customer Segmentation API",
    description="API for interactive customer segmentation using K-Means.",
    version="1.0.0"
)


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"]
)


# --------------------------------
# PYDANTIC RESPONSE MODELS
# --------------------------------

class CustomerResult(BaseModel):
    CustomerID: int
    PC1: float
    PC2: float
    Cluster: int


class EvaluationMetrics(BaseModel):
    silhouette_score: float
    davies_bouldin_score: float
    calinski_harabasz_score: float


class ClusterDistribution(BaseModel):
    cluster: int
    customers: int
    percentage: float


class ClusterStatistics(BaseModel):
    mean: float
    median: float
    count: int


class SegmentationResponse(BaseModel):
    dataset: str
    k: int
    metrics: EvaluationMetrics
    customers: List[CustomerResult]
    cluster_distribution: List[ClusterDistribution]
    cluster_profile: Dict[str, Dict[str, ClusterStatistics]]


# --------------------------------
# API ENDPOINTS
# --------------------------------

@app.get("/")
def home():
    return {
        "message": "Customer Segmentation API is running."
    }


@app.get("/datasets")
def get_datasets():
    return {
        "available_datasets": list(FEATURES.keys())
    }


@app.get("/segment", response_model=SegmentationResponse)
def segment_customers(
    dataset: str = "RFM",
    k: int = 4
):

    try:

        if dataset not in FEATURES:
            raise ValueError("Dataset must be RFM or Reduced.")

        if not 2 <= k <= 10:
            raise ValueError("K must be between 2 and 10.")

        # Perform segmentation
        results, model, X_scaled = perform_segmentation(
            dataset,
            k
        )

        labels = results["Cluster"].values

        # Evaluate clustering
        metrics = evaluate_clusters(
            X_scaled,
            labels
        )

        # Load original customer features
        features = FEATURES[dataset]
        original_df = load_customer_data(dataset)

        # Generate cluster profiles
        profile = generate_cluster_profile(
            original_df,
            labels,
            features
        )

        # Correctly convert MultiIndex profile into dictionaries
        profile_dict = {}

        for cluster in profile.index:

            profile_dict[str(cluster)] = {}

            for feature in features:

                profile_dict[str(cluster)][feature] = {
                    "mean": float(profile.loc[cluster, (feature, "mean")]),
                    "median": float(profile.loc[cluster, (feature, "median")]),
                    "count": int(profile.loc[cluster, (feature, "count")])
                }

        # Generate cluster distribution
        distribution = generate_cluster_distribution(labels)

        distribution_dict = [
            {
                "cluster": int(cluster),
                "customers": int(row["customers"]),
                "percentage": float(row["percentage"])
            }
            for cluster, row in distribution.iterrows()
        ]

        return {
            "dataset": dataset,
            "k": k,
            "metrics": metrics,
            "customers": results.to_dict(orient="records"),
            "cluster_distribution": distribution_dict,
            "cluster_profile": profile_dict
        }

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=str(error)
        )
