"""Reusable K-Means customer segmentation workflow."""
from __future__ import annotations

from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

FEATURES = ["Annual Income (k$)", "Spending Score (1-100)"]


def load_customers(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found: {path}")
    frame = pd.read_csv(path)
    missing = sorted(set(FEATURES) - set(frame.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    values = frame[FEATURES].apply(pd.to_numeric, errors="coerce")
    if values.isna().any().any() or not np.isfinite(values.to_numpy()).all():
        raise ValueError("Clustering features must be finite numeric values without missing data.")
    if len(frame) < 3:
        raise ValueError("At least 3 customer rows are required.")
    if (values.nunique() < 2).any():
        raise ValueError("Each clustering feature must contain at least two distinct values.")
    return frame.copy()


def evaluate_k(values: np.ndarray, k_values=range(2, 11), random_state: int = 42) -> pd.DataFrame:
    rows = []
    n = len(values)
    for k in k_values:
        if not 2 <= int(k) < n:
            continue
        model = KMeans(n_clusters=int(k), random_state=random_state, n_init=20)
        labels = model.fit_predict(values)
        rows.append({"k": int(k), "inertia": float(model.inertia_),
                     "silhouette": float(silhouette_score(values, labels))})
    if not rows:
        raise ValueError("No valid k values: each k must be between 2 and n_samples - 1.")
    return pd.DataFrame(rows)


def fit_segmentation(frame: pd.DataFrame, n_clusters: int | None = None, random_state: int = 42):
    clean = load_customers_from_frame(frame)
    scaler = StandardScaler()
    scaled = scaler.fit_transform(clean[FEATURES])
    scores = evaluate_k(scaled, random_state=random_state)
    chosen_k = int(scores.loc[scores["silhouette"].idxmax(), "k"]) if n_clusters is None else int(n_clusters)
    if not 2 <= chosen_k < len(clean):
        raise ValueError("n_clusters must be between 2 and n_samples - 1.")
    model = KMeans(n_clusters=chosen_k, random_state=random_state, n_init=20)
    labels = model.fit_predict(scaled)
    result = clean.copy()
    result["Cluster"] = labels
    centers = pd.DataFrame(scaler.inverse_transform(model.cluster_centers_), columns=FEATURES)
    summary = result.groupby("Cluster").agg(
        customer_count=("Cluster", "size"),
        average_income=(FEATURES[0], "mean"),
        average_spending=(FEATURES[1], "mean"),
    ).round(2).reset_index()
    metadata = {"n_clusters": chosen_k, "silhouette": float(silhouette_score(scaled, labels)),
                "random_state": random_state, "features": FEATURES}
    return result, summary, scores, scaler, model, centers, metadata


def load_customers_from_frame(frame: pd.DataFrame) -> pd.DataFrame:
    missing = sorted(set(FEATURES) - set(frame.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    clean = frame.copy()
    clean[FEATURES] = clean[FEATURES].apply(pd.to_numeric, errors="coerce")
    clean = clean.dropna(subset=FEATURES).reset_index(drop=True)
    if len(clean) < 3 or not np.isfinite(clean[FEATURES].to_numpy()).all():
        raise ValueError("At least 3 rows with finite clustering features are required.")
    return clean


def save_artifacts(output_dir, scaler, model, summary, scores, metadata):
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    joblib.dump({"scaler": scaler, "model": model, "features": FEATURES}, output / "kmeans_bundle.joblib")
    summary.to_csv(output / "cluster_summary.csv", index=False)
    scores.to_csv(output / "k_selection_metrics.csv", index=False)
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
