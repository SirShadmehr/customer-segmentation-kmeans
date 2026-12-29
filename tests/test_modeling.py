import numpy as np
import pandas as pd
import pytest
from customer_segmentation.modeling import FEATURES, evaluate_k, fit_segmentation, load_customers_from_frame

def sample():
    rng = np.random.default_rng(42)
    a = rng.normal([25, 20], [2, 3], size=(20, 2))
    b = rng.normal([75, 80], [3, 2], size=(20, 2))
    return pd.DataFrame(a.tolist() + b.tolist(), columns=FEATURES)

def test_fit_returns_assignments_and_metrics():
    result, summary, scores, scaler, model, centers, meta = fit_segmentation(sample(), n_clusters=2)
    assert len(result) == 40
    assert result["Cluster"].nunique() == 2
    assert summary["customer_count"].sum() == 40
    assert 0 <= meta["silhouette"] <= 1
    assert set(scores.columns) == {"k", "inertia", "silhouette"}

def test_missing_rows_are_removed_and_bad_schema_rejected():
    frame = sample()
    frame.loc[0, FEATURES[0]] = np.nan
    assert len(load_customers_from_frame(frame)) == 39
    with pytest.raises(ValueError):
        load_customers_from_frame(pd.DataFrame({"x": [1, 2, 3]}))

def test_k_validation():
    with pytest.raises(ValueError):
        evaluate_k(np.array([[1, 2], [2, 3]]))
