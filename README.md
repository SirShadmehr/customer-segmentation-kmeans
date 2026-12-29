# Customer Segmentation with K-Means

A reusable, command-line-ready unsupervised ML project that segments mall customers by annual income and spending score.

## What this repository demonstrates
- Input validation and reproducible preprocessing with `StandardScaler`.
- K-Means model selection using inertia and silhouette score over candidate values of k.
- Optional fixed k for business-led experiments, with a documented metric either way.
- Customer-level assignments, cluster profiles, model bundle, and JSON metadata.
- Automated tests and GitHub Actions CI.

## Quick start
```bash
git clone https://github.com/SirShadmehr/customer-segmentation-kmeans.git
cd customer-segmentation-kmeans
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]"
```

Download the Mall Customers dataset from a source whose terms permit your use, then place it at `data/Mall_Customers.csv`. The raw dataset is intentionally not committed.

Train with silhouette-based k selection:
```bash
customer-segmentation-train --data data/Mall_Customers.csv --output artifacts
```

Or specify a business-selected number of clusters:
```bash
customer-segmentation-train --clusters 5
```

## Outputs
- `artifacts/customer_segments.csv`: customer rows with cluster assignments.
- `artifacts/cluster_summary.csv`: cluster sizes and average income/spending.
- `artifacts/k_selection_metrics.csv`: inertia and silhouette for candidate k.
- `artifacts/kmeans_bundle.joblib`: fitted scaler, model, and feature list.
- `artifacts/metadata.json`: reproducibility metadata.

## Methodology and caveats
Only annual income and spending score are used for clustering; identifiers and demographic columns are not model features. The scaler is fitted on the dataset used for this unsupervised analysis. Silhouette is a diagnostic, not proof that segments are commercially meaningful. Compare it with the elbow curve, segment sizes, stability, and business context. K-Means is sensitive to outliers, scaling, initialization, and k. Cluster IDs are arbitrary and must be interpreted from their profiles.

## Development
```bash
pytest -q
```
The test suite uses generated synthetic data; it does not require the external CSV.

## License
Add a license if you intend to grant reuse permissions. Dataset rights are separate from code rights.
