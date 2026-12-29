from __future__ import annotations
import argparse
from pathlib import Path
from .modeling import load_customers, fit_segmentation, save_artifacts

def main():
    parser = argparse.ArgumentParser(description="Train and evaluate a K-Means customer segmentation model.")
    parser.add_argument("--data", default="data/Mall_Customers.csv")
    parser.add_argument("--output", default="artifacts")
    parser.add_argument("--clusters", type=int, default=None, help="Optional fixed number of clusters; default selects by silhouette.")
    args = parser.parse_args()
    frame = load_customers(args.data)
    segmented, summary, scores, scaler, model, centers, metadata = fit_segmentation(frame, args.clusters)
    save_artifacts(args.output, scaler, model, summary, scores, metadata)
    segmented.to_csv(Path(args.output) / "customer_segments.csv", index=False)
    print(f"Trained KMeans with k={metadata['n_clusters']} | silhouette={metadata['silhouette']:.3f}")
    print(summary.to_string(index=False))

if __name__ == "__main__":
    main()
