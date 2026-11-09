# Mall Customers Segmentation

An end-to-end **unsupervised machine learning project** that groups mall customers based on annual income and spending score using the K-Means clustering algorithm.

The project demonstrates a reproducible scikit-learn workflow with exploratory data analysis, feature scaling, cluster-count comparison, silhouette evaluation, customer segment profiling, and model persistence.

## Project workflow

1. Inspect and validate the dataset.
2. Explore customer demographics and feature distributions.
3. Select annual income and spending score as clustering features.
4. Standardize numerical features using `StandardScaler`.
5. Compare candidate cluster counts using the Elbow Method and Silhouette Score.
6. Fit the final K-Means model.
7. Visualize clusters and centroids in the original feature scale.
8. Summarize customer segment profiles.
9. Save the fitted scaler, clustering model, and metadata.

## Repository structure

```text
customer-segmentation-kmeans/
├── data/
│   └── Mall_Customers.csv
├── models/
│   └── .gitkeep
├── notebooks/
│   └── Mall_Customers.ipynb
├── .gitignore
├── requirements.txt
└── README.md
```

The dataset and generated model files are not committed to this repository.

## Getting started

### 1. Clone the repository

```bash
git clone https://github.com/SirShadmehr/customer-segmentation-kmeans.git
cd customer-segmentation-kmeans
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it:

**macOS / Linux**
```bash
source .venv/bin/activate
```

**Windows PowerShell**
```powershell
.venv\\Scripts\\Activate.ps1
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Add the dataset

Place the CSV file at:

```text
data/Mall_Customers.csv
```

The notebook expects these columns:

- `CustomerID`
- `Gender`
- `Age`
- `Annual Income (k$)`
- `Spending Score (1-100)`

The dataset is not included. Obtain it from a trusted source and follow its terms of use and redistribution.

### 5. Run the notebook

```bash
jupyter notebook
```

From the repository root, open `notebooks/Mall_Customers.ipynb` and run the cells from top to bottom.

## Model and evaluation

| Component | Approach |
|---|---|
| Algorithm | K-Means Clustering |
| Features | Annual Income and Spending Score |
| Scaling | StandardScaler |
| Cluster selection | Elbow Method and Silhouette Score |
| Visualization | Cluster scatter plot and centroids |
| Interpretation | Customer segment profiles |
| Persistence | Joblib model bundle and JSON metadata |

The notebook uses the best Silhouette Score among the tested candidate values as a reproducible starting point. Review the Elbow plot and business interpretability before finalizing the number of clusters.

## Business interpretation

The resulting groups can support hypotheses for customer retention, personalized promotions, loyalty programs, and premium experiences. These are not causal conclusions; validate marketing decisions with controlled experiments and additional customer behavior data.

## Limitations and responsible use

- The model uses only two features and may miss patterns present in richer customer behavior data.
- K-Means favors compact, distance-based clusters and can be sensitive to outliers and initialization.
- Cluster IDs are arbitrary; interpret them using their feature profiles rather than their numeric labels.
- Silhouette Score is one diagnostic and should not be treated as the only criterion for selecting K.
- Customer segmentation should be used responsibly and should not be treated as a definitive judgment about an individual.

## Future improvements

- Compare K-Means with DBSCAN, Gaussian Mixture Models, and hierarchical clustering.
- Add purchase frequency, recency, and product-category features if available.
- Test cluster stability across random seeds.
- Build a reusable prediction/assignment script or lightweight dashboard.
- Validate marketing hypotheses with campaign experiments.

## Author

**SirShadmehr**  
GitHub: [@SirShadmehr](https://github.com/SirShadmehr)

---

If you find this project useful, feel free to star the repository.
