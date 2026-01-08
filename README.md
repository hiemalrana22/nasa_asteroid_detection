# Asteroid Hazard Prediction (NEO)

**Author:** Hiemal Rana  
**Project:** NASA Near-Earth Object Hazard Classification

I built a scientifically grounded machine learning pipeline that predicts whether a Near-Earth Object (NEO) is potentially hazardous (binary classification) using NASA/Kaggle data. The project emphasizes scientific rigor, ML best practices, and interpretability, and is set up for end-to-end reproducibility.

## Problem Statement
Predict the `hazardous` status of an asteroid using its physical and orbital properties (e.g., diameter, approach velocity, miss distance). This is a safety-critical problem where recall is prioritized (minimizing false negatives, i.e., missing hazardous asteroids).

## Dataset
- Source: Kaggle NEO dataset, originally compiled from NASA NEO data.
- Typical fields include: estimated diameter (km), relative velocity (km/s), miss distance (km), absolute magnitude `H`, orbiting body, and hazardous flag.
- I implemented robust column detection to handle common schema variations (e.g., `Hazardous`, `is_potentially_hazardous_asteroid`, `relative_velocity(km per sec)`).

Kaggle dataset: https://www.kaggle.com/datasets/sakhawat18/asteroid-dataset

## Approach
- Data validation and cleaning:
  - Flexible column detection with slugified synonyms.
  - Type coercion (numeric parsing, boolean mapping), missing value imputation.
- Exploratory Data Analysis:
  - Class imbalance plots; feature distributions; correlation heatmaps.
  - Hazard relationships (size vs velocity, distance).
- Feature Engineering (physics-inspired):
  - Mean diameter (km) from min/max.
  - Velocity-to-diameter ratio.
  - Kinetic energy proxy: `0.5 * density * volume * v^2` (density assumed ~3000 kg/m³; proxy only).
  - Normalized miss distance (miss distance divided by diameter).
  - Log-transforms for scale robustness.
- Modeling:
  - Baseline Logistic Regression with `class_weight='balanced'`.
  - Random Forest with class weight.
  - XGBoost (`scale_pos_weight=neg/pos`) for class imbalance handling.
  - Stratified 5-fold CV; StandardScaler in pipeline for stability.
- Evaluation:
  - ROC-AUC, PR-AUC, Precision, Recall, F1 (per fold, averaged).
  - Threshold tuning prioritizing recall subject to precision floor.
  - PR curve plots saved under `reports/figures`.
- Explainability:
  - SHAP global importance (bar + beeswarm) and local waterfall for sample asteroid.
- Visualization:
  - PCA and UMAP 2D cluster plots to assess separability.

## Results
- The pipeline writes `cv_metrics.csv` and `metrics_summary.json` to `reports/`.
- `metrics_summary.json` includes class counts, best model, and averaged metrics.
- PR and ROC curves are saved as figures; SHAP global/local plots and PCA/UMAP cluster visualizations are also saved under `reports/figures`.

Note: Results depend on the exact dataset instance and its class balance. The threshold tuning is configured to emphasize recall for hazardous objects while maintaining reasonable precision.

## Scientific Insights
- Larger asteroids with higher velocities tend to produce larger kinetic energy proxies, which often correlate with hazard classifications.
- Miss distance relative to asteroid size (normalized miss distance) provides additional context beyond raw miss distance.
- Absolute magnitude `H` offers a photometric proxy for size/brightness; combining with diameter improves predictive power.
- Clusters seen in PCA/UMAP often align with size-velocity regimes, offering intuition for model decision boundaries.

## Limitations and Future Work
- Kinetic energy is a proxy that assumes uniform density; real asteroids vary by composition and porosity.
- Per-approach dynamics (e.g., encounter geometry, epoch) are not modeled here; adding more orbital elements (e, i, q) would likely improve performance.
- Temporal trends and observational biases could be studied via time-series approaches.
- Calibrated probability estimates and cost-sensitive optimization could further align thresholds to operational targets.
- Extend comparisons to LightGBM and calibrated SVM; add Optuna-based tuning if warranted.

## How to Run
1) Install dependencies:
```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
```

2) Download the Kaggle CSV and place it at `data/asteroids.csv` (or any path).

3) Run the pipeline:
```bash
python3 pipeline.py --data data/asteroids.csv --reports reports
```

4) Check outputs:
- `reports/metrics_summary.json` and `reports/cv_metrics.csv`
- Figures under `reports/figures/*`:
  - `class_distribution.png`, `dist_*.png`, `correlation_heatmap.png`
  - `hazard_*_vs_*.png`, `roc_curve_*.png`, `pr_curve_*.png`
  - `shap_global_importance.png`, `shap_beeswarm.png`, `shap_local_waterfall_0.png`
  - `pca_clusters.png`, `umap_clusters.png`

## Reproducibility Notes
- Random seeds set where applicable (RF/XGB/PCA/UMAP).
- StandardScaler used to stabilize model training and distance-based projections.
- Class imbalance handled via `class_weight`/`scale_pos_weight` and threshold tuning.

---
This repository is intentionally focused on scientific rigor and interpretability for safety-relevant classification. The pipeline is modular and resume-ready for MAANG data science internships, demonstrating best practices across EDA, feature engineering, modeling, evaluation, explainability, and visualization.