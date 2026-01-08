"""
NASA Asteroid Hazard Prediction Pipeline
Author: Hiemal Rana
Description: End-to-end ML pipeline for predicting potentially hazardous asteroids
"""

import argparse
import os
import json

import numpy as np
import pandas as pd

from src.utils import ensure_dir
from src.data_loader import load_dataset, validate_and_clean, save_mapping
from src.eda import class_imbalance, feature_distributions, correlations, hazard_relationships
from src.features import engineer_features
from src.models import get_models
from src.evaluation import evaluate_models
from src.explain import explain_model
from src.viz import dimensionality_reduction


def main():
    parser = argparse.ArgumentParser(description="Asteroid Hazard Prediction Pipeline")
    parser.add_argument("--data", type=str, required=True, help="Path to Kaggle/NASA NEO CSV file")
    parser.add_argument("--reports", type=str, default="reports", help="Directory to save figures and metrics")
    args = parser.parse_args()

    ensure_dir(args.reports)
    ensure_dir(os.path.join(args.reports, "figures"))

    df = load_dataset(args.data)
    df_clean, mapping = validate_and_clean(df)
    save_mapping(mapping, os.path.join(args.reports, "column_mapping.json"))
    label_col = mapping["hazardous"]

    pos, neg, pos_ratio = class_imbalance(df_clean, label_col, os.path.join(args.reports, "figures"))
    feature_distributions(df_clean, mapping, os.path.join(args.reports, "figures"))
    correlations(df_clean, mapping, os.path.join(args.reports, "figures"))
    hazard_relationships(df_clean, mapping, label_col, os.path.join(args.reports, "figures"))

    X, y = engineer_features(df_clean, mapping)

    neg_count = int((y == 0).sum())
    pos_count = int((y == 1).sum())
    scale_pos_weight = (neg_count / max(pos_count, 1)) if pos_count > 0 else 1.0
    models = get_models(pos_weight=scale_pos_weight)

    results, best_model_name, best_model = evaluate_models(
        X,
        y,
        models,
        reports_dir=args.reports,
        figures_dir=os.path.join(args.reports, "figures"),
        n_splits=5,
    )

    explain_model(best_model, X, os.path.join(args.reports, "figures"), sample_idx=0)

    dimensionality_reduction(X, y, os.path.join(args.reports, "figures"))

    summary = {
        "class_counts": {"hazardous": int(pos_count), "non_hazardous": int(neg_count), "positive_ratio": float(pos_ratio)},
        "best_model": best_model_name,
        "cv_results": [r.__dict__ for r in results],
    }
    with open(os.path.join(args.reports, "metrics_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(f"Done. Best model: {best_model_name}")
    print(f"Reports saved to: {args.reports}")


if __name__ == "__main__":
    main()