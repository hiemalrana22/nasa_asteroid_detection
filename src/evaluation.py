import os
from dataclasses import dataclass
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    roc_auc_score,
    precision_recall_curve,
    auc,
    precision_score,
    recall_score,
    f1_score,
    RocCurveDisplay,
    PrecisionRecallDisplay,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from src.utils import ensure_dir


@dataclass
class CVResult:
    name: str
    roc_auc_mean: float
    pr_auc_mean: float
    precision_mean: float
    recall_mean: float
    f1_mean: float
    best_threshold: float


def _tune_threshold(y_true: np.ndarray, y_proba: np.ndarray) -> float:
    precision, recall, thresholds = precision_recall_curve(y_true, y_proba)
    # Use indices aligned with thresholds (precision/recall are length thresholds+1)
    valid = np.where(precision[:-1] >= 0.30)[0]
    if len(valid) > 0:
        best_i = valid[np.argmax(recall[valid])]
        return thresholds[best_i]
    f1s = (2 * precision[:-1] * recall[:-1]) / (precision[:-1] + recall[:-1] + 1e-9)
    best_i = int(np.argmax(f1s))
    return thresholds[best_i]


def evaluate_models(
    X: pd.DataFrame,
    y: pd.Series,
    models: Dict[str, object],
    reports_dir: str,
    figures_dir: str,
    n_splits: int = 5,
) -> Tuple[List[CVResult], str, object]:
    ensure_dir(reports_dir)
    ensure_dir(figures_dir)

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    results: List[CVResult] = []

    best_model_name = ""
    best_model_obj = None
    best_score = -np.inf

    for name, model in models.items():
        roc_aucs, pr_aucs, precisions, recalls, f1s, thresholds = [], [], [], [], [], []

        needs_scaling = name in {"logistic_regression"}
        pipe = Pipeline([("scaler", StandardScaler() if needs_scaling else "passthrough"), ("clf", model)])

        for fold_idx, (train_idx, test_idx) in enumerate(skf.split(X, y)):
            X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
            y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

            pipe.fit(X_train, y_train)
            y_proba = pipe.predict_proba(X_test)[:, 1]

            roc = roc_auc_score(y_test, y_proba)
            precision, recall, thr_arr = precision_recall_curve(y_test, y_proba)
            pr = auc(recall, precision)
            thr = _tune_threshold(y_test.values, y_proba)
            y_pred = (y_proba >= thr).astype(int)

            roc_aucs.append(roc)
            pr_aucs.append(pr)
            precisions.append(precision_score(y_test, y_pred))
            recalls.append(recall_score(y_test, y_pred))
            f1s.append(f1_score(y_test, y_pred))
            thresholds.append(thr)

        res = CVResult(
            name=name,
            roc_auc_mean=float(np.mean(roc_aucs)),
            pr_auc_mean=float(np.mean(pr_aucs)),
            precision_mean=float(np.mean(precisions)),
            recall_mean=float(np.mean(recalls)),
            f1_mean=float(np.mean(f1s)),
            best_threshold=float(np.mean(thresholds)),
        )
        results.append(res)

        if res.roc_auc_mean > best_score:
            best_score = res.roc_auc_mean
            best_model_name = name
            best_model_obj = pipe

    # Save metrics CSV
    df_res = pd.DataFrame([r.__dict__ for r in results])
    df_res.to_csv(os.path.join(reports_dir, "cv_metrics.csv"), index=False)

    # Refit best pipeline on full data and plot diagnostics on full set
    best_model_obj.fit(X, y)
    y_proba_full = best_model_obj.predict_proba(X)[:, 1]

    RocCurveDisplay.from_predictions(y, y_proba_full)
    plt.title(f"ROC Curve - {best_model_name}")
    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, f"roc_curve_{best_model_name}.png"))
    plt.close()

    PrecisionRecallDisplay.from_predictions(y, y_proba_full)
    plt.title(f"Precision-Recall Curve - {best_model_name}")
    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, f"pr_curve_{best_model_name}.png"))
    plt.close()

    return results, best_model_name, best_model_obj