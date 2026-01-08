import os
import numpy as np
import shap
import pandas as pd
from typing import Any

import matplotlib.pyplot as plt

from src.utils import ensure_dir


def explain_model(model: Any, X: pd.DataFrame, out_dir: str, sample_idx: int = 0) -> None:
    ensure_dir(out_dir)
    is_pipeline = hasattr(model, "named_steps")
    estimator = getattr(model, "named_steps", {}).get("clf", model)

    X_for_tree = X
    if is_pipeline:
        scaler = model.named_steps.get("scaler")
        if scaler is not None and scaler != "passthrough" and hasattr(scaler, "transform"):
            Xt = scaler.transform(X)
            X_for_tree = pd.DataFrame(Xt, columns=X.columns, index=X.index)

    try:
        cls_name = estimator.__class__.__name__.lower()
        if "xgb" in cls_name or "randomforest" in cls_name:
            explainer = shap.TreeExplainer(estimator)
            shap_values = explainer.shap_values(X_for_tree)
            expected_value = explainer.expected_value
            if isinstance(expected_value, (list, np.ndarray)):
                base = expected_value[1] if len(np.atleast_1d(expected_value)) > 1 else expected_value[0]
            else:
                base = expected_value
        else:
            # For non-tree models, explain the full model (pipeline) so preprocessing is applied.
            predict_fn = model.predict_proba if hasattr(model, "predict_proba") else estimator.predict_proba
            background = shap.sample(X, min(200, len(X)))
            explainer = shap.KernelExplainer(predict_fn, background)
            sv_list = explainer.shap_values(X.iloc[: min(500, len(X))], nsamples=200)
            shap_values = sv_list[1]
            X = X.iloc[: min(500, len(X))]
            expected_value = explainer.expected_value
            base = expected_value[1] if isinstance(expected_value, (list, np.ndarray)) else expected_value
    except Exception:
        predict_fn = model.predict_proba if hasattr(model, "predict_proba") else getattr(estimator, "predict_proba")
        background = shap.sample(X, min(200, len(X)))
        explainer = shap.KernelExplainer(predict_fn, background)
        sv_list = explainer.shap_values(X.iloc[: min(500, len(X))], nsamples=200)
        shap_values = sv_list[1]
        X = X.iloc[: min(500, len(X))]
        expected_value = explainer.expected_value
        base = expected_value[1] if isinstance(expected_value, (list, np.ndarray)) else expected_value

    plt.figure(figsize=(8, 6))
    shap.summary_plot(shap_values, X, plot_type="bar", show=False)
    plt.title("Global Feature Importance (SHAP)")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "shap_global_importance.png"))
    plt.close()

    plt.figure(figsize=(8, 6))
    shap.summary_plot(shap_values, X, show=False)
    plt.title("SHAP Beeswarm")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "shap_beeswarm.png"))
    plt.close()

    idx = min(sample_idx, len(X) - 1)
    exp = shap.Explanation(values=shap_values[idx], base_values=base, data=X.iloc[idx], feature_names=X.columns)
    shap.plots.waterfall(exp, max_display=20, show=False)
    plt.title(f"Local SHAP Waterfall (sample={idx})")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"shap_local_waterfall_{idx}.png"))
    plt.close()