import os
from typing import Dict, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.utils import ensure_dir

try:
    import seaborn as sns

    HAS_SEABORN = True
except Exception:
    HAS_SEABORN = False


def class_imbalance(df: pd.DataFrame, label_col: str, out_dir: str) -> Tuple[int, int, float]:
    ensure_dir(out_dir)
    vc = df[label_col].value_counts(dropna=False)
    pos = int(vc.get(1, 0))
    neg = int(vc.get(0, 0))
    ratio = float(pos / max(pos + neg, 1))

    plt.figure(figsize=(6, 4))
    plt.bar(["non_hazardous (0)", "hazardous (1)"], [neg, pos], color=["#4C72B0", "#C44E52"])
    plt.title("Class Distribution")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "class_distribution.png"))
    plt.close()
    return pos, neg, ratio


def _plot_hist(series: pd.Series, title: str, path: str) -> None:
    s = series.dropna()
    plt.figure(figsize=(7, 4))
    if HAS_SEABORN:
        sns.histplot(s, bins=40, kde=True)
    else:
        plt.hist(s.values, bins=40, alpha=0.85)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def feature_distributions(df: pd.DataFrame, mapping: Dict[str, Optional[str]], out_dir: str) -> None:
    ensure_dir(out_dir)
    to_plot = {
        "diameter_km_min": mapping.get("diameter_km_min"),
        "diameter_km_max": mapping.get("diameter_km_max"),
        "relative_velocity_km_s": mapping.get("relative_velocity_km_s"),
        "miss_distance_km": mapping.get("miss_distance_km"),
        "absolute_magnitude_h": mapping.get("absolute_magnitude_h"),
        "eccentricity": mapping.get("e"),
        "semi_major_axis": mapping.get("a"),
        "perihelion_distance": mapping.get("q"),
        "inclination": mapping.get("i"),
        "moid_au": mapping.get("moid_au"),
    }
    for key, col in to_plot.items():
        if not col or col not in df.columns:
            continue
        _plot_hist(df[col], f"Distribution: {key}", os.path.join(out_dir, f"dist_{key}.png"))


def correlations(df: pd.DataFrame, mapping: Dict[str, Optional[str]], out_dir: str) -> None:
    ensure_dir(out_dir)
    cols = [c for c in mapping.values() if c and c in df.columns]
    # Keep only numeric columns
    numeric = df[cols].select_dtypes(include=[np.number])
    if numeric.shape[1] < 2:
        return
    corr = numeric.corr()

    plt.figure(figsize=(10, 7))
    if HAS_SEABORN:
        sns.heatmap(corr, cmap="coolwarm", center=0, square=False, cbar=True)
    else:
        plt.imshow(corr.values, cmap="coolwarm", vmin=-1, vmax=1)
        plt.colorbar()
        plt.xticks(range(len(corr.columns)), corr.columns, rotation=45, ha="right")
        plt.yticks(range(len(corr.index)), corr.index)
    plt.title("Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "correlation_heatmap.png"))
    plt.close()


def hazard_relationships(
    df: pd.DataFrame, mapping: Dict[str, Optional[str]], label_col: str, out_dir: str
) -> None:
    ensure_dir(out_dir)
    v_col = mapping.get("relative_velocity_km_s")
    m_col = mapping.get("miss_distance_km")
    dmin = mapping.get("diameter_km_min")
    dmax = mapping.get("diameter_km_max")
    if v_col and m_col and v_col in df.columns and m_col in df.columns:
        # Velocity vs miss distance
        plt.figure(figsize=(7, 6))
        plt.scatter(df[m_col], df[v_col], c=df[label_col], cmap="coolwarm", alpha=0.6)
        plt.xlabel("Miss Distance (km)")
        plt.ylabel("Relative Velocity (km/s)")
        plt.title("Hazard vs Miss Distance & Velocity")
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "hazard_miss_distance_vs_velocity.png"))
        plt.close()

    diameter = None
    if dmin and dmax and dmin in df.columns and dmax in df.columns:
        diameter = (df[dmin] + df[dmax]) / 2.0
    elif dmin and dmin in df.columns:
        diameter = df[dmin]

    if diameter is not None:
        if v_col and v_col in df.columns:
            plt.figure(figsize=(7, 6))
            plt.scatter(diameter, df[v_col], c=df[label_col], cmap="coolwarm", alpha=0.6)
            plt.xlabel("Estimated Diameter (km)")
            plt.ylabel("Relative Velocity (km/s)")
            plt.title("Hazard vs Diameter & Velocity")
            plt.tight_layout()
            plt.savefig(os.path.join(out_dir, "hazard_diameter_vs_velocity.png"))
            plt.close()

        if m_col and m_col in df.columns:
            plt.figure(figsize=(7, 6))
            plt.scatter(diameter, df[m_col], c=df[label_col], cmap="coolwarm", alpha=0.6)
            plt.xlabel("Estimated Diameter (km)")
            plt.ylabel("Miss Distance (km)")
            plt.title("Hazard vs Diameter & Miss Distance")
            plt.tight_layout()
            plt.savefig(os.path.join(out_dir, "hazard_diameter_vs_miss_distance.png"))
            plt.close()
            
    # Orbital elements vs Hazard (MOID vs Inclination is a classic one)
    moid_col = mapping.get("moid_au")
    i_col = mapping.get("i")
    
    if moid_col and i_col and moid_col in df.columns and i_col in df.columns:
        plt.figure(figsize=(7, 6))
        plt.scatter(df[moid_col], df[i_col], c=df[label_col], cmap="coolwarm", alpha=0.6)
        plt.xlabel("MOID (au)")
        plt.ylabel("Inclination (deg)")
        plt.title("Hazard vs MOID & Inclination")
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "hazard_moid_vs_inclination.png"))
        plt.close()

