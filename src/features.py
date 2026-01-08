"""Physics-inspired feature engineering - Hiemal Rana"""

import numpy as np
import pandas as pd
from typing import Dict, Tuple


def engineer_features(df: pd.DataFrame, cols: Dict[str, str]) -> Tuple[pd.DataFrame, pd.Series]:
    hazard_col = cols["hazardous"]
    
    # 1. Diameter
    dmin_col = cols.get("diameter_km_min")
    dmax_col = cols.get("diameter_km_max")
    
    dmin = (
        df[dmin_col].astype(float)
        if dmin_col and dmin_col in df.columns
        else pd.Series(np.nan, index=df.index)
    )
    dmax = (
        df[dmax_col].astype(float)
        if dmax_col and dmax_col in df.columns
        else pd.Series(np.nan, index=df.index)
    )
    # Prefer the mean when both exist; otherwise fallback to whichever exists.
    diameter_km = pd.Series(np.nan, index=df.index, dtype=float)
    both = dmin.notna() & dmax.notna()
    diameter_km.loc[both] = (dmin.loc[both] + dmax.loc[both]) / 2.0
    diameter_km.loc[~both] = dmin.combine_first(dmax).loc[~both]

    # 2. Approach params (optional)
    v_col = cols.get("relative_velocity_km_s")
    miss_col = cols.get("miss_distance_km")
    
    v_km_s = df[v_col] if v_col and v_col in df.columns else pd.Series(np.nan, index=df.index)
    miss_km = df[miss_col] if miss_col and miss_col in df.columns else pd.Series(np.nan, index=df.index)
    
    hmag_col = cols.get("absolute_magnitude_h")
    hmag = (
        df[hmag_col]
        if hmag_col and hmag_col in df.columns
        else pd.Series(np.nan, index=df.index)
    )

    velocity_to_diameter = v_km_s / (diameter_km.replace(0, np.nan))

    diameter_m = diameter_km * 1000.0
    radius_m = diameter_m / 2.0
    volume_m3 = (4.0 / 3.0) * np.pi * (radius_m ** 3)
    density_kg_m3 = 3000.0
    mass_kg = density_kg_m3 * volume_m3
    v_m_s = v_km_s * 1000.0
    ke_proxy = 0.5 * mass_kg * (v_m_s ** 2)

    normalized_miss_distance = miss_km / (diameter_km.replace(0, np.nan))

    log_d_km = np.log10(diameter_km.clip(lower=1e-6))
    log_v_km_s = np.log10(v_km_s.clip(lower=1e-6))
    log_miss_km = np.log10(miss_km.clip(lower=1e-6))
    log_ke_proxy = np.log10(ke_proxy.clip(lower=1e-12))
    
    # 3. Orbital elements
    features = {
        "diameter_km": diameter_km,
        "absolute_magnitude_h": hmag,
        "log_diameter_km": log_d_km,
    }
    
    # Add approach features if available
    if v_col and v_col in df.columns:
        features["velocity_km_s"] = v_km_s
        features["log_velocity_km_s"] = log_v_km_s
        features["velocity_to_diameter"] = velocity_to_diameter.replace([np.inf, -np.inf], np.nan)
        features["log_ke_proxy"] = log_ke_proxy
        
    if miss_col and miss_col in df.columns:
        features["miss_distance_km"] = miss_km
        features["log_miss_distance_km"] = log_miss_km
        features["normalized_miss_distance"] = normalized_miss_distance.replace([np.inf, -np.inf], np.nan)

    # Add orbital features
    orbital_keys = ["e", "a", "q", "i", "om", "w", "ma", "n", "moid_au"]
    for k in orbital_keys:
        col_name = cols.get(k)
        if col_name and col_name in df.columns:
            features[k] = df[col_name]
            # Add log transform for some
            if k in ["a", "q", "i", "moid_au"]:
                 features[f"log_{k}"] = np.log10(df[col_name].clip(lower=1e-6))

    X = pd.DataFrame(features)

    # Median imputation (keeps rows independent; avoids leakage from ffill/bfill).
    X = X.apply(lambda s: s.fillna(s.median()), axis=0)

    y = df[hazard_col].astype(int)

    return X, y