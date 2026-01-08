"""Data loading and validation module - Hiemal Rana"""

import json
from pathlib import Path
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import pandas as pd

from src.utils import coerce_bool_series, coerce_numeric_series, ensure_dir, slugify


def load_dataset(path: str) -> pd.DataFrame:
    """Load a CSV dataset from disk."""
    return pd.read_csv(path, low_memory=False)


@dataclass(frozen=True)
class ColumnMapping:
    hazardous: str
    relative_velocity_km_s: Optional[str] = None
    miss_distance_km: Optional[str] = None
    diameter_km_min: Optional[str] = None
    diameter_km_max: Optional[str] = None
    absolute_magnitude_h: Optional[str] = None
    # Orbital elements
    orbit_id: Optional[str] = None
    e: Optional[str] = None  # eccentricity
    a: Optional[str] = None  # semi-major axis
    q: Optional[str] = None  # perihelion distance
    i: Optional[str] = None  # inclination
    om: Optional[str] = None  # longitude of ascending node
    w: Optional[str] = None  # argument of perihelion
    ma: Optional[str] = None  # mean anomaly
    n: Optional[str] = None  # mean motion
    moid_au: Optional[str] = None  # minimum orbit intersection distance

    def as_dict(self) -> Dict[str, Optional[str]]:
        return {
            "hazardous": self.hazardous,
            "relative_velocity_km_s": self.relative_velocity_km_s,
            "miss_distance_km": self.miss_distance_km,
            "diameter_km_min": self.diameter_km_min,
            "diameter_km_max": self.diameter_km_max,
            "absolute_magnitude_h": self.absolute_magnitude_h,
            "orbit_id": self.orbit_id,
            "e": self.e,
            "a": self.a,
            "q": self.q,
            "i": self.i,
            "om": self.om,
            "w": self.w,
            "ma": self.ma,
            "n": self.n,
            "moid_au": self.moid_au,
        }


def _best_column(columns: List[str], patterns: List[str]) -> Optional[str]:
    """
    Pick the best matching column for a logical role based on slugified pattern scoring.
    """
    scored: List[Tuple[int, str]] = []
    pats = [slugify(p) for p in patterns]
    for c in columns:
        sc = 0
        slug = slugify(c)
        for p in pats:
            if not p:
                continue
            if slug == p:
                sc = max(sc, 100)
            elif p in slug:
                sc = max(sc, 60)
        # bonus: prefer km/s etc in velocity fields and km in miss distance fields
        if any("velocity" in p for p in pats) and ("kmpersec" in slug or "kms" in slug):
            sc += 5
        if any("miss" in p for p in pats) and ("kilometer" in slug or "km" in slug):
            sc += 5
        if sc > 0:
            scored.append((sc, c))
    if not scored:
        return None
    scored.sort(key=lambda t: (t[0], len(t[1])), reverse=True)
    return scored[0][1]


def infer_column_mapping(df: pd.DataFrame) -> ColumnMapping:
    cols = list(df.columns)

    hazardous = _best_column(
        cols,
        [
            "hazardous",
            "is_potentially_hazardous_asteroid",
            "ispotentiallyhazardousasteroid",
            "is_potentially_hazardous",
            "potentially_hazardous",
            "potentiallyhazardous",
            "pha",
        ],
    )
    if hazardous is None:
        raise ValueError("Could not find hazardous label column. Expected a hazardous/is_potentially_hazardous_asteroid-like field.")

    rel_v = _best_column(
        cols,
        [
            "relative_velocity",
            "relativevelocity",
            "relative_velocity(km per sec)",
            "relative_velocity_km_s",
            "relativevelocitykmpersec",
        ],
    )
    miss = _best_column(
        cols,
        [
            "miss_distance",
            "missdistance",
            "miss_distance(kilometers)",
            "miss_distance_km",
            "missdistancekilometers",
        ],
    )
    miss = _best_column(
        cols,
        [
            "miss_distance",
            "missdistance",
            "miss_distance(kilometers)",
            "miss_distance_km",
            "missdistancekilometers",
        ],
    )
    
    # Optional orbital elements (mostly for JPL style data)
    orbit_id = _best_column(cols, ["orbit_id", "orbitid"])
    e = _best_column(cols, ["e", "eccentricity"])
    a = _best_column(cols, ["a", "semimajor_axis", "semi_major_axis"])
    q = _best_column(cols, ["q", "perihelion_distance"])
    i = _best_column(cols, ["i", "inclination"])
    om = _best_column(cols, ["om", "longitude_of_ascending_node"])
    w = _best_column(cols, ["w", "argument_of_perihelion"])
    ma = _best_column(cols, ["ma", "mean_anomaly"])
    n = _best_column(cols, ["n", "mean_motion"])
    moid = _best_column(cols, ["moid", "moid_ld", "moid_au"])

    # If key columns are missing but we have orbital data, we can proceed
    has_approach = (rel_v is not None) and (miss is not None)
    has_orbit = (e is not None) and (q is not None) and (moid is not None)
    
    if not has_approach and not has_orbit:
        raise ValueError("Could not find sufficient data for prediction. Need either approach data (velocity/miss) or orbital elements.")

    dmin = _best_column(
        cols,
        [
            "estimated_diameter_min",
            "estimated_diameter_min(km)",
            "diameter_min",
            "estimateddiametermin",
            "estimateddiameterminkm",
        ],
    )
    dmax = _best_column(
        cols,
        [
            "estimated_diameter_max",
            "estimated_diameter_max(km)",
            "diameter_max",
            "estimateddiametermax",
            "estimateddiametermaxkm",
            # Fallback for single diameter column
            "diameter", 
            "diameter_km",
        ],
    )
    hmag = _best_column(
        cols,
        [
            "absolute_magnitude_h",
            "absolute_magnitude",
            "absolutemagnitudeh",
            "h",
        ],
    )

    return ColumnMapping(
        hazardous=hazardous,
        relative_velocity_km_s=rel_v,
        miss_distance_km=miss,
        diameter_km_min=dmin,
        diameter_km_max=dmax,
        absolute_magnitude_h=hmag,
        orbit_id=orbit_id,
        e=e,
        a=a,
        q=q,
        i=i,
        om=om,
        w=w,
        ma=ma,
        n=n,
        moid_au=moid,
    )


def validate_and_clean(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Optional[str]]]:
    """
    Validate, coerce schema, and return cleaned dataframe and a mapping dict.
    """
    if df is None or len(df) == 0:
        raise ValueError("Empty dataframe.")

    mapping_obj = infer_column_mapping(df)
    mapping = mapping_obj.as_dict()

    out = df.copy()

    # Coerce label
    out[mapping["hazardous"]] = coerce_bool_series(out[mapping["hazardous"]])
    out = out.dropna(subset=[mapping["hazardous"]])
    out[mapping["hazardous"]] = out[mapping["hazardous"]].astype(int)
    out = out[out[mapping["hazardous"]].isin([0, 1])]

    # Coerce numeric columns that exist
    for key in [
        "relative_velocity_km_s",
        "miss_distance_km",
        "diameter_km_min",
        "diameter_km_max",
        "absolute_magnitude_h",
        "e", "a", "q", "i", "om", "w", "ma", "n", "moid_au",
    ]:
        col = mapping.get(key)
        if col and col in out.columns:
            out[col] = coerce_numeric_series(out[col])
            # Physical sanity: remove negative values.
            out.loc[out[col] < 0, col] = float("nan")

    # Basic sanitation
    out = out.drop_duplicates()

    # Fill numeric NaNs with medians for mapped numeric columns
    numeric_cols = [
        c for c in mapping.values() 
        if c and c in out.columns 
        and c != mapping["hazardous"] 
        and c != mapping.get("orbit_id")
    ]
    for c in numeric_cols:
        # distinct check to ensure we only try median on actual numeric types
        if pd.api.types.is_numeric_dtype(out[c]):
            med = out[c].median(skipna=True)
            out[c] = out[c].fillna(med)

    return out, mapping


def save_mapping(mapping: Dict[str, Optional[str]], path: str) -> None:
    out_dir = str(Path(path).resolve().parent)
    ensure_dir(out_dir)
    with open(path, "w") as f:
        json.dump(mapping, f, indent=2)

