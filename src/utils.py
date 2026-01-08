import os
import re
from typing import Any, Iterable, Optional


def ensure_dir(path: str) -> None:
    """Create a directory if it doesn't exist."""
    os.makedirs(path, exist_ok=True)


_NON_ALNUM = re.compile(r"[^a-z0-9]+")


def slugify(value: Any) -> str:
    """Lowercase and strip non-alphanumeric characters for robust column matching."""
    if value is None:
        return ""
    s = str(value).strip().lower()
    s = _NON_ALNUM.sub("", s)
    return s


def first_match(items: Iterable[str], predicates: Iterable[str]) -> Optional[str]:
    """
    Return the first item whose slug contains any predicate slug.
    """
    pred = [slugify(p) for p in predicates]
    for it in items:
        sit = slugify(it)
        if any(p and p in sit for p in pred):
            return it
    return None


def coerce_bool_series(s):
    """
    Coerce a pandas Series to 0/1 ints. Handles bools, 0/1, and common strings.
    """
    import pandas as pd

    if s.dtype == bool:
        return s.astype(int)
    ss = s.astype(str).str.strip().str.lower()
    mapping = {
        "true": 1,
        "false": 0,
        "t": 1,
        "f": 0,
        "yes": 1,
        "no": 0,
        "y": 1,
        "n": 0,
        "1": 1,
        "0": 0,
    }
    out = ss.map(mapping)
    # If it already was numeric-ish, fallback to numeric coercion.
    out = out.fillna(pd.to_numeric(s, errors="coerce"))
    return out.astype("Int64")


def coerce_numeric_series(s):
    """Coerce a pandas Series to float, stripping commas and unit text where possible."""
    import pandas as pd

    if s is None:
        return None
    if pd.api.types.is_numeric_dtype(s):
        return s.astype(float)
    cleaned = (
        s.astype(str)
        .str.replace(",", "", regex=False)
        .str.replace(r"[^\d\.\-eE]+", "", regex=True)
    )
    return pd.to_numeric(cleaned, errors="coerce").astype(float)

