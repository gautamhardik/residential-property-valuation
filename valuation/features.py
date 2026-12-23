"""Feature engineering, shared by training and serving.

Every feature is a pure function of one property. Nothing depends on the other
rows in the batch or on a table fitted to prices, so a home gets the same
features (and the same estimate) whether it is scored alone or in a batch.
`node/scorer.js` implements the same formulas; the golden tests compare them.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from valuation.geo import haversine_km
from valuation.schema import SCHEMA

SEATTLE_LAT, SEATTLE_LONG = 47.6062, -122.3321

FEATURES: tuple[str, ...] = tuple(SCHEMA["features"])

# A larger or better home must never get a lower estimate. Living area also moves
# above-ground or basement area and area per bedroom, so all of them are listed.
# Ratios that fall as the home grows are left out: they would break the promise.
MONOTONE_INCREASING = (
    "sqft_living",
    "sqft_above",
    "sqft_basement",
    "living_per_bedroom",
    "grade",
    "condition",
    "view",
    "waterfront",
    "bathrooms",
    "sqft_living15",
)


def engineer(home: Mapping) -> dict:
    """Model features for one home (scalars) or many (DataFrame columns)."""
    derived = {
        "sale_period": (home["sale_year"] - 2014) * 4 + home["sale_quarter"],
        "age": np.maximum(home["sale_year"] - home["yr_built"], 0),
        "since_update": np.maximum(
            home["sale_year"] - np.maximum(home["yr_built"], home["yr_renovated"]), 0
        ),
        "living_per_bedroom": home["sqft_living"] / (home["bedrooms"] + 1),
        "dist_to_center_km": haversine_km(home["lat"], home["long"], SEATTLE_LAT, SEATTLE_LONG),
    }
    return {name: derived[name] if name in derived else home[name] for name in FEATURES}


def feature_matrix(homes) -> np.ndarray:
    """Float32 matrix in model column order for a DataFrame of homes."""
    columns = engineer(homes)
    return np.column_stack([np.asarray(columns[name], dtype=np.float32) for name in FEATURES])
