"""Distance helper used by both validation and feature engineering."""

import numpy as np

EARTH_RADIUS_KM = 6371.0


def haversine_km(lat_a, long_a, lat_b, long_b):
    """Great-circle distance in km. Accepts scalars or arrays."""
    lat_a, long_a, lat_b, long_b = (np.radians(v) for v in (lat_a, long_a, lat_b, long_b))
    h = (
        np.sin((lat_b - lat_a) / 2) ** 2
        + np.cos(lat_a) * np.cos(lat_b) * np.sin((long_b - long_a) / 2) ** 2
    )
    return EARTH_RADIUS_KM * 2 * np.arcsin(np.sqrt(h))
