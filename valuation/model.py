"""Load the exported model and score one validated home.

Reads the same three JSON files as `node/scorer.js`. No pickles are involved.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import xgboost as xgb

from valuation.features import FEATURES, engineer
from valuation.schema import ROOT, SCHEMA, validate

MODEL_DIR = ROOT / "models"
TOP_N = 5


def round_half_up(value: float, digits: int = 0) -> float:
    """Same rounding as the Node scorer (Python's round() is half-to-even)."""
    scale = 10**digits
    return math.floor(value * scale + 0.5) / scale


class Valuator:
    def __init__(self, model_dir: Path = MODEL_DIR):
        self.metadata: dict = json.loads((model_dir / "metadata.json").read_text(encoding="utf-8"))
        if tuple(self.metadata["features"]) != FEATURES:
            raise RuntimeError("models/metadata.json does not match valuation.features.FEATURES")
        self.booster = xgb.Booster(model_file=str(model_dir / "model.json"))
        self.booster.set_param({"nthread": 1})

    @property
    def version(self) -> str:
        return self.metadata["model_version"]

    def interval(self, price: float, waterfront: int, imputed: bool) -> dict:
        """Prediction interval from cross-validated errors for this kind of home.

        It is wider when location details were filled in from the ZIP code.
        """
        spec = self.metadata["interval"]["zip_typical" if imputed else "exact"]
        if waterfront:
            width = spec["waterfront_half_width"]
        else:
            bands = spec["bands"]
            width = next(
                b["half_width"] for b in bands if b["up_to"] is None or price <= b["up_to"]
            )
        return {
            "low": int(round_half_up(price * math.exp(-width))),
            "high": int(round_half_up(price * math.exp(width))),
            "coverage": self.metadata["interval"]["coverage"],
        }

    def explain(self, contributions: np.ndarray) -> dict:
        """TreeSHAP on log-price: baseline x every (1 + effect) equals the estimate."""
        effects = [
            {
                "feature": name,
                "label": SCHEMA["features"][name],
                "effect": round_half_up(math.expm1(float(phi)), 4),
            }
            for name, phi in zip(FEATURES, contributions[:-1], strict=True)
        ]
        order = sorted(range(len(FEATURES)), key=lambda i: (-abs(float(contributions[i])), i))
        up = [i for i in order if effects[i]["effect"] > 0][:TOP_N]
        down = [i for i in order if effects[i]["effect"] < 0][:TOP_N]
        rest = sum(float(contributions[i]) for i in order if i not in {*up, *down})
        return {
            "baseline_price": int(round_half_up(math.exp(float(contributions[-1])))),
            "raises": [effects[i] for i in up],
            "lowers": [effects[i] for i in down],
            "other_effect": round_half_up(math.expm1(rest), 4),
        }

    def score(self, home: dict, notes: list[str] | None = None) -> dict:
        """Estimate for a home that has already been validated."""
        values = engineer(home)
        row = np.array([[values[name] for name in FEATURES]], dtype=np.float32)
        matrix = xgb.DMatrix(row, feature_names=list(FEATURES))
        price = math.exp(float(self.booster.predict(matrix)[0]))
        contributions = self.booster.predict(matrix, pred_contribs=True)[0]
        return {
            "predicted_price": int(round_half_up(price)),
            "interval": self.interval(price, home["waterfront"], bool(notes)),
            "explanation": self.explain(contributions),
            "valued_as_of": f"{home['sale_year']} Q{home['sale_quarter']}",
            "notes": list(notes or []),
            "model_version": self.version,
        }

    def valuate(self, payload) -> dict:
        """Validate a raw request and score it."""
        home, notes = validate(payload, self.metadata["zip_table"])
        return self.score(home, notes)
