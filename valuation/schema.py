"""Request validation driven by `shared/schema.json`.

`node/schema.js` is the same logic for the serverless functions. Both are run
against `tests/fixtures/validation_cases.json`, so they cannot drift apart.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from valuation.geo import haversine_km

ROOT = Path(__file__).resolve().parents[1]
SCHEMA: dict = json.loads((ROOT / "shared" / "schema.json").read_text(encoding="utf-8"))
FIELDS: dict = SCHEMA["fields"]
SALE_PERIODS = {tuple(p) for p in SCHEMA["sale_periods"]}


class ValidationError(ValueError):
    """Invalid request. `details` lists one entry per problem."""

    def __init__(self, details: list[dict]):
        super().__init__(details[0]["message"])
        self.details = details


def _number(value) -> bool:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:  # an integer too large for a float
        return False


def _format(bound) -> str:
    return f"{bound:g}" if isinstance(bound, float) else str(bound)


def validate(payload, zip_table: dict) -> tuple[dict, list[str]]:
    """Return `(home, notes)`: a complete property and notes on filled-in values.

    Raises ValidationError for anything the model has no basis to score.
    """
    if not isinstance(payload, dict):
        raise ValidationError([{"field": None, "message": "Request body must be a JSON object."}])

    errors: list[dict] = []
    home: dict = {}

    def fail(field, message):
        errors.append({"field": field, "message": message})

    for name in payload:
        if name not in FIELDS:
            # JSON allows half of a surrogate pair, which cannot be sent back as UTF-8.
            fail(name[:64].encode("utf-8", "replace").decode(), "Unknown field.")

    for name, rule in FIELDS.items():
        value = payload.get(name)
        if value is None:
            if rule.get("required"):
                fail(name, f"{rule['label']} is required.")
            elif "default" in rule:
                home[name] = rule["default"]
            continue
        if not _number(value):
            fail(name, f"{rule['label']} must be a number.")
        elif rule["type"] == "integer" and value != math.floor(value):
            fail(name, f"{rule['label']} must be a whole number.")
        elif not rule["min"] <= value <= rule["max"]:
            low, high = _format(rule["min"]), _format(rule["max"])
            fail(name, f"{rule['label']} must be between {low} and {high}.")
        else:
            home[name] = int(value) if rule["type"] == "integer" else float(value)
    if errors:
        raise ValidationError(errors)

    notes: list[str] = []
    zone = zip_table.get(str(home["zipcode"]))
    if zone is None:
        raise ValidationError(
            [{"field": "zipcode", "message": "ZIP code is not a King County ZIP the model covers."}]
        )

    above = home["sqft_living"] - home["sqft_basement"]
    if above < FIELDS["sqft_above"]["min"]:
        fail("sqft_basement", "Basement area must be smaller than the living area.")
    elif home.setdefault("sqft_above", above) != above:
        fail("sqft_above", "Above-ground and basement area must add up to the living area.")

    if (home["sale_year"], home["sale_quarter"]) not in SALE_PERIODS:
        fail("sale_quarter", "Sale date must be between 2014 Q2 and 2015 Q2.")
    if home["yr_built"] > home["sale_year"] + 1:
        fail("yr_built", "Year built cannot be after the sale.")
    if home["yr_renovated"]:
        if home["yr_renovated"] < home["yr_built"]:
            fail("yr_renovated", "Year renovated cannot be before the year built.")
        elif home["yr_renovated"] > home["sale_year"] + 1:
            fail("yr_renovated", "Year renovated cannot be after the sale.")

    if ("lat" in home) != ("long" in home):
        fail("lat" if "long" in home else "long", "Give both latitude and longitude, or neither.")
    elif "lat" not in home:
        home["lat"], home["long"] = zone["lat"], zone["long"]
        notes.append("Location not given: used the centre of the ZIP code.")
    else:
        distance = haversine_km(home["lat"], home["long"], zone["lat"], zone["long"])
        if distance > zone["radius_km"] + SCHEMA["zip_margin_km"]:
            fail("lat", f"These coordinates are not in ZIP code {home['zipcode']}.")

    for name, text in (("sqft_living15", "living area"), ("sqft_lot15", "lot size")):
        if name not in home:
            home[name] = zone[name]
            notes.append(f"Nearby homes' {text} not given: used the ZIP code median.")

    if errors:
        raise ValidationError(errors)
    return home, notes
