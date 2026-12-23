"""Write tests/fixtures/golden.json: Python's answers, which Node must reproduce.

    python -m tests.make_golden

Run after every change to the model, the features or the validation rules.
"""

import json

import pandas as pd

from valuation.model import Valuator
from valuation.schema import FIELDS, ROOT, ValidationError

FIXTURES = ROOT / "tests" / "fixtures"
RAW = [
    "bedrooms", "bathrooms", "sqft_living", "sqft_lot", "floors", "waterfront", "view",
    "condition", "grade", "sqft_basement", "yr_built", "yr_renovated", "zipcode", "lat", "long",
    "sqft_living15", "sqft_lot15",
]  # fmt: skip


def validation_payload(base: dict, case: dict):
    if "raw" in case:
        return json.loads(case["raw"])
    return {**base, **case["set"]}


def real_homes(n: int) -> list[dict]:
    homes = pd.read_csv(ROOT / "data" / "test.csv.gz")
    for name in RAW:  # the API declines homes outside the range of the training data
        homes = homes[homes[name].between(FIELDS[name]["min"], FIELDS[name]["max"])]
    # Random homes plus the extremes, where float32 rounding differs most.
    extreme = [homes.nlargest(4, c) for c in ("sqft_living", "sqft_lot", "waterfront", "grade")]
    picked = pd.concat([homes.sample(n, random_state=7), *extreme]).drop_duplicates("id")
    date = picked["date"].astype(str)
    payloads = json.loads(picked[RAW].to_json(orient="records"))
    for payload, day in zip(payloads, date, strict=True):
        payload["sale_year"] = int(day[:4])
        payload["sale_quarter"] = (int(day[4:6]) + 2) // 3
    return payloads


def build() -> dict:
    valuator = Valuator()
    spec = json.loads((FIXTURES / "validation_cases.json").read_text(encoding="utf-8"))
    invalid = []
    for case in spec["cases"]:
        try:
            valuator.valuate(validation_payload(spec["base"], case))
            details = []
        except ValidationError as exc:
            details = exc.details
        invalid.append({"name": case["name"], "details": details})
    homes = [{"input": p, "output": valuator.valuate(p)} for p in real_homes(120)]
    return {"model_version": valuator.version, "homes": homes, "validation": invalid}


if __name__ == "__main__":
    text = json.dumps(build(), indent=1) + "\n"
    (FIXTURES / "golden.json").write_text(text, encoding="utf-8", newline="\n")
    print("Wrote golden.json")
