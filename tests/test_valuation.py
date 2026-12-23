"""Validation, features, model behaviour and shipped artifacts."""

import hashlib
import json
import math

import numpy as np
import pandas as pd
import pytest
import xgboost as xgb

from tests.make_golden import RAW, build, validation_payload
from valuation import __version__
from valuation.cli import main as cli
from valuation.features import FEATURES, MONOTONE_INCREASING, engineer, feature_matrix
from valuation.model import MODEL_DIR, Valuator, round_half_up
from valuation.schema import FIELDS, ROOT, SCHEMA, ValidationError, validate

SPEC = json.loads((ROOT / "tests/fixtures/validation_cases.json").read_text(encoding="utf-8"))
BASE = SPEC["base"]


@pytest.fixture(scope="module")
def valuator():
    return Valuator()


@pytest.fixture(scope="module")
def homes():
    """Unlabelled homes the model was not trained on."""
    df = pd.read_csv(ROOT / "data/test.csv.gz")
    for name in RAW:
        df = df[df[name].between(FIELDS[name]["min"], FIELDS[name]["max"])]
    df = df.sample(200, random_state=1).reset_index(drop=True)
    df["sale_year"] = df["date"] // 10000
    df["sale_quarter"] = (df["date"] // 100 % 100 + 2) // 3
    return df


# --- validation ---


@pytest.mark.parametrize("case", SPEC["cases"], ids=lambda c: c["name"])
def test_validation(case, valuator):
    payload = validation_payload(BASE, case)
    if case["fields"]:
        with pytest.raises(ValidationError) as caught:
            valuator.valuate(payload)
        assert [d["field"] for d in caught.value.details] == case["fields"]
        assert all(d["message"] for d in caught.value.details)
    else:
        assert valuator.valuate(payload)["predicted_price"] > 0


def test_missing_optional_values_are_filled_and_reported(valuator):
    payload = {k: v for k, v in BASE.items() if k not in ("lat", "long")}
    home, notes = validate(payload, valuator.metadata["zip_table"])
    zone = valuator.metadata["zip_table"]["98052"]
    assert (home["lat"], home["sqft_lot15"]) == (zone["lat"], zone["sqft_lot15"])
    assert home["sqft_above"] == 2400
    assert len(notes) == 3


def test_every_training_home_passes_validation(valuator):
    """The rules must not reject the kind of home the model learned from."""
    df = pd.read_csv(ROOT / "data/train.csv.gz").query("bedrooms <= 11")
    df["sale_year"] = df["date"] // 10000
    df["sale_quarter"] = (df["date"] // 100 % 100 + 2) // 3
    for home in json.loads(df[list(FIELDS)].to_json(orient="records")):
        validate(home, valuator.metadata["zip_table"])


# --- features ---


def test_features_do_not_depend_on_the_batch(homes):
    """Regression: a ZIP frequency used to be computed from the batch being scored."""
    batch = feature_matrix(homes)
    alone = np.vstack([feature_matrix(homes.iloc[[i]]) for i in range(len(homes))])
    np.testing.assert_array_equal(batch, alone)


def test_feature_values():
    home = {
        **{name: 1 for name in FIELDS},
        "sqft_living": 2000, "bedrooms": 3,
        "yr_built": 1985, "yr_renovated": 2005, "sale_year": 2015, "sale_quarter": 2,
        "lat": 47.6062, "long": -122.3321,
    }  # fmt: skip
    values = engineer(home)
    assert (values["age"], values["since_update"], values["sale_period"]) == (30, 10, 6)
    assert values["living_per_bedroom"] == 500
    assert values["dist_to_center_km"] == pytest.approx(0, abs=1e-9)


# --- model behaviour ---


def test_explanation_reproduces_the_price(valuator, homes):
    for home in json.loads(homes[list(FIELDS)].head(50).to_json(orient="records")):
        result = valuator.valuate(home)
        explained = result["explanation"]
        price = explained["baseline_price"] * (1 + explained["other_effect"])
        for item in explained["raises"] + explained["lowers"]:
            price *= 1 + item["effect"]
        assert price == pytest.approx(result["predicted_price"], rel=2e-3)


def test_interval_contains_the_estimate(valuator, homes):
    for home in json.loads(homes[list(FIELDS)].head(50).to_json(orient="records")):
        result = valuator.valuate(home)
        interval = result["interval"]
        assert interval["low"] < result["predicted_price"] < interval["high"]


IMPROVEMENTS = {
    "living area above ground": {"sqft_living": 100},
    "much more living area": {"sqft_living": 500},
    "living area in the basement": {"sqft_living": 100, "sqft_basement": 100},
    "grade": {"grade": 1},
    "condition": {"condition": 1},
    "view": {"view": 1},
    "waterfront": {"waterfront": 1},
    "bathrooms": {"bathrooms": 0.5},
    "larger nearby homes": {"sqft_living15": 200},
}


@pytest.mark.parametrize("change", IMPROVEMENTS.values(), ids=IMPROVEMENTS)
def test_improving_a_home_never_lowers_the_estimate(valuator, homes, change):
    """Changes what a user would enter, so derived features move as well."""
    better = homes.copy()
    for name, step in change.items():
        better[name] = (better[name] + step).clip(upper=FIELDS[name]["max"])
    better["sqft_above"] = better["sqft_living"] - better["sqft_basement"]
    before, after = (
        valuator.booster.predict(xgb.DMatrix(feature_matrix(h), feature_names=list(FEATURES)))
        for h in (homes, better)
    )
    assert (after >= before - 1e-5).all()


def test_interval_is_wider_when_the_location_is_filled_in(valuator):
    exact = {**BASE, "sqft_living15": 2000, "sqft_lot15": 8000}
    typical = {k: v for k, v in exact.items() if k not in ("lat", "long")}
    widths = []
    for payload in (exact, typical):
        interval = valuator.valuate(payload)["interval"]
        widths.append(interval["high"] / interval["low"])
    assert widths[1] > widths[0]


def test_rounding_is_half_up():
    assert [round_half_up(v) for v in (0.5, 1.5, 2.5)] == [1, 2, 3]
    assert round_half_up(-0.00005, 4) == 0


# --- shipped files ---


def test_versions_and_checksums_agree(valuator):
    package = json.loads((ROOT / "package.json").read_text(encoding="utf-8"))
    assert valuator.version == __version__ == package["version"]
    for file, key in ((MODEL_DIR / "model.json", "model_sha256"),
                      (ROOT / "data/train.csv.gz", "data_sha256")):  # fmt: skip
        assert hashlib.sha256(file.read_bytes()).hexdigest() == valuator.metadata[key]


def test_metadata_matches_the_evaluation_report(valuator):
    report = json.loads((ROOT / "reports/evaluation.json").read_text(encoding="utf-8"))
    for name, values in valuator.metadata["metrics"].items():
        assert report[name] == values


def test_documented_accuracy_is_current(valuator):
    documents = [ROOT / "README.md", ROOT / "docs" / "MODEL_CARD.md"]
    for document in documents:
        text = document.read_text(encoding="utf-8")
        for name, m in valuator.metadata["metrics"].items():
            row = f"{m['median_ape']:.1%} | {m['within_20pct']:.0%} |"
            assert row in text, f"{document.name} is out of date for {name}"


def test_example_homes_are_scored_sensibly(valuator):
    prices = [valuator.valuate(e)["predicted_price"] for e in valuator.metadata["examples"]]
    assert prices == sorted(prices)


def test_golden_file_is_current():
    stored = json.loads((ROOT / "tests/fixtures/golden.json").read_text(encoding="utf-8"))
    fresh = json.loads(json.dumps(build()))
    assert stored["validation"] == fresh["validation"]
    assert len(stored["homes"]) == len(fresh["homes"])
    for old, new in zip(stored["homes"], fresh["homes"], strict=True):
        assert old["input"] == new["input"]
        assert math.isclose(
            old["output"]["predicted_price"], new["output"]["predicted_price"], abs_tol=1
        )


def test_schema_covers_every_feature_label():
    assert set(MONOTONE_INCREASING) <= set(SCHEMA["features"])


# --- command line ---


def test_cli(capsys):
    args = [f"--{k}={v}" for k, v in BASE.items()]
    assert cli([*args, "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["predicted_price"] > 0
    assert cli(args) == 0
    assert "90% interval" in capsys.readouterr().out
    assert cli([*args, "--grade=99"]) == 2
    assert "grade" in capsys.readouterr().err
