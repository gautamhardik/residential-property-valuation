"""Train, evaluate and export the model.

    python -m valuation.training --tune   # search parameters, write valuation/params.json
    python -m valuation.training          # evaluate, check quality gates, export models/

Protocol
- Tuning and every design choice use only the 80% `dev` rows, scored on two kinds
  of cross-validation: random folds and folds of whole ZIP codes.
- The 20% `holdout` rows are scored once by the resulting model. They are the
  rows the original project reported on, so the two versions can be compared.
- The exported model is then refitted on all rows with the same settings.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import platform
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import GroupKFold, KFold

from valuation.features import FEATURES, MONOTONE_INCREASING, feature_matrix
from valuation.geo import haversine_km
from valuation.model import MODEL_DIR
from valuation.schema import FIELDS, ROOT

DATA_FILE = ROOT / "data" / "train.csv.gz"
PARAMS_FILE = ROOT / "valuation" / "params.json"
REPORT_FILE = ROOT / "reports" / "evaluation.json"
MODEL_VERSION = "2.0.0"
SEED = 42
COVERAGE = 0.9
N_BANDS = 5
TIME_CUTOFF = 20150301
ZIP_FILLED = ("lat", "long", "sqft_living15", "sqft_lot15")

# Export is refused if the holdout result is worse than any of these.
GATES = {"r2_min": 0.90, "median_ape_max": 0.09, "coverage_min": 0.88, "coverage_max": 0.93}


def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_FILE)
    # A 1,620 sq ft home listed with 33 bedrooms is a known entry error.
    df = df[df["bedrooms"] <= FIELDS["bedrooms"]["max"]].reset_index(drop=True)
    date = pd.to_datetime(df["date"].astype(str), format="%Y%m%d")
    df["sale_year"], df["sale_quarter"] = date.dt.year, date.dt.quarter
    return df


def xgb_params(params: dict) -> dict:
    monotone = "(" + ",".join(str(int(f in MONOTONE_INCREASING)) for f in FEATURES) + ")"
    return {
        "objective": "reg:squarederror",
        "tree_method": "hist",
        "monotone_constraints": monotone,
        "seed": SEED,
        "nthread": int(os.getenv("TRAIN_THREADS", "4")),
        **{k: v for k, v in params.items() if k != "n_estimators"},
    }


def price_weights(price) -> np.ndarray:
    """A 10% miss on a $2M home matters more than on a $200K one.

    Without weights a log-price fit sacrifices waterfront and luxury homes and
    leaves estimates too low on average.
    """
    price = np.asarray(price, float)
    return price / price.mean()


def fit(df: pd.DataFrame, params: dict) -> xgb.Booster:
    data = xgb.DMatrix(
        feature_matrix(df),
        np.log(df["price"]),
        weight=price_weights(df["price"]),
        feature_names=list(FEATURES),
    )
    return xgb.train(xgb_params(params), data, num_boost_round=params["n_estimators"])


def predict_log(model: xgb.Booster, df: pd.DataFrame) -> np.ndarray:
    data = xgb.DMatrix(feature_matrix(df), feature_names=list(FEATURES))
    return model.predict(data).astype(float)


def metrics(price, predicted) -> dict:
    price, predicted = np.asarray(price, float), np.asarray(predicted, float)
    error = predicted - price
    ape = np.abs(error) / price
    return {
        "n": len(price),
        "rmse": round(float(np.sqrt(np.mean(error**2)))),
        "mae": round(float(np.mean(np.abs(error)))),
        "median_ape": round(float(np.median(ape)), 4),
        "within_20pct": round(float(np.mean(ape <= 0.2)), 4),
        "r2": round(float(1 - np.sum(error**2) / np.sum((price - price.mean()) ** 2)), 4),
        "mean_bias": round(float(error.mean())),
    }


def random_folds(df):
    return list(KFold(5, shuffle=True, random_state=SEED).split(df))


def zip_folds(df):
    return list(GroupKFold(5).split(df, groups=df["zipcode"]))


def out_of_fold(df, params, folds) -> np.ndarray:
    return out_of_fold_both(df, params, folds)[0]


def with_zip_values(df: pd.DataFrame, table: dict) -> pd.DataFrame:
    """The homes as a visitor enters them who gives only the ZIP code."""
    zones = df["zipcode"].astype(str).map(table)
    filled = {name: [zone[name] for zone in zones] for name in ZIP_FILLED}
    return df.assign(**filled)


def out_of_fold_both(df, params, folds, table=None) -> tuple[np.ndarray, np.ndarray]:
    """Held-out predictions from full inputs and, given a table, from ZIP values."""
    exact, typical = np.empty(len(df)), np.empty(len(df))
    for train, test in folds:
        model = fit(df.iloc[train], params)
        exact[test] = predict_log(model, df.iloc[test])
        if table:
            typical[test] = predict_log(model, with_zip_values(df.iloc[test], table))
    return exact, typical


# --- prediction intervals -------------------------------------------------


def _covering_error(residual) -> float:
    """The smallest log-error that covers COVERAGE of new homes (split conformal)."""
    r = np.sort(residual)
    rank = min(int(np.ceil((len(r) + 1) * COVERAGE)), len(r)) - 1
    return round(float(r[rank]), 4)


def calibrate(price, log_pred, waterfront) -> dict:
    """Interval widths by price level, with waterfront homes calibrated separately.

    Waterfront homes are under 1% of sales and much harder to predict, so widths
    learned from ordinary homes would be far too narrow for them.
    """
    residual = np.abs(np.log(np.asarray(price)) - log_pred)
    waterfront = np.asarray(waterfront) == 1
    predicted, inland = np.exp(log_pred)[~waterfront], residual[~waterfront]
    edges = np.round(np.quantile(predicted, np.linspace(0, 1, N_BANDS + 1))[1:-1])
    band = np.searchsorted(edges, predicted, side="left")
    return {
        "bands": [
            {
                "up_to": int(edges[i]) if i < N_BANDS - 1 else None,
                "half_width": _covering_error(inland[band == i]),
            }
            for i in range(N_BANDS)
        ],
        "waterfront_half_width": _covering_error(residual[waterfront]),
    }


def covered(price, log_pred, waterfront, interval) -> np.ndarray:
    edges = [b["up_to"] for b in interval["bands"][:-1]]
    widths = np.array([b["half_width"] for b in interval["bands"]])
    width = widths[np.searchsorted(edges, np.exp(log_pred), side="left")]
    width = np.where(np.asarray(waterfront) == 1, interval["waterfront_half_width"], width)
    return np.abs(np.log(np.asarray(price)) - log_pred) <= width


# --- tuning ---------------------------------------------------------------


def weighted_log_rmse(df, params, folds) -> float:
    """The training loss, measured on held-out homes."""
    residual = np.log(df["price"]) - out_of_fold(df, params, folds)
    return float(np.sqrt(np.average(residual**2, weights=price_weights(df["price"]))))


def tune(n_trials: int) -> None:
    dev = load_data().query("split == 'dev'").reset_index(drop=True)
    splits = {"random": random_folds(dev), "zip_held_out": zip_folds(dev)}
    rng = np.random.default_rng(SEED)
    candidates = [
        {
            "n_estimators": int(rng.integers(300, 1000)),
            "learning_rate": round(float(10 ** rng.uniform(-1.7, -0.9)), 4),
            "max_depth": int(rng.integers(3, 8)),
            "min_child_weight": int(rng.integers(1, 20)),
            "subsample": round(float(rng.uniform(0.6, 1.0)), 2),
            "colsample_bytree": round(float(rng.uniform(0.4, 0.9)), 2),
            "reg_lambda": round(float(10 ** rng.uniform(-1, 1.3)), 2),
        }
        for _ in range(n_trials)
    ]

    def run(params):
        scores = {
            name: round(weighted_log_rmse(dev, params, folds), 5) for name, folds in splits.items()
        }
        print(scores, params, flush=True)
        return {"params": params, "scores": scores, "mean": float(np.mean(list(scores.values())))}

    # XGBoost releases the GIL while training, so threads are enough here.
    with ThreadPoolExecutor(max_workers=4) as pool:
        trials = list(pool.map(run, candidates))
    best = min(trials, key=lambda t: t["mean"])
    record = {
        "method": f"{n_trials} random trials; "
        "mean of random and ZIP-held-out 5-fold price-weighted log-RMSE, dev rows",
        "cv_weighted_log_rmse": best["scores"],
        "params": best["params"],
    }
    PARAMS_FILE.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8", newline="\n")
    print("best", record)


# --- evaluation -----------------------------------------------------------


def zip_baseline(train, test) -> np.ndarray:
    """What a person might do: the ZIP's median price per sq ft times the area."""
    rate = train["price"] / train["sqft_living"]
    by_zip = rate.groupby(train["zipcode"]).median()
    return test["zipcode"].map(by_zip).fillna(rate.median()) * test["sqft_living"]


def segments(df, predicted) -> dict:
    groups = {
        "price_quartile": pd.qcut(df["price"], 4, labels=["lowest", "second", "third", "highest"]),
        "waterfront": df["waterfront"].map({0: "no", 1: "yes"}),
        "grade": pd.cut(df["grade"], [0, 6, 8, 10, 13], labels=["1-6", "7-8", "9-10", "11-13"]),
        "condition": pd.cut(df["condition"], [0, 2, 3, 5], labels=["1-2", "3", "4-5"]),
    }
    predicted = np.asarray(predicted)
    return {
        name: {
            str(value): metrics(df["price"][key == value], predicted[(key == value).to_numpy()])
            for value in key.cat.categories
        }
        for name, key in ((n, k.astype("category")) for n, k in groups.items())
    }


def evaluate(df: pd.DataFrame, params: dict) -> dict:
    dev = df[df["split"] == "dev"].reset_index(drop=True)
    holdout = df[df["split"] == "holdout"].reset_index(drop=True)

    table = zip_table(dev)
    oof, oof_typical = out_of_fold_both(dev, params, random_folds(dev), table)
    interval = calibrate(dev["price"], oof, dev["waterfront"])
    typical_interval = calibrate(dev["price"], oof_typical, dev["waterfront"])
    model = fit(dev, params)
    log_pred = predict_log(model, holdout)
    typical_pred = predict_log(model, with_zip_values(holdout, table))
    inside = covered(holdout["price"], log_pred, holdout["waterfront"], interval)

    zip_oof = out_of_fold(dev, params, zip_folds(dev))
    before, after = dev[dev["date"] < TIME_CUTOFF], dev[dev["date"] >= TIME_CUTOFF]
    time_pred = predict_log(fit(before, params), after)
    # Calibrated without the later sales, as it would have been at the time.
    earlier = before.reset_index(drop=True)
    earlier_oof = out_of_fold(earlier, params, random_folds(earlier))
    earlier_interval = calibrate(earlier["price"], earlier_oof, earlier["waterfront"])

    def coverage_of(part, prediction, spec=interval) -> float:
        hit = covered(part["price"], prediction, part["waterfront"], spec)
        return round(float(hit.mean()), 4)

    return {
        "holdout": {
            **metrics(holdout["price"], np.exp(log_pred)),
            "interval_coverage": round(float(inside.mean()), 4),
        },
        "holdout_zip_only": {
            **metrics(holdout["price"], np.exp(typical_pred)),
            "interval_coverage": coverage_of(holdout, typical_pred, typical_interval),
        },
        "cross_validation": metrics(dev["price"], np.exp(oof)),
        "zip_held_out": {
            **metrics(dev["price"], np.exp(zip_oof)),
            "interval_coverage": coverage_of(dev, zip_oof),
        },
        "later_sales": {
            **metrics(after["price"], np.exp(time_pred)),
            "interval_coverage": coverage_of(after, time_pred, earlier_interval),
            "trained_before": str(TIME_CUTOFF),
        },
        "baseline_zip_median_rate": metrics(holdout["price"], zip_baseline(dev, holdout)),
        "holdout_segments": segments(holdout, np.exp(log_pred)),
        "holdout_coverage_by_waterfront": {
            label: round(float(inside[(holdout["waterfront"] == v).to_numpy()].mean()), 4)
            for v, label in ((0, "no"), (1, "yes"))
        },
    }


def check_gates(result: dict) -> list[str]:
    h = result["holdout"]
    failures = []
    if h["r2"] < GATES["r2_min"]:
        failures.append(f"R2 {h['r2']} < {GATES['r2_min']}")
    if h["median_ape"] > GATES["median_ape_max"]:
        failures.append(f"median APE {h['median_ape']} > {GATES['median_ape_max']}")
    if not GATES["coverage_min"] <= h["interval_coverage"] <= GATES["coverage_max"]:
        failures.append(f"interval coverage {h['interval_coverage']} outside the allowed range")
    return failures


# --- export ---------------------------------------------------------------


def zip_table(df: pd.DataFrame) -> dict:
    table = {}
    for code, g in df.groupby("zipcode"):
        lat, long = round(float(g["lat"].median()), 4), round(float(g["long"].median()), 4)
        table[str(code)] = {
            "lat": lat,
            "long": long,
            "radius_km": round(float(haversine_km(g["lat"], g["long"], lat, long).max()), 2),
            "sqft_living15": int(g["sqft_living15"].median()),
            "sqft_lot15": int(g["sqft_lot15"].median()),
            "homes": len(g),
        }
    return table


def example_homes(df: pd.DataFrame) -> list[dict]:
    """Real sales spread across the price range, for the form's example button."""
    ordered = df[df["split"] == "holdout"].sort_values(["price", "id"])
    names = [n for n in FIELDS if n != "sqft_above"]
    rows = ordered.iloc[[int(len(ordered) * q) for q in (0.1, 0.35, 0.6, 0.85, 0.97)]]
    return [
        {n: (float(r[n]) if FIELDS[n]["type"] == "number" else int(r[n])) for n in names}
        for _, r in rows.iterrows()
    ]


def importance(model: xgb.Booster, df: pd.DataFrame) -> dict:
    sample = df.sample(2000, random_state=SEED)
    data = xgb.DMatrix(feature_matrix(sample), feature_names=list(FEATURES))
    mean_abs = np.abs(model.predict(data, pred_contribs=True)[:, :-1]).mean(axis=0)
    order = np.argsort(-mean_abs)
    return {FEATURES[i]: round(float(np.expm1(mean_abs[i])), 4) for i in order}


def export(df: pd.DataFrame, params: dict, result: dict) -> None:
    model = fit(df, params)
    table = zip_table(df)
    exact, typical = out_of_fold_both(df, params, random_folds(df), table)
    MODEL_DIR.mkdir(exist_ok=True)
    model_file = MODEL_DIR / "model.json"
    model.save_model(model_file)
    headline = ("holdout", "holdout_zip_only", "zip_held_out", "later_sales")
    metadata = {
        "model_version": MODEL_VERSION,
        "trained_on": datetime.date.today().isoformat(),
        "algorithm": "XGBoost regression on log price with monotonic constraints",
        "training_rows": len(df),
        "sales_period": "May 2014 to May 2015",
        "data_sha256": hashlib.sha256(DATA_FILE.read_bytes()).hexdigest(),
        "model_sha256": hashlib.sha256(model_file.read_bytes()).hexdigest(),
        "libraries": {"python": platform.python_version(), "xgboost": xgb.__version__},
        "params": params,
        "features": list(FEATURES),
        "metrics": {name: result[name] for name in headline},
        "interval": {
            "coverage": COVERAGE,
            "exact": calibrate(df["price"], exact, df["waterfront"]),
            "zip_typical": calibrate(df["price"], typical, df["waterfront"]),
        },
        "importance": importance(model, df),
        "examples": example_homes(df),
        "zip_table": table,
    }
    (MODEL_DIR / "metadata.json").write_text(
        json.dumps(metadata, indent=1) + "\n", encoding="utf-8", newline="\n"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tune", action="store_true", help="search parameters instead of training")
    parser.add_argument("--trials", type=int, default=24)
    args = parser.parse_args()
    if args.tune:
        tune(args.trials)
        return 0

    params = json.loads(PARAMS_FILE.read_text(encoding="utf-8"))["params"]
    df = load_data()
    result = evaluate(df, params)
    REPORT_FILE.parent.mkdir(exist_ok=True)
    REPORT_FILE.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({k: v for k, v in result.items() if k != "holdout_segments"}, indent=2))
    failures = check_gates(result)
    if failures:
        print("Not exported. Failed quality gates:", "; ".join(failures))
        return 1
    export(df, params, result)
    print("Exported to", MODEL_DIR)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
