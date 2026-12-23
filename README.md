# Residential Property Valuation

Estimates what a King County, Washington home would have sold for between May
2014 and May 2015, with a prediction range and an explanation of what moved the
estimate. It runs as a web page and API, on Vercel (Node.js) or in a container
(Python).

![The web page showing an estimate, its likely range and the factors behind it](docs/screenshot.jpg)

> **Estimates are in 2014–15 prices, not today's.** This is a demonstration, not
> an appraisal. Do not use it for lending, insurance, tax or purchase decisions.
> See the [model card](docs/MODEL_CARD.md).

## Accuracy

Every figure comes from [`reports/evaluation.json`](reports/evaluation.json),
which the training command writes.

| Test | Typical (median) error | Within 20% | RMSE | R² | 90% range covers |
|---|---|---|---|---|---|
| Held-out homes, same areas | 8.7% | 83% | $112,017 | 0.907 | 90% |
| Held-out homes, only the ZIP code given as location | 9.7% | 79% | $129,802 | 0.876 | 90% |
| ZIP codes the model never saw | 10.5% | 76% | $133,130 | 0.862 | 86% |
| Later sales (trained before March 2015) | 10.6% | 81% | $121,200 | 0.883 | 88% |
| *Baseline: ZIP median price per sq ft* | *14.8%* | *63%* | *$175,336* | *0.773* | |

The ranges aim to cover 90%. They fall short in new areas and for later sales, and
they are wider when location details are filled in from the ZIP code.

## Run it

You need [uv](https://docs.astral.sh/uv/) for Python, or Node.js 20 or later.

```bash
# Python service: page on http://127.0.0.1:8000, API docs on /docs
uv sync
uv run uvicorn valuation.server:app

# The same page and API on the Node functions Vercel runs: http://127.0.0.1:3000
npm run dev

# Container
docker build -t property-valuation .
docker run -p 8000:8000 property-valuation

# Command line
uv run python -m valuation.cli --zipcode 98052 --bedrooms 4 --bathrooms 2.5 \
    --sqft_living 2400 --sqft_lot 8000 --floors 2 --yr_built 1995
```

To deploy on Vercel, import the repository. `vercel.json` has all the settings.

## API

`POST /api/predict` with `Content-Type: application/json`:

```json
{
  "zipcode": 98052, "bedrooms": 4, "bathrooms": 2.5, "sqft_living": 2400,
  "sqft_lot": 8000, "floors": 2, "yr_built": 1995
}
```

Those seven fields are required. Every field, range and default is in
[`shared/schema.json`](shared/schema.json). `sqft_living` includes the basement.
Give coordinates and nearby home sizes if you have them. Otherwise typical values
for the ZIP code are used, `notes` says so, and the range is wider.

```json
{
  "predicted_price": 613175,
  "interval": { "low": 472600, "high": 795563, "coverage": 0.9 },
  "explanation": {
    "baseline_price": 636504,
    "raises": [{ "feature": "lat", "label": "North-south location", "effect": 0.1642 }],
    "lowers": [{ "feature": "grade", "label": "Construction grade", "effect": -0.1059 }],
    "other_effect": -0.0568
  },
  "valued_as_of": "2015 Q2",
  "notes": ["Location not given: used the centre of the ZIP code."],
  "model_version": "2.0.0"
}
```

The lists are shortened here. Effects multiply: the baseline times every
`1 + effect` gives the estimate.

| Status | Meaning |
|---|---|
| 400, 413, 415 | Malformed JSON, body over 16 KB, or not `application/json` |
| 405 | Wrong method |
| 422 | Invalid property; `details` lists each field and problem |
| 429 | Over 60 requests a minute from one address; see `Retry-After` |
| 500 | Our fault; `request_id` finds the error in the log |

`GET /api/health` reports readiness and `GET /api/metadata` describes the model
and form fields.

## Operating notes

- **Rate limit.** Set `RATE_LIMIT_PER_MINUTE` to change it. It counts per process,
  so on Vercel add a firewall rule if you need a hard limit.
- **Behind a proxy**, set uvicorn's `FORWARDED_ALLOW_IPS` to the proxy address.
  Otherwise all visitors share one rate limit.
- **Logs** hold the request id, status and duration, never the submitted property.

## How it works

```
shared/schema.json   Fields, ranges and labels: read by Python, Node and the page
valuation/           Python: validation, features, model, training, server, CLI
node/ and api/       Node: the same validation and model with no npm dependencies
public/              The web page
models/              Trained model and metadata, as JSON
data/                Cleaned sales, with the train and holdout split
tests/               Tests, and fixtures that both languages must satisfy
research/            Version 1 and the satellite image experiments (not deployed)
```

The model is XGBoost on log price with 22 features. It is constrained so that a
larger or better home never gets a lower estimate.

There are two implementations because the Vercel deployment runs without Python.
`tests/fixtures/golden.json` holds Python's answers for about 130 homes and every
validation case, and the Node tests fail if Node disagrees.

## Development

```bash
make check    # lint and all tests
make train    # evaluate, check quality gates, export the model, refresh fixtures
make tune     # search model parameters
```

Training refuses to export a model that misses its accuracy or coverage gates.

- [Model card](docs/MODEL_CARD.md): intended use, limits and known weak spots
- [Audit](docs/AUDIT.md): what was wrong in version 1 and how it was fixed
- [Project chronicle](docs/PROJECT_CHRONICLE.md): current state and history

## Data

King County house sales, May 2014 to May 2015: 16,110 homes after keeping the
latest sale of each. One entry error (33 bedrooms in 1,620 sq ft) is dropped.
