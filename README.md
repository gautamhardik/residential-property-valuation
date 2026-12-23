<div align="center">

<img src="docs/images/banner.webp" width="100%" alt="Maquette. Every price, to scale. King County home prices, 2014–15. Beside the name, a scale model of a waterfront home">

# Maquette

**Describe a home. Watch it take shape. See what it would have sold for, and why.**

*A maquette is the small scale model an architect makes before the real thing.*

[![CI](https://github.com/gautamhardik/residential-property-valuation/actions/workflows/ci.yml/badge.svg)](https://github.com/gautamhardik/residential-property-valuation/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-1f4d3a?logo=python&logoColor=white)
![Node 20+](https://img.shields.io/badge/Node-20%2B-1f4d3a?logo=nodedotjs&logoColor=white)
![XGBoost](https://img.shields.io/badge/model-XGBoost-c8552b)
![three.js](https://img.shields.io/badge/3D-three.js-1d1b18?logo=threedotjs&logoColor=white)

[**Open the live app**](https://propertyvaluationbyhardik.vercel.app) &nbsp;·&nbsp;
[Watch the demo with sound](docs/demo.mp4) &nbsp;·&nbsp;
[Run it](#run-it) &nbsp;·&nbsp;
[API](#api) &nbsp;·&nbsp;
[Model card](docs/MODEL_CARD.md)

<a href="docs/demo.mp4"><img src="docs/images/demo.webp" width="920" alt="Animated preview: the Maquette logo, then a 3D model of a home changes as the form is filled in, then an estimated price, a likely range and the reasons appear, and the season changes with the sale date"></a>

</div>

> [!IMPORTANT]
> **Estimates are in 2014–15 prices, not today's.** The model learned from King
> County, Washington sales between May 2014 and May 2015. This is a demonstration,
> not an appraisal. Do not use it for lending, insurance, tax or purchase decisions.

## What Maquette does

| Feature | What it means |
|---|---|
| **A price with a range** | Every estimate comes with a range built to hold about 9 in 10 similar homes. |
| **The reasons** | The page lists what raised and lowered the price, and by how much. |
| **A model that follows the form** | Floors, lot, view, waterfront and build grade all change the 3D home as you type. |
| **Sensible behaviour** | More living area or better quality never lowers the estimate. The model is built that way and tests check it. |
| **Honest limits** | Accuracy is also measured on ZIP codes and dates the model never saw. |

Even the sale date shows. This is one home in four seasons:

<img src="docs/images/seasons.webp" width="100%" alt="The same waterfront home as a 3D model in winter, spring, summer and autumn">

## How accurate is it?

<img src="docs/images/accuracy.svg" width="100%" alt="Bar chart of median error: homes held out of training 8.7%, only the ZIP code known 9.7%, ZIP codes never seen 10.5%, later sales 10.6%, baseline 14.8%">

<details>
<summary><b>All the numbers</b></summary>

| Test | Median error | Within 20% | RMSE | R² | 90% range covers |
|---|--:|--:|--:|--:|--:|
| Homes held out of training | 8.7% | 83% | $112,017 | 0.907 | 90% |
| Only the ZIP code known | 9.7% | 79% | $129,802 | 0.876 | 90% |
| ZIP codes never seen | 10.5% | 76% | $133,130 | 0.862 | 86% |
| Later sales (trained before March 2015) | 10.6% | 81% | $121,200 | 0.883 | 88% |
| *Baseline: ZIP median price per sq ft* | *14.8%* | *63%* | *$175,336* | *0.773* | |

Every figure comes from [`reports/evaluation.json`](reports/evaluation.json), which
the training command writes.

</details>

**Where it is weak**

- **Waterfront homes** are under-predicted. The holdout has only 21 of them.
- **New areas and later sales:** the range covers 86% and 88% of homes, not the 90% it aims for.
- **Homes in poor condition** are often further off: the median error is 22%, measured on 35 homes.

### What changed from version 1

Version 1 leaned on average prices per ZIP code. It did slightly better in areas it
knew and much worse in areas it did not. Version 2 gives up some accuracy in familiar
areas and on later sales to gain far more in new ones.

| Median error | Version 1 | Version 2 |
|---|--:|--:|
| Homes held out of training | **8.5%** | 8.7% |
| ZIP codes never seen | 15.8% | **10.5%** |
| Later sales | **9.4%** | 10.6% |

The [audit](docs/AUDIT.md) lists everything that was wrong and how it was fixed.

## Run it

You need [uv](https://docs.astral.sh/uv/) for Python, **or** Node.js 20 to 24. Pick one:

**Node** (the same functions Vercel runs, nothing to install)

```bash
npm run dev          # http://127.0.0.1:3000
```

**Python** (interactive API docs on `/docs`)

```bash
uv sync
uv run uvicorn valuation.server:app          # http://127.0.0.1:8000
```

**Docker**

```bash
docker build -t property-valuation .
docker run -p 8000:8000 property-valuation   # http://127.0.0.1:8000
```

**Command line**

```bash
uv run python -m valuation.cli --zipcode 98052 --bedrooms 4 --bathrooms 2.5 \
    --sqft_living 2400 --sqft_lot 8000 --floors 2 --yr_built 1995
```

To deploy on Vercel, import the repository. `vercel.json` has all the settings.

## API

Seven fields are enough:

```bash
curl -X POST http://127.0.0.1:3000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"zipcode": 98052, "bedrooms": 4, "bathrooms": 2.5, "sqft_living": 2400,
       "sqft_lot": 8000, "floors": 2, "yr_built": 1995}'
```

```jsonc
{
  "predicted_price": 613175,
  "interval": { "low": 472600, "high": 795563, "coverage": 0.9 },
  "explanation": {
    "baseline_price": 636504,
    "raises": [{ "feature": "lat", "label": "North-south location", "effect": 0.1642 }],      // shortened
    "lowers": [{ "feature": "grade", "label": "Construction grade", "effect": -0.1059 }],     // shortened
    "other_effect": -0.0568
  },
  "valued_as_of": "2015 Q2",
  "notes": ["Location not given: used the centre of the ZIP code."],                          // shortened
  "model_version": "2.0.0"
}
```

Effects multiply: the baseline times every `1 + effect` gives the estimate. If you
have coordinates and nearby home sizes, send them. Otherwise typical values for the
ZIP code are used, `notes` says so, and the range is wider.

<details>
<summary><b>Fields, other endpoints and errors</b></summary>

Every field, range and default is in [`shared/schema.json`](shared/schema.json).
`sqft_living` includes the basement.

| Endpoint | Purpose |
|---|---|
| `POST /api/predict` | Estimate one home |
| `GET /api/metadata` | Model details, accuracy and form fields |
| `GET /api/health` | Readiness and model version |

| Status | Meaning |
|---|---|
| 400, 413, 415 | Malformed JSON, body over 16 KB, or not `application/json` |
| 405 | Wrong method |
| 422 | Invalid property; `details` lists each field and problem |
| 429 | Over 60 requests a minute from one address; see `Retry-After` |
| 500 | Our fault; `request_id` finds the error in the log |

</details>

<details>
<summary><b>Running it in production</b></summary>

- **Rate limit.** Set `RATE_LIMIT_PER_MINUTE` to change it. It counts per process,
  so on Vercel add a firewall rule if you need a hard limit.
- **Behind a proxy**, set uvicorn's `FORWARDED_ALLOW_IPS` to the proxy address.
  Otherwise all visitors share one rate limit.
- **Logs** hold the request id, status and duration, never the submitted property.

</details>

## How it works

<img src="docs/images/architecture.svg" width="100%" alt="Training exports one model. A Python service and a Node service read that model and the same shared rules, tests compare their answers, and the web page talks to either.">

- **The model** is XGBoost on log price with 22 features. Ranges come from the errors
  it made on homes it had not trained on. Explanations use TreeSHAP.
- **Two services, one answer.** Vercel runs the app without Python, so the model also
  runs in plain Node. The tests compare the two on 134 homes and 31 validation cases.
- **The page** has no build step. Its 3D scene is an illustration: it is never sent to
  the API and does not affect the estimate. Without WebGL, or with "reduce motion" on,
  the page still works.

```text
shared/schema.json   Fields, ranges and labels, read by Python, Node and the page
valuation/           Python: validation, features, model, training, server, CLI
node/  api/          Node: the same validation and model, no npm dependencies
public/              The web page, its 3D scene, and three.js in public/vendor/
models/              Trained model and metadata, as JSON
data/                Cleaned sales, with the train and holdout split
tests/               Tests, and fixtures that both languages must satisfy
research/            Version 1 and the satellite image experiments (not deployed)
```

## Development

```bash
make check    # lint and all tests
make train    # evaluate, check quality gates, export the model, refresh fixtures and the chart
make tune     # search model parameters
```

Training refuses to export a model that misses its accuracy or coverage gates.

| Document | What is in it |
|---|---|
| [Model card](docs/MODEL_CARD.md) | Intended use, limits and known weak spots |
| [Audit](docs/AUDIT.md) | What was wrong in version 1 and how it was fixed |
| [Project chronicle](docs/PROJECT_CHRONICLE.md) | Current state, decisions and history |

## Data and credits

- **Data:** King County house sales, May 2014 to May 2015. 16,110 homes after keeping
  the latest sale of each; one entry error (33 bedrooms in 1,620 sq ft) is dropped.
- **Libraries:** [XGBoost](https://xgboost.ai), [FastAPI](https://fastapi.tiangolo.com),
  and [three.js](https://threejs.org) r184 (MIT, copied unchanged into `public/vendor/`).
- **Demo video:** original music; the voice is synthetic
  ([Chatterbox](https://github.com/resemble-ai/chatterbox), MIT).
- **Name and logo:** made for this project. The name has not been checked as a trademark.
- **Licence:** none has been chosen yet, so no rights to reuse this code are granted.
