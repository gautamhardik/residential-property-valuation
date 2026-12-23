# Audit of version 1

Reviewed on 23 December 2026 at commit `1ec607d`. Every item was reproduced by
running the code. Items marked **live** were also seen on the deployed site.
"Fixed" means fixed in version 2.0.0 and covered by a test, unless noted.

## Critical: the estimates were not what they claimed to be

| # | Finding | Evidence | Status |
|---|---|---|---|
| 1 | **The deployed model received different inputs from the evaluated one (live).** `zip_freq` was the ZIP's share of whatever batch was being scored, so a single request always got 1.0. In training it ranged from 0.002 to 0.028. | The same 5,404 homes scored through the API and in `submission.csv` differ by 3.8% (median) and up to 38%. | Fixed: each feature depends only on the home itself |
| 2 | **Nonsense input got a confident price.** Text, booleans, lists and impossible places were accepted. | `sqft_living: "abc"` returned $806,408. The North Pole returned $326,176. Sale year 9999 returned $567,135. | Fixed: strict validation |
| 3 | **Python and Node disagreed.** Node joined text and numbers, so `"3"` bedrooms became `"31"`. | $557,597 in Python, $558,232 in Node. | Fixed: both must pass the same cases |
| 4 | **Prices from 2014–15 were presented as "Estimated market value"** with no date. | Page text (live). | Fixed: dated on the page, in the API and in the CLI |
| 5 | **The default home and all five examples were impossible.** Coordinates did not match the ZIP, areas did not add up, and one home sold in 2015 was "renovated in 2018". | ZIP 98065 lies between longitudes −121.89 and −121.74; the default used −122.23. | Fixed: examples are real sales |

## High: evaluation and modelling

| # | Finding | Evidence | Status |
|---|---|---|---|
| 6 | **Weak outside known ZIPs.** The model leaned on a table of average prices per ZIP. | With whole ZIPs held out, median error is 15.8% against 8.5% on a random split. | Fixed: table removed, now 10.5% |
| 7 | **The spatial test was a single cluster.** `int(8 * 0.2)` picks one of eight clusters: 454 homes. The published "spatial R² 0.809" rests on it, as does part of the case against CatBoost. | `split_validation.py` | Fixed: five folds of whole ZIPs |
| 8 | **The README misreported that test.** "99.6% of spatial-validation points are within 1 km of a training point" was measured on the random split. | `split_validation.py` computes it before the spatial split. | Fixed |
| 9 | **The holdout was used to choose the model**, then quoted as its unbiased result. | `tune_models.py` ranks models by holdout RMSE. | Fixed: choices use the training split only (see the note below) |
| 10 | **No usable uncertainty.** The "error band" was a median error, so half of all homes fall outside it. | `explain.py` | Fixed: 90% intervals; 90% covered on the holdout |
| 11 | **Basement counted twice.** `total_sqft` added the basement to a living area that already includes it. A test asserted the wrong value. | Living area equals above-ground plus basement in every row. | Fixed: feature removed |
| 12 | **The default sale date, 2015 Q3, is after the data ends.** | The data stops in May 2015. | Fixed: only quarters in the data are accepted |
| 13 | **The README's feature table did not match the code**: four formulas were wrong and `has_view` did not exist. | `build_features.py` | Fixed |

## High: engineering

| # | Finding | Evidence | Status |
|---|---|---|---|
| 14 | **Two of the five Node checks could not run** outside the author's computer. | Absolute path in `test_prediction.js` and `test_shap.js`. | Fixed |
| 15 | **CI never ran the code that is deployed.** Only Python was tested; production is Node. | `ci.yml` | Fixed: Python, Node and the container |
| 16 | **Some tests could not fail.** The regression test compared a value with itself. `test_api.js` always exited 0. Another asserted that latitude 90 is accepted. | `test_core.py`, `test_api.js` | Fixed: replaced |
| 17 | **Internal errors were reported as the user's mistake** (422) and were not logged. | `api/predict.js`, `main.py` | Fixed: 500, a request id and a log line |
| 18 | **The health check did not check the model.** It returned "ok" without loading it. | `api/health.js` | Fixed |
| 19 | **Models were stored as pickles**, which can run code when loaded and already produced an XGBoost version warning. | `*.joblib` | Fixed: JSON with checksums |
| 20 | **Nothing was pinned**, so builds could change without warning. The container ran as root and included tests and about 140 MB of research files. | `requirements.txt`, `Dockerfile` | Fixed: lock file, non-root user, allow-listed files |
| 21 | **The data-loading code could not be imported** after `make install`: it needed the image-download packages. | `src/data/__init__.py` | Fixed |
| 22 | **A checksum test failed on Windows** because line endings changed the file. | `pytest`: 1 failed, 28 passed | Fixed: `.gitattributes` |

## Medium

- No security headers, request size limit, rate limit or content-type check. Fixed.
  The rate limit is per process, so it is not a defence against an attack.
- Rules, labels and accuracy figures were copied between Python, Node and the page.
  Fixed: one schema file, and the page reads its figures from the API.
- `uvicorn app.backend.main:app`, the command in the file's own instructions, served
  a page whose API calls returned 404. Fixed.
- `vercel.json` used the deprecated `builds` setting. Fixed; checked with a local
  `vercel build`, not with a deployment.
- Prices were shown to the cent. Fixed: whole dollars.

## Accuracy: version 1 against version 2

Both versions were scored with the same rows, folds and metrics. Version 1 is
scored as it was deployed.

| Test | | Median error | Within 20% | RMSE | Average bias |
|---|---|---|---|---|---|
| Random holdout | v1 | 8.5% | 83% | $102,613 | +$3,178 |
| | v2 | 8.7% | 83% | $112,017 | +$1,167 |
| Cross-validation | v1 | 9.1% | 81% | $120.2K | +$13.5K |
| | v2 | 8.7% | 82% | $115,096 | +$2,592 |
| Unseen ZIPs | v1 | 15.8% | 59% | $163,178 | +$8,538 |
| | v2 | 10.5% | 76% | $133,130 | +$4,598 |
| Later sales | v1 | 9.4% | 81% | $124,613 | −$17,767 |
| | v2 | 10.6% | 81% | $121,200 | −$27,877 |

**Version 2 is clearly better in areas it has not seen, and that is the main gain
in accuracy.** Elsewhere the two are close:

- On the 3,222 holdout homes version 1 has the lower median error and RMSE. Those are
  the rows it was selected on.
- In cross-validation over 12,887 other homes version 2 is slightly ahead.
- On later sales version 2 has the lower RMSE and version 1 the lower median error.
- Waterfront homes are under-predicted more by version 2 (−$247,392 on average,
  against −$124,356 as version 1 reported) on 21 homes. They now get a much wider
  range, which covers 95% of them.

The rule that a larger home never gets a lower estimate costs about 0.2 points of
median error. It was kept because breaking it would make the estimates hard to trust.

**A note on the holdout.** Version 1 was selected on these holdout rows. Version 2
was not tuned on them, but its holdout results were looked at during development
and showed two problems: waterfront homes were under-covered, then under-predicted.
Both fixes were chosen on training rows alone. Even so, treat the holdout figure as slightly
optimistic and the unseen-ZIP figure as the better guide to new areas.

## Left for the owner

- **No licence.** Without one, nobody else may legally reuse the code. That choice
  is yours.
- **Data terms.** The repository now includes the cleaned sales as CSV; version 1
  already had them as pickles. Confirm that you may redistribute them.
- **Repository size.** `research/` holds about 140 MB of model files and image
  embeddings. Moving them to a release or to Git LFS would speed up cloning.
- **The live site still runs version 1** until version 2 is pushed.
- **A hard rate limit** needs a firewall rule in the Vercel dashboard.
