# Project Chronicle — Residential Property Valuation

> **Last updated:** 2026-12-23 · **Status:** version 2.0.0 in [pull request 1](https://github.com/gautamhardik/residential-property-valuation/pull/1), checks passing, not merged · **Headline result:** holdout median error 8.7%, R² 0.907; unseen ZIPs 10.5% (version 1: 15.8%)
> **Upstream:** https://github.com/gautamhardik/residential-property-valuation, cloned at `1ec607d`

## 0. Briefing (read this first)
- **Task:** estimate King County, WA sale prices (May 2014 – May 2015) with a range and an explanation, as a web page and API.
- **Where we are:** version 1 was audited and rebuilt as 2.0.0 on branch `version-2`. Its checks and preview deployment pass. The public site still runs version 1.
- **What the system is:** our validation, features, training and two serving stacks (Python, Node) around the XGBoost library.
- **Main strategic fact:** version 1's live model got a different `zip_freq` from the one it was evaluated with, and relied on ZIP price averages that fail in new areas.
- **Next decision (owner):** merge (a push to `main` deploys), choose a licence, decide where the 140 MB archive should live.
- **Do not break:** §8 rules 1–3.

## 1. Project Overview
| Item | Value |
| :--- | :--- |
| Goal | Dated price estimates with honest uncertainty; a demonstration, not an appraisal |
| Success metric | Holdout R² ≥ 0.90, median error ≤ 9%, 90% interval covering 88–93% (`GATES` in `valuation/training.py`) |
| Constraints | Vercel runs Node without Python, so the model is implemented twice |

## 2. Current State & Next Steps
1. **[P0]** Review and merge pull request 1. *Done when:* `/api/health` on the live site returns `2.0.0`.
2. **[P1]** Choose a licence and confirm the data may be redistributed.
3. **[P2]** Move the large files in `research/` to a release or Git LFS.
4. **[P2]** More waterfront sales, or a separate waterfront model.

## 3. Methodology — How the System Works Now
| Stage | What it does | Origin | File |
| :--- | :--- | :--- | :--- |
| Contract | Fields, ranges, labels | ours | `shared/schema.json` |
| Validation | Strict types, ranges, cross-field and ZIP checks | ours | `valuation/schema.py`, `node/schema.js` |
| Features | 22 per-home features, no lookups fitted to prices | ours | `valuation/features.py`, `node/scorer.js` |
| Model | Log price, price-weighted, monotonic constraints | XGBoost | `valuation/training.py` |
| Interval | Cross-validated errors by price band; separate waterfront group; wider set when location is filled from the ZIP | ours (split conformal method) | `valuation/training.py` |
| Explanation | TreeSHAP on log price | XGBoost; Node port of its algorithm | `valuation/model.py`, `node/treeshap.js` |
| Serving | FastAPI; Vercel functions | ours | `valuation/server.py`, `api/`, `node/http.js` |

## 4. Inputs
| Input | Location | Size | Notes |
| :--- | :--- | :--- | :--- |
| Training sales | `data/train.csv.gz` | 16,110 rows | `split` keeps version 1's 80/20 split; one 33-bedroom error is dropped in code |
| Unlabelled homes | `data/test.csv.gz` | 5,404 rows | Used only for fixtures |

## 5. Outputs & Artifacts
| Artifact | Location | Status |
| :--- | :--- | :--- |
| Model, metadata | `models/` (checksums in `metadata.json`) | current, not deployed |
| Evaluation | `reports/evaluation.json` | current |
| Golden cases | `tests/fixtures/golden.json` | current |
| Audit, model card | `docs/AUDIT.md`, `docs/MODEL_CARD.md` | current |
| Page screenshot | `docs/screenshot.jpg` (used in `README.md`) | current, taken from the final container |
| Version 1 and imagery research | `research/` | frozen archive |

## 6. Results Ledger
Version 1 rows for the same folds come from a one-off script; the rest from `reports/evaluation.json` at the time.
| ID | What changed | Result | Verdict |
| :--- | :--- | :--- | :--- |
| B0 | Version 1 as evaluated, holdout | RMSE 102,066 · R² 0.923 (published: 103,803 / 0.9205, other library version) | baseline |
| B1 | Version 1 as served, holdout | RMSE 102,613 · R² 0.922 · median error 8.5% | baseline |
| B2 | Version 1 as served, unseen ZIPs | RMSE 163,178 · median error 15.8% | main weakness |
| E1 | No ZIP encoding, log price, constraints | Unseen ZIPs: median error 10.1% | adopted |
| E2 | E1 with deep trees (depth 7), unweighted | Holdout R² 0.917, waterfront bias −329K | rejected: waterfront |
| E3 | Price weights, 22 features, constraints that hold for real edits | Holdout R² 0.907, 8.7%; unseen ZIPs 10.5%; waterfront bias −247K | **2.0.0** |

An earlier entry gave 103,970 and 104,969 for B0 and B1. Those runs kept the 33-bedroom row and used the original loading code.

## 7. Evaluation — What to Trust
- **Unseen ZIPs** is the best guide to new areas. **Later sales** shows the model lags a rising market.
- **Holdout:** version 1 was selected on it, and version 2's results on it were seen during development. Slightly optimistic.
- Waterfront figures rest on 21 holdout homes.

## 8. Rules & Invariants
| # | Rule | Why |
| :--- | :--- | :--- |
| 1 | A feature may depend only on the home being scored | Version 1's skew (`docs/AUDIT.md`, item 1) |
| 2 | After changing model, features or validation: retrain, then `python -m tests.make_golden` | Keeps Python and Node equal |
| 3 | Choose models on `dev` rows only | Version 1 chose on the holdout |
| 4 | No feature that falls as the home grows | Breaks "a larger home never gets a lower estimate" |
| 5 | Test constraints by editing raw inputs, not one matrix column | The column test passed while the promise was broken |

## 9. Dead Ends
| Approach | Result | Rule |
| :--- | :--- | :--- |
| Out-of-fold ZIP target encoding | Still 16% median error on unseen ZIPs | Do not encode ZIP prices |
| Adding sale quarter for seasonality | No change on later sales | One year cannot separate season from trend |
| Gamma or Tweedie loss for waterfront | No improvement | Price weights and shallower trees helped instead |
| Satellite imagery (version 1) | Did not beat tabular data | See `research/reports/` |

## 10. Lessons (strategic)
- Test the path users hit. Version 1's evaluation was sound for a model nobody was served.
- Look at segments before headlines. Holdout R² hid a large waterfront error.
- A second reviewer found faults that the author's own tests were shaped to miss.

## 11. Known Issues & Uncertainties
- Not live. Only a preview deployment has been tested.
- Four Vercel projects build this repository on every push. `propertyvaluationbyhardik` is the public one; the other three look like leftovers.
- Waterfront homes are under-predicted.
- The rate limit is per process.
- No licence file; redistribution terms of the data are unconfirmed.
- An empty body gets 422 on Vercel and 400 from the Python service (seen on the preview). Harmless.

## 12. Environment & How to Run
`uv sync`, then `uv run uvicorn valuation.server:app` or `npm run dev`. Checks: `make check`. Training: `make train` (about a minute), `make tune` (several minutes).

On Windows, background processes can be throttled heavily (seen here as 10–20× slower). That is the operating system, not the code.

## 13. Session Log (newest first)
### S-2026-12-23 — Audit and rebuild as 2.0.0
- **Intent:** clone, audit, fix everything found, repeat until clean.
- **Changes:** `+` `valuation/`, `node/`, `shared/`, `data/`, `models/`, `tests/`, `public/app.js`, `public/styles.css`, `pyproject.toml`, `uv.lock`, docs; `~` `api/`, `public/index.html`, `Dockerfile`, `vercel.json`, CI, `Makefile`, `README.md`; original tree moved to `research/`; `-` old app, its tests and scripts that depended on it.
- **Results:** 75 Python and 8 Node tests pass. Container and page checked by hand. Scoring takes about 13 ms per home in Node.
- **Final check:** the files git would commit (without `research/`) were exported to an empty folder; all 83 tests and the linter pass there. `docs/screenshot.jpg` was then current with the final page.
- **Review loop:** a second, independent review found ten further defects in the rebuild, including rules 4 and 5 above and example coordinates that stayed in the form. Nine were fixed; the tenth only affects the order of errors for unknown numeric field names.
- **Decisions:** keep both serving stacks; drop ZIP prices as a feature; accept about 0.2 points of median error for the size guarantee.
- **Pull request:** commit `44da2be` pushed to `version-2`; pull request 1 opened. All 7 CI jobs passed (Python 3.11 and 3.13 on Linux and Windows, Node 20 and 24, Docker).
- **Preview:** API, error codes, security headers and page checked on the `propertyvaluationbyhardik` preview; prices match local ones; source and data files are not served. Requests took 0.5–0.8 s from India.
- **Next:** §2.

## 14. Glossary
| Term | Meaning |
| :--- | :--- |
| Skew | A model receiving different inputs live from those it was tested on |
| Coverage | The share of true prices that fall inside the stated range |
| Unseen ZIPs | Cross-validation in which whole ZIP codes are held out |
