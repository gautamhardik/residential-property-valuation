# Model card: King County sale prices, version 2.0.0

## What it does

Estimates the sale price of a single home in King County, Washington, sold between
May 2014 and May 2015, with a 90% prediction interval.

**Suitable for** learning, demonstration and exploring this dataset.

**Not suitable for** lending, insurance, tax assessment, setting an asking price or
any decision about a person. It has not been tested for fair-lending compliance.
Location strongly affects the estimate, and location is closely linked to race and
income, so the model can repeat historical patterns in who lives where.

## Model

- XGBoost regression on log price, 16,109 homes, 22 features.
- Homes are weighted by price, so waterfront and luxury homes are not ignored.
- More living area, a better grade, condition or view, more bathrooms, waterfront or
  larger nearby homes can never lower the estimate.
- ZIP code is not a feature. It is used to check coordinates and to fill in values
  left blank.
- Parameters came from 32 random trials scored on random folds and on folds of whole
  ZIPs, using the 80% training split only.
- Intervals use cross-validated errors, grouped by predicted price, with waterfront
  homes in a group of their own. A second, wider set applies when location details
  are filled in from the ZIP code.

## Performance

| Test | Homes | Median error | Within 20% | R² | Interval covers |
|---|---|---|---|---|---|
| Holdout | 3,222 | 8.7% | 83% | 0.907 | 90% |
| Holdout, ZIP code only | 3,222 | 9.7% | 79% | 0.876 | 90% |
| Unseen ZIPs | 12,887 | 10.5% | 76% | 0.862 | 86% |
| Later sales | 2,827 | 10.6% | 81% | 0.883 | 88% |

### Where it is weakest (holdout)

| Group | Homes | Median error | Within 20% | Average bias |
|---|---|---|---|---|
| Waterfront | 21 | 15.2% | 71% | −$247,392 |
| Condition 1–2 | 35 | 22.2% | 40% | +$14,089 |
| Grade 1–6 | 334 | 11.4% | 69% | +$3,790 |
| Grade 11–13 | 60 | 10.1% | 83% | −$21,576 |
| Cheapest quarter | 807 | 9.8% | 76% | +$19,453 |
| Most expensive quarter | 806 | 9.5% | 82% | −$35,373 |
| Not waterfront | 3,201 | 8.7% | 83% | +$2,798 |

- **Waterfront homes** are the weakest group. There are about 110 in all the data, so
  their interval is very wide and even their error figures are uncertain.
- **Rising prices.** The model cannot extend a trend. Trained on sales before March
  2015, it was $27,877 too low on average for the sales that followed.
- **New areas.** Intervals cover 86% of homes in unseen ZIPs, not 90%.

## Explanations

Effects come from TreeSHAP on log price and multiply together. They describe how the
model reached its number, not what would happen if the home changed.

## Retraining

`make train` evaluates the model, refuses to export it if R² falls below 0.90, median
error exceeds 9% or interval coverage leaves 88–93%, and records data and model
checksums in `models/metadata.json`. New data must include a `split` column.
