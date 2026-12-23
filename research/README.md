# Research archive (version 1)

The original project as it stood before the 2.0 rebuild, moved here unchanged so
its paths still resolve relative to this folder. **Nothing in here is deployed.**

- `src/`, `scripts/`, `notebooks/`: version 1 tabular code and the satellite
  imagery experiments.
- `models/`, `preprocessed/`, `predictions/`, `reports/`: their frozen outputs.
- `node/`: the version 1 scorer and its parity check (`node node/parity.js`).

Run scripts from this folder, for example `python scripts/tabular_baselines.py`,
after `pip install -r requirements-research.txt scikit-learn xgboost pandas scipy`.

Read the numbers with care. Version 1 results were computed with features that
the deployed version 1 model did not receive; `docs/AUDIT.md` has the details.
The satellite conclusion (imagery did not help) compares models that shared the
same features, so it is not affected by that problem.
