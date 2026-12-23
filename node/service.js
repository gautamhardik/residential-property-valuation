"use strict";
/** The deployed model, loaded once per process. `require` lets Vercel bundle the files. */
const { createScorer } = require("./scorer.js");
const { SCHEMA } = require("./schema.js");

let scorer;
function getScorer() {
  scorer ??= createScorer(require("../models/model.json"), require("../models/metadata.json"));
  return scorer;
}

/** What the web page needs to build its form and describe the model. */
function publicMetadata() {
  const { metadata } = getScorer();
  const { model_version, trained_on, algorithm, training_rows, sales_period } = metadata;
  const { metrics, interval, importance, examples } = metadata;
  return {
    model_version, trained_on, algorithm, training_rows, sales_period,
    metrics,
    interval_coverage: interval.coverage,
    importance: Object.entries(importance).map(([feature, effect]) => ({
      feature, label: SCHEMA.features[feature], effect,
    })),
    examples,
    fields: SCHEMA.fields,
    sale_periods: SCHEMA.sale_periods,
    zip_codes: Object.keys(metadata.zip_table),
  };
}

module.exports = { getScorer, publicMetadata };
