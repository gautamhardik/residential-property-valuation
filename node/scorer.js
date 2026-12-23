"use strict";
/**
 * Scores the exported XGBoost model without Python or any npm dependency.
 *
 * Mirrors valuation/features.py and valuation/model.py. Tree values and sums are
 * float32, as in XGBoost. tests/fixtures/golden.json holds Python's output for
 * the same homes and node/scorer.test.js fails if the two disagree.
 */
const { SCHEMA, validate } = require("./schema.js");
const { haversineKm } = require("./geo.js");
const { treeShap } = require("./treeshap.js");

const f32 = Math.fround;
const TOP_N = 5;
const SEATTLE = [47.6062, -122.3321];
const FEATURES = Object.keys(SCHEMA.features);

function roundHalfUp(value, digits = 0) {
  const scale = 10 ** digits;
  return Math.floor(value * scale + 0.5) / scale;
}

function engineer(home) {
  const lastWork = Math.max(home.yr_built, home.yr_renovated);
  const derived = {
    sale_period: (home.sale_year - 2014) * 4 + home.sale_quarter,
    age: Math.max(home.sale_year - home.yr_built, 0),
    since_update: Math.max(home.sale_year - lastWork, 0),
    living_per_bedroom: home.sqft_living / (home.bedrooms + 1),
    dist_to_center_km: haversineKm(home.lat, home.long, ...SEATTLE),
  };
  return Float32Array.from(FEATURES, (name) => (name in derived ? derived[name] : home[name]));
}

/** Build a scorer from the parsed contents of model.json and metadata.json. */
function createScorer(modelJson, metadata) {
  const { learner } = modelJson;
  const same = (names) => names.join() === FEATURES.join();
  if (!same(metadata.features) || !same(learner.feature_names)) {
    throw new Error("Model files do not match the feature list in shared/schema.json");
  }
  const baseScore = f32(Number(learner.learner_model_param.base_score.replace(/[[\]]/g, "")));
  const trees = learner.gradient_booster.model.trees.map((t) => ({
    left: Int32Array.from(t.left_children),
    right: Int32Array.from(t.right_children),
    feature: Int32Array.from(t.split_indices),
    // Split threshold for inner nodes, output value for leaves.
    value: Float32Array.from(t.split_conditions),
    cover: Float32Array.from(t.sum_hessian),
  }));

  function predictLog(x) {
    let sum = baseScore;
    for (const t of trees) {
      let n = 0;
      while (t.left[n] !== -1) n = x[t.feature[n]] < t.value[n] ? t.left[n] : t.right[n];
      sum = f32(sum + t.value[n]);
    }
    return sum;
  }

  function interval(price, waterfront, imputed) {
    const { coverage, exact, zip_typical: typical } = metadata.interval;
    const { bands, waterfront_half_width: waterfrontWidth } = imputed ? typical : exact;
    const band = bands.find((b) => b.up_to === null || price <= b.up_to);
    const width = waterfront ? waterfrontWidth : band.half_width;
    return {
      low: roundHalfUp(price * Math.exp(-width)),
      high: roundHalfUp(price * Math.exp(width)),
      coverage,
    };
  }

  function explain(x) {
    const { contributions, base } = treeShap(trees, baseScore, x);
    const effects = FEATURES.map((feature, i) => ({
      feature,
      label: SCHEMA.features[feature],
      effect: roundHalfUp(Math.expm1(contributions[i]), 4),
    }));
    const order = FEATURES.map((_, i) => i).sort(
      (a, b) => Math.abs(contributions[b]) - Math.abs(contributions[a]) || a - b,
    );
    const up = order.filter((i) => effects[i].effect > 0).slice(0, TOP_N);
    const down = order.filter((i) => effects[i].effect < 0).slice(0, TOP_N);
    const shown = new Set([...up, ...down]);
    const rest = order.reduce((sum, i) => (shown.has(i) ? sum : sum + contributions[i]), 0);
    return {
      baseline_price: roundHalfUp(Math.exp(base)),
      raises: up.map((i) => effects[i]),
      lowers: down.map((i) => effects[i]),
      other_effect: roundHalfUp(Math.expm1(rest), 4),
    };
  }

  function valuate(payload) {
    const { home, notes } = validate(payload, metadata.zip_table);
    const x = engineer(home);
    const price = Math.exp(predictLog(x));
    return {
      predicted_price: roundHalfUp(price),
      interval: interval(price, home.waterfront, notes.length > 0),
      explanation: explain(x),
      valued_as_of: `${home.sale_year} Q${home.sale_quarter}`,
      notes,
      model_version: metadata.model_version,
    };
  }

  return { valuate, predictLog, metadata };
}

module.exports = { FEATURES, createScorer, engineer };
