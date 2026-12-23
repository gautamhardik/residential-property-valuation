"use strict";
/**
 * TreeSHAP contributions, following XGBoost's quadrature algorithm in float32.
 * Trees must have been trained without missing values (validation guarantees it).
 */
const f32 = Math.fround;
const NODES = 8;
const UNSEEN = -999;
const MIN_WEIGHT = f32(1e-12);

/** Gauss-Legendre rule on [0, 1] after the substitution t = s^2. */
function quadratureRule() {
  const legendre = (n, x) => {
    let previous = 1;
    let current = x;
    for (let k = 2; k <= n; k++) {
      [previous, current] = [current, ((2 * k - 1) * x * current - (k - 1) * previous) / k];
    }
    return { value: current, slope: (n * (x * current - previous)) / (x * x - 1) };
  };
  const points = new Float32Array(NODES);
  const weights = new Float32Array(NODES);
  for (let i = 0; i < NODES; i++) {
    let x = Math.cos((Math.PI * (i + 0.75)) / (NODES + 0.5));
    for (let step = 0; step < 64; step++) {
      const { value, slope } = legendre(NODES, x);
      x -= value / slope;
      if (Math.abs(value / slope) < 1e-15) break;
    }
    const { slope } = legendre(NODES, x);
    const s = (x + 1) / 2;
    points[NODES - 1 - i] = s * s;
    weights[NODES - 1 - i] = (2 * s) / ((1 - x * x) * slope * slope);
  }
  return { points, weights };
}
const { points: POINTS, weights: WEIGHTS } = quadratureRule();

function delta(h, probability, sign) {
  let sum = 0;
  const alpha = f32(probability - 1);
  for (let i = 0; i < NODES; i++) {
    sum = f32(sum + sign * f32(f32(alpha * h[i]) / f32(1 + f32(alpha * POINTS[i]))));
  }
  return sum;
}

function treeShap(trees, baseScore, x) {
  const n = x.length;
  const total = new Float32Array(n);
  const pathProbability = new Float32Array(n).fill(UNSEEN);
  let base = 0;
  let tree;
  let current;

  const weightOf = (child, parent) => {
    if (tree.cover[parent] <= 0) return f32(0.5);
    return Math.max(f32(tree.cover[child] / tree.cover[parent]), MIN_WEIGHT);
  };

  // One pair of buffers per depth, reused, because allocating per node is slow.
  const buffers = [];
  const buffersAt = (depth) =>
    (buffers[depth] ??= { c: new Float32Array(NODES), right: new Float32Array(NODES) });

  /** Writes the subtree's quadrature values into `out`. */
  function visit(node, depth, c, weight, out) {
    if (tree.left[node] === -1) {
      const scale = f32(weight * tree.value[node]);
      for (let i = 0; i < NODES; i++) out[i] = f32(f32(c[i] * scale) * WEIGHTS[i]);
      return;
    }
    const goesLeft = x[tree.feature[node]] < tree.value[node];
    const { right } = buffersAt(depth);
    descend(node, depth, tree.left[node], goesLeft, c, weight, out);
    descend(node, depth, tree.right[node], !goesLeft, c, weight, right);
    for (let i = 0; i < NODES; i++) out[i] = f32(out[i] + right[i]);
  }

  function descend(parent, depth, child, followed, c, weight, out) {
    const feature = tree.feature[parent];
    const childWeight = weightOf(child, parent);
    const before = pathProbability[feature];
    const prior = before === UNSEEN ? 1 : before;
    const enter = followed ? f32(prior / childWeight) : 0;

    const next = buffersAt(depth).c;
    const alpha = f32(enter - 1);
    const alphaPrior = f32(prior - 1);
    for (let i = 0; i < NODES; i++) {
      next[i] = f32(c[i] * f32(1 + f32(alpha * POINTS[i])));
      if (alphaPrior !== 0) next[i] = f32(next[i] / f32(1 + f32(alphaPrior * POINTS[i])));
    }
    pathProbability[feature] = enter;
    visit(child, depth + 1, next, f32(weight * childWeight), out);
    let change = enter === 1 ? 0 : delta(out, enter, 1);
    if (prior !== 1) change = f32(change + delta(out, prior, -1));
    current[feature] = f32(current[feature] + change);
    pathProbability[feature] = before;
  }

  function mean(node) {
    if (tree.left[node] === -1) return tree.value[node];
    const [l, r] = [tree.left[node], tree.right[node]];
    if (tree.cover[node] === 0) return f32((mean(l) + mean(r)) / 2);
    const weighted = f32(f32(mean(l) * tree.cover[l]) + f32(mean(r) * tree.cover[r]));
    return f32(weighted / tree.cover[node]);
  }

  const ones = new Float32Array(NODES).fill(1);
  const rootOut = new Float32Array(NODES);
  current = new Float32Array(n);
  for (tree of trees) {
    current.fill(0);
    visit(0, 0, ones, 1, rootOut);
    for (let i = 0; i < n; i++) total[i] = f32(total[i] + current[i]);
    base = f32(base + mean(0));
  }
  return { contributions: Array.from(total), base: f32(base + baseScore) };
}

module.exports = { treeShap };
