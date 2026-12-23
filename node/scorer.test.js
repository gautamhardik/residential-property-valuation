"use strict";
const assert = require("node:assert/strict");
const test = require("node:test");
const golden = require("../tests/fixtures/golden.json");
const spec = require("../tests/fixtures/validation_cases.json");
const { ValidationError } = require("./schema.js");
const { getScorer } = require("./service.js");

const scorer = getScorer();
const close = (a, b, tolerance, what) =>
  assert.ok(Math.abs(a - b) <= tolerance, `${what}: Node ${a}, Python ${b}`);

test("the golden file belongs to this model", () => {
  assert.equal(golden.model_version, scorer.metadata.model_version);
  assert.ok(golden.homes.length > 100);
});

test("Node reproduces Python for every golden home", () => {
  golden.homes.forEach(({ input, output }, i) => {
    const got = scorer.valuate(input);
    close(got.predicted_price, output.predicted_price, 1, `home ${i} price`);
    close(got.interval.low, output.interval.low, 1, `home ${i} low`);
    close(got.interval.high, output.interval.high, 1, `home ${i} high`);
    close(got.explanation.baseline_price, output.explanation.baseline_price, 1, `home ${i} baseline`);
    close(got.explanation.other_effect, output.explanation.other_effect, 1.01e-4, `home ${i} other`);
    for (const side of ["raises", "lowers"]) {
      const expected = output.explanation[side];
      assert.deepEqual(got.explanation[side].map((e) => e.feature), expected.map((e) => e.feature));
      got.explanation[side].forEach((e, k) =>
        close(e.effect, expected[k].effect, 1.01e-4, `home ${i} ${e.feature}`),
      );
    }
    assert.deepEqual([got.notes, got.valued_as_of], [output.notes, output.valued_as_of]);
  });
});

test("Node rejects the same requests with the same messages", () => {
  spec.cases.forEach((c, i) => {
    const payload = "raw" in c ? JSON.parse(c.raw) : { ...spec.base, ...c.set };
    let details = [];
    try {
      scorer.valuate(payload);
    } catch (error) {
      assert.ok(error instanceof ValidationError, `${c.name}: ${error.stack}`);
      details = error.details;
    }
    assert.deepEqual(details, golden.validation[i].details, c.name);
    assert.deepEqual(details.map((d) => d.field), c.fields, c.name);
  });
});
