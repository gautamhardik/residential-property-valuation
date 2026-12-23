"use strict";
const { endpoint, readJson } = require("../node/http.js");
const { getScorer } = require("../node/service.js");

module.exports = endpoint({ methods: ["POST"], limited: true }, async (req) =>
  getScorer().valuate(await readJson(req)),
);
