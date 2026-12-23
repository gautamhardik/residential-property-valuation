"use strict";
const { endpoint } = require("../node/http.js");
const { getScorer } = require("../node/service.js");

// Loading the model here makes this a readiness check, not just "the process is up".
module.exports = endpoint({ methods: ["GET", "HEAD"] }, () => ({
  status: "ok",
  model_version: getScorer().metadata.model_version,
}));
