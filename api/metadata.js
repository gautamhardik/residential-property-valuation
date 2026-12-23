"use strict";
const { endpoint } = require("../node/http.js");
const { publicMetadata } = require("../node/service.js");

module.exports = endpoint({ methods: ["GET", "HEAD"], cache: "public, max-age=300" }, publicMetadata);
