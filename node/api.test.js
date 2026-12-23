"use strict";
process.env.RATE_LIMIT_PER_MINUTE = "30";
const assert = require("node:assert/strict");
const { after, before, test } = require("node:test");
const golden = require("../tests/fixtures/golden.json");
const predict = require("../api/predict.js");
const { createServer } = require("./dev-server.js");

const home = golden.homes[0];
const server = createServer();
let origin;
before(async () => {
  console.log = () => {};
  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
  origin = `http://127.0.0.1:${server.address().port}`;
});
after(() => server.close());

const post = (body, type = "application/json") =>
  fetch(`${origin}/api/predict`, { method: "POST", headers: { "Content-Type": type }, body });

test("predict returns an estimate", async () => {
  const response = await post(JSON.stringify(home.input));
  assert.equal(response.status, 200);
  assert.equal(response.headers.get("cache-control"), "no-store");
  assert.ok(response.headers.get("x-request-id"));
  assert.equal((await response.json()).predicted_price, home.output.predicted_price);
});

test("bad requests get the right status and a JSON error", async () => {
  const cases = [
    [await post("{"), 400],
    [await post(""), 400],
    [await post(`"${"x".repeat(20_000)}"`), 413],
    [await post(Buffer.from([0xef, 0xbb, 0xbf, 0x7b, 0x7d])), 400],
    [await post(Buffer.from([0x22, 0xff, 0x22])), 400],
    [await post("{}", "text/plain"), 415],
    [await post("{}", "application/json-patch+json"), 415],
    [await post("{}"), 422],
    [await fetch(`${origin}/api/predict`), 405],
  ];
  for (const [response, status] of cases) {
    assert.equal(response.status, status);
    const body = await response.json();
    assert.ok(body.error);
    assert.equal(body.request_id, response.headers.get("x-request-id"));
  }
  assert.equal(cases.at(-1)[0].headers.get("allow"), "POST");
});

test("health, metadata and the page are served", async () => {
  const version = golden.model_version;
  for (const path of ["/health", "/api/health"]) {
    const body = await (await fetch(origin + path)).json();
    assert.deepEqual(body, { status: "ok", model_version: version });
  }
  const metadata = await (await fetch(`${origin}/api/metadata`)).json();
  assert.equal(metadata.zip_codes.length, 70);
  assert.equal(metadata.zip_table, undefined);
  const scripts = ["/app.js", "/scene.js", "/vendor/three.module.min.js", "/vendor/three.core.min.js"];
  for (const path of ["/", "/styles.css", "/favicon.svg", "/og.jpg", "/vendor/three.LICENSE.txt", ...scripts]) {
    const response = await fetch(origin + path);
    assert.equal(response.status, 200);
    if (scripts.includes(path)) assert.match(response.headers.get("content-type"), /^text\/javascript/);
    assert.match(response.headers.get("content-security-policy"), /default-src 'self'/);
  }
  assert.equal((await fetch(`${origin}//`)).status, 404);
  assert.equal((await fetch(`${origin}/vendor`)).status, 404);
  assert.equal((await fetch(`${origin}/..%2fpackage.json`)).status, 404);
});

test("works with the request body Vercel has already parsed", async () => {
  const call = async (request) => {
    const response = { headers: {}, setHeader(k, v) { this.headers[k] = v; }, end(text) { this.body = JSON.parse(text); } };
    await predict({ method: "POST", headers: { "content-type": "application/json" }, ...request }, response);
    return response;
  };
  const good = await call({ body: home.input });
  assert.equal(good.body.predicted_price, home.output.predicted_price);
  const bad = {};
  Object.defineProperty(bad, "body", { enumerable: true, get() { throw new Error("Invalid JSON"); } });
  const request = Object.defineProperties({ method: "POST", headers: { "content-type": "application/json" } },
    Object.getOwnPropertyDescriptors(bad));
  const response = { setHeader() {}, end(text) { this.body = JSON.parse(text); } };
  await predict(request, response);
  assert.equal(response.statusCode, 400);
});

test("a runaway client is slowed down", async () => {
  let last;
  for (let i = 0; i < 31; i++) last = await post("{}");
  assert.equal(last.status, 429);
  assert.ok(Number(last.headers.get("retry-after")) > 0);
});
