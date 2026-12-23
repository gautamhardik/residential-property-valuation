"use strict";
/** HTTP plumbing shared by the functions in api/. */
const { randomUUID } = require("node:crypto");
const { SCHEMA, ValidationError } = require("./schema.js");

const WINDOW_MS = 60_000;
const LIMIT = Number(process.env.RATE_LIMIT_PER_MINUTE || 60);
// Strict, like the Python service: invalid UTF-8 and byte order marks are errors.
const UTF8 = new TextDecoder("utf-8", { fatal: true, ignoreBOM: true });
let windowStart = 0;
let hits = new Map();

class HttpError extends Error {
  constructor(status, message, headers = {}) {
    super(message);
    this.status = status;
    this.headers = headers;
  }
}

/**
 * Best effort only: serverless instances do not share memory, so this stops a
 * runaway client, not an attacker. Use the platform firewall for a hard limit.
 */
function checkRate(req) {
  const now = Date.now();
  if (now - windowStart >= WINDOW_MS) {
    windowStart = now;
    hits = new Map();
  }
  // x-real-ip is only trustworthy where the platform sets it itself.
  const client = (process.env.VERCEL && req.headers["x-real-ip"]) || req.socket?.remoteAddress || "";
  const count = (hits.get(client) || 0) + 1;
  hits.set(client, count);
  if (count > LIMIT) {
    const wait = Math.ceil((windowStart + WINDOW_MS - now) / 1000);
    throw new HttpError(429, "Too many requests. Please try again shortly.", { "Retry-After": wait });
  }
}

async function readBytes(req) {
  const tooLarge = new HttpError(413, "Request body is too large.");
  if (Number(req.headers["content-length"]) > SCHEMA.max_body_bytes) throw tooLarge;
  const chunks = [];
  let size = 0;
  for await (const chunk of req) {
    size += chunk.length;
    if (size > SCHEMA.max_body_bytes) throw tooLarge;
    chunks.push(chunk);
  }
  return Buffer.concat(chunks);
}

async function readJson(req) {
  const type = (req.headers["content-type"] || "").split(";")[0].trim().toLowerCase();
  if (type !== "application/json") {
    throw new HttpError(415, "Send the request as application/json.");
  }
  // Vercel has already parsed the body into req.body; a plain server has not.
  // Its getter throws on malformed JSON.
  const parsedByPlatform = "body" in req;
  const bytes = parsedByPlatform ? null : await readBytes(req);
  if (Number(req.headers["content-length"]) > SCHEMA.max_body_bytes) {
    throw new HttpError(413, "Request body is too large.");
  }
  try {
    return parsedByPlatform ? req.body : JSON.parse(UTF8.decode(bytes));
  } catch {
    throw new HttpError(400, "Request body is not valid JSON.");
  }
}

function send(req, res, status, body, headers) {
  res.statusCode = status;
  for (const [name, value] of Object.entries(headers)) res.setHeader(name, String(value));
  res.setHeader("Content-Type", "application/json; charset=utf-8");
  res.end(req.method === "HEAD" ? undefined : JSON.stringify(body));
}

/** Wrap a handler: method check, errors as JSON, request id and one log line. */
function endpoint({ methods, limited = false, cache = "no-store" }, handler) {
  return async (req, res) => {
    const started = Date.now();
    const id = randomUUID();
    const headers = { "X-Request-Id": id, "Cache-Control": "no-store" };
    let status = 200;
    let body;
    try {
      if (!methods.includes(req.method)) {
        throw new HttpError(405, "Method not allowed.", { Allow: methods.join(", ") });
      }
      if (limited) checkRate(req);
      body = await handler(req);
      headers["Cache-Control"] = cache;
    } catch (error) {
      if (error instanceof ValidationError) {
        status = 422;
        body = { error: error.message, details: error.details, request_id: id };
      } else if (error instanceof HttpError) {
        status = error.status;
        body = { error: error.message, request_id: id };
        Object.assign(headers, error.headers);
      } else {
        status = 500;
        body = { error: "Something went wrong on our side. Please try again.", request_id: id };
        console.error(JSON.stringify({ level: "error", id, message: String(error?.stack || error) }));
      }
    }
    send(req, res, status, body, headers);
    // The submitted property is deliberately not logged.
    console.log(JSON.stringify({ level: "info", id, method: req.method, status, ms: Date.now() - started }));
  };
}

module.exports = { endpoint, readJson };
