"use strict";
/** Local stand-in for Vercel: serves public/ and the functions in api/. */
const fs = require("node:fs");
const http = require("node:http");
const path = require("node:path");

const ROOT = path.resolve(__dirname, "..");
const PUBLIC = path.join(ROOT, "public");
const { headers: headerRules, rewrites } = require("../vercel.json");
const HANDLERS = {
  "/api/predict": require("../api/predict.js"),
  "/api/health": require("../api/health.js"),
  "/api/metadata": require("../api/metadata.js"),
};
const TYPES = {
  ".html": "text/html; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".js": "text/javascript; charset=utf-8",
  ".svg": "image/svg+xml",
  ".txt": "text/plain; charset=utf-8",
  ".jpg": "image/jpeg",
};

function createServer() {
  return http.createServer((req, res) => {
    let { pathname } = new URL(`http://localhost${req.url}`);
    for (const { key, value } of headerRules[0].headers) res.setHeader(key, value);
    pathname = rewrites.find((r) => r.source === pathname)?.destination ?? pathname;
    if (HANDLERS[pathname]) return HANDLERS[pathname](req, res);

    // Only files found under public/ can be served, so ".." has nothing to reach.
    const name = pathname === "/" ? "index.html" : pathname.slice(1);
    const files = fs.readdirSync(PUBLIC, { recursive: true }).map((file) => file.replaceAll("\\", "/"));
    if (!files.includes(name) || !path.extname(name)) {
      res.statusCode = 404;
      return res.end("Not found");
    }
    res.setHeader("Content-Type", TYPES[path.extname(name)] || "application/octet-stream");
    return fs.createReadStream(path.join(PUBLIC, name)).pipe(res);
  });
}

if (require.main === module) {
  const port = Number(process.env.PORT || 3000);
  createServer().listen(port, "127.0.0.1", () => console.log(`http://127.0.0.1:${port}`));
}

module.exports = { createServer };
