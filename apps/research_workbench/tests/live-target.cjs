"use strict";
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");

function loopback(value) {
  const url = new URL(value);
  assert.ok(["127.0.0.1", "localhost"].includes(url.hostname) && url.protocol === "http:"
    && !url.username && !url.password && url.pathname === "/" && !url.search && !url.hash,
    "Expected a loopback HTTP service origin");
  return url.origin;
}

// Match the explicit filesystem root with the service catalog before any PUT
// or analysis call. A project ID copied from a different run is insufficient.
async function fixture(origin, root, id) {
  assert.ok(root && path.isAbsolute(root), "Supply an absolute isolated fixture root");
  const real = fs.realpathSync(root);
  const response = await fetch(loopback(origin) + "/api/projects", { redirect: "error" });
  assert.ok(response.ok);
  const { projects } = await response.json();
  const project = projects.find(item => item.root === real && item.availability !== "unavailable");
  assert.ok(project && (!id || id === project.id), "Fixture root and registered project must agree");
  return project;
}

module.exports = { loopback, fixture };
