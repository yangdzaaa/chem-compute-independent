const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const ts = require("typescript");

test("overview reuses only complete, explicitly revalidated page snapshots", async () => {
  const source = fs.readFileSync(path.join(__dirname, "../src/api.ts"), "utf8");
  const js = ts.transpileModule(source, { compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2020 } }).outputText;
  const exports = {}, requests = [];
  let response;
  vm.runInNewContext(js, { exports, fetch: async (url, options) => {
    assert.equal(url, "/api/tasks");
    assert.equal(options.cache, "no-store");
    requests.push(options.headers?.["If-None-Match"]);
    return response;
  } });
  const read = exports.taskOverviewReader();
  const tag = 'W/"batch-1"', tasks = [{ project_id: "first", task_id: "same" }];
  response = Response.json({ tasks, observed_at: "first" }, { headers: { ETag: tag } });
  assert.deepEqual((await read()).tasks, tasks);
  response = new Response(null, { status: 304, headers: { ETag: "wrong" } });
  await assert.rejects(read(), /304/);
  response = new Response(null, { status: 304, headers: { ETag: tag, "X-Workbench-Observed-At": "second" } });
  const again = await read();
  assert.equal(again.observed_at, "second");
  assert.deepEqual(again.tasks, tasks);
  response = Response.json({ tasks: [], project_errors: [{ error: "offline" }] }, { headers: { ETag: tag } });
  assert.deepEqual((await read()).tasks, []);
  response = new Response(null, { status: 304, headers: { ETag: tag } });
  await assert.rejects(read(), /304/);
  assert.deepEqual(requests, [undefined, tag, tag, tag, undefined]);
});
