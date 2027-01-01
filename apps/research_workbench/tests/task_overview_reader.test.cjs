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

test("project task lists require live scoped validation and cannot replay edited or partial rows", async () => {
  const source = fs.readFileSync(path.join(__dirname, "../src/api.ts"), "utf8");
  const js = ts.transpileModule(source, { compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2020 } }).outputText;
  const exports = {}, requests = [];
  let response;
  vm.runInNewContext(js, { exports, fetch: async (url, options) => {
    assert.equal(options.cache,"no-store");
    requests.push([url,options.headers?.["If-None-Match"]]);
    return response;
  } });
  const project = {id:"first",root:"a"}, api = new exports.WorkbenchApi(project);
  const base = "/api/projects/first/tasks/", url = base + "?compact_logs=1", tag = 'W/"list"';
  const logs = {text:"[stderr]\nfailed", files:[{name:"stderr",status:"observed",text:"failed"}]};
  const data = {status:"ok",tasks:[{task_id:"same",review:{value:1},logs}]};
  response = Response.json(data,{headers:{ETag:tag}});
  (await api.get("tasks")).tasks[0].review.value=999;
  response = new Response(null,{status:304,headers:{ETag:tag}});
  const oldServer=(await api.get("tasks")).tasks[0];
  assert.equal(oldServer.review.value,1);
  assert.equal(oldServer.logs.text,logs.text);
  assert.equal(oldServer.logs.files[0].text,"failed");
  await assert.rejects(api.get("tasks","same"),/304/);
  project.root="replacement";
  await assert.rejects(api.get("tasks"),/304/);
  response=Response.json({...data,status:"partial"},{headers:{ETag:tag}});
  await api.get("tasks");
  response=new Response(null,{status:304,headers:{ETag:tag}});
  await assert.rejects(api.get("tasks"),/304/);
  delete logs.files[0].text;
  response=Response.json(data,{headers:{ETag:tag}});
  assert.equal((await api.get("tasks")).tasks[0].logs.text,logs.text);
  assert.equal(api.url("tasks"),base);
  response=Response.json({task_id:"same",events:[]});
  await api.get("tasks","same/history");
  assert.deepEqual(requests,[[url,undefined],[url,tag],[base+"same",undefined],[url,undefined],[url,undefined],[url,undefined],[url,undefined],[base+"same/history",undefined]]);
});

test("hub reads once at the initial SSE cursor, refreshes across gaps, and tolerates a stalled stream", () => {
  const source = fs.readFileSync(path.join(__dirname, "../src/workbench.ts"), "utf8")
    .replace("void main();", "export {Workbench};");
  const js = ts.transpileModule(source, { compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2020 } }).outputText;
  const exports = {}, timers = [];
  class EventSource {
    addEventListener(name, fn) { this[name] = fn; }
  }
  vm.runInNewContext(js, { exports, EventSource, require: () => ({}), window:{setTimeout: f=>timers.push(f)} });
  const hub = Object.create(exports.Workbench.prototype);
  let calls=0;
  Object.assign(hub,{workspaces:new Map(),connection:{},refreshHub:()=>calls++});
  hub.connectEvents(true);
  const events = hub.eventStream;
  events.onopen();
  assert.equal(calls,0);
  events.snapshot();
  timers.shift()();
  assert.equal(calls,1);
  events.snapshot(); // cursor gap
  assert.equal(calls,2);
  events.onerror(); events.onopen(); events.snapshot();
  assert.equal(calls,3);
  events["task.updated"]({data:"{}"});timers.shift()();
  assert.equal(calls,4);
  hub.connectEvents(true);
  timers.shift()(); // fallback while no snapshot
  assert.equal(calls,5);
  hub.eventStream.onopen();hub.eventStream.snapshot();
  assert.equal(calls,6); // include changes between fallback and cursor
  events.onopen();events.snapshot();
  assert.equal(calls,6); // abandoned connection
});

test("browsing results is read-only, but choosing another task invalidates the cached result even on a round trip", () => {
  const source = fs.readFileSync(path.join(__dirname, "../src/workbench.ts"), "utf8")
    .replace("void main();", "export {Workbench};");
  const js = ts.transpileModule(source, { compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2020 } }).outputText;
  const exports = {}, location = new URL("https://workbench.invalid/");
  const history = {replaceState: (_, _title, url) => { location.href = url; }};
  const frame = () => ({contentWindow:{}, replaceWith(){}});
  vm.runInNewContext(js, {exports, require: () => ({}), URL, location, history, document:{createElement: frame}});
  const app = Object.create(exports.Workbench.prototype);
  const project = id => ({api:{project:{id}}, tasks:{taskId:"A"}});
  const first = project("first"), second = project("second");
  Object.assign(app,{active:first,results:frame(),analysis:{},fileStatus:{},view:"results"});
  const select = (task, source, project="first", history=false) => app.resultScopeChanged({
    origin:location.origin, source, data:{type:"chem-result-scope", task, project, history}
  });
  const link = () => new URL(app.analysis.href).searchParams;
  app.updateResults();
  const old = app.results.contentWindow;
  select("B",old);
  assert.equal(link().get("task"),"B");
  assert.equal(app.fileStatus.textContent,"查看结果：B");
  assert.equal(location.searchParams.get("task"),"A");
  app.view="tasks"; app.syncLocation();
  select("B",old,"first",true); // event finished while hidden
  assert.equal(link().get("task"),"A");
  assert.equal(app.fileStatus.textContent,"当前任务：A");
  app.view="results"; app.syncLocation(); app.updateResults();
  assert.equal(app.results.contentWindow,old);
  assert.equal(link().get("history"),"1");
  app.view="tasks";
  for (const id of ["C","A"]) {
    first.tasks.taskId=id; app.taskSelectionChanged(first);
    assert.equal(link().get("task"),id);
    assert.equal(app.fileStatus.textContent,"当前任务："+id);
  }
  app.view="results"; app.syncLocation(); app.updateResults();
  assert.notEqual(app.results.contentWindow,old);
  select("B",old);
  assert.equal(link().get("task"),"A");
  assert.equal(link().has("history"),false);
  const previous=app.results.contentWindow;
  app.active=second; app.syncLocation(); app.updateResults();
  select("B",previous);
  select("B",app.results.contentWindow,"first");
  assert.equal(link().get("task"),"A");
  assert.equal(link().get("project"),"second");
  select("",app.results.contentWindow,"second");
  assert.equal(link().has("task"),false);
  assert.equal(app.fileStatus.textContent,"查看结果：全部任务");
  assert.equal(location.searchParams.get("task"),"A");
});
