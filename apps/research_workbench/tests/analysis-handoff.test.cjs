const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const path = require("node:path");
const script = fs.readFileSync(path.join(__dirname, "../analysis.js"), "utf8");
const tick = () => new Promise(resolve => setImmediate(resolve));

async function open(query, failures=[], data={ atomnos:[1] }) {
  const elements = {}, calls = [];
  function get(id) {
    return elements[id] ||= {
      value: "", listeners: {}, addEventListener(type, listener) { this.listeners[type] = listener; },
      add() {}, append() {}, replaceChildren() {}
    };
  }
  const location = new URL("http://localhost/analysis.html?project=A&" + query);
  const context = vm.createContext({ location, URL, URLSearchParams, Option: class {},
    history: { replaceState(_data,_title,url) { location.href = url.href; } }, document: { getElementById: get },
    window: { addEventListener() {}, confirm: () => false },
    fetch: async (url, init) => {
      if (!init) return { json: async () => ({ projects: ["A","B"].map(id => ({id, name:"same", root:id})) }) };
      const body = JSON.parse(init.body);
      calls.push({ url, body });
      const error = failures.shift();
      if (error) return {ok:false,status:400,json:async()=>({error})};
      const doc = { schema_version:"chem.compute.molecular-analysis.v1", analysis_id:"analysis.a", engine:body.engine || "orca", data };
      const binding = { project_id:url.split("/")[3], engine:doc.engine, analysis_id:doc.analysis_id, segment_index:body.segment_index };
      const result = body.operation === "from_task" ? { result:doc, analysis_binding:{...binding, task_id:body.task_id} }
        : body.operation === "import" ? { document:doc, analysis_binding:{...binding, source_path:body.source_path} }
        : body.operation === "load" ? { document:doc, sha256:"version1" } : { result:{} };
      return { ok:true, status:200, json:async () => result };
    } });
  vm.runInContext(script, context);
  await tick();
  return { get, calls, context };
}

test("recorded task arrays stay bound to their project and drafts survive switching", async () => {
  const {get,calls,context} = await open("task=task%2B1");
  assert.equal(calls[0].body.task_id, "task+1");
  assert.equal(calls[0].body.engine, undefined);
  assert.equal(get("engine").value, "orca");
  get("operation").value = "scene";
  const body = context.requestBody();
  assert.equal(body.analysis_binding.project_id, "A");
  assert.equal(body.document, undefined);
  get("document").value = "unsaved";
  assert.throws(() => context.requestBody(), /已编辑/);
  get("project").value = "B"; context.changeProject();
  assert.equal(get("task").value, "");
  assert.equal(get("document").value, "");
  assert.ok(!get("workbench").href.includes("task="));
  get("operation").value = "scene";
  assert.equal(context.requestBody().analysis_binding, undefined);
  get("project").value = "A"; context.changeProject();
  assert.equal(get("document").value, "unsaved");
  assert.equal(calls.length, 1);
});

test("entry URLs only read explicitly scoped results; historical and ambiguous links do not auto-run", async () => {
  for (const query of ["task=same&history=1","task=same&file=other.out","file=script.sh"])
    assert.equal((await open(query)).calls.length, 0);
  for (const [file, operation] of [["a + b.log","import"],["a.out","import"],["series.plot.json","load"],["a.cube","field"]]) {
    const {calls,get,context} = await open("file=" + encodeURIComponent(file) + "&output_path=not-allowed");
    assert.equal(calls.length, 1);
    const {body,url} = calls[0];
    assert.equal(url, "/api/projects/A/analysis");
    assert.equal(body.operation, operation);
    assert.equal(body.source_path || body.path, file);
    assert.equal(body.output_path, undefined);
    if (file === "a.out") {
      get("operation").value = "tables";
      assert.equal(context.requestBody().analysis_binding.source_path, file);
      get("source").value = "stale.out";
      assert.throws(() => context.requestBody(), /来源/);
    }
  }
});

test("late analysis response cannot overwrite a draft after A to B to A", async () => {
  const {get,context} = await open("");
  let complete;
  context.fetch = () => new Promise(resolve => { complete = resolve; });
  const load = context.execute({operation:"load", path:"old.scene.json"});
  for (const project of ["B","A"]) { get("project").value = project; context.changeProject(); }
  get("document").value = "draft";
  complete({ok:true,status:200,json:async () => ({document:{old:true},sha256:"obsolete"})});
  await load;
  assert.equal(get("document").value,"draft");
});

test("local result exports select the actual writer and keep their original source", async () => {
  const {get,context} = await open("file=a.out");
  get("operation").value = "export_data";
  context.chooseOperation();
  for (const format of ["xlsx","xyz","json","cube","obj","ply"]) {
    get("output").value = "run.1/old sample." + format.toUpperCase();
    const body = context.requestBody();
    assert.equal(body.format, format);
    assert.equal(body.analysis_binding.source_path, "a.out");
    assert.equal(body.document, undefined);
  }
  assert.match(get("hint").textContent, /\.xlsx/);
  get("output").value = "wrong.csv";
  assert.throws(() => context.requestBody(), /格式/);
  get("output").value = "data.xlsx";
  get("options").value = '{"format":"json"}';
  assert.throws(() => context.requestBody(), /冲突/);
  get("options").value = '{"format":"xlsx"}';
  assert.equal(context.requestBody().format, "xlsx");
  get("output").value = "legacy.dat";
  assert.equal(context.requestBody().format, "xlsx");
  get("options").value = "{}";
  get("output").value = "data.xlsx";
  get("source").value = "changed.out";
  assert.throws(() => context.requestBody(), /来源/);
  for (const op of ["import","tables"]) {
    get("operation").value = op;
    assert.throws(() => context.requestBody(), /导出科学数据/);
  }
});

test("field and surface saves require a JSON intermediate, linked to the exact project", async () => {
  const {get,context,calls} = await open("file=a.cube");
  for (const [op,ext] of [["field","cub"],["field","cube"],["combine","cube"],["isosurface","obj"],["isosurface","ply"]]) {
    get("operation").value = op;
    context.chooseOperation();
    get("output").value = "direct." + ext;
    assert.throws(() => context.requestBody(), /只保存 JSON/);
  }
  const path = "surfaces/one + two & #3.json";
  get("output").value = path;
  const links = [];
  get("artifacts").append = link => links.push(link);
  context.document.createElement = tag => ({tag});
  context.fetch = async () => ({ok:true, json:async () => ({status:"saved",path})});
  await context.execute(context.requestBody());
  assert.equal(calls.length, 1);
  assert.equal(links.length, 1);
  const url = new URL(links[0].href,context.location);
  assert.equal(url.searchParams.get("file"),path);
  assert.equal(url.searchParams.get("project"),"A");
  assert.equal(links[0].target,"_blank");
  const reopened = await open(url.searchParams.toString());
  assert.equal(reopened.calls[0].body.operation,"load");
  assert.equal(reopened.calls[0].body.path,path);
  reopened.get("operation").value = "export_data";
  reopened.get("output").value = "mesh.obj";
  assert.equal(reopened.context.requestBody().path,path);
  assert.equal(reopened.context.requestBody().format,"obj");
});

test("saving a displayed import or task checks the displayed revision, not just the filename", async () => {
  for (const query of ["file=history.out","task=t1"]) {
    const {get,context,calls} = await open(query);
    const initial = calls[0].body;
    get("output").value = "snapshot.json";
    get("options").value = '{"base_sha256":"expected"}';
    const save = context.requestBody();
    assert.equal(save.operation,"export_data");
    assert.equal(save.format,"json");
    assert.equal(save.analysis_binding.analysis_id,"analysis.a");
    assert.equal(save.base_sha256,"expected");
    assert.equal(save.document,undefined);
    assert.equal(save.source_path,undefined);
    assert.equal(save.task_id,undefined);
    const original = get("document").value;
    context.fetch = async () => ({ok:false,status:400,json:async () => ({error:"analysis_source_changed_reopen"})});
    await context.execute(save);
    assert.match(get("status").textContent,/未保存/);
    assert.equal(get("document").value,original);
    get("options").value = '{"segment_index":2}';
    assert.throws(() => context.requestBody(),/来源/);
    get("options").value = "{}";
    get("document").value = "draft";
    assert.throws(() => context.requestBody(),/已编辑/);
    get("document").value = original;
    get(initial.operation === "import" ? "source" : "task").value = "changed";
    assert.throws(() => context.requestBody(),/来源/);
    get("output").value = "";
    assert.equal(context.requestBody().operation,initial.operation);
  }
});

test("reopening a saved document after a project switch keeps its own read version", async () => {
  const {get,context} = await open("file=history.json");
  get("operation").value = "tables";
  const a = context.requestBody();
  assert.equal(a.document_binding.sha256,"version1");
  assert.equal(a.document_binding.project_id,"A");
  assert.equal(a.document_binding.path,"history.json");
  assert.equal(a.document,undefined);
  get("project").value = "B"; context.changeProject();
  get("operation").value = "tables";
  get("path").value = "history.json";
  assert.equal(context.requestBody().document_binding,undefined);
  get("project").value = "A"; context.changeProject();
  assert.deepEqual(context.requestBody().document_binding,a.document_binding);
  get("path").value = "other.json";
  assert.equal(context.requestBody().document_binding,undefined);
});

test("native standalone source files enter their existing reader directly", async () => {
  for (const [file,engine] of [["one.fch","gaussian"],["two.FCHK","gaussian"],["freq.hess","orca"]]) {
    const {calls,get}=await open("file="+file);
    assert.equal(calls.length,1);
    assert.equal(calls[0].body.operation,"import");
    assert.equal(calls[0].body.source_path,file);
    assert.equal(calls[0].body.engine,engine);
    assert.equal(get("engine").value,engine);
  }
  assert.equal((await open("file=raw.chk")).calls.length,0);
});

test("only a reader-confirmed signature mismatch can reroute an automatic read-only log import once", async () => {
  const g="orca_log_contains_gaussian_output",o="gaussian_log_contains_orca_output";
  for (const [file,engine,reason] of [["job.out","gaussian",g],["job.log","orca",o]]) {
    const {calls,get,context}=await open("file="+file+"&output_path=unsafe", [reason]);
    assert.equal(calls.length,2);
    assert.equal(calls[1].body.engine,engine);
    assert.equal(get("engine").value,engine);
    for (const {body} of calls) {
      assert.equal(body.source_path,file);
      assert.equal(body.operation,"import");
      assert.equal(body.output_path,undefined);
    }
    get("operation").value="tables";
    assert.equal(context.requestBody().analysis_binding.engine,engine);
  }
  const mixed=await open("file=both.out",[g,o]);
  assert.equal(mixed.calls.length,2);
  assert.equal(mixed.get("document").value,"");
  assert.match(mixed.get("status").textContent,/未完成/);
  assert.equal((await open("file=bad.out",["truncated"])).calls.length,1);
  const manual=await open("",[g]);
  await manual.context.execute({operation:"import",engine:"orca",source_path:"job.out"});
  assert.equal(manual.calls.length,1);
  assert.match(manual.get("result").textContent,/Gaussian.*不符/);
  const explicit=await open("file=job.out&engine=gaussian",[o]);
  assert.equal(explicit.calls.length,1);
  assert.equal(explicit.calls[0].body.engine,"gaussian");
  assert.match(explicit.get("result").textContent,/ORCA.*不符/);
});

test("unknown log with empty native summary is not presented as a completed analysis", async () => {
  const unknown=await open("file=unknown.out",[],{printed_electronic:{}});
  assert.match(unknown.get("status").textContent,/未识别/);
  assert.equal(unknown.get("document").value,"");
  assert.equal(unknown.calls.length,1);
});

test("reopen follows the last successful read per project, never a previous task or export action", async () => {
  const {get,context}=await open("task=old&history=1&output_path=no");
  const url=()=>context.location.searchParams;
  const file="day 2/run + b#.out";
  get("operation").value="import";
  get("engine").value="gaussian";
  get("source").value=file;
  await context.execute(context.requestBody());
  assert.equal(url().get("file"),file);
  assert.equal(url().get("engine"),"gaussian");
  for (const key of ["task","history","output_path"]) assert.equal(url().has(key),false);
  assert.equal(get("workbench").href,"./?project=A");
  get("project").value="B";context.changeProject();
  assert.equal(url().has("file"),false);
  await context.execute({operation:"from_task",task_id:"new"});
  assert.equal(url().get("task"),"new");
  assert.equal(get("workbench").href,"./?project=B&task=new");
  get("project").value="A";context.changeProject();
  const reopened=await open(url().toString());
  assert.equal(reopened.calls[0].body.source_path,file);
  assert.equal(reopened.calls[0].body.engine,"gaussian");
  await context.execute({operation:"load",path:"copy.json"});
  assert.equal(url().get("file"),"copy.json");
  assert.equal(get("source").value,"");
  const previous=context.location.href;
  context.fetch=async()=>({ok:false,status:400,json:async()=>({error:"missing"})});
  await context.execute({operation:"import",source_path:"other.log",engine:"gaussian"});
  assert.equal(context.location.href,previous);
});

test("a specific log segment reopens intact and never duplicates the bound selector", async () => {
  const {get,context}=await open("file=first.log");
  get("source").value="series.log";
  get("options").value='{"segment_index":0}';
  await context.execute(context.requestBody());
  const fresh=await open(context.location.searchParams.toString());
  assert.equal(fresh.calls[0].body.segment_index,0);
  fresh.get("operation").value="tables";
  const body=fresh.context.requestBody();
  assert.equal(body.analysis_binding.segment_index,0);
  assert.equal(body.segment_index,undefined);
  fresh.get("options").value='{"segment_index":1}';
  assert.throws(()=>fresh.context.requestBody(),/来源/);
  assert.equal((await open("file=bad.log&segment_index=x")).calls.length,0);
});

test("absolute and parent-relative paths never become bookmarks even on a malformed success", async () => {
  const {context}=await open("task=old");
  for (const path of ["/private/one.json","C:\\data\\two.json","../three.json"]) {
    await context.execute({operation:"load",path});
    assert.equal(context.location.search,"?project=A");
  }
});

test("file selectors and conditional saves keep a real leading space distinct from the neighbouring file", async () => {
  for (const name of [" orca.out"," saved.json"," sample.cube"]) {
    const {calls,context,get}=await open("file="+encodeURIComponent(name));
    assert.equal(calls[0].body.source_path || calls[0].body.path,name);
    assert.equal(context.location.searchParams.get("file"),name);
    if (name.endsWith(".json")) {
      const request=context.saveRequest();
      assert.equal(request.path,name);
      assert.equal(request.base_sha256,"version1");
      get("path").value=name.trim();
      assert.equal(context.saveRequest().base_sha256,null);
    } else if (name.endsWith(".out")) {
      get("operation").value="tables";
      get("output").value="  ";
      assert.equal(context.requestBody().output_path,undefined);
      assert.equal(context.requestBody().analysis_binding.source_path,name);
      get("source").value=name.trim();
      assert.throws(()=>context.requestBody(),/来源/);
    }
  }
  assert.equal((await open("file=neigh%0Abour.out")).calls.length,0);
});

test("an HTTP success with no orbitals or usable sticks is not a measured result or a failed job", async () => {
  const {get,context}=await open("task=A");
  const orbitals={channels:[], unit:"eV",analysis_id:"analysis.a",
    definition:"occupied/unoccupied orbital gap per spin channel"};
  const run=async(operation,result)=>{
    context.fetch=async()=>({ok:true,json:async()=>({status:"ok",result})});
    await context.execute({operation});
    assert.deepEqual(JSON.parse(get("result").textContent).result,result);
    return get("status").textContent;
  };
  assert.match(await run("orbitals",orbitals),/无可用轨道/);
  for (const kind of ["ir","raman","uv_vis"]) {
    const message=await run(kind,{status:"unavailable",reason:"no_usable_spectral_data",omitted:[{}]});
    assert.match(message,/无可用光谱/);
    assert.doesNotMatch(message,/已完成|失败/);
  }
  assert.match(await run("uv_vis",{status:"available",processing_id:"p",x_unit:"eV",y_unit:"relative",
    sticks:[{}],omitted:[{}]}),/1 条谱线.*eV.*relative.*略过 1/);
  const result={...orbitals,channels:[
    {spin:"alpha",homo:{energy:0},lumo:{energy:0},gap:0},
    {spin:"beta",status:"occupation_unavailable",gap:null}
  ]};
  assert.match(await run("orbitals",result),/部分/);
  assert.match(get("energies").textContent,/α.*HOMO 0 eV.*LUMO 0 eV.*轨道能隙 0 eV.*β.*占据数缺失/);
  context.fetch=async()=>({ok:true,json:async()=>({status:"ok",document:result,sha256:"file-b"})});
  await context.execute({operation:"load",path:"previous.json"});
  assert.match(get("status").textContent,/历史.*部分/);
  assert.doesNotMatch(get("workbench").href,/task=/);
  assert.match(get("energies").textContent,/previous.json.*analysis.a/);
  assert.doesNotMatch(get("energies").textContent,/任务 A/);
});

test("only a unique digest match can name a recorded output; analysis files override the draft task", async () => {
  const {get,context}=await open("task=A");
  const sha256="f".repeat(64);
  const source={task_id:"A",sha256,output_identity:{"other.log":{sha256:"0".repeat(64)},"real.out":{sha256}}};
  assert.equal(context.recordedOutput(source,"B"),"");
  assert.equal(context.recordedOutput({...source,sha256:undefined},"A"),"");
  assert.equal(context.recordedOutput({...source,output_identity:{a:{sha256},b:{sha256}}},"A"),"");
  const doc={source,analysis_id:"analysis.a",engine:"orca"};
  const binding={task_id:"A",project_id:"A",analysis_id:doc.analysis_id,engine:"orca"};
  context.fetch=async()=>({ok:true,json:async()=>({status:"ok",result:doc,analysis_binding:binding})});
  await context.execute({operation:"from_task",task_id:"A"});
  assert.match(get("origin").textContent,/记录输出 real.out/);
  get("path").value="older.plot.json";
  get("operation").value="plot_export";
  context.updateControls();
  assert.match(get("origin").textContent,/older.plot.json.*不复用/);
  assert.doesNotMatch(get("origin").textContent,/real.out/);
  assert.equal(context.requestBody().analysis_binding,undefined);
});

test("saved spectrum figures reopen as project documents, not as the current task", async () => {
  const {get,context}=await open("task=new");
  const links=[];
  get("artifacts").append=link=>links.push(link);
  context.document.createElement=tag=>({tag});
  const path="results/IR #1 + reference.plot.json";
  const save=async(plot,attached=false)=>{
    context.fetch=async()=>({ok:true,json:async()=>attached
      ? {status:"saved",path:"numbers.json",plot} : {status:"ok",result:{plot}}});
    await context.execute({operation:"ir",plot_path:path});
  };
  await save({status:"blocked",path});
  await save({status:"saved",path:"previous.json"});
  assert.equal(links.length,0);
  for (const attached of [false,true]) await save({status:"saved",path},attached);
  assert.equal(links.length,2);
  for (const link of links) {
    const url=new URL(link.href,context.location);
    assert.deepEqual(Object.fromEntries(url.searchParams),{project:"A",file:path});
    assert.equal(link.rel,"noopener");
  }
  const document={schema_version:"chem.compute.scientific-plot.v1",kind:"spectrum",
    datasets:[{source:{task_id:"original"}}],x_axis:{unit:"cm^-1"},y_axis:{unit:"relative"}};
  context.fetch=async()=>({ok:true,json:async()=>({status:"ok",document,sha256:"saved-plot"})});
  get("path").value=path;
  await context.execute({operation:"load",path});
  assert.match(get("status").textContent,/历史.*original.*cm\^-1.*relative/);
  assert.equal(context.location.searchParams.has("task"),false);
  get("operation").value="plot_export";
  assert.equal(context.requestBody().document_binding.sha256,"saved-plot");
});

test("native plot saves validate before replacing a version, ordinary JSON still uses analysis", async () => {
  const {get,context}=await open("");
  const path="study.json", schema_version="chem.compute.scientific-plot.v1";
  const source={schema_version, datasets:[{label:"IR",x_unit:"cm^-1"}],x_axis:{unit:"cm^-1"}};
  get("path").value=path;
  context.fetch=async()=>({ok:true,json:async()=>({status:"ok",document:source,sha256:"original"})});
  await context.execute({operation:"load",path});
  const sent=[];
  let status=400;
  context.fetch=async(url,init)=>{
    sent.push([url,JSON.parse(init.body)]);
    return {ok:status===200,status,json:async()=>status===200 ? {path,sha256:"updated"} :
      {error:"plot_overlay_requires_matching_units_or_explicit_data_conversion"}};
  };
  const draft=JSON.stringify({...source,x_axis:{unit:"eV"}});
  get("document").value=draft;
  await context.execute(context.saveRequest());
  assert.equal(sent[0][0],"/api/projects/A/plots");
  assert.equal(sent.length,1);
  assert.match(get("status").textContent,/单位.*未保存/);
  assert.equal(get("document").value,draft);
  assert.equal(context.saveRequest().base_sha256,"original");
  status=200;
  get("document").value=JSON.stringify({...source,datasets:[{label:"new",x_unit:"cm^-1"}]});
  await context.execute(context.saveRequest());
  assert.equal(sent[1][1].base_sha256,"original");
  assert.equal(context.saveRequest().base_sha256,"updated");
  get("document").value='{"comment":"notes"}';
  assert.throws(()=>context.saveRequest(),/科学图/);
  get("path").value="notes.plot.json";
  await context.execute(context.saveRequest());
  assert.equal(sent[2][0],"/api/projects/A/analysis");
  assert.equal(sent[2][1].base_sha256,null);
});

test("read-only plot history ignores late replies and leaves current draft and version unchanged", async () => {
  const {get,context}=await open("");
  const path="series.plot.json", schema_version="chem.compute.scientific-plot.v1";
  get("path").value=path;
  context.fetch=async()=>({ok:true,json:async()=>({status:"ok",document:{schema_version},sha256:"current"})});
  await context.execute({operation:"load",path});
  const draft=JSON.stringify({schema_version,title:"unsaved"});
  get("document").value=draft;
  let select,info;
  context.document.createElement=()=>({add(){},setAttribute(){},replaceChildren(){},append(){},
    addEventListener(name,fn){this[name]=fn;},isConnected:true});
  get("artifacts").append=(a,b)=>{select=a;info=b;};
  const revisions=["earlier","later"].map(id=>({id,sha256:id,created:"2022-04-05"}));
  context.fetch=async()=>({ok:true,json:async()=>({status:"ok",revisions:[{id:"delete",sha256:null},...revisions]})});
  await context.execute({operation:"revisions",path});
  const pending=[];
  context.fetch=async(url,init)=>{
    const body=JSON.parse(init.body);
    assert.equal(url,"/api/projects/A/plots");
    assert.deepEqual(body,{operation:"read_revision",path,revision_id:body.sha256,sha256:body.sha256});
    return new Promise(resolve=>pending.push(()=>resolve({ok:true,blob:async()=>new Blob([JSON.stringify({
      schema_version,title:body.sha256,x_axis:{unit:"nm"},y_axis:{unit:"f"},datasets:[{label:"IR"}]})])})));
  };
  select.value="0";const first=select.change();
  select.value="1";const second=select.change();
  pending[1]();await second;
  pending[0]();await first;
  assert.match(info.textContent,/只读.*later.*nm.*IR/);
  assert.equal(JSON.parse(get("result").textContent).title,"later");
  assert.equal(get("document").value,draft);
  assert.equal(context.saveRequest().base_sha256,"current");
  context.clearResults();
});

test("multi-part log reads use one-based controls, never replay a save, and remain project scoped", async () => {
  const {context,get}=await open("file=series.out");
  const sent=[];
  context.fetch=async(url,init)=>{
    const body=JSON.parse(init.body); sent.push(body);
    const i=body.segment_index??1;
    const source={segment_count:2,segment_index:i,start_line:1+i*10,end_line:10+i*10};
    const document={source,engine:"orca",analysis_id:"analysis."+i};
    return {ok:true,json:async()=>({status:"ok",document,analysis_binding:{project_id:"A",
      engine:"orca",analysis_id:document.analysis_id,source_path:body.source_path,segment_index:body.segment_index}})};
  };
  await context.execute(context.requestBody());
  assert.match(get("segment-note").textContent,/第 2.*2 段.*11.*20/);
  get("operation").value="ir";
  get("output").value="never.json";
  get("options").value='{"plot_path":"never.plot.json"}';
  get("segment").value="1";
  await context.execute(context.segmentRequest());
  assert.deepEqual(sent[1],{operation:"import",engine:"orca",source_path:"series.out",segment_index:0});
  assert.equal(context.location.searchParams.get("segment_index"),"0");
  assert.match(get("segment-note").textContent,/第 1.*2 段.*1.*10/);
  assert.equal(context.requestBody().analysis_binding.segment_index,0);
  get("operation").value="import";
  assert.equal(context.requestBody().operation,"export_data");
  get("output").value="";
  get("source").value="different.out";
  context.updateControls();
  assert.equal(get("segment-picker").hidden,true);
  assert.equal(context.requestBody().segment_index,undefined);
  get("source").value="series.out";
  get("project").value="B"; context.changeProject();
  assert.equal(get("segment-picker").hidden,true);
  get("project").value="A"; context.changeProject();
  assert.equal(get("segment-picker").hidden,false);
  assert.equal(context.requestBody().segment_index,0);
  get("document").value="unsaved";
  get("segment").value="2";
  await context.execute(context.segmentRequest());
  assert.equal(get("document").value,"unsaved");
  assert.equal(sent.length,2);
});

test("task-bound records cannot switch log segments even when the document carries source metadata", async () => {
  const {get,context}=await open("task=first");
  const result={analysis_id:"old",engine:"gaussian",source:{segment_count:3,segment_index:2}};
  context.fetch=async()=>({ok:true,json:async()=>({status:"ok",result,analysis_binding:{
    analysis_id:"old",engine:"gaussian",task_id:"first",project_id:"A"}})});
  await context.execute({operation:"from_task",task_id:"first"});
  assert.equal(get("segment-picker").hidden,true);
  get("segment").value="1";
  assert.throws(()=>context.segmentRequest(),/段号/);
  assert.equal(context.location.searchParams.get("task"),"first");
});

test("figure text edits use the selected dataset only and preserve the raw draft across projects", async () => {
  const {get,context}=await open("");
  const path="run.json";
  const plot={schema_version:"chem.compute.scientific-plot.v1",title:"Lag",kind:"line",datasets:["a","b"].map(task_id=>({
    label:"identical",dataset_id:task_id,source:{task_id,source_ref:{file:task_id+".csv"}},
    x_unit:"ps",y_unit:"nm²",points:[{x:0,y:0},{x:2,y:null}]
  }))};
  get("path").value=path;
  context.fetch=async()=>({ok:true,json:async()=>({status:"ok",document:plot,sha256:"current"})});
  await context.execute({operation:"load",path});
  assert.equal(get("plot-editor").hidden,false);
  assert.equal(get("plot-text").value,"Lag");
  const edit=text=>{get("plot-text").value=text;get("plot-text").listeners.input();};
  edit("New title");
  get("plot-item").value="1";get("plot-item").listeners.change();
  assert.match(get("plot-info").textContent,/ps.*nm².*b.csv/);
  edit("New legend");
  get("project").value="B";context.changeProject();
  assert.equal(get("plot-editor").hidden,true);
  get("project").value="A";context.changeProject();
  const saved=context.saveRequest();
  plot.title="New title";plot.datasets[1].label="New legend";
  assert.deepEqual(JSON.parse(JSON.stringify(saved.document)),plot);
  assert.equal(saved.base_sha256,"current");
  get("operation").value="export_data";get("output").value="test.xlsx";
  assert.throws(()=>context.requestBody(),/已编辑/);
});

test("direct import and task saves follow only the exact readback and never reissue a write", async () => {
  for (const operation of ["import","from_task"]) {
    const {get,context}=await open(operation==="import"?"file=old.json":"");
    get("operation").value=operation;
    get("output").value="new.json";
    get(operation==="import"?"source":"task").value="new";
    const requests=[];
    const document={schema_version:"chem.compute.molecular-analysis.v1",engine:"orca",analysis_id:"id.new",
      source:operation==="import"?{path:"new"}:{task_id:"new"}};
    context.fetch=async(url,init)=>{
      const request=JSON.parse(init.body);
      requests.push(request);
      const reply=request.operation==="load"?{status:"ok",document,sha256:"fresh"}:
        {status:"saved",path:"new.json",sha256:"fresh",analysis_id:"id.new"};
      return {ok:true,json:async()=>reply};
    };
    await context.execute(context.requestBody());
    assert.equal(requests.length,2);
    assert.deepEqual(requests[1],{operation:"load",path:"new.json"});
    assert.equal(get("output").value,"");
    assert.equal(get("source").value,"");
    assert.equal(get("task").value,"");
    assert.deepEqual(JSON.parse(get("document").value),document);
    assert.equal(context.location.searchParams.get("file"),"new.json");
    assert.equal(get("engine").value,"orca");
    get("operation").value="tables";
    assert.equal(context.requestBody().document_binding.sha256,"fresh");
    assert.equal(context.requestBody().path,"new.json");
    assert.equal(context.saveRequest().base_sha256,"fresh");
  }
});

test("another writer or a failed import never turns the earlier file into the new source", async () => {
  for (const ok of [true,false]) {
    const {get,context}=await open("file=old.json");
    get("source").value="next.log";get("output").value="new.json";get("operation").value="import";
    const previous=get("document").value;
    get("document").value='{"draft":"unsaved"}';context.window.confirm=()=>true;
    let count=0;
    context.fetch=async()=>{
      count++;
      return {ok,status:ok?200:409,json:async()=>count===1?
        {status:"saved",path:"new.json",sha256:"original"}:{status:"ok",document:{other:true},sha256:"changed"}};
    };
    await context.execute(context.requestBody());
    assert.equal(count,ok?2:1);
    assert.equal(get("document").value,'{"draft":"unsaved"}');
    if (ok) assert.match(get("status").textContent,/已保存.*未核实/);
    else assert.match(get("status").textContent,/冲突.*保留草稿/);
    get("operation").value="tables";get("output").value="";
    get("document").value=previous;
    assert.throws(()=>context.requestBody(),/来源/);
  }
});

test("a saved import pending readback cannot overwrite a different project or a newer draft", async () => {
  const {get,context}=await open("file=first.json");
  let complete;
  context.fetch=async(url,init)=>JSON.parse(init.body).operation==="load" ?
    new Promise(resolve=>{complete=resolve;}) :
    {ok:true,json:async()=>({status:"saved",path:"second.json",sha256:"fresh"})};
  const request=context.execute({operation:"import",source_path:"second.log",output_path:"second.json"});
  await tick();
  get("project").value="B";context.changeProject();
  get("document").value="project B";
  get("project").value="A";context.changeProject();
  get("document").value="project A";
  complete({ok:true,json:async()=>({status:"ok",sha256:"fresh",document:{data:"late"}})});
  await request;
  assert.equal(get("document").value,"project A");
  assert.equal(context.location.searchParams.get("file"),"first.json");
  get("project").value="B";context.changeProject();
  assert.equal(get("document").value,"project B");
});

test("molecular export presets suggest only the bound document, never write or carry frames to a new source", async () => {
  const data = {atomnos:[1],atomcoords:[[[0,0,0]],[[0,0,1]]]};
  for (const query of ["file=samples%2Ftrial.log","task=trial","file=trial.json"]) {
    const {get,calls,context} = await open(query,[],data);
    const choose = id => { get("export-choice").value=id; get("export-choice").listeners.change(); };
    assert.equal(get("export-tools").hidden,true);
    get("operation").value="export_data"; context.chooseOperation(); context.updateControls();
    assert.equal(get("export-tools").hidden,false);
    assert.match(get("export-note").textContent,/末帧索引 1.*不代表收敛/);
    choose("last");
    const last=context.requestBody();
    assert.equal(last.output_path,"trial.last.xyz");
    assert.equal(last.parameters.frame_index,1);
    assert.equal((last.analysis_binding || last.document_binding).project_id,"A");
    choose("xyz");
    assert.equal(context.requestBody().parameters.frame_index,undefined);
    assert.equal(context.requestBody().output_path,"trial.frames.xyz");
    choose("xlsx");
    assert.equal(context.requestBody().format,"xlsx");
    choose("json");
    assert.equal(context.requestBody().output_path,"trial.analysis.json");
    assert.equal(calls.length,1);
    choose("last");
    get("task").value="different"; get("task").listeners.input();
    assert.equal(get("export-tools").hidden,true);
    assert.equal(get("output").value,"");
    assert.equal(get("parameters").value,"{}");
    assert.equal(calls.length,1);
  }
});

test("editable export suggestions keep manual fields and invalidate a last-frame name after a frame edit", async () => {
  const {get,context} = await open("task=sample",[],{atomnos:[1],atomcoords:[[[0,0,0]],[[0,1,0]]]});
  const pick=()=>{get("export-choice").value="last";get("export-choice").listeners.change();};
  const write=(id,value)=>{get(id).value=value; get(id).listeners.input();};
  get("operation").value="export_data"; context.chooseOperation(); context.updateControls(); pick();
  write("parameters",'{"frame_index":0}');
  assert.equal(get("output").value,"");
  assert.equal(get("export-choice").disabled,true);
  write("output","manual.xyz"); pick();
  assert.equal(context.requestBody().parameters.frame_index,0);
  assert.equal(context.requestBody().output_path,"manual.xyz");
  write("output","");write("parameters","{}"); pick();
  write("output",""); write("output","renamed.xyz");
  assert.equal(context.requestBody().parameters.frame_index,1);
  get("project").value="B"; context.changeProject();
  assert.equal(get("output").value,"");
  get("project").value="A"; context.changeProject();
  assert.equal(get("output").value,"renamed.xyz");
  assert.equal(context.requestBody().parameters.frame_index,1);
  assert.equal(get("export-choice").value,"last");
  write("options",'{"base_sha256":"manual"}');
  assert.equal(get("export-choice").disabled,true);
  assert.equal(get("options").value,'{"base_sha256":"manual"}');
  const empty=await open("task=no-frames");
  empty.get("operation").value="export_data"; empty.context.updateControls();
  assert.equal(empty.get("export-all").hidden,true);
  assert.equal(empty.get("export-last").hidden,true);
});
