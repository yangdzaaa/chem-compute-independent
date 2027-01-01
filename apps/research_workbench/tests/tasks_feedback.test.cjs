const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const ts = require("typescript");

let confirmAction = () => false;
function compile(name, require_) {
  const source = fs.readFileSync(path.join(__dirname, `../src/${name}.ts`), "utf8");
  const js = ts.transpileModule(source, { compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2020 } }).outputText;
  const exports = {};
  vm.runInNewContext(js, { exports, require: require_, Intl, Date, Blob, TextEncoder, crypto: require("node:crypto").webcrypto, document: { createElement: tag => new Element(tag), createTextNode: text => Object.assign(new Element("text"),{textContent:text}) }, window: { addEventListener() {}, confirm: text => confirmAction(text) }, setTimeout, clearTimeout });
  return exports;
}

class Element {
  constructor(tagName) { this.style = {}; this.tagName = tagName; this.children = []; this.attributes = {}; this.dataset = {}; this.className = ""; this.value = ""; this.hidden = false; this._text = ""; this.classList = { add: name => { this.className += ` ${name}`; } }; }
  showModal() { this.open = true; }
  close() { this.open = false; this.onclose?.(); }
  remove() { this.parent.children = this.parent.children.filter(child=>child!==this); }
  append(...children) { for (const child of children) { if (child.parent) child.parent.children = child.parent.children.filter(item => item !== child); child.parent = this; this.children.push(child); } }
  replaceChildren(...children) { this.children = []; this._text = ""; this.append(...children); }
  setAttribute(name, value) { this.attributes[name] = value; }
  getAttribute(name) { return this.attributes[name] ?? null; }
  get textContent() { return this._text + this.children.map(child => child.textContent).join(""); }
  set textContent(value) { this._text = String(value ?? ""); this.children = []; }
  get childElementCount() { return this.children.length; }
  get parentElement() { return this.parent; }
  contains(child) { return child === this || this.children.some(el => el.contains(child)); }
  before(child) { child.parent = this.parent; this.parent.children.splice(this.parent.children.indexOf(this),0,child); }
  querySelector(selector) {
    if (selector === "button:enabled") return this.children.find(el => el.tagName==="button" && !el.disabled);
    throw new Error("Unexpected selector " + selector);
  }
  focus() { this.focused = true; }
  add(tag) { const el = new Element(tag); this.append(el); return el; }
  createTHead() { return this.add("thead"); }
  createTBody() { return this.add("tbody"); }
  insertRow() { return this.add("tr"); }
  insertCell() { return this.add("td"); }
}
const presentation = compile("task-presentation");

test("comparison preserves energy definitions, scopes and missing thermodynamic conditions", () => {
  const text = presentation.resultValues({last_scf_energy_hartree:-13.00000014, energy_scope:"QM",
    energy_hartree:-14.2, energy_label:"FINAL SINGLE POINT ENERGY", frequency_count:0, imaginary_frequency_count:0,
    sum_electronic_thermal_gibbs_hartree:-13.5, candidate_diffusion_cm2_s:0});
  assert.match(text,/FINAL SINGLE POINT ENERGY -14.2 Eh .*末次 SCF -13.00000014 Eh .*范围 QM/);
  assert.match(text,/G -13.5 Eh（— K，— atm）/);
  assert.doesNotMatch(text,/虚频数/);
  assert.match(text,/候选 D 0 cm²\/s/);
  assert.equal(presentation.resultValues({}),"");
});

test("comparison keeps raw and active forces separate and shows incomplete fits", () => {
  const text = presentation.resultValues({energy_ev:-17.8713251, max_force_ev_per_ang:3,
    force_threshold_ev_per_ang:0.02, active_force_to_target_ratio:0, convergence_status:"not_converged"});
  assert.match(text, /-17.8713251 eV/);
  assert.match(text, /全部最大力 3 eV\/Å/);
  assert.match(text, /力阈值 0.02 eV\/Å/);
  assert.match(text, /活动力为阈值的 0 倍/);
  assert.match(text, /未收敛/);
  assert.match(presentation.resultValues({msd_fit_status:"unavailable", msd_fit_reason:"too_few_fit_points"}),
    /MSD 拟合.*too_few_fit_points/);
  assert.match(presentation.reviewNotes({findings:["runtime_error","output_incomplete"]}), /运行异常.*输出不完整/);
});

test("forces stay with their job, preserve measured zeros and label unresolved constraints", () => {
  const row = { job_id: "13", workdir: "/test/13", max_force_ev_per_ang: 3, max_force_atom_1based: 1,
    active_max_force_ev_per_ang: 0, active_max_force_atom_1based: 2, latest_force_block_complete: false,
    force_threshold_ev_per_ang: .03, force_to_threshold_ratio: 0 };
  const task = { job_id: "13", remote_workdir: row.workdir, scientific_progress: row };
  const format = presentation.formatForceProgress;
  assert.match(format(task), /末步未完整.*活动方向最大力 0 eV\/Å（原子 2）.*0 倍.*原始最大力 3 eV\/Å（原子 1，含固定原子）/);
  assert.match(format({ job_ids: [13], progress: row }), /原子 2/);
  for (const overrides of [{ job_id: 14 }, { scheduler: { job_id: 14 } }, { remote_workdir: "/other" },
      { scientific_progress: [row] }, { scientific_progress: { ...row, max_force_ev_per_ang: null } },
      { scheduler: { state: "PENDING" } }, { scheduler: { identity_verified: false } }]) {
    assert.equal(format({ ...task, ...overrides }), undefined);
  }
  const unknown = format({ ...task, stale: true, scientific_progress: { ...row, active_max_force_ev_per_ang: null,
    raw_force_trend: { label: "flat", recent_ev_per_ang: [3, 3, 3, 3, 3] } } });
  assert.match(unknown, /历史采样.*活动方向最大力未知.*原始力近 5 步.*平稳/);
  assert.doesNotMatch(unknown, /倍|已收敛|NaN/);
  assert.match(format({ ...task, scientific_progress: { ...row, force_mask_warning: "no_active_directions" } }), /无活动方向/);
});
let chooseInput = async () => ({ button: { accept: false } });
const downloads = [];
const { TasksPane } = compile("tasks-pane", name => {
  if (name === "./structure-visuals") return {download: (blob, name) => downloads.push({blob, name})};
  if (name === "./task-presentation") return presentation;
  if (name === "./api") return { errorText: error => error.message || String(error) };
  if (name === "@jupyterlab/apputils") return { InputDialog: { getItem: options => chooseInput(options) } };
  throw new Error(name);
});
const settle = () => new Promise(resolve => setImmediate(resolve));

test("unconfirmed frames are reviewable without inventing a distance violation or force", () => {
  const rule = {i_1based:1, j_1based:2, min_ang:1, max_ang:null};
  const frame = {scf_converged:true, bond_distances_ang:[1.2]};
  assert.doesNotMatch(presentation.frameReading(frame, [rule]), /越界/);
  assert.match(presentation.frameReading(frame, [rule]), /范围未确认/);
  assert.equal(presentation.frameFlagged({scf_converged:true}, [{...rule,max_ang:2}]), true);
  assert.equal(presentation.frameFlagged({}, []), true);
  assert.equal(presentation.frameFlagged(frame, [{...rule,max_ang:2}]), false);
  assert.match(presentation.frameReading({scf_converged:true}, [rule]), /缺测/);
  const groups = presentation.frameReading({...frame, adsorbate_active_max_ev_per_ang:0,
    substrate_active_max_ev_per_ang:null, adsorbate_normal_force_ev_per_ang:-.1, fixed_raw_max_ev_per_ang:3,
    adsorbate_max_displacement_ang:0, substrate_max_displacement_ang:.1, free_energy_ev:-17.01}, []);
  assert.match(groups,/固定原子原始最大力 3 eV\/Å.*\n.*吸附物 \/ 基底） 0 \/ — eV\/Å/);
  assert.match(groups,/最大位移（吸附物 \/ 基底） 0 \/ 0.1 Å\n吸附物法向合力 -0.1 eV\/Å\n本帧 TOTEN -17.01 eV/);
  const row = {job_id:"1", workdir:"/one", max_force_ev_per_ang:3, active_max_force_ev_per_ang:.01,
    force_threshold_ev_per_ang:.02, force_to_threshold_ratio:150,
    active_force_trend:{recent_ev_per_ang:[2,3],label:"up"}};
  const force = () => presentation.formatForceProgress({job_id:"1",scientific_progress:row});
  assert.doesNotMatch(force(), /150 倍|上升/);
  row.force_to_threshold_ratio = .5;
  row.active_force_trend = {recent_ev_per_ang:[.03,.01],label:"down"};
  assert.match(force(), /0.5 倍.*0.03 → 0.01.*下降/);
});

test("comparison and replay use the selected calculation and discard stale or incomplete frames", async () => {
  const task = {task_id:"water", engine:"vasp", calculation_id:"c1", review:{
    analysis_id:"a",observations:{complete_steps:2}}, endpoint_review:{classification:"hydrogen_transfer",
    electronic:true, ionic:true, reusable_as_new_structure:true, original_species_metric_eligible:false,
    energy_sigma0_ev:-12.345, assessment_force:{active_max_force_ev_per_ang:.04, max_force_ev_per_ang:3,
      force_threshold_ev_per_ang:.01,force_to_threshold_ratio:4}}};
  let detail = "c1", reads = 0, broken = false, fail = false;
  const selected = [];
  const get = async (_, id) => {
    if (fail) throw new Error("offline");
    if (!id) return {tasks:[structuredClone(task)]};
    reads++;
    const frames = [broken ? null : {ionic_iteration:1,scf_converged:true}, {ionic_iteration:2,scf_converged:true}];
    return {task:{...task,calculation_id:detail, review:{...task.review,segments:[{frames}]}}};
  };
  const pane = new TasksPane(new Element("section"),{get},()=>{},()=>false,id=>selected.push(id));
  await pane.selectTask(task.task_id);
  pane.comparison.open = true; pane.comparison.ontoggle();
  assert.match(pane.compareTable.textContent,/迁氢.*原物种指标不可用/);
  assert.match(pane.compareTable.textContent,/评估 E\(σ→0\) -12.345 eV.*0.04（评估）/);
  assert.match(pane.detail.textContent,/末态评估.*活动方向最大力 0.04.*4 倍/);
  assert.match(pane.detail.textContent,/迁氢.*电子已收敛.*离子已收敛.*-12.345 eV.*可复用/);
  const replay = () => all(pane.detail).find(e => e.tagName === "details" && e.textContent.includes("轨迹回放"));
  const open = async () => { const v = replay(); v.open = true; await v.ontoggle(); return v.textContent; };
  assert.match(await open(),/离子步 2/);
  all(replay()).find(e=>e.textContent === "上一帧").onclick();
  await pane.refresh();
  assert.ok(replay().open);
  assert.match(replay().textContent,/离子步 1/);
  assert.equal(reads,1);
  task.calculation_id = "c2";
  await pane.refresh();
  assert.match(await open(),/版本或任务已变化/);
  detail = "c2"; broken = true;
  assert.match(await open(),/帧与摘要不完整/);
  broken = false;
  assert.match(await open(),/离子步 2/);
  fail = true;
  await pane.selectTask("missing");
  assert.ok(!selected.includes("missing"));
  assert.equal(pane.taskId,"water");
  assert.match(replay().textContent,/离子步 2/);
});

test("a marked incomplete final frame is not counted or substituted in regional observations", async () => {
  const task = {task_id:"sample", engine:"vasp", calculation_id:"c", review:{
    analysis_id:"a", observations:{complete_steps:2, nonconverged_steps:1, nelm_limit_contacts:2,
      force_threshold_ev_per_ang:.01}}};
  const frames = [{ionic_iteration:1, scf_converged:false, substrate_active_max_ev_per_ang:0},
    {ionic_iteration:2, scf_converged:true, substrate_active_max_ev_per_ang:.01, adsorbate_active_max_ev_per_ang:0},
    {ionic_iteration:3, complete:false, substrate_active_max_ev_per_ang:0, adsorbate_active_max_ev_per_ang:.03}];
  const get = async (_, id) => !id ? {tasks:[task]} : {task:{...task,review:{...task.review,segments:[{frames}]}}};
  const pane = new TasksPane(new Element("section"), {get}, ()=>{}, ()=>false, ()=>{});
  await pane.selectTask("sample");
  const replay = all(pane.detail).find(e => e.tagName === "details" && e.textContent.includes("轨迹回放"));
  replay.open = true;
  await replay.ontoggle();
  assert.match(replay.textContent,/离子步 2 · SCF 收敛/);
  assert.match(replay.textContent,/吸附物 1\/1.*基底 1\/2/);
  assert.match(replay.textContent,/末帧未完整/);
  assert.doesNotMatch(replay.textContent,/离子步 3/);
});

test("NEB task detail splits bound images and masks unverified image and job fields", async () => {
  const images = [
    {image_id:"01",started:true,abnormal:false,ionic_step:1,electronic_step:2,completed_ionic_steps:0},
    {image_id:"02",started:null,abnormal:null,ionic_step:99,electronic_step:98},
  ];
  const task = {task_id:"band",job_id:"41",scientific_progress:{job_id:"41",workdir:"/band",stale:true,
    neb_progress:{scope:"directory_snapshot",image_sequence_verified:true,images}}};
  const pane = new TasksPane(new Element("section"),{get:async()=>({tasks:[task]})},()=>{},()=>false,()=>{});
  await pane.selectTask("band");
  assert.match(pane.detail.textContent,/图像 01.*离子步 1.*已完成 0.*电子步 2.*图像 02.*未核实/);
  assert.doesNotMatch(pane.detail.textContent,/离子步 99|电子步 98/);
  task.job_id="42";
  await pane.refresh();
  assert.doesNotMatch(pane.detail.textContent,/NEB|图像 01/);
});

test("a burst of status changes refreshes once more after the active read without racing", async () => {
  let reads = 0, release;
  const pane = new TasksPane(new Element("section"), { get: async () => {
    const n = ++reads;
    if (n === 1) await new Promise(resolve => { release = resolve; });
    return { tasks: [{ task_id: "one", status: n === 1 ? "running" : "completed" }] };
  } }, () => {}, () => false, () => {});
  const calls = Array.from({ length: 80 }, () => pane.refresh());
  const concurrent = reads;
  release();
  await Promise.all(calls);
  assert.equal(concurrent, 1);
  assert.equal(reads, 2);
  assert.equal(pane.tasks[0].status, "completed");
});

test("switching input families and losing a selection cannot reuse the previous task", async () => {
  let data = [{ task_id: "one", status: "prepared" }];
  const selection = [];
  const pane = new TasksPane(new Element("section"), { get: async () => data }, () => {}, () => false, id => selection.push(id));
  pane.selectInput("water.gjf");
  pane.selectInput("sandbox/POSCAR");
  assert.equal(pane.engine.value, "vasp");
  pane.selectInput("water.mdp");
  assert.equal(pane.engine.value, "gromacs");
  await pane.selectTask("one");
  data = [];
  await pane.refresh();
  assert.equal(pane.taskId, null);
  assert.deepEqual(selection, ["one", null]);
});

test("unavailable and partial task reads cannot clear selection or masquerade as an empty project", async () => {
  let result = { status: "ok", tasks: [{task_id: "one"}] };
  const selection = [], errors = [];
  const pane = new TasksPane(new Element("section"), { get: async () => result }, message => errors.push(message), () => false, id => selection.push(id));
  await pane.selectTask("one");
  for (const status of ["blocked", "partial"]) {
    result = { status, tasks: [] };
    await pane.refresh();
    assert.equal(pane.taskId, "one");
    assert.equal(pane.tasks.length, 1);
  }
  assert.equal(errors.length, 2);
  result = {status: "ok", tasks: []};
  await pane.selectTask("missing");
  assert.deepEqual(selection, ["one", null]);
});

test("poll only the selected project and stop when the operation receipt is missing", async () => {
  let url;
  const api = { project: {id: "project.one"}, request: async path => {url = path; throw {status: 404};} };
  const pane = new TasksPane(new Element("section"), api, () => {}, () => false, () => {});
  const state = pane.beginOperation("one", "提交");
  pane.followOperation("id", "one", state);
  await settle();
  assert.equal(url, "/api/operations/id?project_id=project.one");
  assert.equal(state.pending, false);
  assert.equal(state.envelope.status, "uncertain");
});

test("a partial task listing cannot silently deselect the active task", async () => {
  const messages = [];
  let data = { tasks: [{ task_id: "one", status: "submitted" }] };
  const pane = new TasksPane(new Element("section"), { get: async () => data }, text => messages.push(text), () => false, () => {});
  await pane.selectTask("one");
  data = { tasks: [], status: "partial", has_more: true, pagination_status: "task_index_changed" };
  await pane.refresh();
  assert.equal(pane.taskId, "one");
  assert.equal(messages.length, 1);
  assert.equal(pane.tasks[0].task_id, "one");
});
function all(node) { return [node, ...node.children.flatMap(all)]; }

test("monitor and analysis stay separate on partial or failed refresh and recover without a cached ratio", async () => {
  const row = {job_id:"11",workdir:"/one",sampled_at:new Date().toISOString(),
    max_force_ev_per_ang:3,active_max_force_ev_per_ang:.3,active_max_force_atom_1based:2,
    force_threshold_ev_per_ang:.01,force_to_threshold_ratio:30,latest_force_block_complete:true};
  const task = {task_id:"same",engine:"vasp",job_ids:["11"],remote_workdir:"/one",scientific_progress:row,
    review:{observations:{max_force_ev_per_ang:4,active_max_force_ev_per_ang:.1}}};
  let data = {tasks:[task]};
  const pane = new TasksPane(new Element("section"), {get:async () => {
    if (!data) throw Error("offline");
    return data;
  }},()=>{},()=>false,()=>{});
  await pane.selectTask("same");
  pane.comparison.open = true; pane.comparison.ontoggle();
  const displays = () => [pane.compareTable.textContent,pane.detail.textContent];
  for (const text of displays()) assert.match(text,/活动方向最大力 0.3 .*30 倍.*采样于/);
  assert.match(pane.compareTable.textContent,/全部最大力 4/);
  for (data of [null,{tasks:[],status:"partial"}]) {
    await pane.refresh();
    for (const text of displays()) {
      assert.match(text,/历史采样.*原始最大力 3/);
      assert.doesNotMatch(text,/30 倍/);
    }
  }
  data = {tasks:[{...task,scientific_progress:{...row,force_mask_warning:"unavailable",latest_force_block_complete:false}}]};
  await pane.refresh();
  for (const text of displays()) {
    assert.match(text,/末步未完整.*活动方向最大力未知/);
    assert.doesNotMatch(text,/30 倍/);
  }
  data = {tasks:[task]}; await pane.refresh();
  for (const text of displays()) assert.match(text,/30 倍/);
  data = {tasks:[{...task,scientific_progress:undefined}]}; await pane.refresh();
  for (const text of displays()) assert.doesNotMatch(text,/30 倍|采样于/);
});

test("monitor suppresses impossible projections, inapplicable limits and stale verdicts", () => {
  const row = {job_id:"11",workdir:"/one",sampled_at:new Date().toISOString(),
    max_force_ev_per_ang:.2,active_max_force_ev_per_ang:.1,
    force_threshold_ev_per_ang:.01,force_to_threshold_ratio:10};
  const format = overrides => presentation.formatForceProgress({job_id:"11",scientific_progress:{...row,...overrides}});
  assert.match(format({stale:true}),/历史采样/);
  assert.match(format({sampled_at:"invalid"}),/采样时间未知/);
  for (const invalid of [{stale:true},{active_force_available:false},{active_degrees_of_freedom:0},
    {force_criterion_status:"not_applicable"},{active_max_force_ev_per_ang:.3,force_to_threshold_ratio:30}])
    assert.doesNotMatch(format(invalid),/倍/);
  assert.match(format({force_criterion_status:"not_applicable"}),/力阈值不适用/);
  const scalar = format({force_scope:"summary_only",active_max_force_ev_per_ang:null});
  assert.match(scalar,/力摘要 0.2 .*未核实完整力表/);
  assert.doesNotMatch(scalar,/含固定原子|倍/);
  const missing = format({force_scope:"unavailable",max_force_ev_per_ang:null,force_mask_warning:"unavailable",
    latest_force_block_complete:false});
  assert.match(missing,/末步未完整.*受力缺测.*力阈值 0.01.*采样于/);
  assert.doesNotMatch(missing,/倍|原始最大力|活动方向最大力 0|最近可用值/);
  assert.doesNotMatch(presentation.resultValues({...row,active_force_to_target_ratio:50}),/倍/);
  assert.doesNotMatch(presentation.frameReading({...row,active_max_force_ev_per_ang:4},[]),/活动最大力 4/);
});

test("a mismatched project response cannot replace an identically named task or its monitor", async () => {
  const project = {id:"first",root:"/one"};
  let current = {task_id:"relax",project_root:"/one",job_id:"41",
    scientific_progress:{job_id:"41",workdir:"/same",max_force_ev_per_ang:3}};
  const api = {project,get:async () => ({tasks:[current]})};
  const pane = new TasksPane(new Element("section"), api,()=>{},()=>false,()=>{});
  await pane.selectTask("relax");
  current={...current,project_root:"/two",scientific_progress:{...current.scientific_progress,max_force_ev_per_ang:9}};
  await pane.refresh();
  assert.match(pane.detail.textContent,/历史采样.*原始最大力 3/);
  assert.doesNotMatch(pane.detail.textContent,/原始最大力 9/);
  assert.equal(pane.listConfirmed,false);
  current={...current,project_root:"/one"}; await pane.refresh();
  assert.match(pane.detail.textContent,/原始最大力 9/);
  assert.doesNotMatch(pane.detail.textContent,/历史采样/);
});

test("an assessed local snapshot is neither a planned job nor a live monitor", async () => {
  const task = {task_id:"archived",action:"assess",phase:"planned",endpoint_review:{
    source_scope:"local_snapshot",stage:"relax",classification:"not_evaluated",
    assessment_force:{max_force_ev_per_ang:3,active_max_force_ev_per_ang:0,force_threshold_ev_per_ang:.01,
      force_to_threshold_ratio:0}}};
  const pane = new TasksPane(new Element("section"),{get:async()=>({tasks:[task]})},()=>{},()=>false,()=>{});
  await pane.selectTask("archived");
  pane.comparison.open=true; pane.comparison.ontoggle();
  assert.match(pane.compareTable.textContent,/archivedVASP文件快照.*0（评估）/);
  assert.doesNotMatch(pane.compareTable.textContent,/后台受力|已规划/);
  assert.match(pane.detail.textContent,/文件快照.*末态评估.*0 倍/);
});

test("local filtering, paged comparison and lazy numerical playback retain zero, gaps and task identity", async () => {
  const tasks = Array.from({length:101}, (_, i) => ({ task_id:"test-" + i, engine:"vasp", review: {
    labels:{group:i === 2 ? "beta" : "alpha"}, findings:["distance_excursion"],
    analysis_id:"analysis." + i, observations:{complete_steps:2,active_max_force_ev_per_ang:0} } }));
  const segments = [{frames:[{ionic_iteration:5,scf_converged:false,bond_distances_ang:[2.4]}],
    bond_history:[{i_1based:1,j_1based:2,min_ang:1,max_ang:2}]},
    {frames:[{ionic_iteration:1,scf_converged:true,active_max_force_ev_per_ang:0,max_force_ev_per_ang:3}]}];
  let reads = 0;
  const get = async (kind, path) => {
    if (!path) return {tasks};
    reads++;
    return {task:{...tasks[2],review:{...tasks[2].review,segments}}};
  };
  const selected = [];
  const pane = new TasksPane(new Element("section"),{get},()=>{},()=>false,id => selected.push(id));
  await pane.refresh();
  pane.comparison.open = true; pane.comparison.ontoggle();
  assert.match(pane.compareTable.textContent,/1 \/ 3/);
  all(pane.compareTable).find(el => el.textContent === "下一页").onclick();
  assert.match(pane.compareTable.textContent,/test-50/);
  pane.filter.value = "VASP group=beta 越界"; pane.filter.oninput();
  assert.equal(pane.list.children.length, 1);
  assert.equal(reads,0);
  all(pane.compareTable).find(el => el.tagName === "button" && el.textContent === "test-2").onclick();
  assert.equal(pane.taskId,"test-2");
  const open = async () => {
    const el = all(pane.detail).find(e => e.tagName === "details" && e.textContent.includes("轨迹回放"));
    el.open = true; await el.ontoggle(); return el;
  };
  const replay = await open();
  assert.match(replay.textContent,/段 2 .*帧 2 \/ 2[\s\S]*活动最大力 0 .*全部最大力 3/);
  all(replay).find(el => el.textContent === "下一处异常").onclick();
  assert.match(replay.textContent,/离子步 5 .*SCF 失败[\s\S]*距离 2.4 Å.*越界/);
  replay.open = false; await replay.ontoggle(); await open();
  assert.equal(reads,1);
  pane.filter.value = "alpha"; pane.filter.oninput();
  assert.equal(pane.taskId,null); assert.equal(selected.at(-1),null);
  pane.list.children[0].onclick();
  assert.match((await open()).textContent,/版本或任务已变化/);
  assert.doesNotMatch(pane.detail.textContent,/距离 2.4 Å/);
});

test("a local process has no Slurm identity and its exit is separate from scientific qualification", async () => {
  const task = {
    task_id: "water", backend: "local", status: "collected", phase: "collected", local_run_id: "native.water",
    local_process_status: "completed", local_terminal_confirmed: true, scientific_qualification: "not_qualified",
    scheduler: { query_status: "not_observed", identity_verified: false, source: "scontrol/sacct" },
    logs: { text: "native stdout", source: "remote_file_tail" },
  };
  const host = new Element("section");
  const pane = new TasksPane(host, { get: async () => ({ tasks: [task] }) }, () => {}, () => false, () => {});
  await pane.selectTask("water");
  assert.match(host.textContent, /本机运行 · 已回收/);
  assert.match(host.textContent, /native\.water/);
  assert.match(host.textContent, /本机日志末尾/);
  assert.doesNotMatch(host.textContent, /Slurm|尚未查询该作业|远端日志末尾|集群 \/ 作业号|作业 未提供|取消作业/);
});

test("task action feedback appears before POST resolves and never follows another task", async () => {
  const tasks = ["one", "two"].map(task_id => ({ task_id, title: task_id, status: "submitted", available_actions: ["status", "logs"], scheduler: { state: "UNKNOWN", job_id: "44810", query_status: "failed", diagnostics: [{ source_id: "scontrol", failure_class: "timeout" }] } }));
  let accept, complete;
  const api = { get: async () => ({ tasks }), url: (_resource, suffix) => suffix, request: async (_url, method) => method === "POST" ? new Promise(resolve => { accept = resolve; }) : new Promise(resolve => { complete = resolve; }) };
  const host = new Element("section");
  const pane = new TasksPane(host, api, () => {}, () => false, () => {});
  await pane.selectTask("one");
  const request = pane.act(tasks[0], "status");
  assert.match(pane.operationSummary.textContent, /查询状态.*服务已接收/);
  assert.equal(pane.operationPanel.hidden, false);
  const button = all(host).find(node => node.tagName === "button" && node.textContent === "查询状态中…");
  assert.equal(button.disabled, true);
  assert.match(host.textContent, /Slurm 实时查询：查询超时/);
  await pane.selectTask("two");
  assert.equal(pane.operationPanel.hidden, true, "another task must not display the first task's action");
  accept({ operation_id: "operation-one" });
  await request;
  complete({ status: "completed", result: { status: "unknown", blockers: ["slurm_monitor_sources_failed"] } });
  await settle();
  assert.equal(pane.operationPanel.hidden, true);
  await pane.selectTask("one");
  assert.match(pane.operationSummary.textContent, /未取得有效状态/);
  assert.equal(pane.operationPanel.dataset.state, "warning");
  assert.match(pane.operation.textContent, /"completed"/);
  assert.equal(pane.operationDetails.children[0].textContent, "操作技术详情");
});

test("POST failure is visible at the action and releases its busy state", async () => {
  const task = { task_id: "one", status: "submitted", available_actions: ["status"] };
  const api = { get: async () => ({ tasks: [task] }), url: (_resource, suffix) => suffix, request: async () => { throw new Error("本地服务连接失败"); } };
  const pane = new TasksPane(new Element("section"), api, () => {}, () => false, () => {});
  await pane.selectTask("one");
  await pane.act(task, "status");
  assert.equal(pane.operationPanel.hidden, false);
  assert.equal(pane.operationPanel.dataset.state, "error");
  assert.match(pane.operationSummary.textContent, /本地服务连接失败/);
  assert.equal(pane.operations.get("one").pending, false);
});

test("task list shows an observed scheduler failure while identity remains unverified", async () => {
  const task = { task_id: "legacy", title: "旧计算", status: "unknown", phase: "submitted", scheduler: { state: "OUT_OF_MEMORY", query_status: "unverified", identity_verified: false, job_id: "44810" } };
  const pane = new TasksPane(new Element("section"), { get: async () => ({ tasks: [task] }) }, () => {}, () => false, () => {});
  await pane.selectTask("legacy");
  const button = pane.list.children.find(node => node.dataset.taskId === "legacy");
  assert.match(button.textContent, /内存不足/);
  assert.match(button.textContent, /记录身份待核对/);
  assert.doesNotMatch(button.textContent, /状态未知/);
  assert.match(pane.detail.textContent, /记录身份待核对/);
  assert.match(pane.detail.textContent, /回收、取消等操作仍按原任务条件限制/);
});

test("empty logs show this task's last read failure without leaking it to another task", async () => {
  const tasks = [{ task_id: "one", status: "submitted" }, { task_id: "two", status: "submitted" }];
  const host = new Element("section");
  const pane = new TasksPane(host, { get: async () => ({ tasks }) }, () => {}, () => false, () => {});
  const failedLogRead = { label: "读取日志", pending: false, envelope: { status: "completed", result: { status: "blocked", blockers: ["log_tail_response_invalid"] } } };
  pane.operations.set("one", failedLogRead); pane.logReads.set("one", failedLogRead);
  await pane.selectTask("one");
  const logSection = () => all(host).find(node => node.tagName === "section" && node.children[0]?.textContent === "日志与产物");
  assert.equal(logSection().children[1].textContent, `本次日志读取失败：${presentation.formatDiagnostic("log_tail_response_invalid")}`);
  assert.equal(pane.operationPanel.hidden, false);
  pane.operations.set("one", { label: "查询状态", pending: false, envelope: { status: "completed", result: { status: "completed" } } });
  await pane.refresh();
  assert.match(logSection().children[1].textContent, /本次日志读取失败/);
  await pane.selectTask("two");
  assert.equal(logSection().children[1].textContent, "未提供");
  assert.equal(pane.operationPanel.hidden, true);
});

test("cancel confirms only the posted member and cannot expand to other tasks", async () => {
  const task = { task_id: "one", status: "running", job_id: "123_3", job_ids: ["123_3", "123_4"], available_actions: ["cancel"] };
  const sent = [], prompts = [];
  const api = { get: async () => ({ tasks: [task] }), url: (_resource, suffix) => suffix,
    request: async (url, method, body) => {
      if (method === "POST") { sent.push([url, body.arguments.job_id]); return { operation_id: "one-cancel" }; }
      return { status: "completed", result: { status: "cancel_unconfirmed" } };
    } };
  const pane = new TasksPane(new Element("section"), api, () => {}, () => false, () => {});
  await pane.selectTask("one");
  confirmAction = prompt => { prompts.push(prompt); return true; };
  try {
    for (const args of [{ job_id: "123_7" }, { tasks: [{task_id:"other", job_id:"123_6"}] }]) {
      pane.argumentsEditor.value = JSON.stringify(args);
      await pane.act(task, "cancel");
      assert.equal(sent.length, 0);
      assert.equal(prompts.length, 0);
    }
    pane.argumentsEditor.value = '{"job_id":"123_4"}';
    await pane.act(task, "cancel");
    await settle();
    assert.match(prompts[0], /123_4/);
    assert.doesNotMatch(prompts[0], /123_3/);
    assert.deepEqual(sent, [["one/cancel", "123_4"]]);
    assert.equal(pane.operationPanel.dataset.state, "warning");
    assert.match(pane.operationSummary.textContent, /取消.*待核对/);
    pane.argumentsEditor.value = "{}";
    task.job_ids = ["123_3"];
    await pane.act(task, "cancel");
    assert.deepEqual(sent[1], ["one/cancel", "123_3"]);
  } finally { confirmAction = () => false; }
});

test("lost submit, cancel or recovery POST responses use only a project-bound receipt GET, never another POST", async () => {
  const task = {task_id:"one", job_id:"123_4", can_submit:true, available_actions:["submit","cancel","recover"]};
  for (const action of ["submit", "cancel", "recover"]) {
    const calls = [];
    const api = {project:{id:"project.one"}, get: async () => ({tasks:[task]}), url: (_, suffix) => suffix,
      request: async (url, method, body) => {
        calls.push([url, method, body]);
        if (method === "POST") throw new Error("connection lost after acceptance");
        return {status:"completed", result:{status:action === "submit" ? "submitted" : "cancel_requested"}};
      }};
    const pane = new TasksPane(new Element("section"), api, () => {}, () => false, () => {});
    await pane.selectTask("one");
    if (action === "recover") pane.argumentsEditor.value = '{"recovery_mode":"original"}';
    confirmAction = () => true;
    try { await pane.act(task, action); } finally { confirmAction = () => false; }
    await settle();
    assert.equal(calls.length, 2);
    const id = calls[0][2].arguments.request_id;
    assert.ok(id);
    const digest = require("node:crypto").createHash("sha256").update("project.one:" + id).digest("hex").slice(0,32);
    assert.equal(calls[1][0], "/api/operations/" + digest + "?project_id=project.one");
    assert.equal(calls[1][1], undefined);
    assert.equal(pane.operations.get("one").envelope.status, "completed");
  }
});

test("collection queue selects one bound task, then opens a verified output after reload", async () => {
  const digest = "a".repeat(64);
  const ready = {task_id:"water", engine:"orca", calculation_id:"calc", scheduler_terminal_confirmed:true,
    task_card:{next_action:"collect"}, scheduler:{state:"COMPLETED"}, available_actions:["collect"]};
  const partial = {...ready, task_id:"band", engine:"vasp", incomplete_collection:["01/OUTCAR","02/OUTCAR"],
    output_origin:"collected", output_identity:{"01/OUTCAR":{sha256:digest,bytes:8}}};
  const tasks = [ready, partial, {...ready,task_id:"blocked",action_reasons:{collect:"未核实"}},
    {...ready,task_id:"stopped",task_card:{next_action:"done"}},
    {...ready,task_id:"uncertain",scheduler_terminal_confirmed:false},
    {...ready,task_id:"review",task_card:{next_action:"review"},scheduler:{state:"FAILED"}}];
  const posted = [], previews = [];
  const api = {get: async () => ({tasks}), url: (resource,suffix) => resource+"/"+suffix,
    request: async (url, method, body) => {
      if (method === "POST") { posted.push([url,body]);return {operation_id:"receipt"}; }
      if (url.startsWith("/api/operations/")) {
        Object.assign(ready,{task_card:{next_action:"analyze"},output_origin:"collected",
          output_identity:{"water.out":{sha256:digest,bytes:8}}});
        return {status:"completed",result:{status:"collected"}};
      }
      previews.push(url);
      return {text:"energy=0",truncated:false,sha256:digest,bytes:8};
    }};
  const create = async () => {
    const pane = new TasksPane(new Element("section"),api,()=>{},()=>false,()=>{});
    await pane.refresh(); return pane;
  };
  const nodes = root => [root,...root.children.flatMap(nodes)];
  const button = (root, re) => nodes(root).find(el=>el.tagName==="button" && re.test(el.textContent));
  const pane = await create();
  const queue = button(pane.host,/^待回收 2$/);
  assert.ok(queue);
  queue.onclick();
  assert.deepEqual([...pane.list.children.map(el=>el.dataset.taskId)],["water","band"]);
  assert.match(pane.list.textContent,/待补齐/);
  pane.list.children[0].onclick();
  await pane.act(ready,"collect");await settle();
  assert.equal(posted.length,1);
  assert.equal(posted[0][0],"tasks/water/collect");
  assert.equal(JSON.stringify(posted[0][1]),'{"arguments":{}}');
  assert.equal(pane.taskId,"water");
  assert.ok(button(pane.host,/^待回收 1$/));
  const reopened = await create();
  button(reopened.host,/^已回收 1$/).onclick();
  reopened.list.children[0].onclick();
  assert.equal(previews.length,0);
  await button(reopened.detail,/查看.*water\.out/).onclick();
  assert.match(previews[0],/^tasks\/water\/outputs\/water\.out\?/);
  assert.match(previews[0],/calculation_id=calc/);
  assert.match(previews[0],new RegExp("sha256="+digest));
  assert.match(reopened.detail.textContent,/energy=0/);
  await reopened.selectTask("band");
  assert.doesNotMatch(reopened.detail.textContent,/energy=0/);
  assert.equal(posted.length,1);
});

test("output preview ignores late reads and a changed task receipt", async () => {
  const sha256 = "b".repeat(64);
  const tasks = [{task_id:"water", calculation_id:"first", output_origin:"collected",
    output_identity:{log:{bytes:4,sha256},stdout:{bytes:4,sha256}}}];
  const reads = [];
  const api = {get:async()=>({tasks}), url:(_,path)=>path,
    request: url=>new Promise(resolve=>reads.push({url,resolve}))};
  const pane = new TasksPane(new Element("section"),api,()=>{},()=>false,()=>{});
  await pane.selectTask("water");
  const nodes = el=>[el,...el.children.flatMap(nodes)];
  const load = name=>nodes(pane.detail).find(el=>el.textContent==="查看 "+name).onclick();
  const first=load("log"), second=load("stdout");
  reads[1].resolve({bytes:4,sha256,text:"next"});
  await second;
  reads[0].resolve({bytes:4,sha256,text:"late"});
  await first;
  assert.match(pane.detail.textContent,/next/);
  assert.doesNotMatch(pane.detail.textContent,/late/);
  const pending=load("log");
  tasks[0].calculation_id="second";
  await pane.refresh();
  reads[2].resolve({bytes:4,sha256,text:"past"});
  await pending;
  assert.doesNotMatch(pane.detail.textContent,/next|past/);
  const mismatch=load("log");
  reads[3].resolve({bytes:4,sha256:"c".repeat(64),text:"fake"});
  await mismatch;
  assert.doesNotMatch(pane.detail.textContent,/fake/);
});

test("a recovered task links back to the exact parent after reload, not a namesake or another calculation", async () => {
  const parent = {task_id:"timed",title:"water",engine:"orca",calculation_id:"calc.timed",phase:"timeout"};
  const stable = {...parent,task_id:"stable",phase:"completed"};
  const lineage = {parent_task_id:"timed",parent_calculation_id:"calc.timed",recovery_mode:"original"};
  const child = {...parent,task_id:"next",calculation_id:"calc.child",lineage,phase:"prepared"};
  const rows = [parent,stable,child,{...child,task_id:"other",lineage:{...lineage,parent_calculation_id:"old"}}];
  const nodes = el => [el,...el.children.flatMap(nodes)];
  const open = async id => {
    const pane = new TasksPane(new Element("section"),{get:async()=>({tasks:rows})},()=>{},()=>false,()=>{});
    await pane.selectTask(id);
    return pane;
  };
  const pending = await open("timed");
  const links = nodes(pending.detail).filter(el=>el.tagName==="button" && el.textContent.startsWith("打开下一轮"));
  assert.equal(links.length,1);
  assert.match(links[0].textContent,/原始输入 · next/);
  links[0].onclick(); await settle();
  assert.equal(pending.selectedId,"next");
  const restored = await open("next");
  nodes(restored.detail).find(el=>el.tagName==="button" && el.textContent.startsWith("返回来源任务")).onclick();
  await settle();
  assert.equal(restored.selectedId,"timed");
  assert.doesNotMatch((await open("stable")).detail.textContent,/打开下一轮/);
  assert.doesNotMatch((await open("other")).detail.textContent,/返回来源任务/);
  const feedback = status => presentation.operationFeedback("恢复 / 下一轮",
    {status,result:{status:"inputs_recovered", task_id:"next",submission_performed:false}});
  assert.match(feedback("completed").text,/next，未提交/);
  assert.match(feedback("uncertain").text,/勿重复创建/);
  const blocked = presentation.operationFeedback("恢复 / 下一轮", {status:"completed",
    result:{status:"blocked",blockers:["vaspkit_recovery_local_adapter_unavailable"]}});
  assert.equal(blocked.severity,"warning");
  assert.match(blocked.text,/未配置 VASPKIT.*chem_compute_project_recover/);
});

test("recovery arguments stay with the selected run across filtering, missing tasks and refreshed IDs", async () => {
  let rows = ["one","two"].map(id => ({task_id:id, title:"same", calculation_id:"calc."+id,
    scheduler_terminal_confirmed:true, available_actions:["recover"]}));
  const sent = [];
  const api = {get:async () => ({tasks:rows}),url:(_, key)=>key,request:async (...args) => {sent.push(args);return {status:"failed"};}};
  const pane = new TasksPane(new Element("section"),api,()=>{},()=>false,()=>{});
  await pane.selectTask("one");
  const first = '{"new_task_id":"child-one","recovery_mode":"original"}';
  pane.argumentsEditor.value = first;
  await pane.selectTask("two");
  await pane.act(rows[1],"recover"); // default mock cancels the source dialog
  assert.deepEqual(sent, []);
  assert.equal(pane.argumentsEditor.value,"{}");
  await pane.selectTask("one");
  assert.equal(pane.argumentsEditor.value,first);
  await pane.selectTask("missing");
  assert.equal(pane.taskId,null);
  assert.equal(pane.argumentsEditor.value,"{}");
  await pane.selectTask("one");
  rows = [{...rows[0],calculation_id:"calc.changed"}]; await pane.refresh();
  assert.equal(pane.argumentsEditor.value,"{}");
  assert.deepEqual(sent,[]);
});

test("a recovery source dialog cannot outlive its run, action receipt, list or task view", async () => {
  const task = {task_id:"same",calculation_id:"calc",job_ids:["local-fixture"],available_actions:["recover"]};
  const saved = chooseInput;
  try {
    for (const change of ["run","pending","receipt","partial","page","dirty","unavailable","unchanged"]) {
      const sent = [];
      let data = {tasks:[task]}, dirty = false;
      const api = {project:{id:"P"},get:async () => data,url:(_, key)=>key,request:async (url,method) => {
        if(method === "POST") { sent.push(url); return {operation_id:"op"}; }
        return {status:"completed",result:{status:"blocked"}};
      }};
      const pane = new TasksPane(new Element("section"),api,()=>{},()=>dirty,()=>{});
      await pane.selectTask("same");
      chooseInput = async options => {
        if (change === "run") data = {tasks:[{...task,job_ids:["other"]}]};
        if (change === "pending") data = {tasks:[{...task,pending_operations:{recover:"op"}}]};
        if (change === "receipt") data = {tasks:[task],operation_read_error:"offline"};
        if (change === "partial") data = {tasks:[],status:"partial"};
        if (change === "page") pane.leaveView();
        if (change === "dirty") dirty = true;
        if (change === "unavailable") api.project.availability = "unavailable";
        await pane.refresh();
        return {button:{accept:true},value:options.items[0]};
      };
      await pane.act(task,"recover"); await settle();
      assert.deepEqual(sent,change === "unchanged" ? ["same/recover"] : [],change);
    }
  } finally { chooseInput = saved; }
});

test("interruption review compares recorded failures and recovery prerequisites without queries or mutations", async () => {
  const base = {title:"same",engine:"orca",task_id:"late",phase:"failed",calculation_id:"calc.A",
    scheduler_terminal_confirmed:true,scheduler:{state:"TIMEOUT",identity_verified:true},
    task_card:{failure_codes:["scheduler_time_limit"]},available_actions:["recover"],
    input_files:{"water.inp":{sha256:"a".repeat(64)}}};
  const child = {engine:"orca",task_id:"next",phase:"prepared",calculation_id:"calc.B",
    lineage:{parent_task_id:"late",parent_calculation_id:"calc.A",recovery_mode:"original"}};
  const rows = [base,child,{...child,task_id:"other",lineage:{...child.lineage,parent_calculation_id:"old"}},
    {...base,task_id:"node",task_card:{failure_codes:["scheduler_node_failure"]},scheduler:{state:"NODE_FAIL",identity_verified:true}},
    {...base,task_id:"unknown",submission_uncertain:true},
    {...base,task_id:"unverified",scheduler:{state:"TIMEOUT",identity_verified:false}},
    {...base,task_id:"active",pending_operations:{recover:"op"}},
    {...base,task_id:"stopped",scheduler:{state:"CANCELLED"},task_card:{failure_codes:["scheduler_cancelled"]}},
    {task_id:"healthy",phase:"completed",scheduler_terminal_confirmed:true,available_actions:["recover"]},
    {task_id:"live",phase:"running",scheduler:{query_status:"failed",error:"timeout"}}];
  let requests = 0, offline = false;
  const api = {get:async () => {requests++; if(offline) throw new Error("offline");return {tasks:rows};}};
  const pane = new TasksPane(new Element("section"),api,()=>{},()=>false,()=>{});
  await pane.refresh();
  pane.collectionFilters.get("中断与恢复").onclick();
  assert.equal(pane.comparison.open,true);
  const table = () => pane.compareTable.textContent;
  assert.match(table(),/达到时限.*已有下一轮.*next/);
  assert.match(table(),/节点故障.*核对恢复来源/);
  assert.match(table(),/提交.*待核对/);
  assert.match(table(),/归属待核对/);
  assert.match(table(),/恢复已受理/);
  assert.match(table(),/核对取消原因/);
  assert.doesNotMatch(table(),/healthy|other|live|查询超时/);
  assert.equal(requests,1);
  pane.filter.value="节点故障";pane.filter.oninput();
  assert.equal(pane.list.children.length,1);
  assert.equal(pane.list.children[0].dataset.taskId,"node");
  offline=true;await pane.refresh();
  assert.doesNotMatch(table(),/可核对恢复来源/);
  assert.match(table(),/刷新/);
  assert.equal(requests,2);
});

test("unresolved recovery after reopening is a warning, not success or permission to silently repeat", async () => {
  const task = {task_id:"parent",calculation_id:"run-one",engine:"orca",available_actions:["recover"],
    uncertain_recoveries:[{status:"uncertain",operation_id:"a".repeat(32),new_task_id:"maybe"}]};
  const sent = [];
  const api = {project:{id:"P"},get:async()=>({tasks:[task]}),url:(_,key)=>key,
    request:async (url,method,body) => {
      if (method === "POST") {sent.push(body);return {operation_id:"new"};}
      return {status:"completed",result:{status:"blocked"}};
    }};
  const pane = new TasksPane(new Element("section"),api,()=>{},()=>false,()=>{});
  await pane.selectTask("parent");
  pane.argumentsEditor.value = '{"recovery_mode":"original","new_task_id":"deliberate"}';
  await pane.act(task,"recover");
  assert.equal(sent.length,0);
  assert.match(pane.detail.textContent,/恢复结果待核对.*maybe/);
  assert.doesNotMatch(pane.detail.textContent,/已恢复输入|打开下一轮/);
  try {
    confirmAction = message => /maybe/.test(message) && /deliberate/.test(message);
    await pane.act(task,"recover");
    assert.equal(sent.length,1);
    assert.equal(sent[0].parent_calculation_id,"run-one");
    assert.equal(sent[0].arguments.new_task_id,"deliberate");
  } finally { confirmAction = () => false; }
});

test("multi-job review and filters include live and failed siblings without permitting recovery", async () => {
  const { categories } = compile("hub-pane", name => name === "./task-presentation" ? presentation : {});
  const task = (task_id, states) => ({
    task_id, engine:"orca", job_ids:["510_1","510_2","510_3"],
    available_actions:["collect","recover"],scheduler_terminal_confirmed:true,
    scheduler:{state:"COMPLETED",members:states.map((state,i)=>({
      job_id:"510_"+(i+1), state, terminal:["COMPLETED","TIMEOUT"].includes(state),
      observation:state==="UNKNOWN"?"unobserved":"confirmed"
    }))}
  });
  const mixed = task("mixed",["COMPLETED","RUNNING","TIMEOUT"]);
  const partial = task("partial",["COMPLETED","UNKNOWN","PENDING"]);
  const complete = task("complete",Array(3).fill("COMPLETED"));
  assert.deepEqual([...categories(mixed)],["running","failed","attention"]);
  assert.deepEqual([...categories(partial)],["pending","attention"]);
  assert.deepEqual([...categories(complete)],[]);
  for (const action of ["collect","recover"]) {
    assert.match(presentation.taskActionReason(mixed,action),/未结束/);
    assert.match(presentation.taskActionReason(task("missing",["COMPLETED","UNKNOWN","COMPLETED"]),action),/未核实/);
    assert.equal(presentation.taskActionReason(complete,action),"");
  }
  const api = {get:async()=>({tasks:[mixed,partial,complete]})};
  const pane = new TasksPane(new Element("section"),api,()=>{},()=>false,()=>{});
  await pane.refresh();
  await pane.selectTask("mixed");
  assert.match(pane.detail.textContent,/作业组 · 已完成 1 · 运行中 1 · 超时 1/);
  assert.match(pane.list.textContent,/已完成 1 · 运行中 1 · 超时 1/);
  assert.match(pane.list.textContent,/未观测 1/);
  pane.collectionFilters.get("中断与恢复").onclick();
  assert.match(pane.compareTable.textContent,/510_3 超时.*仍有作业未结束/);
  assert.match(pane.compareTable.textContent,/成员状态待核对/);
  assert.doesNotMatch(pane.compareTable.textContent,/complete|可核对恢复来源/);
});

test("new preparation uses only the selected engine, input path and their own draft", async () => {
  const requests = [], errors = [];
  const api = {get:async()=>({tasks:[{task_id:"parent",engine:"orca",calculation_id:"old"}]}),
    url:path=>path,request:async(...req)=>{requests.push(JSON.parse(JSON.stringify(req)));throw new Error("intercepted");}};
  const pane = new TasksPane(new Element("section"),api,message=>errors.push(message),()=>false,()=>{});
  await pane.selectTask("parent");
  const previous = '{"input_path":"previous.inp","new_task_id":"existing-child","request_id":"old"}';
  pane.argumentsEditor.value = previous;
  pane.selectInput("a/current.gjf");
  await pane.createTask();
  assert.deepEqual(requests,[["tasks","POST",{engine:"gaussian",arguments:{input_path:"a/current.gjf"}}]]);
  await pane.selectTask("parent");
  assert.equal(pane.argumentsEditor.value,previous);
  const editor = pane.preparationEditor;
  editor.value = '{"charge":0}';
  pane.selectInput("b/current.gjf");
  assert.equal(editor.value,"{}");
  editor.value = '{"charge":1}';
  pane.engine.value="orca";pane.engine.onchange();
  assert.equal(editor.value,"{}");
  editor.value = '{"charge":-1}';
  pane.engine.value="gaussian";pane.engine.onchange();
  assert.equal(editor.value,'{"charge":1}');
  pane.input.value="a/current.gjf";pane.input.oninput();
  assert.equal(editor.value,'{"charge":0}');
  await pane.createTask();
  assert.deepEqual(requests[1][2],{engine:"gaussian",arguments:{input_path:"a/current.gjf",charge:0}});
  for (const conflict of [{engine:"orca"},{input_file:"previous.gjf"},{input_path:"other.gjf"}]) {
    editor.value = JSON.stringify(conflict);
    await pane.createTask();
    assert.match(errors.at(-1),/未创建任务/);
  }
  assert.equal(requests.length,2);
  await pane.selectTask("parent");
  assert.equal(pane.argumentsEditor.value,previous);
  const other = new TasksPane(new Element("section"),api,()=>{},()=>false,()=>{});
  other.selectInput("a/current.gjf");
  assert.equal(other.preparationEditor.value,"{}");
});

test("mounted project going offline disables preparation and recovery until rediscovery without losing drafts", async () => {
  const requests = [];
  const api = {project:{id:"one"},get:async()=>({tasks:[{task_id:"old",engine:"gaussian",available_actions:["recover"]}]}),
    request:async(...args)=>requests.push(args)};
  const pane = new TasksPane(new Element("section"),api,()=>{},()=>false,()=>{});
  await pane.selectTask("old");
  pane.argumentsEditor.value='{"recovery_mode":"original"}';
  pane.selectInput("a/current.gjf");
  pane.preparationEditor.value='{"charge":0}';
  const nodes = el => [el,...el.children.flatMap(nodes)];
  const button = () => nodes(pane.detail).find(el=>el.tagName==="button" && el.textContent==="恢复 / 下一轮");
  assert.equal(button().disabled,false);
  api.project.availability="unavailable";
  pane.availabilityChanged();
  assert.equal(button().disabled,true);
  assert.equal(pane.createButton.disabled,true);
  await pane.createTask();
  assert.deepEqual(requests,[]);
  delete api.project.availability;
  pane.availabilityChanged();
  assert.equal(button().disabled,false);
  assert.equal(pane.createButton.disabled,false);
  assert.equal(pane.argumentsEditor.value,'{"recovery_mode":"original"}');
  assert.equal(pane.preparationEditor.value,'{"charge":0}');
});

test("submission preview pins the selected check and cannot spend a real request ID", async () => {
  let task = {task_id:"one",engine:"gaussian",checked_version:"check.1",can_submit:true,
    available_actions:["submit"],input_revision:1,calculation_id:"calc"};
  const requests = [];
  const api = {project:{id:"p"}, get:async()=>({tasks:[task]}),url:(base,path)=>base+"/"+path,
    request:async(url,method,body)=>{
      if(method==="POST"){requests.push(JSON.parse(JSON.stringify(body)));return {operation_id:"mock"};}
      return {status:"completed",result:{status:"planned",submit_executed:false,slurm_script:"#SBATCH --time=00:01:00"}};
    }};
  const pane = new TasksPane(new Element("section"),api,()=>{},()=>false,()=>{});
  await pane.selectTask("one");
  const old = task;
  pane.argumentsEditor.value='{"execute":true,"request_id":"explicit"}';
  const nodes = el=>[el,...el.children.flatMap(nodes)];
  nodes(pane.detail).find(el=>el.tagName==="button" && el.textContent==="预览提交").onclick();
  await settle();
  assert.deepEqual(requests,[{checked_version:"check.1",arguments:{execute:false,dry_run:true}}]);
  assert.match(pane.operationSummary.textContent,/预览.*未提交/);
  assert.match(pane.previewScript.textContent,/--time=00:01:00/);
  assert.match(pane.argumentsEditor.value,/explicit/);
  task={...task,checked_version:"check.2"};
  await pane.refresh();
  assert.equal(pane.argumentsEditor.value,"{}");
  assert.match(pane.operationSummary.textContent,/旧预览.*重新检查/);
  assert.equal(pane.previewScript.hidden,true);
  await pane.act(old,"submit");
  assert.equal(requests.length,1);
  pane.argumentsEditor.value='{"request_id":"second"}';
  await pane.act(task,"submit");
  await settle();
  assert.deepEqual(requests[1],{checked_version:"check.2",arguments:{request_id:"second"}});
  assert.match(pane.operationSummary.textContent,/未提交/);
  assert.match(presentation.operationFeedback("提交",{status:"completed",result:{
    status:"blocked",blockers:["checked_version_changed"]}}).text,/检查版本已变化/);
});

test("optional file picker cannot expand an empty, stale or cross-task selection", async () => {
  const names = ["water.log","water.chk","water.fchk"];
  let row = {task_id:"one",engine:"gaussian",calculation_id:"calc",job_ids:["721"],can_choose_artifacts:true,
    available_actions:["collect"],scheduler_terminal_confirmed:true,task_card:{next_action:"collect"}};
  const peer = {...row,task_id:"two",job_ids:["722"]};
  const requests = [];
  const api = {project:{id:"p"},url:(base,path)=>base+"/"+path,
    get:async(base,key)=>key ? {task:{...(key==="one"?row:peer),collection_candidates:names}} : {tasks:[row,peer]},
    request:async(...args)=>{requests.push(JSON.parse(JSON.stringify(args)));throw new Error("intercepted");}};
  const pane = new TasksPane(new Element("section"),api,()=>{},()=>false,()=>{});
  const nodes = el=>[el,...el.children.flatMap(nodes)];
  async function choose(task) {
    await pane.chooseArtifacts(task);
    const dialog = pane.artifactDialog;
    const boxes = nodes(dialog).filter(el=>el.type==="checkbox");
    const accept = nodes(dialog).find(el=>el.textContent.startsWith("仅回收勾选项"));
    assert.equal(boxes.length,3);
    assert.equal(accept.disabled,true);
    accept.onclick();
    assert.ok(dialog.open);
    boxes[0].checked=true; boxes[0].onchange();
    assert.equal(accept.disabled,false);
    return accept;
  }
  await pane.selectTask("one");
  const stale=await choose(row);
  await pane.selectTask("two");
  stale.onclick();await settle();
  assert.equal(requests.length,0);
  const pending=await choose(peer);
  pending.onclick();await settle();
  assert.deepEqual(requests,[["tasks/two/collect","POST",{arguments:{artifact_names:["water.log"]}}]]);
  await pane.selectTask("one");
  const old = await choose(row);
  row={...row,job_ids:["723"]};await pane.refresh();
  old.onclick();await settle();
  assert.equal(requests.length,1);
  row={...row,can_choose_artifacts:false,output_origin:"collected",selected_artifacts:["water.log","water.chk"],
    output_identity:{"water.log":{bytes:1,sha256:"a".repeat(64)}}};
  await pane.refresh();
  assert.match(pane.list.textContent,/回收不完整（按文件）/);
  assert.match(pane.detail.textContent,/已核验 1 \/ 2.*无回执：water.chk/);
  assert.equal(presentation.operationFeedback("回收",{status:"completed",result:{...row,status:"collected"}}).severity,"warning");
});

test("saved input preview neither renews a check nor hides configuration issues", () => {
  const feedback = result => presentation.operationFeedback("检查已保存输入", {status:"completed", result});
  const preview = feedback({status:"planned", blockers:[], configuration_blockers:[]});
  assert.equal(preview.severity, "success");
  assert.match(preview.text, /只读检查.*未更新提交版本/);
  const incomplete = feedback({status:"planned", configuration_blockers:["missing_resource"]});
  assert.equal(incomplete.severity, "warning");
  assert.match(incomplete.text, /missing_resource/);
  assert.doesNotMatch(feedback({status:"prepared"}).text, /只读/);
  assert.doesNotMatch(feedback({status:"blocked"}).text, /检查完成/);
});

test("recorded analysis export is scoped to bound measurements across pages, not old parses or a new run", async () => {
  const tasks = Array.from({length:51}, (_, i) => ({
    task_id:"sample-"+i, engine:i ? "gaussian" : "orca", calculation_id:"calc-"+i, analysis_id:"parse-"+i,
    output_identity:{"result.log":{sha256:"a".repeat(64), bytes:2}}, output_origin:"collected",
    review:{analysis_id:"parse-"+i, observations:i ? {frequency_count:0,last_scf_energy_hartree:-51.123456789} :
      {energy_hartree:-80,energy_scope:"QM",energy_label:' \t=1+2,"no"',atomcoords:["never copy"]},
      findings:["parsed_only"]}
  }));
  const rows = [...tasks, ...[
    {analysis_id:"older"}, {stale:true}, {submission_uncertain:true}, {pending_operations:{analyze:"working"}},
    {incomplete_collection:["result.log"]}, {selected_artifacts:["result.log","missing.log"]},
    {review:{...tasks[0].review,source_issue:"changed"}},
    {review:{...tasks[0].review,observations:{active_max_force_ev_per_ang:10,max_force_ev_per_ang:-1}}},
    {review:{...tasks[0].review, observations:{}}}
  ].map((extra,i)=>({...tasks[0],task_id:"skip-"+i,...extra}))];
  let reads=0;
  const project={name:"sample",root:"/private/not-in-export",id:"project-a"};
  const api={project,get:async()=>{reads++;return {tasks:rows}}};
  const pane=new TasksPane(new Element("section"),api,()=>{},()=>false,()=>{});
  await pane.refresh();
  const group=pane.collectionFilters.get("已回收有分析值");
  assert.equal(group.textContent,"已回收有分析值 51");
  group.onclick();
  const find=text=>all(pane.compareTable).find(el=>el.tagName==="button"&&el.textContent===text);
  const check=id=>{
    const box=all(pane.compareTable).find(el=>el.attributes["aria-label"]==="选择分析 sample-"+id);
    assert.ok(!box.disabled); box.checked=true; box.onchange();
  };
  assert.ok(find("导出所选 CSV（0）").disabled);
  check(0); find("下一页").onclick();check(50);
  find("导出所选 CSV（2）").onclick();
  assert.equal(reads,1);
  assert.equal(downloads.length,1);
  const {blob,name}=downloads.pop();
  assert.equal(name,"recorded-analysis.csv");
  const csv=await blob.text();
  assert.match(csv,/记录能量 \(Eh\).*末次 SCF \(Eh\).*全部最大力 \(eV\/Å\)/);
  assert.match(csv,/project-a.*sample-0.*parse-0.*"' +=1\+2,""no""".*QM.*-80/);
  assert.match(csv,/sample-50.*-51\.123456789.*频率数 0/);
  assert.doesNotMatch(csv,/private|never copy|skip-|sample-1|undefined/);
  assert.equal(csv.trim().split("\r\n").length,3);
  find("清空选择").onclick();assert.ok(find("导出所选 CSV（0）").disabled);
  check(50);
  const old=find("导出所选 CSV（1）");
  tasks[50].output_identity["result.log"].sha256="b".repeat(64);
  old.onclick(); assert.equal(downloads.length,0);
  check(50);
  project.id="project-b"; await pane.refresh();
  assert.ok(find("导出所选 CSV（0）").disabled);
  check(50); pane.filter.oninput();
  assert.ok(find("导出所选 CSV（0）").disabled);
  check(0); tasks[0].analysis_id="new";await pane.refresh();
  assert.ok(find("导出所选 CSV（0）").disabled);
});

test("comparison CSV neutralises untrusted text without escaping negative numeric measurements", () => {
  for (const text of ["=1+1","\t-1", " +1","\n@name","\u200b＝5","＋2","－1","＠name"]) {
    const csv=presentation.comparisonCsv("project",[{task_id:text,engine:"orca",review:{observations:{energy_ev:-1}}}]);
    assert.ok(csv.startsWith("\ufeff"));
    assert.match(csv.split("\r\n")[1],/^"project","'.*",-1,/);
  }
});

test("hub combines local update date, translated states and engine without confusing jobs, literal paths or roots", () => {
  const {HubPane}=compile("hub-pane",name=>name==="./task-presentation"?presentation:{});
  const first={id:"a",name:"sample",root:"/lab/study  2020-01-01 A/sample"};
  const second={id:"b",name:"sample",root:"/lab/study 2020-01-01 A/sample"};
  const firstRow={project_id:"a",project_name:"sample",project_root:first.root,task_id:"scan",stage:"analyzed",engine:"orca",
    updated_at:new Date(2025,3,2,0,15).toISOString(),scheduler:{observed_at:new Date(2025,2,29).toISOString()}};
  const secondRow={...firstRow,project_id:"b",project_root:second.root,updated_at:new Date(2025,3,1,23,29).toISOString()};
  const moved={...firstRow,project_root:"/old/sample",task_id:"archived"};
  const mixed={...firstRow,task_id:"mixed",stage:"running",engine:"gaussian",job_ids:["510_1","510_2","510_3"],
    scheduler:{state:"COMPLETED",members:["COMPLETED","RUNNING","TIMEOUT"].map((state,i)=>({
      job_id:"510_"+(i+1),state,terminal:i!==1,observation:"confirmed"}))}};
  const opened=[];
  const hub=new HubPane((project,id)=>opened.push([project.id,id]),()=>assert.fail("unexpected refresh"),()=>{});
  hub.update([first,second],{tasks:[firstRow,secondRow,mixed,moved]});
  function find(text){
    hub.search.value=text;hub.search.oninput();
    return all(hub.tasksNode).filter(el=>el.className==="wb-hub-task-open");
  }
  assert.equal(find("scan  已分析 ORCA 2025-04-02 00:15").length,1);
  assert.equal(hub.filters.get("all").textContent,"全部任务 1");
  find("scan 已分析 orca 2025-04-02")[0].onclick();
  assert.deepEqual(opened,[["a","scan"]]);
  assert.equal(find("scan 2025-03-29").length,0,"sample date is not task update time");
  assert.equal(find(first.root).length,2,"repeated spaces and date in project name stay literal");
  assert.equal(find(second.root).length,1);
  assert.equal(find("scan "+first.root).length,1);
  assert.equal(find(first.root+" 已分析 2025-04-02").length,1);
  assert.equal(find("scan "+second.root+" 2025-04-02").length,0);
  assert.ok(find("archived")[0].disabled,"old root must not open under a new project");
  assert.equal(find("510_3 超时 运行中 GAUSSIAN").length,1);
  assert.equal(find("TIMEOUT gaussian").length,1);
  hub.filters.get("failed").onclick();
  assert.equal(find("510_2 running").length,1);
  assert.equal(find("已分析").length,0);
  hub.filters.get("all").onclick();
  const early={...firstRow,task_id:"early",updated_at:"2025-04-03T00:00:00+11:00"};
  const later={...firstRow,task_id:"later",updated_at:"2025-04-02T16:00:00Z"};
  hub.update([first],{tasks:[early,later]});
  assert.match(find("")[0].textContent,/later/);
  assert.match(all(hub.projectsNode).find(el=>el.className==="wb-hub-recent-task").textContent,/later/);
});

test("mount receipt opens only its current root without clearing a later path draft or inheriting a task", async () => {
  let answer;
  const posted=[];
  const opened=[];
  const {HubPane}=compile("hub-pane",name=>name==="./task-presentation"?presentation:{
    requestJson:(url,method,body)=>new Promise(resolve=>{answer=resolve;posted.push([url,method,body.path]);})
  });
  const hub=new HubPane((item,id)=>opened.push([item.root,id]),()=>{},()=>{});
  const project={id:"moved",name:"sample",root:"/lab/new sample"};
  hub.update([{...project,root:"/old/sample",id:"old"},project],{tasks:[]});
  hub.search.value="old";hub.search.oninput();
  const form=all(hub.node).find(el=>el.tagName==="form");
  const submit=()=>form.onsubmit({preventDefault(){}});
  const open=()=>all(hub.addResult).find(el=>el.textContent==="打开此项目");
  hub.path.value=project.root;
  submit();submit();
  hub.path.value="/lab/another";
  answer({project,status:"added"});await settle();
  assert.deepEqual(posted,[["/api/projects","POST",project.root]]);
  assert.equal(hub.path.value,"/lab/another");
  assert.equal(hub.search.value,"old");
  assert.deepEqual(opened,[]);
  open().onclick();
  assert.deepEqual(opened,[[project.root,undefined]]);
  for (const changed of [{...project,availability:"unavailable"},{...project,root:"/different/sample"}]){
    hub.path.value=project.root;
    submit();answer({project,status:"already_mounted"});await settle();
    hub.update([changed],{tasks:[]});open().onclick();
    assert.match(hub.addResult.textContent,/暂不可用或已变化/);
    assert.equal(opened.length,1);
  }
});

test("failure search surfaces the matching member's codes, never an unverified or live sibling's", () => {
  const {HubPane}=compile("hub-pane",name=>name==="./task-presentation"?presentation:{});
  const opened=[];
  const hub=new HubPane((p,id)=>opened.push(id),()=>{},()=>{});
  const project={id:"a",name:"sample",root:"/lab/sample"};
  const members=Array.from({length:6},(_,i)=>({job_id:"510_"+i,state:"TIMEOUT",observation:"confirmed",
    terminal:true,reason:"TimeLimit",exit_code:"0:"+i}));
  members[0].observation="unverified";
  members[1].state="RUNNING"; members[1].terminal=false;
  const t={task_id:"mixed",project_id:"a",project_root:project.root,project_name:"sample",engine:"orca",
    job_ids:members.map(m=>m.job_id),scheduler:{members}};
  const group=presentation.jobGroup(t);
  assert.equal(group.failures.length,4);
  assert.doesNotMatch(group.details,/0:[01]/);
  assert.match(group.details,/510_5 超时.*TimeLimit.*0:5/);
  assert.match(group.reason,/仍有作业未结束/);
  hub.update([project],{tasks:[t]});
  hub.search.value="510_5 超时";hub.search.oninput();
  assert.match(hub.tasksNode.textContent,/失败成员510_5 超时.*0:5.*另 3 项/);
  assert.doesNotMatch(hub.tasksNode.textContent,/0:[01234]/);
  all(hub.tasksNode).find(el=>el.className==="wb-hub-task-open").onclick();
  assert.deepEqual(opened,["mixed"]);
});

test("copy a sealed molecular input with live references, preserving drafts and task identity", async () => {
  for (const [engine,name,ref] of [["gaussian","a.gjf","%oldchk=read.chk\n%chk=write.chk"],["orca","b.inp",'%moinp "old.gbw"\n* xyzfile 0 1 old.xyz']]) {
    const root = "/first/sample", hash = "a".repeat(64), path = "sealed/" + name;
    const task = {task_id:"one",calculation_id:"calc",engine,context:{workdir:root+"/sealed",input_path:"mutable/" + name},
      input_files:{[name]:{sha256:hash}}};
    const writes = [], notices = [];
    let read = {path,hash,format:"text",content:"test\n"+ref+"\n"};
    const api = {project:{root},get:async()=>({tasks:[task]}),url:(kind,path)=>kind+"/"+path,
      request:async(url,method,body)=>{
        if(!method) {assert.equal(url,"contents/"+path+"?content=1&format=text");return read}
        writes.push([url,method,{...body}]);
        if(writes.length===1)throw new Error("collision");
        return {saved:true,path:"new/"+name};
      }};
    const pane = new TasksPane(new Element("section"),api,m=>notices.push(m),()=>false,()=>{});
    await pane.selectTask("one");
    pane.selectInput("other/"+name);
    pane.preparationEditor.value='{"request_id":"old"}';
    const nodes = el => [el,...el.children.flatMap(nodes)];
    const copy = ()=>nodes(pane.detail).find(e=>e.textContent==="复制输入为新文件");
    copy().onclick();await settle();
    const dialog = pane.artifactDialog;
    const [original,editor] = nodes(dialog).filter(e=>e.tagName==="textarea");
    assert.ok(original.readOnly);
    assert.equal(editor.value,read.content);
    assert.ok(dialog.textContent.includes(ref));
    const save = nodes(dialog).find(e=>e.textContent==="另存并填入新任务");
    const dest = nodes(dialog).find(e=>e.tagName==="input");
    editor.value="changed\n"+ref+"\n";editor.oninput();
    assert.match(dialog.textContent,/首处差异：第 1 行/);
    for (dest.value of ["../"+name,"other/"+name,"bad.txt"]) await save.onclick();
    assert.equal(writes.length,0);
    dest.value="new/"+name;
    await save.onclick();
    assert.match(dialog.textContent,/collision/);assert.ok(dialog.open);
    assert.equal(editor.value,"changed\n"+ref+"\n");
    pane.input.focus=()=>{};
    await save.onclick();
    assert.deepEqual(writes[1],["contents/new/"+name,"PUT",{type:"file",format:"text",base_sha256:null,content:editor.value}]);
    assert.equal(pane.engine.value,engine);assert.equal(pane.input.value,"new/"+name);
    assert.equal(pane.preparationEditor.value,"{}");assert.ok(pane.createPanel.open);
    pane.selectInput("other/"+name);assert.equal(pane.preparationEditor.value,'{"request_id":"old"}');
    read.hash="b".repeat(64);
    copy().onclick();await settle();
    assert.match(pane.artifactDialog.textContent,/登记版本不符/);
    assert.ok(!nodes(pane.artifactDialog).some(e=>e.tagName==="textarea"));
    pane.leaveView();
    for(const folder of ["/second/sample/sealed",root+"/../sealed"]) {
      task.context.workdir=folder;await pane.refresh();assert.equal(copy(),undefined);
    }
    task.context.workdir=root+"/sealed";task.input_files.extra={sha256:hash};await pane.refresh();
    assert.equal(copy(),undefined);
    assert.equal(writes.length,2);
  }
});

test("structure comparison reads only the registered task pair and rejects changed identities", async () => {
  const root="/one/sample", a="a".repeat(64), b="b".repeat(64);
  const item={task_id:"same",calculation_id:"one",project_root:root,engine:"vasp",output_origin:"collected",
    context:{local_bundle_dir:root+"/sealed",workdir:root+"/out"},input_files:{POSCAR:{sha256:a}},
    output_identity:{CONTCAR:{sha256:b}},review:{analysis_id:"local",observations:{max_force_ev_per_ang:0},
      findings:["incomplete_endpoint"]}};
  const model={engine:"vasp",cell:[[5,0,0],[0,5,0],[0,0,5]],pbc:[true,true,true],symbols:["Si","Si"]};
  const first={...model,path:"sealed/POSCAR",source_sha256:a,positions:[[0,0,0],[0,0,1.5]]};
  const last={...model,path:"out/CONTCAR",source_sha256:b,positions:[[0,0,0],[0,0,2]]};
  const seen=[];
  let detail=item;
  const api={project:{root},get:async(kind,path)=>{
    if (kind==="tasks")return path ? {task:detail} : {tasks:[item]};
    assert.equal(kind,"structures");seen.push(path);
    return path===first.path ? first : last;
  }};
  const pane=new TasksPane(new Element("section"),api,()=>{},()=>false,()=>{});
  await pane.selectTask("same");
  assert.deepEqual(seen,[]);
  assert.match(pane.detail.textContent,/对照输入与回收结构/);
  await pane.compareStructures(item);
  const text=pane.artifactDialog.textContent;
  assert.deepEqual(seen,["sealed/POSCAR","out/CONTCAR"]);
  assert.match(text,/原子数 2 → 2/);assert.match(text,/最大坐标差 0.5 Å · Si #2/);
  assert.match(text,/末帧未确认.*全部最大力 0 eV\/Å/);
  pane.artifactDialog.close();
  for(const patch of [{project_root:"/two/sample"},{context:{workdir:root+"/../other"}},{output_identity:{}},{calculation_id:null},{output_origin:"unknown"}])
    assert.equal(pane.structurePair({...item,...patch}),undefined);
  last.source_sha256=a;await pane.compareStructures(item);
  assert.match(pane.artifactDialog.textContent,/登记版本不符/);
  assert.doesNotMatch(pane.artifactDialog.textContent,/最大坐标差/);
  pane.artifactDialog.close();last.source_sha256=b;
  detail={...item,calculation_id:"changed"};await pane.compareStructures(item);
  assert.match(pane.artifactDialog.textContent,/任务已变化/);
  assert.doesNotMatch(pane.artifactDialog.textContent,/最大坐标差/);
  for(const invalid of [{symbols:["C","Si"]},{symbols:["Si"]},{cell:[[1,0,0],[0,5,0],[0,0,5]]},
    {positions:[[0,0,0],[0,0,NaN]]},{metadata:{partial_occupancy:true}}])
    assert.equal(presentation.compareSites(first,{...last,...invalid}).rows.length,0);
});

test("saved preparation links only reopen the same project, calculation and check", async () => {
  const project={id:"one",root:"/one/sample"};
  const row={task_id:"same",project_root:project.root,engine:"gaussian",context:{input_path:"b/water.gjf"},
    checked_version:"checked",calculation_id:"calc"};
  const receipt={action:"prepare",status:"completed",task_id:"same",project_id:"one",
    result:{status:"prepared",task_id:"same",check_id:"checked",calculation_id:"calc"}};
  const reads=[],messages=[];
  let payload={project_id:"one",project_root:project.root,receipts:[receipt,
    {...receipt,status:"running"},{...receipt,status:"uncertain"},
    {...receipt,result:{status:"planned"}},{...receipt,result:{status:"blocked"}}]};
  const api={project,get:async kind=>{reads.push(kind);return kind==="tasks"?{tasks:[row]}:payload}};
  const pane=new TasksPane(new Element("section"),api,m=>messages.push(m),()=>false,()=>{});
  await pane.refresh();
  assert.deepEqual(reads,["tasks"]);
  pane.recentPanel.open=true;await pane.readPreparations();
  const links=()=>pane.recentBody.children.flatMap(item=>item.children);
  assert.equal(links().length,1);
  assert.match(pane.recentBody.textContent,/b\/water.gjf.*处理中.*待核对.*仅预览.*准备受阻/);
  assert.equal(pane.preparationLink({...receipt,project_id:"two"}),undefined);
  assert.equal(pane.preparationLink({...receipt,result:{...receipt.result,task_id:"other"}}),undefined);
  assert.equal(pane.preparationLink({...receipt,result:{...receipt.result,persistence_status:"failed"}}),undefined);
  const click=links()[0].onclick;
  row.checked_version="replanned";
  await click();
  assert.equal(pane.taskId,null);
  assert.match(messages.at(-1),/已变化/);
  assert.ok(links()[0].disabled);
  row.checked_version="checked";row.calculation_id="other";
  await pane.refresh();assert.ok(links()[0].disabled);
  row.calculation_id="calc";
  await pane.refresh();
  pane.selectInput("a/water.gjf");pane.preparationEditor.value='{"charge":1}';
  await links()[0].onclick();
  assert.equal(pane.taskId,"same");
  assert.equal(pane.input.value,"a/water.gjf");
  assert.equal(pane.preparationEditor.value,'{"charge":1}');
  assert.equal(reads.filter(kind=>kind==="preparations").length,1);
  payload={...payload,project_root:"/two/sample"};
  pane.recentPanel.open=true;
  await pane.readPreparations();
  assert.match(pane.recentBody.textContent,/项目不符/);
  assert.equal(links().length,0);
});

test("hub and task list distinguish a completed allocation from a negative or missing scientific check", async () => {
  const {HubPane,categories}=compile("hub-pane",name=>name==="./task-presentation"?presentation:{});
  const project={id:"a",root:"/one/sample",name:"sample"};
  const match={project_id:"a",project_root:project.root,task_id:"match",stage:"analyzed",engine:"vasp",
    job_id:"910001",scheduler:{state:"COMPLETED"},review:{findings:["not_converged"]}};
  const unknown={...match,task_id:"unchecked",review:{findings:["convergence_unverified"]}};
  const absent={...match,task_id:"absent",review:undefined,stage:"submitted",scheduler:{state:"Not provided"}};
  const failed={...absent,task_id:"failed",scheduler:{state:"FAILED"}};
  const prepared={...absent,task_id:"ready",stage:"prepared",job_id:undefined};
  const pending={...prepared,task_id:"maybe",submission_uncertain:true};
  const clean={...match,task_id:"clean",review:{findings:["parsed_only"]}};
  const tasks=[match,unknown,absent,failed,prepared,pending,clean];
  assert.deepEqual([...categories(match)],["unconverged","attention"]);
  assert.deepEqual([...categories(unknown)],["attention"]);
  assert.deepEqual([...categories(clean)],[]);
  const hub=new HubPane(()=>{},()=>{},()=>{});
  hub.update([project],{tasks});
  function find(query){
    hub.search.value=query;hub.search.oninput();
    return all(hub.tasksNode).filter(el=>el.className==="wb-hub-task").map(el=>el.dataset.taskId);
  }
  for(const [query,id] of [["已完成 未收敛","match"],["状态未知","absent"],["收敛未确认","unchecked"],
      ["尚未提交","ready"],["提交待核对","maybe"]])assert.deepEqual([...find(query)],[id]);
  hub.filters.get("failed").onclick();assert.deepEqual([...find("")],["failed"]);
  hub.filters.get("unconverged").onclick();assert.deepEqual([...find("")],["match"]);
  assert.match(hub.tasksNode.textContent,/已完成.*已存分析 · 待复核.*未收敛/);
  const pane=new TasksPane(new Element("section"),{project,get:async()=>({tasks})},()=>{},()=>false,()=>{});
  await pane.selectTask("match");
  assert.match(pane.list.textContent,/match.*已完成 · 已存分析：未收敛/);
  assert.match(all(pane.detail).find(el=>el.className==="wb-task-headline").textContent,/已完成.*未收敛/);
  await pane.selectTask("unchecked");
  assert.doesNotMatch(pane.detail.textContent,/未收敛/);
});

test("a single unverified observation remains searchable without claiming a task failure", () => {
  const {categories,HubPane}=compile("hub-pane",name=>name==="./task-presentation"?presentation:{});
  const project={id:"a",name:"sample",root:"/project"};
  const row={project_id:project.id,project_root:project.root,task_id:"check",stage:"submitted",job_id:"990021",
    scheduler:{state:"OUT_OF_MEMORY",query_status:"unverified"}};
  const bound={...row,task_id:"bound",scheduler:{state:"OUT_OF_MEMORY",query_status:"available"}};
  assert.deepEqual([...categories(row)],["attention"]);
  assert.deepEqual([...categories(bound)],["failed"]);
  const hub=new HubPane(()=>{},()=>{},()=>{});
  hub.update([project],{tasks:[row,bound]});
  assert.equal(hub.filters.get("failed").textContent,"记录为失败 1");
  hub.search.value="内存不足 记录身份待核对";hub.search.oninput();
  assert.equal(hub.filters.get("all").textContent,"全部任务 1");
  assert.match(hub.tasksNode.textContent,/内存不足.*记录身份待核对/);
  assert.doesNotMatch(hub.tasksNode.textContent,/bound/);
  assert.deepEqual([...categories({...row,scheduler:{state:"RUNNING",query_status:"unverified"}})],["attention"]);
  assert.deepEqual([...categories({...row,backend:"local",local_process_status:"running"})],["running"]);
});

test("opening an existing preparation from timeout review rechecks both ends before switching", async () => {
  const parent = {task_id:"late",title:"water",engine:"orca",calculation_id:"calc.A",phase:"timeout",
    scheduler_terminal_confirmed:true,scheduler:{state:"TIMEOUT",identity_verified:true},
    task_card:{failure_codes:["scheduler_time_limit"]},available_actions:["recover"]};
  const child = {task_id:"again",title:"water",engine:"orca",calculation_id:"calc.B",phase:"prepared",
    lineage:{parent_task_id:"late",parent_calculation_id:"calc.A",recovery_mode:"original"}};
  const nodes = el => [el,...el.children.flatMap(nodes)];
  for (const change of ["target","parent","relation","correct","direct"]) {
    let tasks = [parent, child], writes = 0;
    const notices = [];
    const pane = new TasksPane(new Element("section"),{project:{id:"demo"},get:async()=>({tasks}),
      request:async()=>{writes++;}},msg=>notices.push(msg),()=>false,()=>{});
    await pane.refresh();
    pane.filter.value = "water"; pane.filter.oninput();
    pane.collectionFilters.get("中断与恢复").onclick();
    if (change!=="direct") nodes(pane.compareTable).find(el=>el.tagName==="button" && el.textContent==="late").onclick();
    const open = nodes(change==="direct" ? pane.compareTable : pane.detail).find(el=>el.tagName==="button" && el.textContent.startsWith("打开下一轮"));
    if (change==="target") tasks = [parent,{...child,calculation_id:"replacement"}];
    if (change==="parent") tasks = [{...parent,calculation_id:"replacement"},child];
    if (change==="relation") tasks = [parent,{...child,lineage:{...child.lineage,parent_task_id:"elsewhere"}}];
    open.onclick(); await settle();
    if (change!=="correct" && change!=="direct") {
      assert.notEqual(pane.taskId,"again",change);
      if (change==="parent") assert.equal(pane.taskId,null);
      assert.match(notices.join(" "),/变化/);
    } else {
      assert.equal(pane.taskId,"again");
      if (change==="direct") {
        tasks = [parent,{...child,checked_version:"new-ready-plan",can_submit:true}];
        await pane.refresh();
      }
      nodes(pane.detail).find(el=>el.tagName==="button" && el.textContent.startsWith("返回来源任务")).onclick();
      await settle();
      assert.equal(pane.taskId,"late");
      assert.equal(pane.comparison.open,change==="direct");
    }
    assert.equal(pane.collection,"中断与恢复");
    assert.equal(pane.filter.value,"water");
    assert.equal(writes,0);
  }
});

test("recovery plans, restored bytes, reviewed preparations and bound runs are not interchangeable", async () => {
  const feedback = result => presentation.operationFeedback("恢复 / 下一轮", {status:"completed",result}).text;
  assert.match(feedback({status:"planned",submission_performed:false}), /仅预览.*未创建.*未提交/);
  assert.match(feedback({status:"inputs_recovered",task_id:"again",recovery_reused:true,submission_performed:false}),
    /复用.*again.*本次未提交/);
  const source = {task_id:"late",phase:"timeout",engine:"gaussian",calculation_id:"original"};
  const input = {task_id:"again",phase:"prepared",engine:"gaussian",calculation_id:"retry",
    lineage:{parent_task_id:"late",parent_calculation_id:"original",recovery_mode:"original"},
    checked_version:null,check_status:"not_checked",available_actions:["status","history","check","prepare"],
    can_submit:false,job_ids:[]};
  const ready = {...input,checked_version:"review",check_status:"ready",can_submit:true,
    available_actions:[...input.available_actions,"submit"]};
  let row = input;
  const pane = new TasksPane(new Element("section"),{get:async()=>({tasks:[source,row]})},()=>{},()=>false,()=>{});
  await pane.selectTask("late");
  assert.match(pane.detail.textContent,/打开下一轮.*again.*已恢复输入.*待准备/);
  await pane.selectTask("again");
  assert.match(pane.detail.textContent,/准备新运行.*检查已保存输入.*只读/);
  row = ready; await pane.refresh();
  assert.match(pane.detail.textContent,/沿用.*预览提交/);
  row = {...ready,submission_uncertain:true}; await pane.refresh();
  assert.match(pane.detail.textContent,/核对提交.*不要重复/);
  assert.doesNotMatch(pane.detail.textContent,/沿用.*预览提交/);
  row = {...ready,job_ids:["fake"],job_id:"fake",scheduler:{state:"RUNNING",identity_verified:true}}; await pane.refresh();
  assert.match(pane.detail.textContent,/已绑定.*运行中/);
  assert.doesNotMatch(pane.detail.textContent,/沿用.*预览提交/);
});

test("recovery source picker makes a preview distinct from creating another run", async () => {
  const source = {task_id:"late",phase:"timeout",engine:"gaussian",calculation_id:"original",
    available_actions:["recover"]};
  const child = {...source,task_id:"saved",calculation_id:"child",phase:"prepared",
    lineage:{parent_task_id:"late",parent_calculation_id:"original",recovery_mode:"original"}};
  const old = {...child,task_id:"unrelated",lineage:{...child.lineage,parent_calculation_id:"older"}};
  const pane = new TasksPane(new Element("section"),{get:async()=>({tasks:[source,child,old]})},()=>{},()=>false,()=>{});
  await pane.selectTask("late");
  const saved = chooseInput, choices = [];
  try {
    chooseInput = async options => { choices.push(options); return {button:{accept:false}}; };
    pane.argumentsEditor.value = '{"execute":false}';
    await pane.act(source,"recover");
    pane.argumentsEditor.value = '{}';
    await pane.act(source,"recover");
    assert.match(choices[0].okLabel,/预览/);
    assert.match(choices[0].label,/不创建.*不提交/);
    assert.match(choices[1].okLabel,/创建/);
    assert.match(choices[1].label,/已有下一轮.*saved/);
    assert.doesNotMatch(choices[1].label,/unrelated/);
  } finally { chooseInput=saved; }
});

test("one metric compares cross-page selections with original values, qualifications and source-bound export", async () => {
  const rows = Array.from({length:51},(_,i)=>({
    task_id:"trial-"+i,engine:"gaussian",calculation_id:"calc-"+i,analysis_id:"parse-"+i,
    output_origin:"collected",output_identity:{"out.log":{bytes:3,sha256:"c".repeat(64)}},
    review:{analysis_id:"parse-"+i,observations:i===50?{sum_electronic_thermal_gibbs_hartree:-1.111111123,temperature_kelvin:300,pressure_atm:1}:
      i===1?{energy_hartree:-99,energy_scope:"QM",energy_label:"other"}:
      {sum_electronic_thermal_gibbs_hartree:0,temperature_kelvin:298.15,pressure_atm:1}}
  }));
  const project = {id:"demo",root:"/private"};
  const api={project,get:async()=>({tasks:structuredClone(rows)})};
  const pane=new TasksPane(new Element("section"),api,()=>{},()=>false,()=>{});
  await pane.refresh();
  pane.filter.value="trial";pane.filter.oninput();
  pane.collectionFilters.get("已回收有分析值").onclick();
  const named = label=>all(pane.compareTable).find(n=>n.attributes["aria-label"]===label);
  const button = text=>all(pane.compareTable).find(n=>n.tagName==="button"&&n.textContent.startsWith(text));
  function check(i) {const box=named("选择分析 trial-"+i);box.checked=true;box.onchange();}
  check(0);check(1);button("下一页").onclick();check(50);
  const picker=named("对照所选指标");
  assert.ok(picker,"must not have to export all columns to see both pages");
  picker.value="sum_electronic_thermal_gibbs_hartree";picker.onchange();
  const preview=()=>named("所选指标对照");
  assert.match(preview().textContent,/记录 G \(Eh\).*trial-0.*298.15 K.*trial-1.*缺测.*trial-50.*-1.111111123.*300 K/);
  assert.match(preview().textContent,/口径.*不一致/);
  assert.doesNotMatch(preview().textContent,/trial-3|-99/);
  await button("导出所选指标").onclick();
  const {blob,name}=downloads.pop();
  assert.equal(name,"recorded-metric.csv");
  const csv=await blob.text();
  assert.match(csv,/记录 G \(Eh\)/);
  assert.equal(csv.trim().split("\r\n").length,4);
  assert.match(csv,/demo.*trial-0.*calc-0.*parse-0.*?,0,.*298.15 K/);
  assert.match(csv,/trial-1.*缺测/);
  assert.doesNotMatch(csv,/private|-99|SCF|undefined/);
  assert.equal(pane.page,1);
  assert.equal(pane.filter.value,"trial");
  rows[50].output_identity["out.log"].sha256="e".repeat(64);
  await button("导出所选指标").onclick();
  assert.equal(downloads.length,0);
  assert.equal(pane.compared.size,0);
});

test("single energy field never substitutes SCF, endpoint energy or another scope, including zero and missing data", () => {
  const data = [
    {energy_hartree:-4,energy_scope:"QM",energy_label:"HF",last_scf_energy_hartree:-77},
    {energy_hartree:0,energy_scope:"total",energy_label:"=unsafe"},
    {last_scf_energy_hartree:-5},
  ].map((observations,i)=>({task_id:"t"+i,engine:"orca",calculation_id:"run"+i,analysis_id:"parse"+i,
    endpoint_review:{original_species_metric_eligible:true,original_species_energy_ev:-88},
    review:{analysis_id:"parse"+i,observations}}));
  const result=presentation.metricComparison(data,"energy_hartree");
  assert.match(result.notice,/口径不一致/);
  const csv=presentation.metricCsv("project",result);
  assert.match(csv,/t0.*,-4,"HF · QM"/);
  assert.match(csv,/t1.*,0,"'=unsafe · total"/);
  assert.match(csv,/t2.*,"","缺测或不适用"/);
  assert.doesNotMatch(csv,/-5|-77|-88/);
  data[0].review.source_issue="changed";
  assert.equal(presentation.metricComparison(data,"energy_hartree"),undefined);
});

test("metric download cannot finish under a namesake project, another selection or an inactive task view", async () => {
  const task = {task_id:"A",engine:"orca",calculation_id:"run",analysis_id:"parse",
    output_origin:"collected",output_identity:{"a.out":{bytes:1,sha256:"f".repeat(64)}},
    review:{analysis_id:"parse",observations:{energy_hartree:-3}}};
  for(const change of ["project","path","metric","cleared","left"]){
    const project={id:"first",name:"water",root:"/first/water"};
    const api={project,get:async()=>({tasks:[task]})};
    const pane=new TasksPane(new Element("section"),api,()=>{},()=>false,()=>{});
    await pane.refresh();pane.collectionFilters.get("已回收有分析值").onclick();
    const named = label=>all(pane.compareTable).find(n=>n.attributes["aria-label"]===label);
    const box=named("选择分析 A");box.checked=true;box.onchange();
    const picker=named("对照所选指标");picker.value="energy_hartree";picker.onchange();
    let release;
    api.get=()=>new Promise(resolve=>{release=resolve});
    const pending=all(pane.compareTable).find(n=>n.tagName==="button"&&n.textContent.startsWith("导出所选指标")).onclick();
    if(change==="project")project.id="second";
    if(change==="path")project.root="/second/water";
    if(change==="metric"){picker.value="";picker.onchange();}
    if(change==="cleared")all(pane.compareTable).find(n=>n.textContent==="清空选择").onclick();
    if(change==="left")pane.leaveView();
    release({tasks:[task]});await pending;
    assert.equal(downloads.length,0,change);
  }
});

test("a lost new-task response follows the exact project preparation receipt, never another POST", async () => {
  for (const result of ["ready","missing","wrong","explicit","rejected"]) {
    const calls=[];
    const project={id:"p.demo",root:"/a/shared"};
    let row, op;
    const api={project,get:async()=>({tasks:row?[row]:[]}),url:path=>path,
      request:async(url,method,body)=>{
        calls.push([url,method,body]);
        if (method==="POST") {
          if (result==="rejected") throw Object.assign(new Error("invalid input"),{status:400});
          const request=body.request_id;
          const id=require("node:crypto").createHash("sha256").update(project.id+":"+request).digest("hex").slice(0,32);
          const task="workbench-"+id.slice(0,16);
          row={task_id:task,calculation_id:"calc",checked_version:"check",engine:"gaussian",project_root:project.root};
          op={operation_id:id,project_id:result==="wrong"?"p.other":project.id,request_id:request,status:"completed",
            action:"prepare",task_id:task,result:{status:"prepared",task_id:task,check_id:"check",calculation_id:"calc"}};
          throw new Error("lost response");
        }
        if(result==="missing")throw Object.assign(new Error("unknown"),{status:404});
        return op;
      }};
    const pane=new TasksPane(new Element("section"),api,()=>{},()=>false,()=>{});
    pane.selectInput("inputs/water.gjf");
    if(result==="explicit")pane.preparationEditor.value='{"request_id":"prior"}';
    await pane.createTask();await settle();
    assert.equal(calls.filter(c=>c[1]==="POST").length,1);
    if(result==="explicit"){
      assert.equal(calls[0][2].arguments.request_id,"prior");
      assert.equal(calls[0][2].request_id,undefined);
      assert.equal(calls.length,1);
    } else if(result==="rejected"){
      assert.equal(calls.length,1);assert.match(pane.operationSummary.textContent,/invalid input/);continue;
    } else {
      assert.ok(calls[0][2].request_id);
      assert.equal(calls[1][0],"/api/operations/"+op.operation_id+"?project_id=p.demo");
    }
    if(result==="ready"){
      const open=all(pane.createdLink).find(el=>el.tagName==="button");
      assert.ok(open&&!open.disabled);
      await open.onclick();assert.equal(pane.taskId,row.task_id);
    } else {
      assert.match(pane.operationSummary.textContent,/最近准备记录.*勿重复/);
      assert.doesNotMatch(pane.operationSummary.textContent,/已完成|提交作业/);
      assert.equal(pane.createdLink.children.length,0);
    }
  }
});

test("hub locates the actual pending step across namesakes and keeps its filter when the step advances", async () => {
  const {HubPane}=compile("hub-pane",name=>name==="./task-presentation"?presentation:{});
  const a={id:"a",root:"/one/sample",name:"sample"}, b={...a,id:"b",root:"/two/sample"};
  const task={task_id:"water",project_id:a.id,project_root:a.root,engine:"gaussian",title:"water",
    calculation_id:"run.A",scheduler:{state:"COMPLETED",query_status:"available"},job_ids:["10"]};
  const rows=[
    {...task,result_step:"collect"}, {...task,project_id:b.id,project_root:b.root,calculation_id:"run.B",result_step:"analyze"},
    {...task,task_id:"partial",title:"partial",result_step:"collect_missing"}, {...task,task_id:"transfer",result_step:"collecting"},
    {...task,task_id:"parse",result_step:"analyzing"}, {...task,task_id:"blocked",result_step:"review_collection"},
    {...task,task_id:"legacy"}, {...task,task_id:"unverified",scheduler:{state:"COMPLETED",query_status:"unverified"}},
  ];
  const opened=[];
  const hub=new HubPane((project,key,calculation)=>opened.push([project.id,key,calculation]),()=>{},()=>{});
  const update=()=>hub.update([a,b],{tasks:rows}); update();
  assert.equal(hub.filters.get("collect").textContent,"待回收 2");
  assert.equal(hub.filters.get("analyze").textContent,"待分析 1");
  assert.match(hub.tasksNode.textContent,/回收待核对/);
  hub.filters.get("collect").onclick();hub.search.value="gaussian";hub.search.oninput();
  assert.match(hub.tasksNode.textContent,/待补齐/);
  hub.search.value="gaussian water /one/sample 待回收";hub.search.oninput();
  const open=()=>all(hub.tasksNode).filter(el=>el.className==="wb-hub-task-open");
  assert.equal(open().length,1);
  open()[0].onclick();
  assert.deepEqual(opened,[["a","water","run.A"]]);
  rows[0].result_step="analyze";update();
  assert.equal(open().length,0);
  assert.equal(hub.search.value,"gaussian water /one/sample 待回收");
  assert.equal(hub.filter,"collect");
  hub.search.value="gaussian /two/sample";hub.filters.get("analyze").onclick();
  open()[0].onclick();
  assert.deepEqual(opened[1],["b","water","run.B"]);
  let version="run.A";const alerts=[];
  const pane=new TasksPane(new Element("section"),{project:a,
    get:async()=>({tasks:[{...task,calculation_id:version}]})},msg=>alerts.push(msg),()=>false,()=>{});
  await pane.selectTask("water","run.A");
  assert.equal(pane.taskId,"water");
  version="new";
  await pane.selectTask("water","run.A");
  assert.equal(pane.taskId,null);
  assert.match(alerts.pop(),/变化/);
});

test("full task output downloads are explicit, bound and discarded after switching views", async () => {
  const task = {task_id:"band",engine:"vasp",calculation_id:"calc A",output_origin:"collected",
    output_identity:{"01/OUTCAR":{sha256:"a".repeat(64),bytes:4}}};
  const requests = [];
  const api = {project:{id:"one",root:"/one"},get:async()=>({tasks:[task]}),
    url:(key,path)=>"/"+key+"/"+path, outputDownload:async url=>{requests.push(url);return new Blob(["full"]);}};
  let notice;
  const pane = new TasksPane(new Element("section"),api,message=>{notice=message;},()=>false,()=>{});
  await pane.selectTask("band");
  assert.equal(requests.length,0);
  const button = all(pane.detail).find(n=>n.tagName==="button" && n.textContent==="下载 01/OUTCAR");
  assert.ok(button);
  await button.onclick();
  assert.match(requests[0],/tasks\/band\/outputs\/01\/OUTCAR\?sha256=a{64}&calculation_id=calc%20A/);
  const file = downloads.pop();
  assert.equal(await file.blob.text(),"full");
  assert.equal(file.name,"OUTCAR");
  api.outputDownload = async()=>new Blob(["cut"]);
  await button.onclick();
  assert.equal(downloads.length,0);
  api.outputDownload = async()=>{throw {status:409};};
  await button.onclick();
  assert.match(notice,/已变化/);
  assert.equal(downloads.length,0);
  let resume;
  api.outputDownload = ()=>new Promise(resolve=>{resume=resolve;});
  const saving=button.onclick();
  pane.leaveView();
  resume(new Blob(["full"]));await saving;
  assert.equal(downloads.length,0);
});

test("failed comparison refresh suspends exports until every selected receipt is revalidated", async () => {
  for (const outcome of ["same","partial","deleted","changed","project","clear"]) {
    const rows=Array.from({length:51},(_,i)=>({task_id:"trial-"+i,engine:"orca",calculation_id:"c"+i,
      analysis_id:"a"+i,output_origin:"collected",output_identity:{"o.out":{bytes:5,sha256:"f".repeat(64)}},
      review:{analysis_id:"a"+i,observations:{energy_hartree:-i}}}));
    const project={id:"first",root:"/one/project"};
    let offline=false;
    const api={project,get:async()=>{
      if (offline && outcome==="partial") return {status:"partial",tasks:rows.slice(0,2)};
      if (offline) throw Error("offline");
      return {tasks:structuredClone(rows)};
    }};
    const pane=new TasksPane(new Element("section"),api,()=>{},()=>false,()=>{});
    if (outcome==="partial") await pane.refresh(); else await pane.selectTask("trial-0");
    pane.filter.value="trial";pane.filter.oninput();
    pane.collectionFilters.get("已回收有分析值").onclick();
    const named = label=>all(pane.compareTable).find(n=>n.attributes["aria-label"]===label);
    const button = text=>all(pane.compareTable).find(n=>n.tagName==="button"&&n.textContent.startsWith(text));
    function check(i){const box=named("选择分析 trial-"+i);box.checked=true;box.onchange();}
    check(0);button("下一页").onclick();check(50);
    const picker=named("对照所选指标");picker.value="energy_hartree";picker.onchange();
    offline=true;
    await button("导出所选指标").onclick();
    assert.equal(downloads.length,0);
    assert.equal(pane.collection,"已回收有分析值");
    assert.equal(pane.compared.size,2);
    assert.equal(pane.page,1);
    assert.match(pane.compareTable.textContent,/保留.*2/);
    assert.equal(button("导出"),undefined);
    if (outcome==="clear") button("清空选择").onclick();
    if (outcome==="project") Object.assign(project,{id:"second",root:"/two/project"});
    if (outcome==="deleted") rows.pop();
    if (outcome==="changed") rows[50].output_identity["o.out"].sha256="e".repeat(64);
    offline=false;
    await pane.refresh();
    assert.equal(downloads.length,0);
    if (["same","partial"].includes(outcome)) {
      assert.equal(named("对照所选指标").value,"energy_hartree");
      assert.equal(named("选择分析 trial-50").checked,true);
      assert.equal(pane.page,1);
      assert.equal(pane.filter.value,"trial");
      await button("导出所选指标").onclick();
      const csv=await downloads.pop().blob.text();
      assert.equal(csv.trim().split("\r\n").length,3);
    } else assert.equal(pane.compared.size,0,outcome);
  }
});

test("automatic retry after a failed export check never downloads by itself", async () => {
  const task={task_id:"sample",engine:"orca",calculation_id:"c",analysis_id:"a",output_origin:"collected",
    output_identity:{"sample.out":{bytes:5,sha256:"a".repeat(64)}},review:{analysis_id:"a",observations:{energy_hartree:-1}}};
  const api={project:{id:"one",root:"/one"},get:async()=>({tasks:[task]})};
  const pane=new TasksPane(new Element("section"),api,()=>{},()=>false,()=>{});
  await pane.refresh();
  pane.collectionFilters.get("已回收有分析值").onclick();
  const named=label=>all(pane.compareTable).find(n=>n.attributes["aria-label"]===label);
  const box=named("选择分析 sample");box.checked=true;box.onchange();
  const picker=named("对照所选指标");picker.value="energy_hartree";picker.onchange();
  let reject;
  api.get=()=>new Promise((_,fail)=>{reject=fail;});
  const exportRequest=all(pane.compareTable).find(n=>n.tagName==="button"&&n.textContent.startsWith("导出所选指标")).onclick();
  const queued=pane.refresh();
  api.get=async()=>({tasks:[task]});
  reject(Error("interrupted"));
  await Promise.all([queued,exportRequest]);
  assert.equal(downloads.length,0);
  assert.equal(named("选择分析 sample").checked,true);
});

test("accounting separates terminal timeout, successful allocation and contradictory exit", async () => {
  const {categories}=compile("hub-pane",name=>name==="./task-presentation"?presentation:{});
  const base={job_ids:["801"],job_id:"801",status:"observed",action:"reconcile",backend:"remote",
    scheduler:{state:"observed",job_id:"801"},scheduler_terminal_confirmed:true};
  const ok={...base,task_id:"ok",phase:"completed",accounting_stage:"completed",result_step:"collect"};
  const late={...base,task_id:"late",phase:"timeout",accounting_stage:"timeout"};
  const check={...base,task_id:"check",phase:"submitted",scheduler_terminal_confirmed:false,
    scheduler_exit_conflicts:{"801":{reason:"completed_exit_not_zero",exit_code:"1:0"}},
    available_actions:["reconcile","status"]};
  assert.ok(categories(ok).includes("collect"));
  assert.ok(categories(late).includes("failed"));
  assert.deepEqual([...categories(check)],["attention"]);
  assert.equal(presentation.exitEvidence({...check,job_ids:["802"]}),"");
  assert.match(presentation.exitEvidence({...check,scheduler_exit_conflicts:{"801":{reason:"completed_exit_unverified"}}}),/缺少有效退出码/);
  const pane=new TasksPane(new Element("section"),{get:async()=>({tasks:[ok,late,check]})},()=>{},()=>false,()=>{});
  await pane.selectTask("check");
  assert.match(pane.detail.textContent,/退出待核对.*801.*非零退出码冲突.*1:0/);
  assert.equal(all(pane.detail).find(el=>el.textContent==="核对退出记录").disabled,false);
  assert.equal(all(pane.detail).find(el=>el.textContent==="取消作业").disabled,true);
  assert.match(pane.list.textContent,/超时/);
  assert.doesNotMatch(pane.list.textContent,/其他状态/);
});

test("same snapshot refresh retains lazy task history; only explicit job changes describe earlier events", async () => {
  let task = {task_id:"one",event_id:"r2",calculation_id:"c",job_ids:["702"],task_record_ref:"ref-one"};
  const events = [
    {task_id:"one",event_id:"r1",action:"status",status:"failed",changes:[{path:["job_ids"],value:["701"]}]},
    {task_id:"one",event_id:"r1b",action:"collect",status:"failed",changes:[]},
    {task_id:"one",event_id:"r2",action:"status",status:"running",changes:[{path:["job_ids"],value:["702"]}]},
  ];
  let reads = 0, resolve;
  const api = {get:async(_,path)=>{
    if (!path) return {tasks:[{...task},{task_id:"two", event_id:"b"}]};
    reads++;
    return new Promise(done=>{ resolve=done; });
  }};
  const pane = new TasksPane(new Element("section"), api, ()=>{}, ()=>false, ()=>{});
  await pane.selectTask("one");
  const history = ()=>all(pane.detail).find(e=>e.tagName==="details" && e.textContent.startsWith("任务历史"));
  const open = ()=>{const el=history();el.open=true;return el.ontoggle();};
  assert.equal(reads,0);
  const pending = open();
  await pane.refresh();
  assert.ok(history().open);
  resolve({task_id:"one",task_record_ref:"ref-one",events,total:3}); await pending;
  const description = ()=>all(history()).find(e=>e.tagName==="pre").textContent;
  assert.match(description(), /当前.*运行中.*702/);
  assert.match(description(), /历史.*失败.*701/);
  assert.doesNotMatch(description().split("\n").find(line=>line.includes("回收")), /70[12]/);
  await pane.refresh(); await open();
  assert.equal(reads,1);
  assert.match(history().textContent,/原始.*记录/);
  const raw = all(history()).find(e=>e.tagName==="details" && e.textContent.startsWith("原始变更记录"));
  assert.doesNotMatch(raw.textContent,/r1b/); raw.open=true; raw.ontoggle();
  assert.match(raw.textContent,/r1b/);
  task.event_id="r3"; await pane.refresh();
  assert.doesNotMatch(history().textContent,/701/);
  const mismatch=open();
  resolve({task_id:"one",task_record_ref:"different",events}); await mismatch;
  assert.match(history().textContent,/不一致/); assert.doesNotMatch(history().textContent,/701/);
  task.stale=true;await pane.refresh();assert.match(history().textContent,/未核实/);
  task.stale=false;await pane.refresh();
  const outdated=open();resolve({task_id:"one",task_record_ref:"ref-one",events});await outdated;
  assert.match(description(),/版本不同/);assert.doesNotMatch(description(),/当前记录/);
  task.event_id="r4";await pane.refresh();
  const late=open();
  await pane.selectTask("two");
  resolve({task_id:"one",task_record_ref:"ref-one",events}); await late;
  assert.doesNotMatch(history().textContent,/701|702/);
});

test("opening a task reveals its row without moving the list on refresh", async () => {
  const rows = [{task_id:"first"}, {task_id:"last"}];
  const pane = new TasksPane(new Element("section"), {get:async()=>({tasks:rows})}, ()=>{}, ()=>false, ()=>{});
  const list = pane.list;
  list.clientHeight=200; list.scrollTop=0;
  list.getBoundingClientRect=()=>({top:100,bottom:300});
  list.querySelector=selector=>{
    assert.equal(selector, 'button[aria-pressed="true"]');
    const button=list.children.find(row=>row.attributes["aria-pressed"]==="true");
    return {getBoundingClientRect:()=>{
      const top=(button.dataset.taskId==="last"?900:100)-list.scrollTop;
      return {top,bottom:top+45,height:45};
    }};
  };
  await pane.selectTask("last");
  assert.equal(list.scrollTop,645);
  list.scrollTop=127;
  await pane.refresh();
  assert.equal(list.scrollTop,127);
  await pane.selectTask("first");
  assert.equal(list.scrollTop,0);
});

test("stable task order keeps focusable rows but refreshes their content and target", async () => {
  let rows = [
    {task_id:"active",title:"same",phase:"running",calculation_id:"before"},
    {task_id:"other",title:"same",phase:"running"},
  ];
  const pane = new TasksPane(new Element("section"), {get:async()=>({tasks:structuredClone(rows)})}, ()=>{}, ()=>false, ()=>{});
  await pane.refresh();
  const [button, other] = pane.list.children;
  button.onclick();
  assert.equal(pane.list.children[0],button);
  assert.equal(button.attributes["aria-pressed"],"true");
  await pane.refresh();
  assert.equal(pane.list.children[0],button);
  assert.equal(pane.list.children[1],other);
  rows[0]={...rows[0],phase:"failed",calculation_id:"after",logs:{text:"new run"}};
  await pane.refresh();
  assert.match(button.textContent,/失败/);
  assert.match(pane.detail.textContent,/new run/);
  let chosen;
  pane.choose=task=>{chosen=task.calculation_id;};
  button.onclick();
  assert.equal(chosen,"after");
  pane.api.project={id:"another",root:"/another"};
  await pane.refresh();
  assert.notEqual(pane.list.children[0],button);
  rows.reverse();
  await pane.refresh();
  assert.deepEqual(pane.list.children.map(b=>b.dataset.taskId),["other","active"]);
  rows.pop(); await pane.refresh();
  assert.equal(pane.list.children.length,1);
  assert.equal(pane.selectedId,null);
  assert.doesNotMatch(pane.detail.textContent,/new run/);
});

test("history distinguishes the observed action from the allocation outcome using only its own delta", async () => {
  const task={task_id:"sample", event_id:"conflict", job_ids:["702"], scheduler_terminal_confirmed:false};
  const change=(name,value)=>({path:[name],value});
  const observation=(id,...changes)=>({event_id:id,task_id:"sample",action:"reconcile",status:"observed",changes});
  const events=[
    observation("failed",change("lifecycle_stage","failed"),change("scheduler_terminal_confirmed",true)),
    observation("no verdict"),
    observation("missing confirmation",change("lifecycle_stage","completed")),
    observation("unconfirmed",change("lifecycle_stage","failed"),change("scheduler_terminal_confirmed",false)),
    {...observation("legacy"),job_ids:["701"],scheduler_terminal_confirmed:true,lifecycle_stage:"timeout"},
    observation("conflict",change("lifecycle_stage","submitted"),change("scheduler_terminal_confirmed",false),
      change("scheduler_exit_conflicts",{"702":{exit_code:"1:0",reason:"completed_exit_not_zero"}})),
  ];
  const pane=new TasksPane(new Element("section"),{get:async(_,path)=>path?{task_id:"sample",events}:{tasks:[task]}},()=>{},()=>false,()=>{});
  await pane.selectTask("sample");
  const history=all(pane.detail).find(e=>e.tagName==="details" && e.textContent.startsWith("任务历史"));
  history.open=true;await history.ontoggle();
  const lines=all(history).find(e=>e.tagName==="pre").textContent.split("\n").slice(1);
  assert.match(lines[0],/当前记录.*退出待核对.*702.*1:0/);
  assert.doesNotMatch(lines[0],/已提交|701/);
  assert.match(lines[1],/调度终态.*超时.*701/);
  for (const line of lines.slice(2,5)) assert.doesNotMatch(line,/已完成|失败|701|702/);
  assert.match(lines[5],/历史.*调度终态.*失败/);
  assert.doesNotMatch(lines[5],/701|702/);
});

test("overview limits only rendered cards, not project links, filters, historical rows or search", () => {
  const {HubPane}=compile("hub-pane",name=>name==="./task-presentation"?presentation:{});
  const projects=["north","south"].map(id=>({id,name:"sample",root:"/"+id+"/sample"}));
  const task=(p,n)=>({project_id:p.id,project_root:p.root,task_id:"sample-"+n,calculation_id:"run-"+n,
    updated_at:new Date(2026,1,28,0,n).toISOString(),status:n===0?"failed":"running",engine:"orca"});
  const rows=Array.from({length:64},(_,i)=>task(projects[0],i));
  const history=rows.slice(0,28).map(t=>({...t,project_root:"/old/sample"}));
  const opened=[],hub=new HubPane((p,t,c)=>opened.push([p.id,t,c]),()=>assert.fail("paging must be local"),()=>{});
  const cards=()=>hub.tasksNode.children.filter(n=>n.className==="wb-hub-task");
  const more=host=>host.children.find(n=>n.className==="wb-hub-more");
  const overview={tasks:[...rows,task(projects[1],0),...history]};
  hub.update(projects,overview);
  assert.equal(hub.filters.get("all").textContent,"全部任务 65");
  assert.equal(hub.filters.get("failed").textContent,"记录为失败 2");
  assert.equal(cards().length,24);
  assert.equal(cards()[0].dataset.taskId,"sample-63");
  const first=cards()[0],original=more(hub.tasksNode);
  original.onclick();
  assert.equal(cards().length,48);
  assert.equal(cards()[0],first);
  assert.equal(cards()[24].children[0].focused,true);
  const archive=hub.tasksNode.children.find(n=>n.tagName==="details");
  more(archive).onclick();
  assert.equal(archive.children.length,29);
  assert.ok(archive.children.slice(1).every(card=>card.children[0].disabled));
  hub.update(projects,{tasks:[...overview.tasks,task(projects[0],64)]});
  assert.equal(cards().length,48);
  original.onclick(); // a detached button must not append rows from an earlier snapshot
  assert.equal(cards().length,48);
  more(hub.tasksNode).onclick();
  assert.equal(cards().length,66);
  assert.equal(new Set(cards().map(el=>el.dataset.projectId+el.dataset.taskId)).size,66);
  assert.equal(more(hub.tasksNode),undefined);
  hub.filters.get("failed").onclick();assert.equal(cards().length,2);
  hub.filters.get("all").onclick();assert.equal(cards().length,24);
  hub.search.value="sample-0 /south/sample";hub.search.oninput();
  assert.equal(cards().length,1);cards()[0].children[0].onclick();
  assert.deepEqual(opened,[["south","sample-0","run-0"]]);
  assert.equal(hub.toProjects.hidden,true);
});
