const test = require("node:test");
const assert = require("node:assert/strict");
const scope = require("../task_scope.js");

test("an invalidated XVG hides only its own candidate findings on reopen", () => {
  const note = {source_id:"analysis.a",calculation_id:"run",findings:["候选 D = 999"]};
  const task = {task_id:"md:A",current_calculation_id:"run",stages:[{result_note:note}]};
  const f = {task_ids:["md:A"],analysis_id:"analysis.a",figure_type:"md_timeseries",
    figure_id:"raw",data_status:"unavailable",series:[]};
  const read = patch => scope.resultNote(task,"current",[{...f,...patch}]).note;
  assert.doesNotMatch(read({}).findings.join(""),/999/);
  assert.match(read({}).findings.join(""),/未核实/);
  for (const patch of [{task_ids:["md:B"]},{analysis_id:"analysis.b"},{figure_id:"raw:residual"}])
    assert.equal(read(patch),note);
});

test("unitless legacy diffusion never becomes a usable point on reopen", () => {
  const legacy = {type:"diffusion_coefficient",value:"1.23e-05",label:"A · 扩散系数"};
  const rows = scope.selectResultVersion({raw_results:[legacy, {...legacy,value:"0 cm²/s"}]}).raw_results;
  assert.equal(rows[0].status,"pending");
  assert.equal(rows[0].value,null);
  assert.match(rows[0].label,/单位未核实/);
  assert.equal(rows[1].value,"0 cm²/s");
  assert.match(rows[1].label,/候选/);
});

test("XVG cannot move between task, point, output and run bindings on reopen", () => {
  const ref = {ref_id:"sha256:" + "a".repeat(64)};
  const item = {figure_id:"msd", figure_type:"md_timeseries", task_ids:["md:a"], calculation_id:"run",
    output_identity:{"msd.xvg":{sha256:"a".repeat(64)}}, source_ref:ref,
    series:[{series_id:"raw",points:[{point_id:"lag",y:0,source_ref:ref}]}]};
  const read = (f, task) => scope.selectResultVersion(scope.selectProjection({figures:[f]}, task)).figures;
  assert.equal(read(item, "md:a")[0].series[0].points[0].y, 0);
  for (const damage of [
    f => f.series[0].points[0].source_ref = {ref_id:"sha256:" + "b".repeat(64)},
    f => f.series[0].points[0].task_ids = ["md:b"],
    f => f.series[0].calculation_id = "other",
    f => f.output_identity = {"msd.xvg":{sha256:"b".repeat(64)}, "md.tpr":{sha256:"a".repeat(64)}},
    f => delete f.source_ref,
  ]) {
    const f = structuredClone(item);
    damage(f);
    for (const task of [null,"md:a","md:b"])
      assert.equal(read(f, task).flatMap(x => x.series).length, 0);
  }
});

test("repeated figure IDs count once and contradictions cannot win by arrival order", () => {
  const data = {figure_id:"f", task_ids:["vasp:x"], series:[{points:[{point_id:"1", y:3}]}]};
  const conflict = {...data, analysis_id:"other"};
  const read = (...figures) => scope.selectResultVersion({figures}).figures;
  assert.equal(read(data, data).length, 1);
  assert.equal(read(data, data)[0].series[0].points[0].y, 3);
  for (const order of [[data, conflict], [conflict, data]]) {
    const figures = read(...order);
    assert.equal(figures.length, 1);
    assert.deepEqual(figures[0].series, []);
    assert.match(figures[0].data_note, /来源不一致/);
  }
});

test("project responses reject foreign root identities and preserve portable workspaces", () => {
  const id = "project." + "a".repeat(24);
  assert.equal(scope.projectMatches(id, "workspace." + "a".repeat(20)), true);
  assert.equal(scope.projectMatches(id, "workspace." + "b".repeat(20)), false);
  assert.equal(scope.projectMatches(id, "project." + "b".repeat(24)), false);
  assert.equal(scope.projectMatches(id, "legacy"), true);
  assert.equal(scope.projectMatches(null, "workspace." + "a".repeat(20)), true);
});

test("old unavailable series and mixed archived references never revive plotted points", () => {
  const ref = {ref_id: "sha256:" + "a".repeat(64)};
  const bound = {
    task_ids: ["vasp:x"], figure_type: "convergence_curve", source_ref: ref,
    output_identity: { OSZICAR: {sha256: "a".repeat(64)} },
    series: [{ points: [{ point_id: "p", source_ref: ref, x: 1, y: 0 }] }]
  };
  const stale = {...bound, data_status: "unavailable", data_note: "来源未核实"};
  const bad = {...bound, output_identity: { OSZICAR: {sha256: "b".repeat(64)} }};
  const wrongPoint = {...bound, series: [{ points: [{ point_id: "x", source_ref: {ref_id: "sha256:" + "c".repeat(64)}, y: 1 }] }]};
  const result = scope.selectResultVersion({figures: [bound, stale, bad, wrongPoint]});
  assert.equal(result.figures[0].series[0].points[0].y, 0);
  assert.equal(result.figures.length, 4);
  assert.equal(result.figures[1].data_note, stale.data_note);
  for (const item of result.figures.slice(1)) {
    assert.deepEqual(item.series, []);
    assert.match(item.data_note, /来源/);
  }
  assert.deepEqual(stale.series, bound.series);
});

test("output sources preserve exact hashes and reject paths or arbitrary payloads", () => {
  const files = scope.outputSources({ output_identity: {
    "OUTCAR": { sha256: "A".repeat(64), bytes: 19, local_path: "/secret" },
    "../private": { sha256: "b".repeat(64), bytes: 2 },
    "bad.log": { sha256: "not-a-digest" },
  } });
  assert.deepEqual(files, [{ name: "OUTCAR", sha256: "a".repeat(64), bytes: 19 }]);
  assert.deepEqual(scope.outputSources({}), []);
});

test("a real outage preserves last results and timestamp; embedded demo never becomes real history", () => {
  const previous = { projection_state: "live", updated_at: "previous-time", raw_results: [{ value: 1 }] };
  const fallback = { projection_state: "unavailable", raw_results: [] };
  const stale = scope.unavailableProjection(previous, fallback);
  assert.equal(stale.stale, true);
  assert.equal(stale.updated_at, "previous-time");
  assert.deepEqual(stale.raw_results, previous.raw_results);
  assert.equal(previous.stale, undefined);
  assert.equal(scope.unavailableProjection({ projection_state: "demo" }, fallback), fallback);
});

test("operation notices follow their task; legacy notices stay in all-task view", () => {
  const p = { tasks: [], blockers: ["failure-b"], warnings: ["warning-b"], next_actions: ["check-b"], notice_task_ids: ["b"] };
  assert.deepEqual(scope.selectProjection(p, "a").blockers, []);
  assert.deepEqual(scope.selectProjection(p, "b").warnings, ["warning-b"]);
  assert.deepEqual(scope.selectProjection({ ...p, notice_task_ids: [] }, "a").next_actions, []);
  assert.equal(scope.selectProjection(p, null), p);
});

test("old notes cannot describe a newly submitted run and missing source is explicit", () => {
  const task = { current_run_id: "run.2", stages: [{ result_note: { source_id: "run.1", recorded_at: "2026-10-25" } }] };
  assert.equal(scope.resultNote(task).historical, true);
  assert.equal(scope.resultNote({ ...task, current_run_id: "run.1" }).bound, true);
  assert.equal(scope.resultNote({ ...task, current_run_id: null }).bound, false);
  assert.equal(scope.resultNote({ stages: [] }).note, null);
});

test("numeric and operation rows stay available while repeated diagnostics use details", () => {
  assert.deepEqual(scope.resultRows({ raw_results: [{ type: "warning" }, { type: "blocker" }, { type: "energy" }, { type: "operation_status" }] }).map(item => item.type), ["energy", "operation_status"]);
});

const projection = {
  workspace_id: "project-a",
  tasks: [{ task_id: "a" }, { task_id: "b" }],
  energy_path: [{ point_id: "ea", task_ids: ["a"], structure_ref: { ref_id: "sa" } }],
  energy_series: [],
  structures: [{ structure_id: "sa" }, { structure_id: "sb", task_ids: ["b"] }],
  raw_results: [{ result_id: "ra", task_ids: ["a"] }, { result_id: "rb", task_ids: ["b"] }, { result_id: "legacy" }],
  figures: [
    { figure_id: "shared", series: [{ series_id: "s", points: [
      { point_id: "a", task_ids: ["a"], y: 1 },
      { point_id: "b", task_ids: ["b"], y: 2 },
      { point_id: "unknown", y: 3 },
    ] }] },
    { figure_id: "only-b", task_ids: ["b"], series: [{ series_id: "bs", points: [{ point_id: "bp", y: 2 }] }] },
    { figure_id: "legacy", series: [{ series_id: "ls", points: [{ point_id: "lp", y: 4 }] }] },
  ],
};

test("calculation identity survives changing operation sources; absent binding is unknown", () => {
  const task = { current_run_id: "query.2", current_calculation_id: "a", stages: [{ result_note: { source_id: "analyze.1", calculation_id: "a" } }] };
  assert.equal(scope.resultNote(task).bound, true);
  assert.equal(scope.resultNote(task).historical, false);
  assert.equal(scope.resultNote({ ...task, current_calculation_id: "b" }).historical, true);
  assert.equal(scope.resultNote({ ...task, current_calculation_id: null }).bound, false);
});

test("current, unknown and historical curves retain gaps and do not join across versions", () => {
  const p = { tasks: [{ task_id: "a", current_calculation_id: "new" }], energy_path: [
    { point_id: "one", task_ids: ["a"], calculation_id: "new", order: 0, relative_energy: 0 },
    { point_id: "two", task_ids: ["a"], calculation_id: "old", order: 1, relative_energy: 1 },
    { point_id: "three", task_ids: ["a"], calculation_id: "new", order: 2, relative_energy: 2 },
    { point_id: "four", task_ids: ["a"], order: 3, relative_energy: 3 },
  ], raw_results: [{ task_ids: ["a"], calculation_id: "old", type: "energy" }], figures: [] };
  const current = scope.selectResultVersion(p);
  assert.deepEqual(current.energy_series.find(s => s.series_id.endsWith(":current")).points.map(p => p.relative_energy), [0, null, 2, null]);
  assert.deepEqual(current.energy_series.find(s => s.series_id.endsWith(":unknown")).points.map(p => p.relative_energy), [null, null, null, 3]);
  assert.equal(current.raw_results.length, 0);
  const history = scope.selectResultVersion(p, "history");
  assert.deepEqual(history.energy_series[0].points.map(p => p.relative_energy), [null, 1, null, null]);
  assert.equal(history.raw_results[0].result_version, "historical");
  assert.equal(p.energy_path[1].relative_energy, 1);
});

test("shared figures evaluate per-point task and calculation bindings", () => {
  const p = { tasks: [{ task_id: "a", current_calculation_id: "a1" }, { task_id: "b", current_calculation_id: "b2" }], figures: [{ figure_id: "mixed", series: [{ series_id: "s", label: "s", points: [
    { point_id: "a", task_ids: ["a"], calculation_id: "a1", x: 0, y: 1 },
    { point_id: "b", task_ids: ["b"], calculation_id: "b1", x: 1, y: 2 },
  ] }] }] };
  const selected = scope.selectResultVersion(scope.selectProjection(p, "a"));
  assert.deepEqual(selected.figures[0].series[0].points.map(p => p.y), [1]);
  assert.equal(scope.selectResultVersion(scope.selectProjection(p, "b")).figures.length, 0);
  assert.equal(scope.selectResultVersion(scope.selectProjection(p, "b"), "history").figures[0].series[0].points[0].y, 2);
});

test("an excluded version leaves a hole without the old source, uncertainty or file identity", () => {
  const view = scope.selectResultVersion({
    tasks: [{ task_id: "a", current_calculation_id: "new" }],
    figures: [{ task_ids: ["a"], series: [{ points: [
      { point_id: "1", x: 1, y: 4, calculation_id: "new" },
      { point_id: "2", x: 2, y: 5, calculation_id: "old", error: 1, source_ref: { ref_id: "old" }, label: "prior" },
    ] }] }],
  });
  const hole = view.figures[0].series[0].points[1];
  assert.equal(hole.y, null);
  assert.equal(hole.x, 2);
  assert.ok(!hole.source_ref && !hole.error && !hole.label && !hole.calculation_id);
});

test("missing diagnostics retain their task, version and original reason without inventing data", () => {
  const p = { tasks: [{ task_id: "a", current_calculation_id: "now" }], figures: [
    { task_ids: ["a"], calculation_id: "now", series: [], data_note: "no intensities" },
    { task_ids: ["a"], calculation_id: "old", series: [], data_note: "no prior modes" },
    { task_ids: ["b"], series: [], data_note: "other" },
    { task_ids: ["a"], series: [{ task_ids: ["b"], points: [{ point_id: "x", y: 1 }] }] },
  ] };
  const selected = scope.selectProjection(p, "a");
  assert.deepEqual(scope.selectResultVersion(selected).figures.map(f => f.data_note), ["no intensities"]);
  assert.deepEqual(scope.selectResultVersion(selected, "history").figures.map(f => f.data_note), ["no prior modes"]);
  assert.deepEqual(scope.selectResultVersion(selected).figures[0].series, []);
});

test("a task includes only bound results, shared points and referenced structures", () => {
  const selected = scope.selectProjection(projection, "a");
  assert.deepEqual(selected.raw_results.map(item => item.result_id), ["ra"]);
  assert.deepEqual(selected.figures.map(item => item.figure_id), ["shared"]);
  assert.deepEqual(selected.figures[0].series[0].points.map(item => item.point_id), ["a"]);
  assert.deepEqual(selected.structures.map(item => item.structure_id), ["sa"]);
  assert.equal(projection.figures[0].series[0].points.length, 3);
});

test("container ownership is inherited, explicit point ownership overrides it", () => {
  const selected = scope.selectProjection({ ...projection, figures: [{ figure_id: "mixed", task_ids: ["a"], series: [{ points: [
    { point_id: "inherited" }, { point_id: "override", task_ids: ["b"] },
  ] }] }] }, "a");
  assert.deepEqual(selected.figures[0].series[0].points.map(item => item.point_id), ["inherited"]);
});

test("all tasks retain legacy data and unknown tasks do not leak another task", () => {
  assert.equal(scope.selectProjection(projection, null), projection);
  const selected = scope.selectProjection(projection, "missing");
  for (const key of ["figures", "raw_results", "energy_path", "energy_series", "structures"]) assert.deepEqual(selected[key], []);
  assert.ok(scope.unassignedCount(projection) > 0);
});

test("refresh retains a live selection, deletion and workspace changes reset it", () => {
  const prior = { projection, selectedTask: "b", expandedTasks: new Set(["a", "b", "gone"]), selectedStructure: "sb" };
  assert.equal(scope.reconcileSelection(prior, projection).selectedTask, "b");
  assert.deepEqual([...scope.reconcileSelection(prior, projection).expandedTasks], ["a", "b"]);
  assert.equal(scope.reconcileSelection(prior, { ...projection, tasks: [{ task_id: "a" }] }).selectedTask, null);
  const changed = scope.reconcileSelection(prior, { ...projection, workspace_id: "project-b" });
  assert.equal(changed.selectedTask, null);
  assert.equal(changed.selectedStructure, null);
  assert.equal(changed.expandedTasks.size, 0);
});

test("structure refresh follows the latest observation of the viewed task without jumping to another task", () => {
  const initial = { structure_id: "initial-a", task_ids: ["a"], geometry_role: "initial" };
  const first = { structure_id: "first-a", task_ids: ["a"], geometry_role: "observed" };
  const second = { structure_id: "second-a", task_ids: ["a"], geometry_role: "observed" };
  const other = { structure_id: "latest-b", task_ids: ["b"], geometry_role: "observed" };
  assert.equal(scope.structureSelection([initial], null), initial.structure_id);
  assert.equal(scope.structureSelection([initial, first], initial.structure_id), first.structure_id);
  assert.equal(scope.structureSelection([initial, first, second, other], first.structure_id), second.structure_id);
  assert.equal(scope.structureSelection([initial, first, second, other], first.structure_id, false), first.structure_id);
  assert.equal(scope.structureSelection([second], first.structure_id, false), second.structure_id);
  assert.equal(scope.structureSelection([], first.structure_id), null);
});

test("structure choices distinguish repeated snapshots with a per-task sequence and latest marker", () => {
  const items = [
    { structure_id: "a1", label: "模型", task_ids: ["a"], geometry_role: "observed" },
    { structure_id: "b1", label: "其他模型", task_ids: ["b"], geometry_role: "observed" },
    { structure_id: "a2", label: "模型", task_ids: ["a"], geometry_role: "observed" },
  ];
  const labels = scope.structureChoices(items).map(item => item.choice_label);
  assert.match(labels[0], /观察 1/);
  assert.doesNotMatch(labels[0], /最新/);
  assert.match(labels[1], /观察 1 · 最新/);
  assert.match(labels[2], /观察 2 · 最新/);
  assert.equal(items[0].choice_label, undefined);
});

test("a stale row cannot import another task's structure or cross calculation boundaries", () => {
  const first={task_ids:["alpha"],calculation_id:"one",geometry_role:"initial",structure_id:"first"};
  const other={task_ids:["beta"],calculation_id:"two",geometry_role:"observed",structure_id:"other"};
  const row={task_ids:["alpha"],calculation_id:"one",structure_ref:{ref_id:"other"},source:"one"};
  const p={tasks:[{task_id:"alpha",current_calculation_id:"one"},{task_id:"beta",current_calculation_id:"two"}],
    structures:[first,other],raw_results:[row],energy_path:[row]};
  const selected=scope.selectResultVersion(scope.selectProjection(p,"alpha"));
  assert.deepEqual(selected.structures.map(item=>item.structure_id),["first"]);
  assert.equal(scope.structureSelection(selected.structures,null),"first");
  for(const view of [selected,scope.selectResultVersion(p)]) {
    assert.equal(view.raw_results[0].structure_ref,null);
    assert.equal(view.energy_path[0].structure_ref,null);
    assert.equal(view.energy_series[0].points[0].structure_ref,null);
  }
  for(const patch of [{task_ids:[]},{task_ids:["alpha"]},{calculation_id:"one"}]) {
    const view=scope.selectResultVersion({...p,structures:[first,{...other,...patch}]});
    assert.equal(view.raw_results[0].structure_ref,null);
  }
  const legacy={...other,task_ids:[],calculation_id:"one"};
  const view=scope.selectResultVersion(scope.selectProjection({...p,structures:[legacy]},"alpha"));
  assert.equal(view.raw_results[0].structure_ref.ref_id,"other");
  assert.equal(row.structure_ref.ref_id,"other");
});

test("implicit result links require one unambiguous matching structure", () => {
  const a={structure_id:"a",task_ids:["a"]},b={structure_id:"b",task_ids:["b"]};
  const read=(...ids)=>scope.selectResultVersion({structures:[a,b],raw_results:[{source:"x",task_ids:["a"]}],
    energy_path:ids.map((id,i)=>({point_id:String(i),structure_ref:{ref_id:id},calculation_ref:{ref_id:"x"}}))}).raw_results[0].structure_ref;
  assert.equal(read("a").ref_id,"a");
  assert.equal(read("b"),undefined);
  assert.equal(read("a","b"),undefined);
  assert.equal(read("b","a"),undefined);
});
