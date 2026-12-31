const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const ts = require("typescript");

const source = fs.readFileSync(path.join(__dirname, "../src/task-presentation.ts"), "utf8");
const compiled = ts.transpileModule(source, { compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2020 } }).outputText;
const exportsObject = {};
vm.runInNewContext(compiled, { exports: exportsObject, Intl, Date });

test("MSD reviews distinguish compact summaries and verified lag windows", () => {
  const read = exportsObject.resultValues;
  const fit = {status:"estimated", candidate_diffusion_cm2_s:1e-5, slope:.006, slope_unit:"nm^2/ps",
    sample_count:8, fit_count:5, actual_fit_window:[1,5], source_sha256:"a".repeat(64), r_squared:1};
  const view = {energy_ev:-2, analysis_kind:"msd", msd_fit_status:"estimated", candidate_diffusion_cm2_s:1e-5};
  assert.match(read(view), /拟合.*未核实/);
  const display = d => read({...view,msd_fit_diagnostics:d});
  assert.match(display(fit), /候选 D .*cm²\/s.*1.*5 ps.*5\/8.*aaaaaa.*未评估/);
  for (const change of [{slope:9}, {r_squared:2}, {candidate_diffusion_cm2_s:999},
    {fit_count:3.5}, {actual_fit_window:[1,1]}, {status:"unavailable"}, {source_sha256:null}]) {
    const text = display({...fit,...change});
    assert.doesNotMatch(text,/候选 D /);
    assert.match(text,/-2 eV/);
  }
  assert.doesNotMatch(read({...view,msd_fit_status:"failed"}), /候选 D /);
});
const { formatStatus, formatLocalTime, formatResource, formatDuration, formatDiagnostic, operationFeedback, rawValue, taskActionReason } = exportsObject;

test("verified NEB directory samples keep image counters separate from convergence", () => {
  for (const spread of [false, true]) {
    const images = Array.from({length:8}, (_, index) => ({
      image_id: String(index + 1).padStart(2, "0"), started:true, abnormal:false,
      ionic_step:1, completed_ionic_steps:0, electronic_step:spread ? 3 + index % 2 : 2,
    }));
    const row = {job_id:"1",workdir:"/work",sampled_at:"2026-12-23T10:26:00+08:00",
      neb_progress:{scope:"directory_snapshot",image_sequence_verified:true,images}};
    const read = () => exportsObject.formatForceProgress({job_id:"1",scientific_progress:row});
    assert.match(read(), /NEB.*启动 8\/8.*异常 0.*离子步 1.*已完成离子步 0.*电子步/);
    assert.ok(read().includes(spread ? "电子步 3–4" : "电子步 2"));
    assert.doesNotMatch(read(), /收敛|达标|能垒/);
    images[7] = {image_id:"08",started:null,abnormal:null};
    row.stale = true;
    assert.match(read(), /历史.*启动 7\/8.*未核实 1.*电子步.*缺测 1/);
    assert.equal(exportsObject.formatForceProgress({job_id:"2",scientific_progress:row}), undefined);
  }
});

test("regional counts use measured active forces and strict threshold on complete frames", () => {
  const row = (ads, slab) => ({max_force_ev_per_ang: 3, active_max_force_ev_per_ang: .03,
    adsorbate_active_max_ev_per_ang: ads, substrate_active_max_ev_per_ang: slab});
  const frames = [row(0, .02), row(.01, .009), row(.04, .001), row(null, null),
    {...row(0, 0), force_mask_warning: "unverified"}, {...row(0, 0), complete: false}];
  assert.match(exportsObject.regionalForceCounts(frames, .01), /吸附物 1\/2.*基底 2\/3/);
  assert.doesNotMatch(exportsObject.regionalForceCounts([row(null, .01)], .01), /\/0/);
  assert.equal(exportsObject.regionalForceCounts(frames, 0), "");
  assert.equal(exportsObject.regionalForceCounts([{}], .01), "");
  assert.doesNotMatch(exportsObject.frameReading(row(.04, .01), []), /0\.04/);
});

test("incomplete or uncertain domain replies never show a successful operation", () => {
  for (const result of [{ status: "BLOCK" }, { status: "partial" }, { status: "uncertain" },
    { status: "denied" }, { status: "submitted", submission_uncertain: true },
    { status: "submitted", persistence_status: "failed" }]) {
    const feedback = operationFeedback("提交", {status: "completed", result});
    assert.equal(feedback.pending, false);
    assert.notEqual(feedback.severity, "success", JSON.stringify(result));
  }
  assert.equal(operationFeedback("提交", {status: "blocked"}).pending, false);
});

test("task and scheduler status labels remain concise Chinese while retaining raw details", () => {
  assert.equal(formatStatus("submitted"), "已提交");
  assert.equal(formatStatus("RUNNING"), "运行中");
  assert.equal(formatStatus("observing"), "监测中");
  assert.equal(formatStatus("paused_deadline"), "监控期限已到");
  assert.equal(formatStatus("Not provided"), "未提供");
  assert.doesNotMatch(formatStatus("CUSTOM_INTERNAL_STATE"), /CUSTOM_INTERNAL_STATE/);
  assert.equal(rawValue("CUSTOM_INTERNAL_STATE"), "CUSTOM_INTERNAL_STATE");
});

test("observed legacy jobs retain a clear identity warning without claiming the query returned no records", () => {
  const feedback = operationFeedback("查询状态", { status: "completed", result: { status: "unknown", blockers: ["scheduler_submission_identity_not_bound"] } });
  assert.equal(feedback.severity, "warning");
  assert.equal(feedback.pending, false);
  assert.match(feedback.text, /记录已读取.*归属待核对/);
  assert.doesNotMatch(feedback.text, /未取得有效状态|已完成/);
});

test("card timestamps follow the machine timezone and omit ISO offset, seconds and fractions", () => {
  const originalTimezone = process.env.TZ;
  process.env.TZ = "America/New_York";
  try {
    const displayed = formatLocalTime("2026-11-25T14:08:39.538640+00:00");
    assert.match(displayed, /0?9:08/);
    assert.doesNotMatch(displayed, /T14:08|:39|538640|\+00:00/);
    assert.equal(formatLocalTime(null), "未提供");
  } finally {
    if (originalTimezone === undefined) delete process.env.TZ;
    else process.env.TZ = originalTimezone;
  }
});

test("resource summaries describe values without displaying protocol keys or mutating observations", () => {
  const resources = { requested: { cpus: 8, nodes: 1, max_ntasks: 8, whole_node: false, max_walltime_minutes: 60 }, allocated: { cpus: 4, memory_mb: 4096 }, internal_dispatch_token: "hidden-in-normal-card" };
  const original = JSON.stringify(resources);
  const displayed = formatResource(resources);
  assert.match(displayed, /CPU 8/);
  assert.match(displayed, /CPU 4/);
  assert.match(displayed, /节点 1/);
  assert.match(displayed, /1 小时/);
  assert.match(displayed, /4[,.]?096 MB/);
  assert.doesNotMatch(displayed, /max_ntasks|whole_node|memory_mb|internal_dispatch_token|hidden-in-normal-card|[{}]/);
  assert.equal(JSON.stringify(resources), original);
  assert.equal(rawValue(resources), original);
  assert.equal(formatDuration("00:00:03"), "3 秒");
});

test("query diagnostics name failed sources and preserve the actual observation", () => {
  const errors = [{ source_id: "scontrol", failure_class: "timeout" }, { source_id: "sacct", failure_class: "timeout" }];
  assert.equal(formatDiagnostic(errors), "Slurm 实时查询：查询超时；Slurm 作业账单：查询超时");
  assert.equal(formatDiagnostic("scheduler_submission_identity_not_bound"), "尚未核实该作业与本次提交的身份对应关系");
  assert.equal(formatStatus("OUT_OF_MEMORY"), "内存不足");
  assert.equal(formatStatus("legacy_monitor_not_adopted"), "旧监控尚未接管");
});

test("completed operation transport does not turn unknown or blocked domain results into success", () => {
  const unknown = operationFeedback("查询状态", { status: "completed", result: { status: "unknown", blockers: ["slurm_monitor_sources_failed"], diagnostics: [{ source_id: "scontrol", failure_class: "timeout" }] } });
  assert.equal(unknown.pending, false);
  assert.equal(unknown.severity, "warning");
  assert.match(unknown.text, /未取得有效状态/);
  assert.match(unknown.text, /查询超时/);
  assert.doesNotMatch(unknown.text, /已完成/);
  const blocked = operationFeedback("回收", { status: "completed", result: { status: "blocked", blockers: ["scheduler_terminal_confirmation_required"] } });
  assert.equal(blocked.severity, "warning");
  assert.match(blocked.text, /暂未执行.*尚未确认作业结束/);
  const pending = operationFeedback("查询状态", { status: "running", observation_error: "connection_failed" });
  assert.equal(pending.pending, true);
  assert.match(pending.text, /进度读取暂时中断.*正在重试/);
});

test("disabled actions explain the current task's admission condition", () => {
  const task = { job_id: "44810", can_submit: false, available_actions: ["status", "logs"], action_reasons: { cancel: "作业身份尚未核实，当前仅可读取状态。" } };
  assert.equal(taskActionReason(task, "status"), "");
  assert.match(taskActionReason(task, "cancel"), /身份尚未核实/);
  assert.match(taskActionReason(task, "collect"), /尚未确认作业结束/);
  assert.match(taskActionReason(task, "prepare"), /已绑定作业/);
  assert.match(taskActionReason(task, "submit"), /有效检查/);
});

test("cancellation receipts distinguish pending scheduler effects, missing acknowledgements and skips", () => {
  for (const [status, wording] of [["cancel_unconfirmed", /待核对/], ["cancel_requested", /已受理.*查询状态/], ["skipped", /未发送/], ["planned", /未发送/]]) {
    const receipt = operationFeedback("取消作业", {status:"completed", result:{status}});
    assert.match(receipt.text, wording);
    assert.doesNotMatch(receipt.text, /已完成|已取消/);
    assert.equal(receipt.pending, false);
  }
});

test("CSV uses only a verified MSD candidate and preserves the actual lag window and source", () => {
  const fit={status:"estimated",profile_id:"md.msd.linear-fit-diagnostics.v1", qualification:"not_evaluated",
    slope:0.006,slope_unit:"nm^2/ps",candidate_diffusion_cm2_s:1e-5, sample_count:7, fit_count:4,
    actual_fit_window:[1235,1238],source_sha256:"a".repeat(64)};
  const obs={analysis_kind:"msd",msd_fit_status:"estimated",msd_fit_diagnostics:fit,candidate_diffusion_cm2_s:1e-5};
  const task={task_id:"lag",engine:"md",analysis_id:"analysis",calculation_id:"calc",
    output_identity:{"lag.xvg":{sha256:fit.source_sha256}},review:{analysis_id:"analysis",observations:obs}};
  assert.ok(exportsObject.hasAnalysisValues(task));
  const csv=exportsObject.comparisonCsv("project",[task]);
  assert.match(csv,/候选 D \(cm²\/s\).*实际拟合滞后起点 \(ps\).*实际拟合滞后终点 \(ps\)/);
  assert.match(csv,/0\.00001,1235,1238,4,7,"a{64}".*科学资格未评估/);
  const metric = () => exportsObject.metricComparison([task], "candidate_diffusion_cm2_s");
  const compact = exportsObject.metricCsv("project", metric());
  assert.match(compact,/候选 D \(cm²\/s\)/);
  assert.match(compact,/0\.00001,.*1235–1238 ps.*4\/7.*科学资格未评估.*a{64}/);
  for (const change of [{slope:1}, {source_sha256:"f".repeat(64)}, {actual_fit_window:[1,0]},
    {qualification:"accepted"}, {profile_id:null}]) {
    obs.msd_fit_diagnostics={...fit,...change};
    assert.ok(!exportsObject.hasAnalysisValues(task));
    assert.equal(metric(),undefined);
    assert.doesNotMatch(exportsObject.comparisonCsv("project",[task]).split("\r\n")[1],/候选 D|0\.00001/);
  }
});
