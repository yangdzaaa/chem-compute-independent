/** User-facing formatting for task cards.
 *
 * This module deliberately only formats values for display.  It does not
 * change scheduler observations, task state, or the resource protocol.
 */

export const MISSING_LABEL = "未提供";

const findings: Record<string, string> = {
  reconcile: "提交待核对", partial_collection: "回收不完整", species_changed: "物种变化",
  distance_outside: "末帧距离越界", distance_excursion: "曾有距离越界", incomplete_trajectory: "轨迹缺测",
  electronic_failure: "末帧 SCF 失败", earlier_scf_failures: "曾有 SCF 失败", scf_unconfirmed: "SCF 未确认",
  moment_sign_change: "投影磁矩变号", incomplete_endpoint: "末帧未确认",
  termination_incomplete: "未确认正常结束", check_blocked: "检查受阻", imaginary_modes: "存在虚频",
  dos_unavailable: "态密度数据不可用", sampling_review: "采样待复核",
  not_converged: "未收敛", convergence_unverified: "收敛未确认", runtime_error: "运行异常",
  output_incomplete: "输出不完整", alignment_unverified: "输出对应关系未确认", kpoints_mismatch: "K 点不匹配",
  assessed: "评估通过", parsed_only: "已解析", no_bound_analysis: "暂无绑定分析",
};

export function reviewNotes(review?: Record<string, any>): string {
  const labels = Object.entries(review?.labels || {}).map(([key, value]) => key + "=" + value);
  const flags = (review?.findings || []).map((key: string) => Object.hasOwnProperty.call(findings, key) ? findings[key] : key);
  return [...labels, ...flags, ...(review?.blocked_checks || []), review?.source_issue].filter(Boolean).join(" · ");
}

/** Negative evidence only: a scheduler exit is not scientific acceptance. */
export function analysisAlert(task: Record<string, any>): string {
  const review = task.review;
  if (!review) return "";
  const flags = (review.findings || []).filter((key: string) => [
    "not_converged", "convergence_unverified", "electronic_failure", "scf_unconfirmed",
    "termination_incomplete", "check_blocked", "runtime_error", "output_incomplete",
  ].includes(key));
  return reviewNotes({ findings: flags, source_issue: review.source_issue });
}

const endpointLabels = new Map(Object.entries({
  intact:"已声明的结构检查通过", not_evaluated:"物种未确认", desorbed:"脱附候选",
  coordination_migration:"配位迁移", dissociation:"解离候选", hydrogen_transfer:"迁氢候选",
  hydrogen_owner_mismatch:"氢归属不符", bond_formed:"成键候选", connectivity_change:"连接变化",
  no_declared_species_checks:"未声明物种检查", hydrogen_owner_ambiguous:"氢归属不明确",
  surface_contact_mapping_missing:"缺表面接触映射", surface_contact_not_declared:"未声明表面接触",
  surface_site_reference_missing:"缺位点参照", incomplete_adsorbate_checks:"吸附物检查不完整",
  frozen_parent_mapping_missing:"缺母结构映射", frozen_parent_reference_missing:"缺母结构参照",
  hydrogen_owner_acquired:"新增氢归属", bond_out_of_range:"键长越界",
  incompatible_geometry:"结构无法对应", evidence_mismatch:"证据与当前任务未核对",
}));

/** Project-bound endpoint checks describe geometry, not a reaction path or a Gibbs energy. */
export function snapshotOnly(task: Record<string, any>): boolean {
  return task.endpoint_review?.source_scope === "local_snapshot" &&
    !task.job_id && !task.job_ids?.length && !task.local_run_id;
}

export function taskEngine(task: Record<string, any>): string {
  return task.engine || (snapshotOnly(task) ? "VASP" : "");
}

export function formatEndpointReview(task: Record<string, any>, compact = false): string {
  const row = task.endpoint_review;
  if (!row) return "";
  const state = (value: unknown) => value === true ? "已收敛" : value === false ? "未通过" : "未确认";
  const names = [row.classification, ...(row.changes || []), ...(row.evidence_gaps || [])].filter(Boolean);
  const parts = ["末态 " + [...new Set(names)].map(code => endpointLabels.get(code) || code).join("、"),
    "电子" + state(row.electronic), row.stage === "static" ? "静态单点" : "离子" + state(row.ionic)];
  if (row.source_scope === "local_snapshot") parts.push(compact ? "文件快照" : "文件快照（未绑定回收记录）");
  if (!compact && Number.isFinite(row.energy_sigma0_ev)) parts.push("记录 E(σ→0) " + row.energy_sigma0_ev + " eV" +
    (row.stage === "frequency" ? "（频率任务，非静态能）" : ""));
  if (!compact && row.reusable_as_new_structure === true) parts.push("结构可复用");
  parts.push(row.original_species_metric_eligible === true && Number.isFinite(row.original_species_energy_ev)
    ? "原物种电子能 " + row.original_species_energy_ev + " eV" : "原物种指标不可用");
  const force = !compact && row.assessment_force && forceReading(row.assessment_force);
  if (force) parts.push("末态评估 · " + force);
  return parts.join(" · ");
}

function magnitude(value: unknown): value is number {
  return typeof value === "number" && Number.isFinite(value) && value >= 0;
}

function validMask(row: Record<string, any>): boolean {
  return !row.force_mask_warning && row.force_scope !== "summary_only" && row.active_force_available !== false &&
    [row.active_degrees_of_freedom, row.active_atom_count].every(n => n == null || (Number.isInteger(n) && n > 0));
}

export function activeReading(row: Record<string, any> = {}): number | undefined {
  const raw = row.max_force_ev_per_ang, active = row.active_max_force_ev_per_ang;
  if (!validMask(row) || !magnitude(active)) return;
  if (raw != null && (!magnitude(raw) || active - raw > Math.max(1e-14, raw * 1e-12))) return;
  return active;
}

function agrees(a: number, b: number): boolean {
  return magnitude(a) && magnitude(b) && Math.abs(a - b) <= Math.max(a, b) * 1e-12;
}

function consistentFit(obs: Record<string, any>): Record<string, any> | undefined {
  const d = obs.msd_fit_diagnostics;
  const value = obs.candidate_diffusion_cm2_s ?? d?.candidate_diffusion_cm2_s;
  if (!d || !magnitude(value) || (obs.msd_fit_status && obs.msd_fit_status !== "estimated")) return;
  const window = d.actual_fit_window;
  if (d.status !== "estimated" || d.slope_unit !== "nm^2/ps" || !magnitude(d.slope) ||
      !agrees(d.candidate_diffusion_cm2_s, value) || !agrees(d.slope / 6 * .01, value) ||
      !Number.isSafeInteger(d.fit_count) || !Number.isSafeInteger(d.sample_count) ||
      d.fit_count < 3 || d.fit_count > d.sample_count || d.sample_count > 250000 ||
      (d.r_squared != null && (!magnitude(d.r_squared) || d.r_squared > 1)) ||
      !Array.isArray(window) || window.length !== 2 || !window.every(magnitude) || window[0] >= window[1] ||
      typeof d.source_sha256 !== "string" || !/^[a-f0-9]{64}$/.test(d.source_sha256)) return;
  return d;
}

function exportFit(task: Record<string, any>): Record<string, any> | undefined {
  const obs = task.review.observations;
  if (obs.analysis_kind !== "msd" || obs.msd_fit_status !== "estimated") return;
  const d = consistentFit(obs);
  if (d?.profile_id !== "md.msd.linear-fit-diagnostics.v1" || d.qualification !== "not_evaluated") return;
  const sources = Object.keys(task.output_identity || {}).filter(name => /\.xvg$/i.test(name));
  if (sources.length === 1 && task.output_identity[sources[0]]?.sha256 === d.source_sha256) return d;
}

function diffusionReading(obs: Record<string, any>): string {
  const d = obs.msd_fit_diagnostics;
  const value = obs.candidate_diffusion_cm2_s ?? d?.candidate_diffusion_cm2_s;
  if (value == null) return "";
  const missing = "扩散拟合证据未核实，请查原始曲线";
  if (!magnitude(value) || (obs.msd_fit_status && obs.msd_fit_status !== "estimated")) return missing;
  const label = "候选 D " + measurement(value) + " cm²/s";
  if (!d) {
    if (obs.analysis_kind === "msd" || obs.msd_fit_status) return missing;
    return label + "（记录值，拟合区间与来源未核实）";
  }
  if (!consistentFit(obs)) return missing;
  const window = d.actual_fit_window;
  return label + " · 实际滞后 " + measurement(window[0]) + "–" + measurement(window[1]) +
    " ps · 选中 " + d.fit_count + "/" + d.sample_count + " 点 · SHA-256 " +
    d.source_sha256.slice(0,12) + " · 科学资格未评估";
}

export function resultValues(obs: Record<string, any>): string {
  const parts: string[] = [];
  if (Number.isFinite(obs.energy_ev)) parts.push("记录能量 " + obs.energy_ev + " eV");
  if (magnitude(obs.max_force_ev_per_ang)) parts.push("全部最大力 " + measurement(obs.max_force_ev_per_ang) + " eV/Å");
  const target = obs.force_threshold_ev_per_ang, ratio = obs.active_force_to_target_ratio, active = activeReading(obs);
  if (active !== undefined) parts.push("活动最大力 " + measurement(active) + " eV/Å");
  if (magnitude(target) && target > 0 && obs.force_criterion_status !== "not_applicable") {
    parts.push("力阈值 " + measurement(obs.force_threshold_ev_per_ang) + " eV/Å");
    if (magnitude(ratio) && validMask(obs) && (!("active_max_force_ev_per_ang" in obs) ||
        (active !== undefined && agrees(active / target, ratio))))
      parts.push("活动力为阈值的 " + measurement(ratio) + " 倍");
  }
  const states: Record<string, string> = {converged:"已收敛", not_converged:"未收敛", unknown:"未确认",
    partial:"部分可用", unavailable:"不可用", estimated:"已估计", insufficient:"数据不足"};
  for (const [prefix, label] of [["convergence", "收敛"], ["sampling", "采样"], ["msd_fit", "MSD 拟合"]]) {
    const status = obs[prefix + "_status"], reason = obs[prefix + "_reason"];
    if (status) parts.push(label + " " + (Object.hasOwnProperty.call(states, status) ? states[status] : status) +
      (reason ? "（" + reason + "）" : ""));
  }
  if (Number.isFinite(obs.energy_hartree))
    parts.push((obs.energy_label || "记录能量") + " " + obs.energy_hartree + " Eh");
  if (Number.isFinite(obs.last_scf_energy_hartree))
    parts.push("末次 SCF " + obs.last_scf_energy_hartree + " Eh");
  if (obs.energy_scope) parts.push("范围 " + obs.energy_scope);
  if (Number.isFinite(obs.sum_electronic_thermal_gibbs_hartree))
    parts.push("记录 G " + obs.sum_electronic_thermal_gibbs_hartree + " Eh（" + measurement(obs.temperature_kelvin) +
      " K，" + measurement(obs.pressure_atm) + " atm）" +
      (Number.isFinite(obs.temperature_kelvin) && Number.isFinite(obs.pressure_atm) ? "" : " · 热力学条件缺失"));
  if (Number.isFinite(obs.frequency_count)) parts.push("频率数 " + obs.frequency_count);
  if (Number.isFinite(obs.imaginary_frequency_count) && obs.frequency_count !== 0)
    parts.push("虚频数 " + obs.imaginary_frequency_count);
  const diffusion = diffusionReading(obs);
  if (diffusion) parts.push(diffusion);
  return parts.join(" · ");
}

// Use the same bound, compact observations as the comparison table. Keep
// unlike energy definitions in separate columns and never fill gaps with zero.
const comparisonFields: [string, string][] = [
  ["能量 (eV)", "energy_ev"], ["记录能量 (Eh)", "energy_hartree"],
  ["末次 SCF (Eh)", "last_scf_energy_hartree"], ["记录 G (Eh)", "sum_electronic_thermal_gibbs_hartree"],
  ["温度 (K)", "temperature_kelvin"], ["压力 (atm)", "pressure_atm"],
  ["频率数", "frequency_count"], ["虚频数", "imaginary_frequency_count"],
  ["全部最大力 (eV/Å)", "max_force_ev_per_ang"], ["活动最大力 (eV/Å)", "active_max_force_ev_per_ang"],
  ["完整帧", "complete_steps"], ["SCF 失败帧", "nonconverged_steps"], ["SCF 未确认帧", "unknown_scf_steps"],
];

function comparisonNumber(obs: Record<string, any>, name: string): number | undefined {
  const value = obs[name];
  if (name === "active_max_force_ev_per_ang") return activeReading(obs);
  if (name === "max_force_ev_per_ang" && !magnitude(value)) return;
  if (name === "imaginary_frequency_count" && obs.frequency_count === 0) return;
  return Number.isFinite(value) ? value : undefined;
}

export function hasAnalysisValues(task: Record<string, any>): boolean {
  const review = task.review;
  if (!task.analysis_id || !task.calculation_id || task.analysis_id !== review?.analysis_id || !review.observations ||
      review.source_issue || task.stale || task.submission_uncertain || task.pending_operations?.analyze ||
      review.findings?.includes("no_bound_analysis")) return false;
  return !!exportFit(task) || comparisonFields.some(([, key]) => comparisonNumber(review.observations, key) !== undefined);
}

function csvCell(value: unknown): string {
  if (typeof value === "number" && Number.isFinite(value)) return String(value);
  const text = String(value ?? "").replace(/[\u0000-\u001f\u007f]/g, " ");
  // CSV quoting alone does not prevent formulas in spreadsheet applications.
  const safe = /^[\s\p{Cf}]*[=+@＝＋－＠-]/u.test(text) ? "'" + text : text;
  return '"' + safe.replace(/"/g, '""') + '"';
}

const diffusionMetric = "candidate_diffusion_cm2_s";
const metrics: [string, string][] = [...comparisonFields, ["候选 D (cm²/s)", diffusionMetric]];

function metricValue(task: Record<string, any>, key: string): number | undefined {
  if (key === diffusionMetric) return exportFit(task)?.candidate_diffusion_cm2_s;
  return comparisonNumber(task.review.observations, key);
}

export function metricOptions(tasks: Record<string, any>[]) {
  return metrics.map(([label, key]) => ({
    label, key, count: tasks.filter(t => metricValue(t, key) !== undefined).length
  })).filter(item => item.count);
}

// Context is descriptive, never evidence that two methods/constraints are equivalent.
function metricContext(task: Record<string, any>, key: string): string {
  const obs = task.review.observations;
  const scope = obs.energy_scope || "能量范围未记录";
  if (key === "energy_hartree") return (obs.energy_label || "能量定义未记录") + " · " + scope;
  if (key === "last_scf_energy_hartree") return "末次 SCF · " + scope;
  if (key === "sum_electronic_thermal_gibbs_hartree") {
    const t = obs.temperature_kelvin, p = obs.pressure_atm;
    return [Number.isFinite(t) ? t + " K" : "缺温度", Number.isFinite(p) ? p + " atm" : "缺压力", scope].join(" · ");
  }
  if (key === diffusionMetric) {
    const fit = exportFit(task)!;
    return "实际滞后 " + fit.actual_fit_window.join("–") + " ps · 拟合 " + fit.fit_count + "/" + fit.sample_count +
      " 点 · 科学资格未评估";
  }
  if (key === "active_max_force_ev_per_ang")
    return "活动自由度 " + (obs.active_degrees_of_freedom ?? "未记录") + " · 请核对约束";
  return [task.review.task_family, obs.analysis_kind].filter(Boolean).join(" · ") || "计算类型未记录";
}

export function metricComparison(tasks: Record<string, any>[], key: string) {
  const label = metrics.find(([, field]) => key === field)?.[0];
  if (!label || !tasks.length || !tasks.every(hasAnalysisValues)) return;
  const rows = tasks.map(task => {
    const value = metricValue(task, key);
    const context = value === undefined ? "缺测或不适用" : metricContext(task, key);
    return {task, value, context, engine: taskEngine(task),
      notes: reviewNotes(task.review)};
  });
  const measured = rows.filter(row => row.value !== undefined);
  if (!measured.length) return;
  const different = new Set(measured.map(row => JSON.stringify([row.engine, row.context]))).size > 1;
  const notice = (different ? "引擎或记录口径不一致，不能直接比较。" : "同单位不代表方法、约束或条件相同。") +
    "仅列已记录原值，不排名，未重读源文件。";
  return {label, rows, notice, key};
}

export function metricCsv(project: string, result: NonNullable<ReturnType<typeof metricComparison>>): string {
  const fit = result.key === diffusionMetric;
  const headers = ["项目 ID", "任务 ID", "引擎", "计算 ID", "分析 ID", result.label, "记录口径",
    ...(fit ? ["XVG SHA-256"] : []), "标签与复核项", "说明"];
  const rows = result.rows.map(({task, value, context, notes, engine}) =>
    [project, task.task_id, engine, task.calculation_id, task.analysis_id, value, context,
      ...(fit ? [exportFit(task)?.source_sha256] : []), notes, result.notice]);
  return "\ufeff" + [headers, ...rows].map(row => row.map(csvCell).join(",")).join("\r\n") + "\r\n";
}

export const comparisonNotice = "仅导出已记录的分析值，未重读文件。空白表示缺测或不适用。不同方法、约束、能量定义或热力学条件不能直接比较。";

export function comparisonCsv(project: string, tasks: Record<string, any>[]): string {
  const headers = ["项目 ID", "任务 ID", "引擎", "计算 ID", "分析 ID", "能量定义", "能量范围",
    ...comparisonFields.map(([label]) => label), "候选 D (cm²/s)", "实际拟合滞后起点 (ps)", "实际拟合滞后终点 (ps)",
    "拟合点数", "总样本数", "XVG SHA-256", "记录摘要", "标签与复核项", "说明"];
  const rows = tasks.map(task => {
    const obs = task.review.observations, fit = exportFit(task);
    const unbound = !fit && (obs.candidate_diffusion_cm2_s ?? obs.msd_fit_diagnostics?.candidate_diffusion_cm2_s) != null;
    const summary = resultValues(unbound ? {...obs, msd_fit_status: "unavailable"} : obs);
    return [project, task.task_id, taskEngine(task), task.calculation_id, task.analysis_id, obs.energy_label, obs.energy_scope,
      ...comparisonFields.map(([, key]) => comparisonNumber(obs, key)),
      fit?.candidate_diffusion_cm2_s, fit?.actual_fit_window[0], fit?.actual_fit_window[1],
      fit?.fit_count, fit?.sample_count, fit?.source_sha256, summary,
      [reviewNotes(task.review), formatEndpointReview(task, true)].filter(Boolean).join(" · "), comparisonNotice];
  });
  return "\ufeff" + [headers, ...rows].map(row => row.map(csvCell).join(",")).join("\r\n") + "\r\n";
}

export function measurement(value: unknown): string {
  return typeof value === "number" && Number.isFinite(value) ? String(Number(value.toPrecision(6))) : "—";
}

function distanceIssue(rule: Record<string, any>, distance: number): string {
  if (!Number.isFinite(distance) || distance < 0) return "缺测或无效";
  if (!Number.isFinite(rule.min_ang) || !Number.isFinite(rule.max_ang) || rule.min_ang > rule.max_ang)
    return "范围未确认";
  return distance < rule.min_ang || distance > rule.max_ang ? "越界" : "";
}

export function frameFlagged(frame: Record<string, any>, rules: Record<string, any>[]): boolean {
  return frame.scf_converged !== true || Boolean(frame.projected_x_sign_changes_1based?.length) ||
    rules.some((rule, i) => distanceIssue(rule, frame.bond_distances_ang?.[i]));
}

function regionalForce(frame: Record<string, any>, region: string): number | undefined {
  if (!validMask(frame) || frame.complete === false) return;
  const value = frame[region + "_active_max_ev_per_ang"];
  const maximum = activeReading(frame);
  if (!magnitude(value) || (frame.active_max_force_ev_per_ang != null && maximum == null)) return;
  const limit = maximum ?? frame.max_force_ev_per_ang;
  if (limit != null && (!magnitude(limit) || (value > limit && !agrees(value, limit)))) return;
  return value;
}

export function regionalForceCounts(frames: Record<string, any>[], threshold: number): string {
  if (!magnitude(threshold) || !threshold) return "";
  const counts = [["adsorbate", "吸附物"], ["substrate", "基底"]].flatMap(([region, label]) => {
    const values = frames.map(frame => regionalForce(frame, region)).filter((value): value is number => value !== undefined);
    return values.length ? [label + " " + values.filter(value => value < threshold).length + "/" + values.length] : [];
  });
  return counts.length ? "活动力 < " + measurement(threshold) + " eV/Å（达标 / 有读数的完整帧） · " + counts.join(" · ") : "";
}

export function frameReading(frame: Record<string, any>, rules: Record<string, any>[]): string {
  const scf = frame.scf_converged === false ? "失败" : frame.scf_converged === true ? "收敛" : "未确认";
  const force = (key: string) => {
    const value = key ? activeReading(frame) : frame.max_force_ev_per_ang;
    const atom = frame[key + "max_force_atom_1based"];
    return magnitude(value) ? measurement(value) + " eV/Å（原子 " +
      (Number.isInteger(atom) && atom > 0 ? atom : "—") + "）" : "—";
  };
  const lines = [
    "离子步 " + measurement(frame.ionic_iteration) + " · SCF " + scf + " · 迭代 " + measurement(frame.scf_iterations) + " 次",
    "活动最大力 " + force("active_") + " · 全部最大力 " + force(""),
    "最大位移 " + measurement(frame.max_displacement_ang) + " Å · 能量变化 " + measurement(frame.energy_change_ev) + " eV",
  ];
  rules.forEach((rule, i) => {
    const d = frame.bond_distances_ang?.[i];
    lines.push("原子 " + rule.i_1based + "–" + rule.j_1based + " 距离 " + measurement(d) +
      " Å（" + measurement(rule.min_ang) + "–" + measurement(rule.max_ang) + " Å）" + distanceIssue(rule, d));
  });
  if (Number.isFinite(frame.fixed_raw_max_ev_per_ang))
    lines.push("固定原子原始最大力 " + measurement(frame.fixed_raw_max_ev_per_ang) + " eV/Å");
  if ("adsorbate_active_max_ev_per_ang" in frame || "substrate_active_max_ev_per_ang" in frame)
    lines.push("活动最大力（吸附物 / 基底） " + measurement(regionalForce(frame, "adsorbate")) +
      " / " + measurement(regionalForce(frame, "substrate")) + " eV/Å");
  if ("adsorbate_max_displacement_ang" in frame || "substrate_max_displacement_ang" in frame)
    lines.push("最大位移（吸附物 / 基底） " + measurement(frame.adsorbate_max_displacement_ang) +
      " / " + measurement(frame.substrate_max_displacement_ang) + " Å");
  if (Number.isFinite(frame.adsorbate_normal_force_ev_per_ang))
    lines.push("吸附物法向合力 " + measurement(frame.adsorbate_normal_force_ev_per_ang) + " eV/Å");
  if (Number.isFinite(frame.free_energy_ev)) lines.push("本帧 TOTEN " + frame.free_energy_ev + " eV");
  if (Array.isArray(frame.projected_x_sign_changes_1based) && frame.projected_x_sign_changes_1based.length)
    lines.push("投影磁矩 x 分量变号 · 原子 " + frame.projected_x_sign_changes_1based.join("、"));
  return lines.join("\n");
}

const STATUS_LABELS: Record<string, string> = {
  planned: "已规划",
  draft: "草稿",
  preparing: "准备中",
  prepared: "已准备",
  checked: "已检查",
  checking: "检查中",
  passed: "通过",
  ready: "已就绪",
  configuration_required: "需要配置",
  configuring: "配置中",
  submitted: "已提交",
  submitting: "提交中",
  pending: "排队中",
  queued: "排队中",
  queue: "排队中",
  pd: "排队中",
  cf: "配置中",
  running: "运行中",
  starting: "启动中",
  terminal_observed: "已确认运行结束",
  active: "运行中",
  r: "运行中",
  completing: "收尾中",
  cg: "收尾中",
  cd: "已完成",
  collecting: "回收中",
  collected: "已回收",
  analyzing: "分析中",
  analyzed: "已分析",
  completed: "已完成",
  complete: "已完成",
  success: "已完成",
  succeeded: "已完成",
  done: "已完成",
  failed: "失败",
  failure: "失败",
  f: "失败",
  timeout: "超时",
  to: "超时",
  out_of_memory: "内存不足",
  oom: "内存不足",
  node_fail: "节点失败",
  nf: "节点失败",
  boot_fail: "启动失败",
  bf: "启动失败",
  cancelled: "已取消",
  canceled: "已取消",
  ca: "已取消",
  deadline: "超过截止时间",
  dl: "超过截止时间",
  preempted: "资源被抢占",
  pr: "资源被抢占",
  requeued: "已重新排队",
  rq: "已重新排队",
  requeue_fed: "已重新排队",
  rf: "已重新排队",
  requeue_hold: "重新排队后暂停",
  rh: "重新排队后暂停",
  resizing: "调整资源中",
  rs: "调整资源中",
  revoked: "作业分配已撤回",
  rv: "作业分配已撤回",
  signaling: "正在发送信号",
  si: "正在发送信号",
  special_exit: "等待处理特殊退出",
  se: "等待处理特殊退出",
  stage_out: "正在传出数据",
  so: "正在传出数据",
  suspended: "已暂停",
  s: "已暂停",
  st: "已停止",
  uncertain: "状态待核对",
  blocked: "受阻",
  attention: "需处理",
  needs_attention: "需处理",
  stale: "观察已过期",
  unknown: "状态未知",
  not_checked: "未检查",
  stale_check: "检查已过期",
  not_parsed: "未解析",
  parsed: "已解析",
  not_qualified: "尚未具备科学资格",
  not_evaluated: "尚未评估",
  engineering_validation: "仅工程验证",
  engineering_validation_only: "仅工程验证",
  fixture_validated_only: "仅样例验证",
  caller_and_engine_gates_required: "待科学检查",
  qualified: "已通过科学资格检查",
  scientifically_qualified: "已通过科学资格检查",
  scientific_qualification_passed: "已通过科学资格检查",
  stopped: "已停止",
  idle: "空闲",
  monitoring: "监测中",
  expired: "已过期",
  accepted: "已接收",
  observing: "监测中",
  legacy_monitor_not_adopted: "旧监控尚未接管",
  paused_deadline: "监控期限已到",
  external_worker_active: "已有监控进程正在运行",
};

const DIAGNOSTIC_LABELS: Record<string, string> = {
  collection_selection_required: "请选择文件，或移除 artifact_names 参数后按默认范围回收",
  checked_version_changed: "检查版本已变化，请刷新并确认最新输入和资源后重新预览",
  recovery_parent_changed: "父计算已变化，请刷新并重新选择恢复来源",
  scheduler_time_limit: "作业达到时限",
  scheduler_node_failure: "节点故障",
  scheduler_boot_failure: "节点启动失败",
  scheduler_out_of_memory: "作业内存不足",
  scheduler_cancelled: "作业已取消",
  scheduler_preempted: "作业被抢占",
  vaspkit_recovery_local_adapter_unavailable: "当前工作台未配置 VASPKIT 约束适配器。请在已配置 VASPKIT 的统一 MCP 中用 chem_compute_project_recover 恢复，保留原约束参数",
  selective_dynamics_policy_invalid: "约束策略格式不正确，请核对 selective_dynamics_policy",
  vaspkit_recovery_requires_vasp_final_geometry_and_relaxation_overrides: "重新生成约束需要 VASP 已回收的最终结构和弛豫参数 incar_overrides",
  log_tail_response_invalid: "远端日志返回格式不符合预期，未取得日志内容",
  timeout: "查询超时",
  completed_exit_not_zero: "已完成标记与非零退出码冲突",
  completed_exit_unverified: "已完成标记缺少有效退出码",
  timed_out: "查询超时",
  remote_timeout: "远端查询超时",
  slurm_monitor_sources_failed: "Slurm 查询来源均未返回有效结果",
  scheduler_query_failed: "调度器查询失败",
  scheduler_submission_identity_not_bound: "尚未核实该作业与本次提交的身份对应关系",
  scheduler_job_identity_mismatch: "查询到的作业身份与本次计算不一致",
  scheduler_terminal_confirmation_required: "尚未确认作业结束，请先查询状态",
  indexed_scheduler_job_required: "尚无已登记的调度器作业号",
  existing_monitor_registration_requires_explicit_status_read: "旧监控记录尚未接管，请查询当前状态",
  legacy_monitor_not_adopted: "旧监控记录尚未接管，请查询当前状态",
  monitor_deadline_reached: "本轮监控期限已到，请查询当前状态",
  operation_queue_full: "服务正在处理其他操作，请稍后重试",
  connection_failed: "连接失败",
  ssh_failed: "SSH 连接失败",
  failed: "查询失败",
  unknown: "未取得有效状态",
};

/** Explain query failures without replacing missing scientific values. */
export function formatDiagnostic(value: unknown): string {
  if (absent(value)) return MISSING_LABEL;
  if (typeof value === "string") return DIAGNOSTIC_LABELS[key(value)] || (/timeout|timed out|TimeoutExpired/i.test(value) ? "查询超时" : value);
  if (Array.isArray(value)) return [...new Set(value.map(formatDiagnostic).filter(item => item !== MISSING_LABEL))].join("；") || MISSING_LABEL;
  if (typeof value === "object") {
    const record = value as Record<string, unknown>;
    const sources = ["scontrol", "sacct"].filter(source => record[source] !== undefined).map(source => `${formatSource(source)}：${formatDiagnostic(record[source])}`);
    if (sources.length) return sources.join("；");
    const parts = ["message", "summary", "failure_class", "code", "reason", "error", "blockers", "errors", "sources", "query_errors"].filter(name => record[name] !== undefined).map(name => formatDiagnostic(record[name])).filter(item => item !== MISSING_LABEL);
    const description = [...new Set(parts)].join("；") || "已保留查询诊断，展开技术详情查看";
    return record.source_id ? `${formatSource(record.source_id)}：${description}` : description;
  }
  return String(value);
}

/** Existing backend action admission, expressed at the action's location. */
export function taskActionReason(task: Record<string, any>, action: string): string {
  if (action === "collect" || action === "recover") {
    const reason = jobGroup(task)?.reason;
    if (reason) return reason;
  }
  const explicit = task.action_reasons?.[action];
  if (explicit) return formatDiagnostic(explicit);
  if (action === "submit" && task.submission_uncertain) return "提交结果待确认，请先核对原提交。";
  if (action === "submit" && task.can_submit !== true) return "需要先对当前已保存输入完成有效检查。";
  if (!Array.isArray(task.available_actions) || task.available_actions.includes(action)) return "";
  if (action === "prepare" && (task.job_id || task.job_ids?.length)) return "该任务已绑定作业；重算请使用“恢复 / 下一轮”。";
  if (action === "collect" || action === "recover") return "尚未确认作业结束，请先查询状态。";
  if (action === "analyze") return "尚无可分析的已回收产物。";
  if (action === "reconcile") return "此操作仅用于核对提交结果不确定的任务。";
  return "该任务当前不提供此操作。";
}

export interface OperationFeedback { text: string; severity: "pending" | "success" | "warning" | "error"; pending: boolean }

/** A completed HTTP worker can still contain a blocked or unknown domain result. */
export function operationFeedback(label: string, envelope: Record<string, any>): OperationFeedback {
  const status = String(envelope.status || "accepted").toLowerCase();
  const result = envelope.result && typeof envelope.result === "object" ? envelope.result : {};
  if (["accepted", "queued", "pending", "running"].includes(status)) return { text: envelope.observation_error ? `${label}：进度读取暂时中断，正在重试。${formatDiagnostic(envelope.observation_error)}。服务端操作仍可能继续，请勿重复发起。` : `${label}：${status === "accepted" ? "服务已接收，正在处理…" : "正在处理…"}`, severity: "pending", pending: true };
  const outcome = String(result.status || status).toLowerCase();
  const reason = formatDiagnostic([envelope.error, result.blockers, result.error, result.diagnostics, result.scheduler?.errors]);
  if (label === "检查并准备任务" && (status === "uncertain" || result.persistence_status === "failed"))
    return { text: "准备回执待核对。请刷新“最近准备记录”，勿重复创建。", severity: "warning", pending: false };
  if (label === "恢复 / 下一轮" && (status === "uncertain" || result.persistence_status === "failed")) {
    return { text: "恢复结果待核对。请刷新任务，查看是否已生成下一轮，勿重复创建。", severity: "warning", pending: false };
  }
  if (outcome === "cancel_unconfirmed" || (label === "取消作业" &&
      (status === "uncertain" || result.persistence_status === "failed"))) {
    return { text: "取消作业：结果待核对。请先查询状态，勿重复取消。", severity: "warning", pending: false };
  }
  if (status === "completed" && outcome === "cancel_requested") {
    return { text: "取消申请已受理，尚未确认作业结束。请查询状态。", severity: "warning", pending: false };
  }
  if (label === "取消作业" && ["skipped", "planned"].includes(outcome)) {
    return { text: "未发送取消请求。" + (reason === MISSING_LABEL ? "" : reason), severity: "warning", pending: false };
  }
  if (result.submission_uncertain || result.persistence_status === "failed" || result.next_action === "reconcile" ||
      ["uncertain", "submission_unknown"].some(value => status === value || outcome === value)) {
    return { text: `${label}：结果待核对。请先核对作业记录，避免重复提交。`, severity: "warning", pending: false };
  }
  if (outcome === "partial" || status === "partial") {
    return { text: `${label}：仅部分完成，请查看技术详情。`, severity: "warning", pending: false };
  }
  if (status !== "completed" || ["block", "blocked", "denied", "invalid", "unknown", "error", "failed", "timeout"].includes(outcome)) {
    const identityPending = outcome === "unknown" && Array.isArray(result.blockers) && result.blockers.some((code: string) => ["scheduler_submission_identity_not_bound", "scheduler_job_identity_mismatch"].includes(code));
    const blocked = ["blocked", "block", "denied"].includes(outcome);
    const state = identityPending ? "调度器记录已读取，作业归属待核对" : outcome === "unknown" ? "未取得有效状态" : blocked ? "暂未执行" : status === "cancelled" ? "已取消" : "失败";
    return { text: `${label}：${state}${reason !== MISSING_LABEL ? `。${reason}` : "。请查看查询诊断或技术详情。"}`, severity: blocked || outcome === "unknown" ? "warning" : "error", pending: false };
  }
  if (label === "检查已保存输入" && outcome === "planned") {
    const blocked = formatDiagnostic([result.blockers, result.configuration_blockers]);
    const note = "只读检查完成，未更新提交版本。";
    return blocked === MISSING_LABEL ? { text: note, severity: "success", pending: false }
      : { text: note + "仍需处理：" + blocked, severity: "warning", pending: false };
  }
  if (label === "回收" && outcome === "planned")
    return { text: "仅预览回收范围，未传输文件。", severity: "success", pending: false };
  if (label === "回收" && Array.isArray(result.selected_artifacts)) {
    const names: string[] = result.selected_artifacts;
    const count = names.filter(name => Object.prototype.hasOwnProperty.call(result.output_identity || {}, name)).length;
    return { text: "回收：已核验 " + count + " / " + names.length + " 个所选文件。其他文件未核验。",
      severity: count === names.length ? "success" : "warning", pending: false };
  }
  if ((label === "提交" || label === "提交预览") && outcome === "planned") {
    return { text: "提交预览已生成，未提交作业。", severity: "success", pending: false };
  }
  if (label === "恢复 / 下一轮" && outcome === "planned")
    return { text: "仅预览恢复方案，未创建下一轮，未提交。", severity: "success", pending: false };
  if (label === "恢复 / 下一轮" && ["inputs_recovered", "prepared"].includes(outcome) &&
      result.submission_performed === false && result.task_id) {
    if (result.recovery_reused === true)
      return { text: `复用已有下一轮：${result.task_id}，本次未提交。打开该任务核对当前状态。`, severity: "success", pending: false };
    const step = outcome === "inputs_recovered" ? "已恢复输入" : "已准备下一轮";
    return { text: `${step}：${result.task_id}，未提交。请打开下一轮核对准备状态。`, severity: "success", pending: false };
  }
  const scheduler = Array.isArray(result.scheduler_states) ? result.scheduler_states.map(formatStatus).join("、") : "";
  return { text: `${label}：已完成${scheduler ? ` · ${scheduler}` : ""}。${label === "读取日志" ? "日志已更新到下方“日志与产物”。" : label === "查询状态" ? "下方显示最近一次实际查询结果。" : ""}`, severity: "success", pending: false };
}

function key(value: string): string {
  return value.trim().toLowerCase().replace(/[\s-]+/g, "_");
}

function absent(value: unknown): boolean {
  return value === undefined || value === null || typeof value === "string" && ["", "not provided", "n/a", "none", "(null)"].includes(value.trim().toLowerCase());
}

/** Map common lifecycle and scheduler states to concise Chinese labels. */
export function formatStatus(value: unknown): string {
  if (absent(value)) return MISSING_LABEL;
  if (typeof value !== "string") return formatText(value);
  const raw = value.trim();
  if (!raw) return MISSING_LABEL;
  const state = key(raw.replace(/\s+by\s+.*$/i, "").split("+")[0]);
  return STATUS_LABELS[state] || (/[^\x00-\x7f]/.test(raw) ? raw : "其他状态（详情见提示）");
}

/** Keep the original value available to a tooltip/details view when useful. */
export function rawValue(value: unknown): string | undefined {
  if (value === undefined || value === null || value === "") return undefined;
  if (typeof value === "object") {
    try { return JSON.stringify(value); } catch { return undefined; }
  }
  return String(value);
}

/** Format a scalar for a normal field without leaking object JSON into cards. */
export function formatText(value: unknown): string {
  if (absent(value)) return MISSING_LABEL;
  if (Array.isArray(value)) return value.map(formatText).join("、") || MISSING_LABEL;
  if (typeof value === "object") {
    const record = value as Record<string, unknown>;
    for (const name of ["message", "summary", "reason", "error", "text"]) {
      if (typeof record[name] === "string" && !absent(record[name])) return String(record[name]);
    }
    return Object.keys(record).length ? "已提供详细信息（详情见提示）" : MISSING_LABEL;
  }
  return String(value);
}

// Reuse the locale lookup for a synchronous batch only. Subsequent renders
// must still pick up a laptop's current time zone.
let batchClock: Intl.DateTimeFormat | undefined;

/**
 * Format an ISO timestamp in the browser's local timezone.  Seconds and the
 * original offset are intentionally omitted from the normal card; callers can
 * use rawValue(value) for a title/details view.
 */
export function formatLocalTime(value: unknown): string {
  if (absent(value)) return MISSING_LABEL;
  const source = String(value);
  const date = new Date(source);
  if (Number.isNaN(date.valueOf())) return source;
  try {
    if (!batchClock) {
      batchClock = new Intl.DateTimeFormat(undefined, {dateStyle: "short", timeStyle: "short"});
      void Promise.resolve().then(() => { batchClock = undefined; });
    }
    return batchClock.format(date);
  } catch {
    return date.toLocaleString(undefined, { year: "numeric", month: "2-digit", day: "2-digit", hour: "2-digit", minute: "2-digit" });
  }
}

function nebReading(band: Record<string, any> | undefined, historical: boolean): string | undefined {
  const images = band?.images;
  if (band?.scope !== "directory_snapshot" || band.image_sequence_verified !== true ||
      !Array.isArray(images) || !images.length || images.length > 32 ||
      images.some((image, i) => image?.image_id !== String(i + 1).padStart(2, "0"))) return;
  const count = (key: string) => {
    const known = images.filter(image => typeof image[key] === "boolean");
    const unknown = images.length - known.length;
    const measured = known.length ? String(known.filter(image => image[key]).length) : "—";
    return measured + (key === "started" ? "/" + images.length : "") + (unknown ? "（未核实 " + unknown + "）" : "");
  };
  const range = (key: string) => {
    const values = images.filter(image => image.started === true).map(image => image[key])
      .filter(value => Number.isSafeInteger(value) && value >= (key === "completed_ionic_steps" ? 0 : 1));
    if (!values.length) return "—";
    const low = Math.min(...values), high = Math.max(...values);
    const absent = images.length - values.length;
    return String(low) + (high > low ? "–" + high : "") + (absent ? "（缺测 " + absent + "）" : "");
  };
  return [historical ? "NEB 历史目录快照" : "NEB 目录快照", "启动 " + count("started"), "异常 " + count("abnormal"),
    "离子步 " + range("ionic_step"), "已完成离子步 " + range("completed_ionic_steps"), "电子步 " + range("electronic_step")].join(" · ");
}

export function formatForceProgress(task: Record<string, any>): string | undefined {
  return progressReading(task)?.text;
}

/** Use only a row bound by the task service, never the first job of a monitor. */
export function progressReading(task: Record<string, any>): {text: string; images?: [string, string][]} | undefined {
  const row = task.scientific_progress ?? task.progress?.scientific_progress ?? task.progress;
  if (!row || typeof row !== "object" || Array.isArray(row) || !row.job_id || !row.workdir) return;
  const scheduler = task.scheduler || task.scheduler_observation || task.observation || {};
  const ids = [task.job_id, scheduler.job_id].filter(id => id != null).map(String);
  const assigned = Array.isArray(task.job_ids) ? task.job_ids.map(String) : [];
  if ((!ids.length && !assigned.length) || ids.some(id => id !== String(row.job_id)) ||
      (assigned.length && !assigned.includes(String(row.job_id))) ||
      [task.remote_workdir, scheduler.workdir].some(path => path && path !== row.workdir) ||
      scheduler.identity_verified === false || /^(PENDING|CONFIGURING)$/i.test(scheduler.state || task.scheduler_state)) return;
  const clock = typeof row.sampled_at === "string" && /T.*(?:Z|[+-]\d{2}:?\d{2})$/i.test(row.sampled_at)
    && Number.isFinite(Date.parse(row.sampled_at));
  const stale = row.stale || task.stale || scheduler.stale || task.monitor?.stale ||
    ("sampled_at" in row && !clock);
  const band = nebReading(row.neb_progress, stale);
  const reading = [band, forceReading(row, stale)].filter(Boolean).join(" · ");
  if (!reading) return;
  const text = reading + (clock ? " · 采样于 " + formatLocalTime(row.sampled_at) : " · 采样时间未知");
  if (!band) return {text};
  const step = (value: number, min = 1) => Number.isSafeInteger(value) && value >= min ? String(value) : "—";
  const images = row.neb_progress.images.map((image: Record<string, any>): [string, string] => {
    const status = image.abnormal === true ? "有异常" : image.abnormal === false ? "未见异常" : "异常未核实";
    const progress = image.started === true
      ? "离子步 " + step(image.ionic_step) + " · 已完成 " + step(image.completed_ionic_steps, 0) + " · 电子步 " + step(image.electronic_step)
      : image.started === false ? "未启动" : "启动未核实";
    return ["图像 " + image.image_id, progress + " · " + status];
  });
  return {text, images};
}

function forceReading(row: Record<string, any>, historical = false): string | undefined {
  const valid = magnitude;
  const display = (value: number) => Number(value.toPrecision(4)).toString();
  const atom = (id: unknown) => valid(id) && Number.isInteger(id) && id > 0 ? `原子 ${id}` : "原子编号未知";
  const raw = row.max_force_ev_per_ang, active = activeReading(row);
  if (!valid(raw) && row.force_scope !== "unavailable") return;
  const parts: string[] = [];
  if (historical) parts.push("历史采样");
  if (row.latest_force_block_complete === false) parts.push(valid(raw) ? "末步未完整，仅列最近可用值" : "末步未完整");
  const known = valid(raw) && valid(active);
  if (known) {
    parts.push(`活动方向最大力 ${display(active)} eV/Å（${atom(row.active_max_force_atom_1based)}）`);
  } else if (!valid(raw)) {
    parts.push("受力缺测");
  } else {
    parts.push(row.force_mask_warning === "no_active_directions" ? "无活动方向" : "活动方向最大力未知（约束或力表未核实）");
  }
  if (row.force_criterion_status === "not_applicable") parts.push("力阈值不适用");
  else if (valid(row.force_threshold_ev_per_ang) && row.force_threshold_ev_per_ang > 0) {
    const ratio = !historical && known && agrees(active / row.force_threshold_ev_per_ang, row.force_to_threshold_ratio)
      ? `（${display(row.force_to_threshold_ratio)} 倍）` : "";
    parts.push(`力阈值 ${display(row.force_threshold_ev_per_ang)} eV/Å${ratio}`);
  } else parts.push("力阈值未知");
  if (!valid(raw)) return parts.join(" · ");
  const trend = known ? row.active_force_trend : row.raw_force_trend;
  const recent = trend?.recent_ev_per_ang;
  if (Array.isArray(recent) && recent.length > 1 && recent.length <= 5 && recent.every(valid) &&
      trend.aligned !== false && agrees(recent[recent.length - 1], known ? active : raw)) {
    const labels: Record<string, string> = { up: "上升", down: "下降", flat: "平稳" };
    parts.push(`${known ? "活动方向" : "原始力"}近 ${recent.length} 步 ${recent.map(display).join(" → ")} eV/Å（窗口趋势${labels[trend.label] || "未知"}）`);
  }
  if (row.force_scope === "summary_only") parts.push(`力摘要 ${display(raw)} eV/Å（未核实完整力表）`);
  else parts.push(`原始最大力 ${display(raw)} eV/Å（${atom(row.max_force_atom_1based)}，含固定原子）`);
  return parts.join(" · ");
}

function numberText(value: unknown): string {
  if (typeof value === "number" && Number.isFinite(value)) return value.toLocaleString();
  return formatText(value);
}

function durationSeconds(value: unknown): string {
  if (typeof value !== "number" || !Number.isFinite(value)) return formatText(value);
  const seconds = Math.max(0, Math.round(value));
  const days = Math.floor(seconds / 86400), hours = Math.floor((seconds % 86400) / 3600), minutes = Math.floor((seconds % 3600) / 60), remainder = seconds % 60;
  return [days ? `${days} 天` : "", hours ? `${hours} 小时` : "", minutes ? `${minutes} 分钟` : "", remainder ? `${remainder} 秒` : ""].filter(Boolean).join(" ") || "0 秒";
}

/** Durations are scheduler wall-clock values, not local timestamps. */
export function formatDuration(value: unknown): string {
  if (absent(value)) return MISSING_LABEL;
  if (typeof value === "number") return durationSeconds(value);
  const text = String(value);
  if (text.toUpperCase() === "UNLIMITED") return "不限时";
  const match = /^(?:(\d+)-)?(\d+):(\d{2}):(\d{2})$/.exec(text);
  if (!match) return text;
  return durationSeconds(Number(match[1] || 0) * 86400 + Number(match[2]) * 3600 + Number(match[3]) * 60 + Number(match[4]));
}

export function formatSource(value: unknown): string {
  const label = { recorded_task_authority: "任务记录", recorded_observation: "调度器采样记录", remote_file_tail: "远端日志末尾", scontrol: "Slurm 实时查询", sacct: "Slurm 作业账单", "scontrol/sacct": "Slurm 查询" }[String(value)];
  return label || formatText(value);
}

const RESOURCE_LABELS: Record<string, string> = {
  nodes: "节点",
  max_nodes: "最多节点数",
  node_count: "节点数",
  ntasks: "任务数",
  tasks: "任务数",
  max_ntasks: "最多任务数",
  cpus: "CPU",
  cores: "CPU 核数",
  max_cpus: "最多 CPU",
  cpus_per_task: "每任务 CPU",
  memory: "内存",
  memory_mb: "内存",
  mem_mb: "内存",
  mem: "内存",
  ram: "内存",
  gpus: "GPU",
  ngpus: "GPU",
  partition: "分区",
  queue: "队列",
  walltime: "时限",
  time_limit: "时限",
  walltime_minutes: "时限",
  time_limit_minutes: "时限",
  walltime_seconds: "时限",
  max_walltime_seconds: "最长时限",
  max_walltime_minutes: "最长时限",
  max_walltime: "最长时限",
  max_rss: "峰值内存",
  total_cpu: "CPU 总用时",
};

function resourceValue(name: string, value: unknown): string {
  if (name === "walltime_seconds" || name === "max_walltime_seconds") return durationSeconds(value);
  if (["walltime_minutes", "time_limit_minutes", "max_walltime_minutes"].includes(name)) {
    return typeof value === "number" && Number.isFinite(value) ? durationSeconds(value * 60) : formatText(value);
  }
  if (["walltime", "time_limit", "max_walltime", "total_cpu"].includes(name)) return formatDuration(value);
  if (["memory_mb", "mem_mb"].includes(name)) return `${numberText(value)} MB`;
  if (name === "memory" && typeof value === "string") {
    const match = /^(\d+(?:\.\d+)?[KMGT]?)([cn])$/i.exec(value);
    if (match) return `${match[1]} / ${match[2].toLowerCase() === "c" ? "CPU" : "节点"}`;
  }
  return ["nodes", "node_count", "ntasks", "tasks", "max_ntasks", "cpus", "cpus_per_task", "gpus", "ngpus"].includes(name)
    ? numberText(value)
    : formatText(value);
}

/** Render known resource fields as a compact human-readable summary. */
export function formatResource(value: unknown): string {
  if (value === null || absent(value)) return MISSING_LABEL;
  if (typeof value !== "object") return formatText(value);
  if (Array.isArray(value)) return value.map(item => formatResource(item)).filter(item => item !== MISSING_LABEL).join(" · ") || MISSING_LABEL;
  const entries: string[] = [];
  for (const [name, item] of Object.entries(value as Record<string, unknown>)) {
    if (absent(item)) continue;
    const container = { resources: "", requested: "申请", allocated: "分配", observed_usage: "用量", requested_resources: "申请", allocated_resources: "分配" }[name];
    if (container !== undefined && typeof item === "object") {
      const nested = formatResource(item);
      if (nested !== MISSING_LABEL) entries.push(container ? `${container}：${nested}` : nested);
      continue;
    }
    if (name === "whole_node" || name === "exclusive") {
      if (item === true) entries.push("独占节点");
      if (item === false) entries.push("共享节点");
      continue;
    }
    const label = RESOURCE_LABELS[name];
    if (!label) continue;
    entries.push(`${label} ${resourceValue(name, item)}`);
  }
  return entries.join(" · ") || (Object.keys(value).length ? "其他资源信息（详情见提示）" : MISSING_LABEL);
}

export function formatMonitor(value: unknown): string {
  if (!value || typeof value !== "object") return formatText(value);
  const monitor = value as Record<string, unknown>;
  const status = absent(monitor.status) ? undefined : formatStatus(monitor.status);
  const stale = monitor.stale === true ? "观察已过期" : monitor.stale === false ? "按最近采样" : undefined;
  const deadline = absent(monitor.deadline) ? undefined : `截至 ${formatLocalTime(monitor.deadline)}`;
  const parts = [status, stale, deadline].filter(Boolean);
  return parts.length ? parts.join(" · ") : "已记录监控信息";
}

/** A member's terminal state describes scheduling only, not scientific success. */
type Member = { job_id: string; observation: string; state: string; terminal: boolean; reason?: string; exit_code?: string };
export function exitEvidence(task: Record<string, any>): string {
  const conflicts = task.scheduler_exit_conflicts;
  if (!conflicts || task.backend === "local" || !Array.isArray(task.job_ids)) return "";
  const lines: string[] = [];
  for (const job of task.job_ids) {
    const entry = conflicts[job];
    if (!entry?.reason) continue;
    const code = entry.reason === "completed_exit_not_zero" && entry.exit_code ? " " + entry.exit_code : "";
    lines.push(job + " " + formatDiagnostic(entry.reason) + code);
  }
  return lines.length ? "退出待核对 · " + lines.join(" · ") : "";
}

export function jobGroup(task: Record<string, any>) {
  const ids = task.job_ids;
  if (task.backend === "local" || !Array.isArray(ids) || ids.length < 2) return;
  const rows = task.scheduler?.members;
  const members: Member[] = ids.map((id, index) => {
    const row = rows?.[index];
    return row?.job_id === String(id) ? row :
      { job_id: String(id), observation: "unobserved", state: "UNKNOWN", terminal: false };
  });
  const counts = new Map<string, number>(), failures: string[] = [];
  let active = false, uncertain = false;
  const details = members.map(row => {
    const known = row.observation === "confirmed";
    const label = known ? formatStatus(row.state) : row.observation === "unobserved" ? "未观测" : "未核实";
    counts.set(label, 1 + (counts.get(label) || 0));
    const diagnostic = known && row.terminal && row.state !== "COMPLETED" ?
      [row.reason && "原因 " + row.reason, row.exit_code && "退出码:信号 " + row.exit_code].filter(Boolean).join("，") : "";
    const text = row.job_id + " " + label + (diagnostic ? "（" + diagnostic + "）" : "");
    if (!known) uncertain = true;
    else if (!row.terminal) active = true;
    else if (row.state !== "COMPLETED") failures.push(text);
    return text;
  }).join(" · ");
  const summary = [...counts].map(([label, count]) => label + " " + count).join(" · ");
  const reason = active ? "仍有作业未结束，先等待并查询状态" :
    uncertain ? "成员状态未核实，先查询状态" :
    task.scheduler?.query_status === "failed" ? "上次查询未成功，先核实状态" : "";
  return { summary, details, members, failures, uncertain, reason };
}

/** Compare registered coordinates by row. Do not infer atom identity or unwrap a trajectory. */
export function compareSites(first: import("./structure-visuals").Structure, last: import("./structure-visuals").Structure) {
  const rows: { site: string; before: number[]; after: number[]; distance: number }[] = [];
  const triple = (point: number[]) => Array.isArray(point) && point.length === 3 && point.every(Number.isFinite);
  for (const row of [first, last]) {
    if (!row.symbols.length || row.positions.length !== row.symbols.length || !row.positions.every(triple) ||
        row.cell.length !== 3 || !row.cell.every(triple) || row.pbc.length !== 3 || !row.pbc.every(Boolean) ||
        row.metadata?.partial_occupancy || row.metadata?.is_ordered === false)
      return { rows, note: "结构不完整或占据未确认，不计算位移。" };
  }
  if (first.symbols.length !== last.symbols.length || first.symbols.some((s, i) => s !== last.symbols[i]))
    return { rows, note: "原子数或元素顺序不同，不计算位移。" };
  if (first.cell.some((v, i) => v.some((x, j) => x !== last.cell[i][j])))
    return { rows, note: "晶胞已改变，不直接比较笛卡尔位移。" };
  first.positions.forEach((before, i) => {
    const after = last.positions[i];
    const distance = Math.hypot(...before.map((x, j) => x - after[j]));
    rows.push({site: first.symbols[i] + " #" + (i + 1), before, after, distance});
  });
  rows.sort((a, b) => b.distance - a.distance);
  return { rows, note: "最大坐标差 " + measurement(rows[0].distance) + " Å · " + rows[0].site +
    "。按原子序号比较笛卡尔坐标，未校正跨周期边界或同元素换序，不代表实际运动路径。" };
}
